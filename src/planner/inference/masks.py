# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from ...core.attention.flex import FlexMask
from ...core.attention.flex.policy import FlexRuntimePolicy

DEAD = -1
DEAD_TEXT_QUERY = -2  # distinct from DEAD so padded queries never match filler keys
SEGMENT_LF_STRIDE = 1 << 24


def make_interval_mask_fn(*, key_lf: Tensor, query_begin: Tensor, query_end: Tensor) -> Callable:
    # `key >= 0` prevents negative stream-start intervals from matching DEAD (-1) cache slots.
    _require_int32(key_lf=key_lf, query_begin=query_begin, query_end=query_end)

    def mask_fn(q, k) -> Tensor:
        key = key_lf[k[0]]
        return (key >= 0) & (key >= query_begin[q[0]]) & (key < query_end[q[0]])

    return mask_fn


def make_plan_self_mask_fn(*, plan_id: Tensor) -> Callable:
    """Bidirectional attention inside one live candidate, and nowhere else."""
    _require_int32(plan_id=plan_id)

    def mask_fn(q, k) -> Tensor:
        query_plan = plan_id[q[0]]
        return (query_plan >= 0) & (plan_id[k[0]] == query_plan)

    return mask_fn


def make_caption_causal_mask_fn(*, block_begin: Tensor) -> Callable:
    """One caption on its encode axis: causal within the caption, filler never a query or a key.

    `block_begin[q]` is 0 on the caption's rows and the axis length on the filler tail: on a caption
    row `k <= q` admits exactly the caption's rows up to its own, and on a filler row no `k` reaches
    `block_begin[q]`, so the row is empty and flex returns zeros for it."""
    _require_int32(block_begin=block_begin)

    def mask_fn(q, k) -> Tensor:
        return (k[0] <= q[0]) & (k[0] >= block_begin[q[0]])

    return mask_fn


def make_text_route_mask_fn(*, query_route: Tensor, key_route: Tensor) -> Callable:
    """A query reads the caption block whose id it carries. Padded queries carry
    `DEAD_TEXT_QUERY` and filler keys `DEAD`, so one comparison suffices."""
    _require_int32(query_route=query_route, key_route=key_route)

    def mask_fn(q, k) -> Tensor:
        return key_route[k[0]] == query_route[q[0]]

    return mask_fn


@dataclass(frozen=True)
class CleanLayout:
    """One clean chunk as the query axis, with its self, history and caption masks."""

    n_real_tokens: int  # the chunk's tokens; they lead the axis
    positions: Tensor  # [query_tokens, 3] fp32
    self_mask: FlexMask
    history_mask: FlexMask
    text_mask: FlexMask


@dataclass(frozen=True)
class PlanGroup:
    segment: int  # the history segment (session) this group reads
    start_lf: int  # first denoised latent frame, on that session's clock
    num_lf: int
    context_lf: int  # clean latent frames visible immediately before `start_lf`
    num_plans: int
    text_block: int  # the caption block this group reads


@dataclass(frozen=True)
class PlanLayout:
    """Every group of one plan call on one query axis, group-major then `[candidate, latent frame,
    token]`, with the self, history and caption masks."""

    n_real_tokens: int
    group_rows: tuple[slice, ...]  # per group: its rows of the query axis
    positions: Tensor  # [query_tokens, 3] fp32
    self_mask: FlexMask
    history_mask: FlexMask
    text_mask: FlexMask


def frame_positions(
    *, first_lf: int, n_lf: int, grid_hw: tuple[int, int], position_units_per_lf: float, device: torch.device
) -> Tensor:
    """[n_lf * tokens_per_lf, 3] fp32: `(time, row, column)` of the tokens of consecutive latent
    frames, frame-major, row-major inside a frame."""
    grid_h, grid_w = grid_hw
    lf = torch.arange(first_lf, first_lf + n_lf, dtype=torch.float32, device=device)
    positions = torch.zeros(n_lf, grid_h * grid_w, 3, dtype=torch.float32, device=device)
    positions[:, :, 0] = lf[:, None] * position_units_per_lf
    positions[:, :, 1] = torch.arange(grid_h, dtype=torch.float32, device=device).repeat_interleave(grid_w)[None]
    positions[:, :, 2] = torch.arange(grid_w, dtype=torch.float32, device=device).repeat(grid_h)[None]
    return positions.flatten(0, 1)


def build_clean_layout(
    *,
    first_lf: int,
    n_lf: int,
    stream_window_lf: int,
    history_key_lf: Tensor,
    text_key_route: Tensor,
    grid_hw: tuple[int, int],
    position_units_per_lf: float,
    policy: FlexRuntimePolicy,
    query_tokens: int,
) -> CleanLayout:
    """A clean chunk of latent frames `first_lf .. first_lf + n_lf - 1`.

    A token of latent frame `l` sees clean latent frames `[l + 1 - stream_window_lf, l]`: those of
    its own chunk through the self mask (bidirectional inside a frame, causal across frames), and
    those cached BEFORE the chunk through the history mask. The history interval ends at
    `first_lf`, not at `l + 1`: the two are the same thing when the chunk continues the stream,
    and a chunk scored at an earlier time must not see the cached frames it stands in for.

    Args:
        history_key_lf: [history_tokens] int32, the latent frame of every cached row (-1: none).
        text_key_route: [text_tokens] int32, 0 on the caption's tokens, -1 on filler.
    """
    assert first_lf >= 0 and n_lf >= 1, f"first_lf={first_lf}, n_lf={n_lf}"
    device = history_key_lf.device
    tokens_per_lf = grid_hw[0] * grid_hw[1]
    n_real = n_lf * tokens_per_lf
    assert n_real <= query_tokens, f"a chunk of {n_lf} latent frames needs {n_real} rows, the axis has {query_tokens}"

    query_lf = torch.full((query_tokens,), DEAD, dtype=torch.int32, device=device)
    query_lf[:n_real] = torch.arange(first_lf, first_lf + n_lf, dtype=torch.int32, device=device).repeat_interleave(
        tokens_per_lf
    )
    # Dead queries keep the empty interval [0, 0).
    begin = torch.zeros(query_tokens, dtype=torch.int32, device=device)
    self_end, history_end = torch.zeros_like(begin), torch.zeros_like(begin)
    begin[:n_real] = query_lf[:n_real] + 1 - stream_window_lf
    self_end[:n_real] = query_lf[:n_real] + 1
    history_end[:n_real] = first_lf
    query_route = torch.full((query_tokens,), DEAD_TEXT_QUERY, dtype=torch.int32, device=device)
    query_route[:n_real] = 0

    positions = torch.zeros(query_tokens, 3, dtype=torch.float32, device=device)
    positions[:n_real] = frame_positions(
        first_lf=first_lf, n_lf=n_lf, grid_hw=grid_hw, position_units_per_lf=position_units_per_lf, device=device
    )
    return CleanLayout(
        n_real_tokens=n_real,
        positions=positions,
        self_mask=_mask(
            make_interval_mask_fn(key_lf=query_lf, query_begin=begin, query_end=self_end),
            query_tokens,
            query_tokens,
            policy,
            device,
        ),
        history_mask=_mask(
            make_interval_mask_fn(key_lf=history_key_lf, query_begin=begin, query_end=history_end),
            query_tokens,
            history_key_lf.shape[0],
            policy,
            device,
        ),
        text_mask=_mask(
            make_text_route_mask_fn(query_route=query_route, key_route=text_key_route),
            query_tokens,
            text_key_route.shape[0],
            policy,
            device,
        ),
    )


def segment_key_lf(slot_frame: Tensor, *, tokens_per_lf: int, segment_tokens: int) -> Tensor:
    """The history key ids of an arena of sessions.

    Args:
        slot_frame: [n_segments, n_slots] int32, the latent frame each cache slot holds (-1: none).
    Returns:
        [n_segments * segment_tokens] int32: `segment * SEGMENT_LF_STRIDE + latent frame` on a
        live row, -1 on an empty slot and on each segment's tail.
    """
    _require_int32(slot_frame=slot_frame)
    n_segments, n_slots = slot_frame.shape
    assert n_slots * tokens_per_lf <= segment_tokens, f"{n_slots} slots x {tokens_per_lf} exceed {segment_tokens}"
    assert n_segments * SEGMENT_LF_STRIDE <= 2**31 - 1, f"{n_segments} segments overflow the int32 segment code"
    base = torch.arange(n_segments, dtype=torch.int32, device=slot_frame.device)[:, None] * SEGMENT_LF_STRIDE
    coded = torch.where(slot_frame >= 0, slot_frame + base, slot_frame)  # [n_segments, n_slots]
    out = torch.full((n_segments, segment_tokens), DEAD, dtype=torch.int32, device=slot_frame.device)
    out[:, : n_slots * tokens_per_lf] = coded.repeat_interleave(tokens_per_lf, dim=1)
    return out.flatten()


def build_plan_layout(
    groups: Sequence[PlanGroup],
    *,
    history_key_lf: Tensor,
    text_key_route: Tensor,
    grid_hw: tuple[int, int],
    position_units_per_lf: float,
    policy: FlexRuntimePolicy,
    query_tokens: int,
) -> PlanLayout:
    """Lay the groups of one plan call on the query axis and build its three masks.

    A token of a group sees its own candidate (self), the clean latent frames
    `[start_lf - context_lf, start_lf)` of its session's segment (history; a longer context than
    the stream has is cut at latent frame 0), and its caption block (text). Zero context and a
    window from latent frame 0 are value changes: the history interval is empty.

    Args:
        history_key_lf: [n_segments * segment_tokens] int32 from `segment_key_lf`.
        text_key_route: [text_tokens] int32, the block index on a caption's tokens, -1 on filler.
    """
    assert groups, "a plan call needs at least one group"
    device = history_key_lf.device
    tokens_per_lf = grid_hw[0] * grid_hw[1]
    n_real = sum(group.num_plans * group.num_lf for group in groups) * tokens_per_lf
    assert n_real <= query_tokens, f"the groups need {n_real} rows, the plan axis has {query_tokens}"

    plan_id = torch.full((query_tokens,), DEAD, dtype=torch.int32, device=device)
    begin = torch.zeros(query_tokens, dtype=torch.int32, device=device)  # dead queries: the empty [0, 0)
    end = torch.zeros_like(begin)
    query_route = torch.full((query_tokens,), DEAD_TEXT_QUERY, dtype=torch.int32, device=device)
    positions = torch.zeros(query_tokens, 3, dtype=torch.float32, device=device)
    group_rows, row, next_plan = [], 0, 0
    for group in groups:
        assert group.num_plans >= 1 and group.num_lf >= 1 and group.context_lf >= 0 and group.start_lf >= 0, group
        assert group.start_lf + group.num_lf <= SEGMENT_LF_STRIDE, (
            f"latent frame {group.start_lf + group.num_lf} exceeds the segment code range {SEGMENT_LF_STRIDE}"
        )
        tokens_per_plan = group.num_lf * tokens_per_lf
        rows = slice(row, row + group.num_plans * tokens_per_plan)
        plan_id[rows] = torch.arange(
            next_plan, next_plan + group.num_plans, dtype=torch.int32, device=device
        ).repeat_interleave(tokens_per_plan)
        segment_base = group.segment * SEGMENT_LF_STRIDE
        # Cutting the interval at latent frame 0 keeps it inside this segment's code range.
        begin[rows] = segment_base + max(group.start_lf - group.context_lf, 0)
        end[rows] = segment_base + group.start_lf
        query_route[rows] = group.text_block
        positions[rows] = frame_positions(
            first_lf=group.start_lf,
            n_lf=group.num_lf,
            grid_hw=grid_hw,
            position_units_per_lf=position_units_per_lf,
            device=device,
        ).repeat(group.num_plans, 1)
        group_rows.append(rows)
        row, next_plan = rows.stop, next_plan + group.num_plans
    assert row == n_real
    return PlanLayout(
        n_real_tokens=n_real,
        group_rows=tuple(group_rows),
        positions=positions,
        self_mask=_mask(make_plan_self_mask_fn(plan_id=plan_id), query_tokens, query_tokens, policy, device),
        history_mask=_mask(
            make_interval_mask_fn(key_lf=history_key_lf, query_begin=begin, query_end=end),
            query_tokens,
            history_key_lf.shape[0],
            policy,
            device,
        ),
        text_mask=_mask(
            make_text_route_mask_fn(query_route=query_route, key_route=text_key_route),
            query_tokens,
            text_key_route.shape[0],
            policy,
            device,
        ),
    )


def build_text_mask(
    layout: PlanLayout, groups: Sequence[PlanGroup], *, text_key_route: Tensor, policy: FlexRuntimePolicy
) -> FlexMask:
    """A second caption mask for the same query rows (the other guidance branch as its own
    forward): `groups` name, row for row, the caption block each group reads in that forward."""
    device = text_key_route.device
    query_tokens = layout.positions.shape[0]
    query_route = torch.full((query_tokens,), DEAD_TEXT_QUERY, dtype=torch.int32, device=device)
    for rows, group in zip(layout.group_rows, groups, strict=True):
        query_route[rows] = group.text_block
    return _mask(
        make_text_route_mask_fn(query_route=query_route, key_route=text_key_route),
        query_tokens,
        text_key_route.shape[0],
        policy,
        device,
    )


def _mask(
    mask_fn: Callable, q_tokens: int, kv_tokens: int, policy: FlexRuntimePolicy, device: torch.device
) -> FlexMask:
    assert q_tokens % policy.q_block_size == 0, f"query axis {q_tokens} is not a multiple of {policy.q_block_size}"
    assert kv_tokens % policy.kv_block_size == 0, f"key axis {kv_tokens} is not a multiple of {policy.kv_block_size}"
    return FlexMask.from_mask_fn(
        mask_fn, q_arr_shape=(q_tokens,), kv_arr_shape=(kv_tokens,), device=device, policy=policy
    )


def _require_int32(**rows: Tensor) -> None:
    for name, row in rows.items():
        assert row.dtype == torch.int32, f"mask id row {name} must be int32, got {row.dtype}"
