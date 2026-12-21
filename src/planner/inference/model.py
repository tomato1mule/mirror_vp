# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import math
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import Tensor

from ...adapters.cosmos3.config import SPATIAL_PATCH
from ...adapters.cosmos3.generator import unpatchify
from ...adapters.wan.tokenizer import WanVideoTokenizer
from ...core.diffusion.unipc import UniPCFlowSolver
from ...core.kv_cache import EMPTY, RollingKvCache
from ...core.runtime import require_fp8_device
from ..captions import WindowCaption
from ..net import PlannerNet
from .config import InferenceConfig, InferenceGeometry
from .masks import DEAD, DEAD_TEXT_QUERY, PlanGroup, build_plan_layout, build_text_mask, segment_key_lf
from .text_bank import TextBank, TextEntry, TextId, reanchored_keys

_COMPILE = {"fullgraph": True, "dynamic": False}
# Note on FP8 inference (`config.fp8=True`): `PerTensor` dynamic activation quantization scales all rows
# of a single forward by one shared max, coupling parallel guidance branches / batched requests slightly;
# in bf16 rows are independent up to reduction rounding. Precision: bf16/FP8 trunk, fp32 islands, fp64 solver.
#
# A session numbers its states from `segment * VERSION_STRIDE`, so a receipt taken from one session
# never validates on another. A version advances by one per reset and per committed latent frame.
VERSION_STRIDE = 1 << 40
# Positions are fp32 and only their differences matter, but the differences are taken from absolute
# coordinates: at 2^17 units the spacing of fp32 is 2^-6, a phase error of 0.008 rad on the fastest
# rotary pair, the size of bf16 rounding. A stream that would pass it is refused; `reset` restarts
# the clock.
MAX_POSITION_UNITS = float(1 << 17)


def _spans_match(a: tuple[float, float] | None, b: tuple[float, float] | None) -> bool:
    if a is None or b is None:
        return a is b
    return math.isclose(a[0], b[0], abs_tol=1e-6) and math.isclose(a[1], b[1], abs_tol=1e-6)


@dataclass(frozen=True, eq=False)
class PlanRequest:
    """One window to plan, for one session.

    `start_lf=None` is the session's next latent frame; `context_lf=None` the model's maximum.
    `text` / `negative_text` are stored ids or raw captions (raw captions need the resident
    encoder); `None` for `text` is the metadata-only caption, and `None` for `negative_text`
    drops the semantic caption of `text` while preserving any effective `(start_s, end_s)` span.
    `negative_text` is read when `text_guidance_scale` is a number or when
    `auto_guidance_drops_window_caption` is True (allowing a pre-cached caption-dropped `TextId`
    after `release_encoder()`).
    `auto_guidance_drops_window_caption` routes the guide net to the caption-dropped window entry;
    mutually exclusive with `text_guidance_scale` (since it already folds the caption contrast into
    `auto_guidance_scale`).
    `generator` (on the model's device) draws this request's noise; `None` uses the device's
    default generator."""

    session: "PlannerSession"  # noqa: F821 (session.py)
    num_lf: int
    num_plans: int = 1
    start_lf: int | None = None
    context_lf: int | None = None
    text: TextId | WindowCaption | None = None
    negative_text: TextId | WindowCaption | None = None
    text_guidance_scale: float | None = None
    auto_guidance_scale: float | None = None
    auto_guidance_drops_window_caption: bool = False
    generator: torch.Generator | None = None


@dataclass(frozen=True, eq=False)
class Plan:
    """`num_plans` candidate continuations of one session."""

    latents: Tensor  # [num_plans, num_lf, h, w, C] fp32
    start_lf: int  # the latent frame the window starts at, on the session's clock
    context_lf: int
    session_version: int  # the session state the plan was made in
    request: PlanRequest


class PlannerModel:
    @property
    def device(self) -> torch.device:
        return self.net.device

    def __init__(
        self,
        config: InferenceConfig,
        *,
        net: PlannerNet,
        tokenizer: WanVideoTokenizer,
        text_bank: TextBank,
        geometry: InferenceGeometry,
        guide_net: PlannerNet | None = None,
    ):
        """
        Args:
            net: on its device, not yet quantized or compiled; a bf16 build for inference.
            tokenizer: the video codec, on the same device.
            text_bank: built from the same `geometry` (it may already have released its encoder).
            guide_net: the weaker net of autoguidance; None: no autoguidance.
        """
        if not isinstance(net, PlannerNet):
            raise TypeError(f"net must be a PlannerNet, got {type(net).__name__}")
        patch_dim = SPATIAL_PATCH * SPATIAL_PATCH * geometry.latent_channels
        if net.generator.config.patch_latent_dim != patch_dim:
            raise ValueError(
                f"the net takes patches of {net.generator.config.patch_latent_dim} dims, the tokenizer gives {patch_dim}"
            )
        attention = net.generator.config.stack.block.attention
        if guide_net is not None:
            if not isinstance(guide_net, PlannerNet):
                raise TypeError(f"guide_net must be a PlannerNet or None, got {type(guide_net).__name__}")
            if guide_net is net:
                raise ValueError("guide_net must be a distinct PlannerNet instance from net")
            if guide_net.device != net.device:
                raise ValueError(f"guide net on {guide_net.device}, net on {net.device}")
            if guide_net.generator.config.patch_latent_dim != patch_dim:
                raise ValueError(
                    f"guide net takes patches of {guide_net.generator.config.patch_latent_dim} dims, expected {patch_dim}"
                )
            guide_attn = guide_net.generator.config.stack.block.attention
            if (
                guide_net.generator.n_layers != net.generator.n_layers
                or (guide_attn.kv_num_heads, guide_attn.head_dim) != (attention.kv_num_heads, attention.head_dim)
            ):
                raise ValueError(
                    "guide net must match net's n_layers and (kv_num_heads, head_dim) to share text KV buffers"
                )
        if hasattr(tokenizer, "device") and tokenizer.device != net.device:
            raise ValueError(f"tokenizer on {tokenizer.device}, net on {net.device}")
        if text_bank.geometry is not geometry:
            raise ValueError("the text bank and the model must be built from the same InferenceGeometry object")
        self.config, self.geometry, self.tokenizer, self.text_bank = config, geometry, tokenizer, text_bank
        self.patch_dim = patch_dim
        self.nets: tuple[PlannerNet, ...] = (net,) if guide_net is None else (net, guide_net)
        if config.fp8:
            require_fp8_device(net.device, owner="InferenceConfig.fp8")
        for net_index, built in enumerate(self.nets):
            built.eval().requires_grad_(False)
            if config.fp8:
                built.quantize()  # replaces linears: before compile
            if config.compile_whole_generator:
                # One static graph per shape for the generator; the velocity head and, on the main
                # net, the likelihood head apart from it. PlannerNet itself stays unwrapped, so that
                # hooks on `model.net` run.
                built.generator.compile(**_COMPILE)
                built.generator.velocity_head.compile(**_COMPILE)
                if net_index == 0:
                    built.likelihood_head.compile(**_COMPILE)
            else:
                built.compile_modules(**_COMPILE)
        tokenizer.compile_modules(**_COMPILE)
        self.net, self.guide_net = net, guide_net

        # ---- one arena per net: every session's cache is a segment of it ----
        device, n_layers = net.device, net.generator.n_layers
        arena_shape = (
            config.max_sessions * geometry.history_segment_tokens,
            attention.kv_num_heads,
            attention.head_dim,
        )
        self._arenas = tuple(
            [
                (
                    torch.zeros(arena_shape, dtype=torch.bfloat16, device=device),
                    torch.zeros(arena_shape, dtype=torch.bfloat16, device=device),
                )
                for _ in range(n_layers)
            ]
            for _ in self.nets
        )
        # [n_nets, max_sessions, cache_length_lf] int32: per-net slot frames so each cache owns its
        # own snapshot/rollback metadata independently even when a mid-chunk failure hits net 1.
        self._slot_frame = torch.full(
            (len(self.nets), config.max_sessions, config.cache_length_lf), EMPTY, dtype=torch.int32, device=device
        )
        # ---- the caption buffers of plan and clean forwards (planned once at construction) ----
        text_rows = geometry.plan_text_blocks * geometry.text_block_tokens
        self._text_shape = (text_rows, attention.kv_num_heads, attention.head_dim)
        n_text_buffers = (1 if config.parallel_guidance else 2) + (0 if guide_net is None else 1)
        self._text_buffers: tuple[list[tuple[Tensor, Tensor]], ...] = tuple(
            [
                (
                    torch.zeros(self._text_shape, dtype=torch.bfloat16, device=device),
                    torch.zeros(self._text_shape, dtype=torch.bfloat16, device=device),
                )
                for _ in range(n_layers)
            ]
            for _ in range(n_text_buffers)
        )
        clean_text_shape = (geometry.text_block_tokens, attention.kv_num_heads, attention.head_dim)
        self._clean_text_buffer: list[tuple[Tensor, Tensor]] = [
            (
                torch.zeros(clean_text_shape, dtype=torch.bfloat16, device=device),
                torch.zeros(clean_text_shape, dtype=torch.bfloat16, device=device),
            )
            for _ in range(n_layers)
        ]
        self._clean_text_entry: TextEntry | None = None
        self._segment_versions: list[int] = [segment * VERSION_STRIDE for segment in range(config.max_sessions)]
        self._sessions: dict[int, "PlannerSession"] = {}  # noqa: F821
        self._busy = False

    # ===========================================================================================
    # Sessions.
    # ===========================================================================================
    def new_session(self, *, decoding: bool = False) -> "PlannerSession":  # noqa: F821
        """A stream of its own on the shared weights. At most `max_sessions` are alive; `close()`
        returns a session's segment.

        `decoding`: when True, the session maintains a continuous decode stream and returns decoded
        pixels on every committed `reset()` / `observe()`. When False, `reset()` / `observe()` skip
        the pixel decoder and `session.decode(plan)` decodes on demand from a short latent prefix."""
        from .session import PlannerSession

        free = [segment for segment in range(self.config.max_sessions) if segment not in self._sessions]
        if not free:
            raise RuntimeError(f"all max_sessions={self.config.max_sessions} sessions are in use; close one")
        segment = free[0]
        session = PlannerSession(
            self, segment, decoding=decoding, initial_version=self._segment_versions[segment]
        )
        self._sessions[segment] = session
        return session

    def session_cache(self, segment: int, net_index: int) -> RollingKvCache:
        """One session's cache of one net: views of that net's arena."""
        rows = slice(
            segment * self.geometry.history_segment_tokens, (segment + 1) * self.geometry.history_segment_tokens
        )
        return RollingKvCache.over(
            [(key[rows], value[rows]) for key, value in self._arenas[net_index]],
            self._slot_frame[net_index, segment],
            tokens_per_frame=self.geometry.tokens_per_lf,
        )

    @contextmanager
    def exclusive(self):
        """Calls are not reentrant: a call that fails halfway must not find another one's state."""
        if self._busy:
            raise RuntimeError("the planner model is in use by another call")
        self._busy = True
        try:
            yield
        finally:
            self._busy = False

    # ===========================================================================================
    # Planning.
    # ===========================================================================================
    @torch.no_grad()
    def plan(self, requests: Sequence[PlanRequest], *, num_steps: int = 20) -> list[Plan]:
        """Denoise every request's candidates in ONE generator forward per solver step (two with
        sequential guidance, and one more per step for the guide net). Sessions are not changed.

        All requests share the solver schedule (`num_steps`, the model's `flow_shift`). Each request
        holds at most `max_num_plans` candidates of at most `max_prediction_lf` latent frames, and a
        call holds at most `config.request_capacity` requests. It runs on the fixed plan axis
        whatever their number; a call with a numeric text-guidance scale runs the axis with both
        branches (`InferenceGeometry.plan_axis`)."""
        with self.exclusive():
            return self._plan(list(requests), num_steps)

    def _plan(self, requests: list[PlanRequest], num_steps: int) -> list[Plan]:
        config, geometry, device = self.config, self.geometry, self.device
        if not requests:
            raise ValueError("a plan call needs at least one request")
        if len(requests) > config.request_capacity:
            knob = (
                f"max_requests={config.max_requests}"
                if config.max_requests is not None
                else f"max_sessions={config.max_sessions} (or set max_requests)"
            )
            raise ValueError(f"{len(requests)} requests in one call; the model was built for {knob}")
        if not isinstance(num_steps, int) or isinstance(num_steps, bool) or num_steps < 1:
            raise ValueError(f"num_steps must be a positive integer, got {num_steps!r}")
        resolved = [self._resolve(index, request) for index, request in enumerate(requests)]
        parallel = config.parallel_guidance
        any_text_guidance = any(item.text_scale is not None for item in resolved)
        all_text_guided = all(item.text_scale is not None for item in resolved)
        any_auto_guidance = any(item.auto_scale is not None for item in resolved)
        only_guide = any_auto_guidance and all(item.auto_scale == 0.0 for item in resolved)
        any_auto_drop = any(item.guide_text is not None for item in resolved)

        # ---- groups of rows, and the caption block each reads ----
        # Parallel guidance: a guided request is two groups (text, negative) of one forward.
        # Sequential guidance: one group per request; a second forward reads the negative blocks
        # (unguided requests get DEAD_TEXT_QUERY and zeroed inputs in that negative forward).
        groups, blocks, negative_groups, negative_blocks = [], [], [], []
        guide_groups, guide_blocks = [], []
        text_group_of, negative_group_of = [], []  # per request: index into `groups`
        for item in resolved:
            blocks.append((item.text, item.start_lf))
            text_group_of.append(len(groups))
            groups.append(item.group(text_block=len(blocks) - 1))
            if any_auto_drop:
                guide_blocks.append((item.text if item.guide_text is None else item.guide_text, item.start_lf))
                guide_groups.append(item.group(text_block=len(guide_blocks) - 1))
            if parallel:
                if item.text_scale is None:
                    negative_group_of.append(text_group_of[-1])
                else:
                    blocks.append((item.negative_text, item.start_lf))
                    negative_group_of.append(len(groups))
                    groups.append(item.group(text_block=len(blocks) - 1))
                    if any_auto_drop:
                        guide_blocks.append((item.negative_text, item.start_lf))
                        guide_groups.append(item.group(text_block=len(guide_blocks) - 1))
            else:
                if item.text_scale is None:
                    negative_groups.append(item.group(text_block=DEAD_TEXT_QUERY))
                else:
                    negative_blocks.append((item.negative_text, item.start_lf))
                    negative_groups.append(item.group(text_block=len(negative_blocks) - 1))
        # A number against `None` is a type and selects the graph; the number of requests does not.
        axis = geometry.plan_axis(text_guided=any_text_guidance)
        n_rows = sum(group.num_plans * group.num_lf for group in groups) * geometry.tokens_per_lf
        assert n_rows <= axis.row_capacity, f"{n_rows} > {axis.row_capacity}"

        if len(self.nets) > 1:
            assert torch.equal(self._slot_frame[0], self._slot_frame[1]), "main and guide caches diverged"

        # ---- cross sources: captions (re-anchored to each window's start) and the arenas ----
        text_route = self._fill_text_buffer(0, blocks)
        layout = build_plan_layout(
            groups,
            history_key_lf=segment_key_lf(
                self._slot_frame[0],
                tokens_per_lf=geometry.tokens_per_lf,
                segment_tokens=geometry.history_segment_tokens,
            ),
            text_key_route=text_route,
            grid_hw=geometry.grid_hw,
            position_units_per_lf=geometry.position_units_per_lf,
            policy=geometry.policy,
            query_tokens=axis.query_tokens,
        )
        negative_text_mask = None
        if not parallel and any_text_guidance:
            negative_route = self._fill_text_buffer(1, negative_blocks)
            negative_text_mask = build_text_mask(
                layout, negative_groups, text_key_route=negative_route, policy=geometry.policy
            )
        guide_text_mask, guide_buf = None, 0
        if any_auto_drop:
            guide_buf = len(self._text_buffers) - 1
            guide_route = self._fill_text_buffer(guide_buf, guide_blocks)
            guide_text_mask = build_text_mask(
                layout, guide_groups, text_key_route=guide_route, policy=geometry.policy
            )

        # ---- the solver state: one copy of every candidate, whatever its number of branches ----
        noise, state_rows, cursor = [], [], 0
        for item in resolved:
            shape = (item.num_plans, item.num_lf, geometry.tokens_per_lf, self.patch_dim)
            noise.append(torch.randn(shape, dtype=torch.float64, device=device, generator=item.generator).flatten(0, 2))
            state_rows.append(slice(cursor, cursor + noise[-1].shape[0]))
            cursor += noise[-1].shape[0]
        x_init = torch.cat(noise)  # [n_state_rows, patch_dim] fp64

        def row_index(group_of: list[int]) -> Tensor:
            """[n_state_rows] int64: for every state row, the query row of the named group that carries it."""
            return torch.cat(
                [
                    torch.arange(layout.group_rows[group].start, layout.group_rows[group].stop, device=device)
                    for group in group_of
                ]
            )

        text_rows = row_index(text_group_of)
        negative_rows = row_index(negative_group_of) if parallel else text_rows
        # The state row every live query row shows: a guided request's two groups show the same rows.
        source = torch.empty(layout.n_real_tokens, dtype=torch.int64, device=device)
        state_index = torch.arange(x_init.shape[0], device=device)
        source[text_rows] = state_index
        source[negative_rows] = state_index

        def per_row(values: list[float | None], default: float) -> Tensor:
            """[n_state_rows, 1] fp64: one value per request, spread over its rows."""
            out = torch.empty(x_init.shape[0], 1, dtype=torch.float64, device=device)
            for rows, value in zip(state_rows, values, strict=True):
                out[rows] = default if value is None else value
            return out

        text_scale = per_row([item.text_scale for item in resolved], 1.0)
        uses_text_guidance = per_row([None if item.text_scale is None else 1.0 for item in resolved], 0.0).bool()
        auto_scale = per_row([item.auto_scale for item in resolved], 1.0)  # unguided rows: the main net alone
        uses_guide = per_row([None if item.auto_scale is None else 1.0 for item in resolved], 0.0).bool()

        any_guide_text_cfg = any(
            item.text_scale is not None and item.auto_scale is not None for item in resolved
        )

        def velocity_of(net_index: int, x_t: Tensor, t_scalar: Tensor) -> Tensor:
            """One net's velocity for every state row, text guidance applied. [n_state_rows, patch_dim] fp64."""
            arena = self._arenas[net_index]
            pos_mask = guide_text_mask if (net_index == 1 and any_auto_drop) else layout.text_mask
            pos_buf = guide_buf if (net_index == 1 and any_auto_drop) else 0
            rows = self._plan_forward(net_index, arena, layout, pos_mask, pos_buf, x_t[source], t_scalar)
            if not (any_text_guidance if net_index == 0 else any_guide_text_cfg):
                return rows[text_rows]
            if parallel:
                v_text, v_negative = rows[text_rows], rows[negative_rows]
            else:
                v_text = rows[text_rows]
                x_neg = x_t[source] if all_text_guided else torch.where(uses_text_guidance, x_t, 0.0)[source]
                v_negative = self._plan_forward(
                    net_index, arena, layout, negative_text_mask, 1, x_neg, t_scalar
                )[text_rows]
            guided_v = v_negative + text_scale * (v_text - v_negative)
            return guided_v if all_text_guided else torch.where(uses_text_guidance, guided_v, v_text)

        solver = UniPCFlowSolver.from_num_steps(num_steps, order=2, shift=config.flow_shift, device=device)
        solver_generator = solver.get_generator(x_init)
        x_t, t = next(solver_generator)
        while True:
            t_scalar = t.to(torch.float64).flatten()[0]
            if only_guide:
                velocity = velocity_of(1, x_t, t_scalar)
            else:
                velocity = velocity_of(0, x_t, t_scalar)
                if any_auto_guidance:
                    velocity_guide = velocity_of(1, x_t, t_scalar)
                    velocity = torch.where(
                        uses_guide, velocity_guide + auto_scale * (velocity - velocity_guide), velocity
                    )
            x0 = x_t - velocity * t_scalar  # v-prediction -> x0, fp64
            try:
                x_t, t = solver_generator.send(x0)
            except StopIteration as stop:
                generated = stop.value  # [n_state_rows, patch_dim] fp64
                break
        if not torch.isfinite(generated).all():
            raise RuntimeError("the planner generated non-finite latents")

        plans = []
        for item, rows in zip(resolved, state_rows, strict=True):
            patches = generated[rows].float().view(item.num_plans, item.num_lf, geometry.tokens_per_lf, self.patch_dim)
            plans.append(
                Plan(
                    latents=unpatchify(patches, latent_grid_hw=geometry.grid_hw),  # [num_plans, num_lf, h, w, C]
                    start_lf=item.start_lf,
                    context_lf=item.context_lf,
                    session_version=item.session.version,
                    request=item.request,
                )
            )
        return plans

    def _plan_forward(
        self,
        net_index: int,
        arena: list[tuple[Tensor, Tensor]],
        layout,
        text_mask,
        text_buffer: int,
        x_rows: Tensor,
        t_scalar: Tensor,
    ) -> Tensor:
        """The velocity of every live query row. `x_rows`: [n_real_tokens, patch_dim] fp64 ->
        [n_real_tokens, patch_dim] fp64. Rows beyond the live ones stay exactly zero."""
        net, query_tokens, n_real = self.nets[net_index], layout.positions.shape[0], layout.n_real_tokens
        x_input = torch.zeros(query_tokens, self.patch_dim, dtype=torch.float32, device=self.device)
        x_input[:n_real] = x_rows.float()
        t_input = torch.zeros(query_tokens, 1, dtype=torch.float32, device=self.device)
        t_input[:n_real] = t_scalar.float()
        noisy_mask = torch.zeros(query_tokens, dtype=torch.float32, device=self.device)
        noisy_mask[:n_real] = 1.0
        hidden = net(
            x_t=x_input,
            pos=layout.positions,
            t=t_input,
            noisy_mask=noisy_mask,
            attn_mask=layout.self_mask,
            cross_kvs=((arena, layout.history_mask), (self._text_buffers[text_buffer], text_mask)),
            return_kv=False,
            activation_checkpointing=False,
        )
        # The head runs over the whole fixed axis; only the live rows are read.
        return net.velocity(hidden)[:n_real]

    def _load_clean_text(self, entry: TextEntry) -> list[tuple[Tensor, Tensor]]:
        """Stage a compact global `TextEntry` into the shared static clean-text buffer.

        `observe` / `reset` run under `self.exclusive()`, so one static buffer serves every session;
        repeated chunks with the same entry skip the copy, and rows past `entry.n_tokens` are masked
        out by `session._global_route`."""
        if self._clean_text_entry is not entry:
            n_tokens = entry.n_tokens
            assert n_tokens <= self.geometry.text_block_tokens, (
                f"global entry has {n_tokens} tokens, buffer holds {self.geometry.text_block_tokens}"
            )
            for (buffer_k, buffer_v), (key, value) in zip(self._clean_text_buffer, entry.layer_kv, strict=True):
                buffer_k[:n_tokens] = key
                buffer_v[:n_tokens] = value
            self._clean_text_entry = entry
        return self._clean_text_buffer

    def _fill_text_buffer(self, buffer: int, blocks: list[tuple[TextEntry, int]]) -> Tensor:
        """Copy caption entries into the buffer, block by block, each re-anchored to the latent
        frame its window starts at. Returns the key route: [text_rows] int32, the block index on a
        caption's tokens and -1 everywhere else (stale rows of earlier calls included)."""
        geometry = self.geometry
        assert len(blocks) <= geometry.plan_text_blocks, f"{len(blocks)} caption blocks for {geometry.plan_text_blocks}"
        block_tokens = geometry.text_block_tokens
        route = torch.full((geometry.plan_text_blocks * block_tokens,), DEAD, dtype=torch.int32, device=self.device)
        rope = self.net.generator.trunk.rope
        for index, (entry, start_lf) in enumerate(blocks):
            begin = index * block_tokens
            live_rows = slice(begin, begin + entry.n_tokens)
            keys = reanchored_keys(
                entry, start_lf=start_lf, rope=rope, position_units_per_lf=geometry.position_units_per_lf
            )
            for (buffer_k, buffer_v), key, (_stored_k, value) in zip(
                self._text_buffers[buffer], keys, entry.layer_kv, strict=True
            ):
                buffer_k[live_rows] = key
                buffer_v[live_rows] = value
            route[live_rows] = index
        return route

    # ===========================================================================================
    # Request resolution.
    # ===========================================================================================
    def _resolve(self, index: int, request: PlanRequest) -> "_ResolvedRequest":
        from .session import PlannerSession

        name = f"requests[{index}]"
        if not isinstance(request, PlanRequest):
            raise TypeError(f"{name} must be a PlanRequest, got {type(request).__name__}")
        session = request.session
        if not isinstance(session, PlannerSession) or session.model is not self or session.closed:
            raise ValueError(f"{name}.session is not a live session of this model")
        session._require_reset()  # a session that was never reset has no stream to plan from
        for field, limit, limit_name in (
            ("num_lf", self.config.max_prediction_lf, "max_prediction_lf"),
            ("num_plans", self.config.max_num_plans, "max_num_plans"),
        ):
            value = getattr(request, field)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name}.{field} must be a positive integer, got {value!r}")
            if value > limit:
                raise ValueError(f"{name}.{field}={value} exceeds {limit_name}={limit}")
        start_lf = session.frames_seen if request.start_lf is None else request.start_lf
        context_lf = self.config.max_context_lf if request.context_lf is None else request.context_lf
        if not isinstance(start_lf, int) or isinstance(start_lf, bool) or not 0 <= start_lf <= session.frames_seen:
            raise ValueError(
                f"{name}.start_lf={start_lf!r} must lie in [0, {session.frames_seen}]: a plan starts at a latent "
                "frame the session has reached"
            )
        if (
            not isinstance(context_lf, int)
            or isinstance(context_lf, bool)
            or not 0 <= context_lf <= self.config.max_context_lf
        ):
            raise ValueError(
                f"{name}.context_lf={context_lf!r} must lie in [0, max_context_lf={self.config.max_context_lf}]"
            )
        # The context a window asks for must still be cached: the cache holds the last
        # `cache_length_lf` latent frames the session committed.
        oldest_cached = max(session.frames_seen - self.config.cache_length_lf, 0)
        oldest_needed = max(start_lf - context_lf, 0)
        if context_lf > 0 and start_lf > 0 and oldest_needed < oldest_cached:
            raise ValueError(
                f"{name}: a window at latent frame {start_lf} with context_lf={context_lf} reads latent frames from "
                f"{oldest_needed}, but the session's cache starts at {oldest_cached}"
            )
        session.require_position(start_lf + request.num_lf)
        for field in ("text_guidance_scale", "auto_guidance_scale"):
            value = getattr(request, field)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or value != value):
                raise ValueError(f"{name}.{field} must be None or a number, got {value!r}")
            if value is not None and abs(value) == float("inf"):
                raise ValueError(f"{name}.{field} must be finite, got {value!r}")
        if not isinstance(request.auto_guidance_drops_window_caption, bool):
            raise TypeError(
                f"{name}.auto_guidance_drops_window_caption must be a bool, got "
                f"{type(request.auto_guidance_drops_window_caption).__name__}"
            )
        if request.auto_guidance_scale is not None and self.guide_net is None:
            raise ValueError(f"{name}.auto_guidance_scale needs a guide net, and the model was built without one")
        if request.auto_guidance_drops_window_caption and request.auto_guidance_scale is None:
            raise ValueError(
                f"{name}.auto_guidance_drops_window_caption is read only when auto_guidance_scale is a number"
            )
        if request.auto_guidance_drops_window_caption and request.text_guidance_scale is not None:
            raise ValueError(
                f"{name}.auto_guidance_drops_window_caption already folds the caption contrast into "
                "auto_guidance_scale and cannot be combined with text_guidance_scale"
            )
        needs_negative = request.text_guidance_scale is not None or request.auto_guidance_drops_window_caption
        if not needs_negative and request.negative_text is not None:
            raise ValueError(
                f"{name}.negative_text is read only when text_guidance_scale is a number or "
                "auto_guidance_drops_window_caption is True"
            )
        if request.generator is not None and request.generator.device != self.device:
            raise ValueError(f"{name}.generator is on {request.generator.device}, the model on {self.device}")
        text = self._window_entry(request.text, num_lf=request.num_lf, name=f"{name}.text")
        contrast_entry = None
        if needs_negative:
            if request.negative_text is None:
                contrast_entry = self._caption_dropped_window_entry(text, num_lf=request.num_lf)
            else:
                contrast_entry = self._window_entry(
                    request.negative_text, num_lf=request.num_lf, name=f"{name}.negative_text"
                )
                self._require_matching_window_span(text, contrast_entry, num_lf=request.num_lf, name=name)
        negative = contrast_entry if request.text_guidance_scale is not None else None
        guide_text = contrast_entry if request.auto_guidance_drops_window_caption else None
        return _ResolvedRequest(
            request=request,
            session=session,
            start_lf=start_lf,
            num_lf=request.num_lf,
            context_lf=context_lf,
            num_plans=request.num_plans,
            text=text,
            negative_text=negative,
            guide_text=guide_text,
            text_scale=None if request.text_guidance_scale is None else float(request.text_guidance_scale),
            auto_scale=None if request.auto_guidance_scale is None else float(request.auto_guidance_scale),
            generator=request.generator,
        )

    def _require_matching_window_span(
        self, text: TextEntry, negative: TextEntry, *, num_lf: int, name: str
    ) -> None:
        if not isinstance(text.caption, WindowCaption) or not isinstance(negative.caption, WindowCaption):
            return
        duration_s = self.geometry.temporal_stride * num_lf / self.config.fps
        text_span = text.caption.resolve_span(duration_s)
        negative_span = negative.caption.resolve_span(duration_s)
        if not _spans_match(text_span, negative_span):
            raise ValueError(
                f"{name}.negative_text resolved span {negative_span} does not match "
                f"{name}.text resolved span {text_span}"
            )

    def _caption_dropped_window_entry(self, text: TextEntry, *, num_lf: int) -> TextEntry:
        """Caption-dropped negative window entry preserving any `(start_s, end_s)` span without
        mutating `self.text_bank`."""
        if isinstance(text.caption, WindowCaption):
            dropped = WindowCaption(start_s=text.caption.start_s, end_s=text.caption.end_s)
        else:
            dropped = WindowCaption()
        return self._window_entry(dropped, num_lf=num_lf, name="caption-dropped window")

    def _window_entry(self, text: TextId | WindowCaption | None, *, num_lf: int, name: str) -> TextEntry:
        """Resolve a stored `TextId`, a raw `WindowCaption`, or `None` (`WindowCaption()`), reading
        stored entries first and encoding transiently without mutating `self.text_bank` otherwise."""
        bank = self.text_bank
        if text is None:
            text = WindowCaption()
        if isinstance(text, WindowCaption):
            stored = bank.stored_id("window", text, num_lf)
            return bank.entry(stored) if stored is not None else bank.encode_window(text, num_lf=num_lf)
        if not isinstance(text, TextId):
            raise TypeError(f"{name} must be a TextId, WindowCaption, or None, got {type(text).__name__}")
        entry = bank.entry(text)
        if entry.kind != "window":
            raise ValueError(f"{name} is a {entry.kind} caption; a plan reads a window caption")
        if entry.num_lf != num_lf:
            raise ValueError(
                f"{name} was stored for a window of {entry.num_lf} latent frames; "
                f"this window has {num_lf} (a window caption states its length)"
            )
        return entry


@dataclass(frozen=True, eq=False)
class _ResolvedRequest:
    request: PlanRequest
    session: "PlannerSession"  # noqa: F821
    start_lf: int
    num_lf: int
    context_lf: int
    num_plans: int
    text: TextEntry
    negative_text: TextEntry | None
    guide_text: TextEntry | None
    text_scale: float | None
    auto_scale: float | None
    generator: torch.Generator | None

    def group(self, *, text_block: int) -> PlanGroup:
        return PlanGroup(
            segment=self.session.segment,
            start_lf=self.start_lf,
            num_lf=self.num_lf,
            context_lf=self.context_lf,
            num_plans=self.num_plans,
            text_block=text_block,
        )
