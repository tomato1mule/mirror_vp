# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from ...core.attention.flex import FlexMask
from .admission import Admission, AdmittedVideo
from .geometry import ResolvedAttentionLayout
from .masks import (
    PAD_TEXT_ROUTE,
    CompositeIdStrides,
    make_generator_self_mask_fn,
    make_text_cross_mask_fn,
)
from .windows import PredictionWindow

# Flat 1-D video token axis layout:
#   [ clean_0 | ... | PAD ][ noisy_0 | ... | PAD ][ PHYSICAL TAIL ]
#     0        max_clean ^                   logical_total ^       physical_total ^
#
# - Videos pack tightly within each segment (arbitrary video counts, lengths, and resolutions per step);
#   the clean/noisy split sits at the static budget literal `max_clean_tokens` (`k[0] < n_clean_tokens`).
# - Clean stream of video `v` holds LF `[0, n_clean_lf)` where `n_clean_lf = max(w.end_lf) - 1` (the final
#   target LF needs neither future clean context nor a clean likelihood copy). The RoPE time table has
#   `n_clean_lf + 1` rows so target LF `n_clean_lf` still indexes its physical timestamp.
# - Padding and the block-alignment physical tail are silenced purely via ID sentinels (`global_lf = -1`,
#   `window_uid = -1`, `[0, 0)` interval, `text_route = PAD_TEXT_ROUTE`), keeping compiled shapes fixed.


@dataclass(frozen=True)
class PackedStep:
    """One step's layout: masks, rope positions, and the loss/viz bookkeeping.

    Two coordinate systems, deliberately separate:
      - the generator TOKEN axis is physical-layout-sized while the noisy bookkeeping axis stays
        logical-budget-sized; real content is head-packed inside the two logical segments;
      - the per-target-LF axis (`[n_real_target_lf]`) is real-only, canonical order
        (video-major, windows in the caller's order, LF-ascending) — the eager diagnostics axis.
    Video `v` is the caller's sample `v`.
    """

    self_mask: FlexMask
    cross_mask: FlexMask
    gen_pos: Tensor  # shape: [physical_total_tokens, 3] fp32 — rope positions; zeros on pads
    videos: tuple[AdmittedVideo, ...]  # one per sample, in the caller's order
    latent_grids: tuple[tuple[int, int], ...]  # per video: the 2x2-patch grid
    windows_by_video: tuple[tuple[PredictionWindow, ...], ...]  # per video: its windows, in the caller's order
    total_windows: int
    n_real_clean_tokens: int
    n_real_target_tokens: int
    n_real_target_lf: int
    target_token_offset: list[int]  # per video: start of its noisy block in the NOISY segment
    # ---- the per-target-LF axis (real rows only, canonical order) ----
    target_video: Tensor  # shape: [n_real_target_lf] int64 — video index
    target_lf: Tensor  # shape: [n_real_target_lf] int64 — LOCAL lf in [0, n_clean_lf]: the latent-gather index
    target_flat_window: Tensor  # shape: [n_real_target_lf] int64 — canonical flat window index
    target_lf_tokens: Tensor  # shape: [n_real_target_lf] int64 — tokens_per_lf of that LF's video
    # ---- per-token maps over the noisy segment (budget-sized; pads route to a dummy) ----
    target_token_flat_window: Tensor  # shape: [max_target_tokens] int64; pads -> total_windows
    target_token_lf_index: Tensor  # shape: [max_target_tokens] int64; pads -> n_real_target_lf
    # Realized likelihood alignment: target LF s / patch p reads clean LF s / patch p.  Target
    # LF n_clean_lf has no clean counterpart and, like budget padding, maps to max_clean_tokens.
    target_token_clean_index: Tensor  # shape: [max_target_tokens] int64; unavailable -> max_clean_tokens
    target_token_weight: Tensor  # shape: [max_target_tokens] fp64 — equal-per-target-LF; 0 on pads

    @property
    def n_eligible_lf(self) -> int:
        """Total target latent frames across windows with `distill_likelihood=True`."""
        return sum(
            window.num_lf for windows in self.windows_by_video for window in windows if window.distill_likelihood
        )


def pack(
    admission: Admission,
    sample_windows: Sequence[tuple[PredictionWindow, ...]],  # every sample's windows, as given to `admit`
    *,
    latent_grids: Sequence[tuple[int, int]],  # one per video: its 2x2-patch grid
    layout: ResolvedAttentionLayout,  # the budget, and the runtime policy every mask built here carries
    device: torch.device,
    stream_window_lf: int,  # the clean stream's sliding window, own LF included
    position_units_per_lf: float,  # rope time units between two consecutive latent frames
    text_uid: Tensor,  # [physical_text_tokens] int32 — key-side routing ids of the text axis
) -> PackedStep:
    """-> the layout tensors, rope positions, and the two generator masks for one flat step.

    `admission` is what `admit` returned for these samples: what fits was decided there, and
    nothing of it is checked again here."""
    budget, policy = layout.budget, layout.policy
    videos = admission.videos
    n_videos = len(videos)
    assert len(sample_windows) == n_videos, f"{len(sample_windows)} window tuples for {n_videos} admitted videos"
    assert len(latent_grids) == n_videos, f"{len(latent_grids)} latent grids for {n_videos} videos"
    grouped = tuple(tuple(windows) for windows in sample_windows)
    strides = CompositeIdStrides.from_budget(budget)
    strides.assert_fit_int32(n_videos)
    for v, video_windows in enumerate(grouped):
        assert len(video_windows) < strides.window_uid_stride, f"video {v}: too many windows"

    n_real_clean_tokens = sum(video.clean_tokens for video in videos)
    n_real_target_tokens = sum(sum(w.num_lf for w in vw) * video.tokens_per_lf for video, vw in zip(videos, grouped))
    max_clean_tokens, max_target_tokens = budget.max_clean_tokens, budget.max_target_tokens
    physical_total_tokens = layout.physical_video_tokens

    # ---- per-video chunks (an O(V) host loop; V is small and this is eager, off the hot graph) ----
    clean_global_lf, clean_vis_begin, clean_vis_end, clean_route, clean_pos = [], [], [], [], []
    noisy_global_lf, noisy_uid, noisy_vis_begin, noisy_vis_end, noisy_route, noisy_pos = [], [], [], [], [], []
    lf_video, lf_local, lf_flat_window, lf_tokens = [], [], [], []
    target_clean_index_chunks = []
    target_token_offset = []
    clean_cursor, target_cursor, flat_window_base = 0, 0, 0

    for v, (video, (grid_h, grid_w), video_windows) in enumerate(zip(videos, latent_grids, grouped)):
        n_lf = video.n_clean_lf
        n_patch = video.tokens_per_lf
        lf_base, uid_base = v * strides.lf_stride, v * strides.window_uid_stride

        # rope: ONE prebuilt physical-time table of n_clean_lf+1 rows, index-selected (never
        # derived from start_lf/num_lf arithmetic). Row n_clean_lf exists for target LF
        # n_clean_lf alone. Spatial ids reset per frame. Positions carry NO video offset —
        # physical coordinates, identical across videos; isolation is the mask's job.
        table = torch.zeros(n_lf + 1, n_patch, 3, dtype=torch.float32, device=device)  # shape: [n_lf+1, n_patch, 3]
        table[:, :, 0] = torch.arange(n_lf + 1, device=device)[:, None] * position_units_per_lf
        table[:, :, 1] = torch.arange(grid_h, device=device).repeat_interleave(grid_w)[None]
        table[:, :, 2] = torch.arange(grid_w, device=device).repeat(grid_h)[None]

        clean_lf = torch.arange(n_lf, device=device)  # shape: [n_lf]
        clean_begin = clean_cursor
        clean_cursor += n_lf * n_patch
        clean_global_lf.append((lf_base + clean_lf).repeat_interleave(n_patch))
        # clean rows: the block-causal sliding window ending at (and INCLUDING) their own LF.
        # Clamped host-side at the video base — CuteDSL cannot lower `clamp` in a mask_mod.
        clean_vis_begin.append((lf_base + (clean_lf + 1 - stream_window_lf).clamp(min=0)).repeat_interleave(n_patch))
        clean_vis_end.append((lf_base + clean_lf + 1).repeat_interleave(n_patch))
        clean_route.append(torch.full((n_lf * n_patch,), uid_base, dtype=torch.int64, device=device))
        clean_pos.append(table[:n_lf].reshape(-1, 3))

        target_token_offset.append(target_cursor)
        if video_windows:
            target_lf_v = torch.tensor(
                [lf for w in video_windows for lf in range(w.start_lf, w.end_lf)],
                device=device,
            )  # shape: [n_target_lf_v] int64 — LOCAL lf in [0, n_lf], window-major LF-ascending
            window_id_v = torch.tensor(
                [i for i, w in enumerate(video_windows) for _ in range(w.num_lf)], device=device
            )  # shape: [n_target_lf_v] int64 — LOCAL window index (the caller's order)
            first_v = torch.tensor([w.start_lf for w in video_windows], device=device)[window_id_v]
            ctx_v = torch.tensor([w.context_lf for w in video_windows], device=device)[window_id_v]
            n_target_lf_v = int(target_lf_v.shape[0])
            target_cursor += n_target_lf_v * n_patch

            noisy_global_lf.append((lf_base + target_lf_v).repeat_interleave(n_patch))
            noisy_uid.append((uid_base + window_id_v).repeat_interleave(n_patch))
            # noisy rows: their window's clean context, ending EXCLUSIVELY at its first predicted
            # LF (host-clamped at the video base, as above). A window at LF 0 or without context
            # gets the empty interval.
            noisy_vis_begin.append((lf_base + (first_v - ctx_v).clamp(min=0)).repeat_interleave(n_patch))
            noisy_vis_end.append((lf_base + first_v).repeat_interleave(n_patch))
            # text block 0 is the video's GLOBAL prompt (clean rows above); block w+1 is window w's.
            noisy_route.append((uid_base + window_id_v + 1).repeat_interleave(n_patch))
            noisy_pos.append(table.index_select(0, target_lf_v).reshape(-1, 3))

            lf_video.append(torch.full((n_target_lf_v,), v, dtype=torch.int64, device=device))
            lf_local.append(target_lf_v)
            lf_flat_window.append(flat_window_base + window_id_v)
            lf_tokens.append(torch.full((n_target_lf_v,), n_patch, dtype=torch.int64, device=device))
            patch_id = torch.arange(n_patch, dtype=torch.int64, device=device)
            clean_index = clean_begin + target_lf_v[:, None] * n_patch + patch_id[None, :]
            target_clean_index_chunks.append(
                torch.where(target_lf_v[:, None] < n_lf, clean_index, max_clean_tokens).reshape(-1)
            )
        flat_window_base += len(video_windows)

    assert clean_cursor == n_real_clean_tokens and target_cursor == n_real_target_tokens
    total_windows = flat_window_base

    def _cat(chunks: list[Tensor]) -> Tensor:
        # Clean chunks may be empty for non-contextual steps (0 clean frames).
        return torch.cat(chunks) if chunks else torch.zeros(0, dtype=torch.int64, device=device)

    # ---- assemble layout-sized buffers: head-packed real chunks, sentinel-filled tails ----
    def _segmented(clean_chunks: list[Tensor], noisy_chunks: list[Tensor], pad_value: int) -> Tensor:
        # int32 mask ids: the int64 chunks are copied in exactly — strides.assert_fit_int32
        # bounded every value above.
        buffer = torch.full((physical_total_tokens,), pad_value, dtype=torch.int32, device=device)
        buffer[:n_real_clean_tokens] = _cat(clean_chunks)
        noisy = _cat(noisy_chunks)
        buffer[max_clean_tokens : max_clean_tokens + noisy.shape[0]] = noisy
        return buffer

    global_lf = _segmented(clean_global_lf, noisy_global_lf, -1)
    window_uid = _segmented([torch.full_like(chunk, -1) for chunk in clean_global_lf], noisy_uid, -1)
    vis_begin = _segmented(clean_vis_begin, noisy_vis_begin, 0)
    vis_end = _segmented(clean_vis_end, noisy_vis_end, 0)  # pads carry the empty [0, 0) interval
    text_route = _segmented(clean_route, noisy_route, PAD_TEXT_ROUTE)

    gen_pos = torch.zeros(physical_total_tokens, 3, dtype=torch.float32, device=device)  # zeros on every kind of pad
    if clean_pos:
        gen_pos[:n_real_clean_tokens] = torch.cat(clean_pos)
    if noisy_pos:
        noisy_pos_cat = torch.cat(noisy_pos)
        gen_pos[max_clean_tokens : max_clean_tokens + noisy_pos_cat.shape[0]] = noisy_pos_cat

    # ---- the per-target-LF axis and the per-token maps ----
    target_video = _cat(lf_video)  # shape: [n_real_target_lf]
    target_lf = _cat(lf_local)
    target_flat_window = _cat(lf_flat_window)
    target_lf_tokens = _cat(lf_tokens)
    n_real_target_lf = int(target_video.shape[0])

    token_flat_window = torch.full((max_target_tokens,), total_windows, dtype=torch.int64, device=device)
    token_flat_window[:n_real_target_tokens] = target_flat_window.repeat_interleave(target_lf_tokens)
    token_lf_index = torch.full((max_target_tokens,), n_real_target_lf, dtype=torch.int64, device=device)
    token_lf_index[:n_real_target_tokens] = torch.arange(n_real_target_lf, device=device).repeat_interleave(
        target_lf_tokens
    )
    token_clean_index = torch.full((max_target_tokens,), max_clean_tokens, dtype=torch.int64, device=device)
    token_clean_index[:n_real_target_tokens] = _cat(target_clean_index_chunks)
    # Equal-per-target-LF loss weighting: each REAL target LF weighs 1/n_real_target_lf however
    # many tokens its resolution spreads it over; pads weigh 0. `(per_token_err * weight).sum()`
    # therefore reproduces the `mean(per-LF means)` objective exactly.
    token_weight = torch.zeros(max_target_tokens, dtype=torch.float64, device=device)
    if n_real_target_lf:
        token_weight[:n_real_target_tokens] = (
            1.0 / (n_real_target_lf * target_lf_tokens.to(torch.float64))
        ).repeat_interleave(target_lf_tokens)

    self_mask = FlexMask.from_mask_fn(
        make_generator_self_mask_fn(
            n_clean_tokens=max_clean_tokens,  # the STATIC boundary is the budget, never the mix
            global_lf=global_lf,
            window_uid=window_uid,
            vis_begin=vis_begin,
            vis_end=vis_end,
        ),
        q_arr_shape=(physical_total_tokens,),
        kv_arr_shape=(physical_total_tokens,),
        device=device,
        policy=policy,
    )
    cross_mask = FlexMask.from_mask_fn(
        make_text_cross_mask_fn(text_uid=text_uid, text_route=text_route),
        q_arr_shape=(physical_total_tokens,),
        kv_arr_shape=(int(text_uid.shape[0]),),
        device=device,
        policy=policy,
    )

    return PackedStep(
        self_mask=self_mask,
        cross_mask=cross_mask,
        gen_pos=gen_pos,
        videos=videos,
        latent_grids=tuple(tuple(grid) for grid in latent_grids),
        windows_by_video=grouped,
        total_windows=total_windows,
        n_real_clean_tokens=n_real_clean_tokens,
        n_real_target_tokens=n_real_target_tokens,
        n_real_target_lf=n_real_target_lf,
        target_token_offset=target_token_offset,
        target_video=target_video,
        target_lf=target_lf,
        target_flat_window=target_flat_window,
        target_lf_tokens=target_lf_tokens,
        target_token_flat_window=token_flat_window,
        target_token_lf_index=token_lf_index,
        target_token_clean_index=token_clean_index,
        target_token_weight=token_weight,
    )
