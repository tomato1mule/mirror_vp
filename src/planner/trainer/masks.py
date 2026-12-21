# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

from dataclasses import dataclass

import torch
from torch import Tensor

from .config import BudgetConfig

# Composite int32 ID encoding on flat 1-D token axes (video isolation lives inside the IDs):
#   window_uid = video * window_uid_stride + window_index   (noisy tokens; -1 on clean and pads)
#   global_lf  = video * lf_stride + lf                     (-1 on pads)
#   text_uid   = video * window_uid_stride + block_index    (0 = global, w + 1 = window w; -1 on filler)
#
# Performance & lowering constraints:
#   - Every captured ID buffer MUST be int32: int64 temporaries spill registers and cost 1.29x attention
#     fwd+bwd on MI350X (1.05x on H200 Triton) at the paper geometry.
#   - FLASH / CuteDSL `mask_mod` lowering requires pure boolean combinations of 1-D `[N]` buffer gathers,
#     comparisons between gathered values, and comparisons of raw indices against Python int literals
#     (no `%`, no arithmetic/`clamp`/`min`/`max` on gathered values, and no 0-dim captured tensors).
INT32_MAX = 2**31 - 1
# Query-side text route on padded video tokens: distinct from text filler keys (-1) so padded queries
# match no filler key without adding an extra validity gather to `make_text_cross_mask_fn`.
PAD_TEXT_ROUTE = -2


def _next_power_of_two_above(n: int) -> int:
    assert n >= 0, f"n={n}"
    return 1 << n.bit_length()


@dataclass(frozen=True)
class CompositeIdStrides:
    """Power-of-two per-video strides bounding `lf <= max_video_lf < lf_stride` and
    `block <= n_windows <= max_target_tokens < window_uid_stride`."""

    lf_stride: int
    window_uid_stride: int

    @classmethod
    def from_budget(cls, budget: BudgetConfig) -> "CompositeIdStrides":
        return cls(
            lf_stride=_next_power_of_two_above(budget.max_video_lf),
            window_uid_stride=_next_power_of_two_above(budget.max_target_tokens),
        )

    def assert_fit_int32(self, n_videos: int) -> None:
        assert n_videos >= 0, f"n_videos={n_videos}"
        stride = max(self.lf_stride, self.window_uid_stride)
        assert n_videos * stride <= INT32_MAX, f"{n_videos} videos x stride {stride} overflows the int32 mask ids"


def _require_int32(**buffers: Tensor) -> None:
    for name, buffer in buffers.items():
        assert buffer.dtype == torch.int32, f"mask id buffer {name} must be int32, got {buffer.dtype}"


def make_prompt_causal_mask_fn(
    block_begin: Tensor,  # [N_text_flat] int32 — block start index; >= N_text_flat on tail filler
):
    """Causal within each contiguous prompt block; tail filler (`block_begin >= N_text_flat`) attends nothing."""
    _require_int32(block_begin=block_begin)

    def mask_fn(q, k) -> Tensor:
        return (k[0] <= q[0]) & (k[0] >= block_begin[q[0]])

    return mask_fn


def make_generator_self_mask_fn(
    n_clean_tokens: int,  # static boundary: [0, n_clean_tokens) clean, [n_clean_tokens, ...) noisy
    global_lf: Tensor,  # [N_video] int32 — video*lf_stride + lf; -1 on pads
    window_uid: Tensor,  # [N_video] int32 — video*window_uid_stride + window_idx on noisy tokens; -1 on clean/pads
    vis_begin: Tensor,  # [N_video] int32 — inclusive clean-context start in global_lf coords (clamped host-side)
    vis_end: Tensor,  # [N_video] int32 — exclusive clean-context end in global_lf coords ([0, 0) on pads)
):
    """Generator self-attention: clean tokens attend `[own_lf + 1 - stream_window_lf, own_lf]`;
    noisy tokens attend clean context `[start_lf - context_lf, start_lf)` plus their own window bidirectionally."""
    _require_int32(global_lf=global_lf, window_uid=window_uid, vis_begin=vis_begin, vis_end=vis_end)

    def mask_fn(q, k) -> Tensor:
        k_is_clean = k[0] < n_clean_tokens
        k_lf = global_lf[k[0]]
        window_q = window_uid[q[0]]
        clean_visible = k_is_clean & (k_lf >= vis_begin[q[0]]) & (k_lf < vis_end[q[0]])
        same_window = (window_uid[k[0]] == window_q) & (window_q >= 0)
        return clean_visible | same_window

    return mask_fn


def make_text_cross_mask_fn(
    text_uid: Tensor,  # [N_text_flat] int32 — video*stride + block (0 global, w+1 window w); -1 on filler
    text_route: Tensor,  # [N_video] int32 — matching block id; PAD_TEXT_ROUTE (-2) on pad tokens
):
    """Route clean video tokens to their global block (0) and noisy window tokens to their window block (w + 1)."""
    _require_int32(text_uid=text_uid, text_route=text_route)

    def mask_fn(q, k) -> Tensor:
        return text_uid[k[0]] == text_route[q[0]]

    return mask_fn
