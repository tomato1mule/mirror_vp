# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import torch
from torch import Tensor
from torch.nn.attention.flex_attention import BlockMask

from .flex import FlexMask, attention

type KvSource = tuple[tuple[Tensor, Tensor], FlexMask | BlockMask]

# Floor pinned onto a massless source's log-sum-exp (~8 orders below fp32's underflow threshold against
# any realistic finite max, so `exp(EMPTY_SOURCE_LOGIT - max) == 0.0` with zero gradient).
EMPTY_SOURCE_LOGIT = -1e30


def mot_attention(q: Tensor, *sources: KvSource) -> Tensor:
    """Exact attention over the disjoint union of N key/value sources via log-sum-exp recombination.

    Sources must expose disjoint key sets (a key reachable through two sources is weighted twice).
    Rows masked out across every source return exact zeros with zero gradient.

    Args:
        q: (*q_arr_shape, num_heads, head_dim) bf16
        sources: one or more `((k, v), mask)` entries; each source has its own `kv_arr_shape` with
            `k` of (*kv_arr_shape, kv_num_heads, head_dim) and `v` of (*kv_arr_shape, kv_num_heads, v_head_dim),
            and `mask` built for `(*q_arr_shape)` queries over `(*kv_arr_shape)` keys.
    Returns:
        (*q_arr_shape, num_heads, v_head_dim) in `q.dtype`.
    """
    assert len(sources) >= 1, "mot_attention needs at least one ((k, v), mask) source"

    # Trace-time branch (`len(sources)` is fixed per compiled arity): skip LSE allocation/retention for 1 source.
    if len(sources) == 1:
        (k, v), mask = sources[0]
        return attention(q, k, v, mask=mask)

    outs: list[Tensor] = []  # each: (*q_arr_shape, num_heads, v_head_dim) bf16
    lses: list[Tensor] = []  # each: (*q_arr_shape, num_heads) fp32
    for (k, v), mask in sources:
        out, lse = attention(q, k, v, mask=mask, return_lse=True)
        outs.append(out)
        lses.append(lse)

    # Keep LSE merge weights in fp32: rounding weights to bf16 costs 2.37 ULP vs 0.55 ULP in fp32
    # (4.3x worse at 4 balanced sources), quantizing the blend ratio whenever multiple sources carry
    # comparable mass.
    #
    # Fully-masked query rows report LSE as `-inf` on some kernel paths and `NaN` on others (e.g., GQA
    # BlockMask paths on both FLASH and TRITON). Plain `softmax` propagates a single `NaN` across all
    # sources, and even if padded output rows are sliced away (`grad_out == 0`), `NaN * 0` silently
    # corrupts parameter gradients in backward while forward loss stays finite. Pin `-inf` and `NaN`
    # to `EMPTY_SOURCE_LOGIT` (leaving `+inf` intact so genuine overflow surfaces), then zero rows
    # that saw nothing in any source.
    stacked_lse = torch.stack(lses, dim=0).float()  # (n_sources, *q_arr_shape, num_heads) fp32
    saw_nothing = stacked_lse.isneginf() | stacked_lse.isnan()  # (n_sources, *q_arr_shape, num_heads) bool
    weights = stacked_lse.masked_fill(saw_nothing, EMPTY_SOURCE_LOGIT).softmax(dim=0)
    weights = weights.masked_fill(saw_nothing.all(dim=0, keepdim=True), 0.0)  # (n_sources, *q_arr_shape, num_heads)

    # Accumulate in a loop rather than stacking outputs: under `torch.compile`, the loop is 37-43%
    # faster at 2-4 sources and 2.9x faster at 8+ sources (eager benchmarks show the reverse) because
    # it avoids materializing `(n_sources, *q_arr_shape, num_heads, v_head_dim)` in fp32.
    merged = torch.zeros_like(outs[0], dtype=torch.float32)  # (*q_arr_shape, num_heads, v_head_dim) fp32
    for out, weight in zip(outs, weights.unbind(dim=0)):
        merged = merged + out.float() * weight.unsqueeze(-1)
    return merged.to(outs[0].dtype)
