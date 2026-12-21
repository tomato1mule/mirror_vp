# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import torch
from einops import rearrange
from torch import Tensor
from torch.nn.attention.flex_attention import (
    AuxRequest,
    BlockMask,
    flex_attention as _flex_attention,
)

from .mask import FlexMask
from .policy import resolve_flex_runtime_policy

_SUPPORTED_DTYPES = (torch.bfloat16,)
# Flex routes a query axis shorter than this to its DECODING kernel, which reads `fwd_` tiles with a
# different BLOCK_M meaning (query rows x GQA group); pinned main-kernel tiles must never reach it.
_FLEX_DECODING_QUERY_LIMIT = 128


def flex_kernel_options(mask: FlexMask | BlockMask, *, device: torch.device, q_tokens: int) -> dict:
    block_mask = mask.block_mask if isinstance(mask, FlexMask) else mask
    policy = mask.policy if isinstance(mask, FlexMask) else None
    if policy is not None:
        assert policy.block_size == tuple(block_mask.BLOCK_SIZE), (
            f"mask was built with BLOCK_SIZE {tuple(block_mask.BLOCK_SIZE)} but carries policy {policy.block_size}"
        )
        if policy.triton_tiles is not None:
            assert q_tokens >= _FLEX_DECODING_QUERY_LIMIT, (
                f"{q_tokens} query tokens would take flex's decoding kernel, which misreads pinned Triton tiles"
            )
        return dict(policy.kernel_options)
    q_block_size, kv_block_size = block_mask.BLOCK_SIZE
    runtime_policy = resolve_flex_runtime_policy(device, actual_block_size=(q_block_size, kv_block_size))
    return {"BACKEND": "FLASH"} if runtime_policy.backend == "FLASH" else {}


def _attention_blocked_eager(
    q: Tensor, k: Tensor, v: Tensor, *, mask: FlexMask | BlockMask, return_lse: bool = False
) -> Tensor | tuple[Tensor, Tensor]:
    """
    Args:
        q: (*q_shape, num_heads, head_dim) bf16
        k: (*kv_shape, kv_num_heads, head_dim) bf16
        v: (*kv_shape, kv_num_heads, v_head_dim) bf16
        mask: BlockMask or FlexMask flattened over `(*q_shape)` queries and `(*kv_shape)` keys.
        return_lse: when True, also return per-query, per-head log-sum-exp for MoT recombination.
    Returns:
        out: (*q_shape, num_heads, v_head_dim) bf16, and `lse` (*q_shape, num_heads) fp32 when `return_lse=True`.
    """
    assert q.dtype == k.dtype == v.dtype, f"{q.dtype} vs {k.dtype} vs {v.dtype}"
    assert q.dtype in _SUPPORTED_DTYPES, f"{q.dtype}"
    assert q.device == k.device == v.device, f"q, k, v devices must match: {q.device} vs {k.device} vs {v.device}"
    # -----------------------------------------------------------------------------
    # Shape Verification
    # -----------------------------------------------------------------------------
    q_arr_shape, num_heads, head_dim = q.shape[:-2], q.shape[-2], q.shape[-1]
    kv_arr_shape, kv_num_heads, v_head_dim = v.shape[:-2], v.shape[-2], v.shape[-1]
    assert k.shape == kv_arr_shape + (kv_num_heads, head_dim), (
        f"{[*k.shape]} vs {[*kv_arr_shape, kv_num_heads, head_dim]}"
    )
    if isinstance(mask, FlexMask):
        block_mask = mask.block_mask
        assert q_arr_shape == mask.q_arr_shape, f"{[*q_arr_shape]} vs {[*mask.q_arr_shape]}"
        assert kv_arr_shape == mask.kv_arr_shape, f"{[*kv_arr_shape]} vs {[*mask.kv_arr_shape]}"
    else:
        block_mask = mask
    assert isinstance(block_mask, BlockMask), f"{type(block_mask)}"
    assert block_mask.kv_num_blocks.device == q.device, (
        f"block_mask is on {block_mask.kv_num_blocks.device} but q is on {q.device}"
    )

    Q_BLOCK_SIZE, KV_BLOCK_SIZE = block_mask.BLOCK_SIZE
    assert (q_arr_shape.numel(), kv_arr_shape.numel()) == block_mask.seq_lengths, (
        f"block_mask.seq_lengths {block_mask.seq_lengths} (tokens) must match q/kv token counts ({q_arr_shape.numel()}, {kv_arr_shape.numel()})"
    )

    assert num_heads % kv_num_heads == 0, f"num_heads ({num_heads}) must be divisible by kv_num_heads ({kv_num_heads})"
    enable_gqa = num_heads != kv_num_heads

    # -----------------------------------------------------------------------------
    # Kernel Options: the mask's policy when it carries one (see `flex_kernel_options`).
    # -----------------------------------------------------------------------------
    kopts = flex_kernel_options(mask, device=q.device, q_tokens=q_arr_shape.numel())

    # -----------------------------------------------------------------------------
    # Collapse arbitrary leading axes (*q_shape / *kv_shape) into a single token axis with batch=1.
    # -----------------------------------------------------------------------------
    q, k, v = q.flatten(end_dim=-3), k.flatten(end_dim=-3), v.flatten(end_dim=-3)  # (Nq, Hq, Dqk), (Nk, Hkv, ...)
    q = rearrange(q, "Nq  Hq  Dqk -> 1 Hq  Nq  Dqk", Hq=num_heads, Dqk=head_dim, Nq=q_arr_shape.numel())
    k = rearrange(
        k,
        "Nk  Hkv  Dqk -> 1 Hkv Nk Dqk",
        Hkv=kv_num_heads,
        Dqk=head_dim,
        Nk=kv_arr_shape.numel(),
    )
    v = rearrange(v, "Nv  Hkv  D -> 1 Hkv Nv D", Hkv=kv_num_heads, D=v_head_dim, Nv=kv_arr_shape.numel())
    flex_kwargs = dict(block_mask=block_mask, enable_gqa=enable_gqa, kernel_options=kopts)
    if not return_lse:
        out = _flex_attention(q, k, v, **flex_kwargs)  # (1, Hq, Nq, D) bf16
        out = rearrange(out, "1 Hq Nq D -> Nq Hq D", Hq=num_heads, Nq=q_arr_shape.numel(), D=v_head_dim)
        return out.view(q_arr_shape + (num_heads, v_head_dim))

    out, aux = _flex_attention(q, k, v, **flex_kwargs, return_aux=AuxRequest(lse=True))
    out = rearrange(out, "1 Hq Nq D -> Nq Hq D", Hq=num_heads, Nq=q_arr_shape.numel(), D=v_head_dim)
    lse = rearrange(aux.lse, "1 Hq Nq -> Nq Hq", Hq=num_heads, Nq=q_arr_shape.numel())  # (Nq, Hq) fp32
    return out.view(q_arr_shape + (num_heads, v_head_dim)), lse.view(q_arr_shape + (num_heads,))


# `dynamic=False`: one static graph per geometry. Left to the default, a second geometry in the
# same process makes the tracer recompile this function with dynamic shapes, and that kernel
# rounds differently, so an eager caller's result would depend on what ran before it. Inside a
# fullgraph-compiled block this function is inlined and the block's own setting applies.
attention = torch.compile(_attention_blocked_eager, dynamic=False)
