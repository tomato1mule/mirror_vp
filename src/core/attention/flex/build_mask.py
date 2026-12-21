# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

from typing import Callable

import torch
from torch import Tensor
from torch.nn.attention.flex_attention import (
    BlockMask,
    create_block_mask as _create_block_mask_eager,
)


# Static shapes: dynamic=True is substantially slower. One graph: past
# `torch._dynamo.config.recompile_limit` distinct (rule, shapes) a compiled function silently falls
# back to eager execution, which for this builder means evaluating the rule on the full query x key
# grid, tens of times slower and quadratic in memory. Under fullgraph the compiler raises instead.
_create_block_mask_full = torch.compile(_create_block_mask_eager, fullgraph=True, dynamic=False)
_create_block_mask_partial = torch.compile(_create_block_mask_eager, fullgraph=True, dynamic=False)


def _unravel_idx(flat_idx: Tensor, arr_shape: torch.Size) -> tuple[Tensor, ...]:
    """Unravel `flat_idx` of (*idx_shape,) into `len(arr_shape)` per-axis index tensors of (*idx_shape,),
    slowest-varying axis first. Strides stay Python ints and components stay unstacked so the traced
    `mask_mod` subgraph lowers as pure scalar index arithmetic."""
    ndim = len(arr_shape)
    strides = [1] * ndim  # row-major: strides[i] = prod(arr_shape[i+1:])
    for i in range(ndim):
        for j in range(i + 1, ndim):
            strides[i] *= int(arr_shape[j])
    return tuple((flat_idx // strides[i]) % int(arr_shape[i]) for i in range(ndim))


def _assert_no_partial_blocks(block_mask: BlockMask) -> None:
    n_partial = block_mask.kv_num_blocks.sum().item()
    if n_partial != 0:
        n_full = block_mask.full_kv_num_blocks.sum().item() if block_mask.full_kv_num_blocks is not None else 0
        raise ValueError(f"Partial block found. (partial: {n_partial}, full: {n_full})")


def build_attn_mask(
    mask_fn: Callable[[tuple[Tensor, ...], tuple[Tensor, ...]], Tensor],
    *,
    q_arr_shape: torch.Size,
    kv_arr_shape: torch.Size,
    device: torch.types.Device,
    BLOCK_SIZE: tuple[int, int] | None = None,
    allow_partial_blocks: bool = True,
) -> BlockMask:
    """Compile-fused BlockMask construction over flattened `q_arr_shape` x `kv_arr_shape`.

    `mask_fn(q_loc, k_loc)` receives tuples of `len(q_arr_shape)` and `len(kv_arr_shape)` index tensors
    and returns a boolean Tensor of the same shape.

    Static-shape & performance notes:
      - Eager `create_block_mask` materializes the full `(Q_LEN, KV_LEN)` grid (`O(N^2)` time/memory),
        and `dynamic=True` does not eliminate that cost. Always pad sequences to static shapes and mask
        out padded positions via captured buffer values.
      - Dynamo keys the compiled builder on `(mask_fn.__code__, q_arr_shape, kv_arr_shape)` plus every
        captured tensor's shape and dtype. Reuse the same `mask_fn` factory and buffer shapes across
        steps so varying content triggers zero recompiles; raise `torch._dynamo.config.recompile_limit`
        above the distinct `(rule, shape)` count if an entrypoint visits more than 8.
      - Captured integer ID buffers should be `int32`: `int64` index temporaries spill vector registers
        and cost ~1.3x attention fwd+bwd on AMD GPUs.
    """
    if BLOCK_SIZE is None:
        BLOCK_SIZE = (128, 128)
    Q_BLOCK_SIZE, KV_BLOCK_SIZE = BLOCK_SIZE

    def mask_mod(b: Tensor, h: Tensor, q_idx: Tensor, k_idx: Tensor) -> Tensor:
        q_loc = _unravel_idx(flat_idx=q_idx, arr_shape=q_arr_shape)
        k_loc = _unravel_idx(flat_idx=k_idx, arr_shape=kv_arr_shape)
        return mask_fn(q_loc, k_loc)

    Q_LEN, KV_LEN = q_arr_shape.numel(), kv_arr_shape.numel()
    create_block_mask = _create_block_mask_partial if allow_partial_blocks else _create_block_mask_full
    # Compiled `create_block_mask` guards on the global grad mode even though a BlockMask holds
    # integer index tables with no gradients. Running under `enable_grad()` here keeps one shared
    # compiled graph cache regardless of whether the caller is inside `no_grad()`.
    with torch.enable_grad():
        block_mask = create_block_mask(
            mask_mod=mask_mod,
            B=None,
            H=None,
            Q_LEN=Q_LEN,
            KV_LEN=KV_LEN,
            device=device,
            BLOCK_SIZE=(Q_BLOCK_SIZE, KV_BLOCK_SIZE),
        )

    # Only the strict whole-block contract performs the partial-block census (`.item()` syncs the
    # device and would add a GPU-to-CPU sync to every partial-enabled mask build).
    if not allow_partial_blocks:
        _assert_no_partial_blocks(block_mask)
    return block_mask
