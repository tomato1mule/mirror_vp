# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import math
from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor
from torch.nn.attention.flex_attention import BlockMask

from .build_mask import build_attn_mask
from .policy import FlexRuntimePolicy

type MaskFn = Callable[[tuple[Tensor, ...], tuple[Tensor, ...]], Tensor]


@dataclass(frozen=True)
class FlexBlockStats:
    total_blocks: int
    n_full_blocks: int
    n_partial_blocks: int

    @property
    def n_nonempty_blocks(self) -> int:
        return self.n_full_blocks + self.n_partial_blocks

    @property
    def sparsity(self) -> float:
        return 1.0 - (self.n_nonempty_blocks / self.total_blocks)

    @property
    def partial_ratio(self) -> float:
        return self.n_partial_blocks / max(self.n_nonempty_blocks, 1)


@dataclass(frozen=True)
class FlexMask:
    """`BlockMask` paired with the unflattened `q_arr_shape` / `kv_arr_shape` it was built for and
    an optional `FlexRuntimePolicy` supplying `kernel_options` directly to `attention()`."""

    block_mask: BlockMask
    q_arr_shape: torch.Size
    kv_arr_shape: torch.Size
    policy: FlexRuntimePolicy | None = None

    @property
    def device(self) -> torch.device:
        return self.block_mask.kv_num_blocks.device

    @classmethod
    def from_mask_fn(
        cls,
        mask_fn: MaskFn,
        *,
        q_arr_shape: torch.types._size,
        kv_arr_shape: torch.types._size,
        device: torch.types.Device,
        block_size: tuple[int, int] | None = None,
        allow_partial_blocks: bool = True,
        policy: FlexRuntimePolicy | None = None,
    ) -> "FlexMask":
        """Build a `FlexMask` over `q_arr_shape` x `kv_arr_shape`. Pass `policy` OR `block_size`, never both."""
        if policy is not None:
            assert isinstance(policy, FlexRuntimePolicy), f"policy must be a FlexRuntimePolicy, got {type(policy)}"
            assert block_size is None, f"pass policy OR block_size, not both (got {block_size} and {policy.block_size})"
            block_size = policy.block_size
        device = torch.device(device)
        q_arr_shape = torch.Size(q_arr_shape)
        kv_arr_shape = torch.Size(kv_arr_shape)
        block_mask = build_attn_mask(
            mask_fn,
            q_arr_shape=q_arr_shape,
            kv_arr_shape=kv_arr_shape,
            device=device,
            BLOCK_SIZE=block_size,
            allow_partial_blocks=allow_partial_blocks,
        )
        return cls(block_mask=block_mask, q_arr_shape=q_arr_shape, kv_arr_shape=kv_arr_shape, policy=policy)

    def get_block_stats(self) -> FlexBlockStats:
        Q_LEN, KV_LEN = self.block_mask.seq_lengths
        Q_BLOCK_SIZE, KV_BLOCK_SIZE = self.block_mask.BLOCK_SIZE
        n_total_blocks = math.ceil(Q_LEN / Q_BLOCK_SIZE) * math.ceil(KV_LEN / KV_BLOCK_SIZE)
        n_partial_blocks = self.block_mask.kv_num_blocks.sum().item()
        n_full_blocks = (
            self.block_mask.full_kv_num_blocks.sum().item() if self.block_mask.full_kv_num_blocks is not None else 0
        )

        return FlexBlockStats(
            total_blocks=n_total_blocks,
            n_full_blocks=n_full_blocks,
            n_partial_blocks=n_partial_blocks,
        )
