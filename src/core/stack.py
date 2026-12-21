# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

from collections.abc import Sequence
from dataclasses import dataclass
from typing_extensions import Self

import torch
import torch.nn as nn
from torch import Tensor
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import FSDPModule, fully_shard

from .attention.flex import FlexMask
from .block import BlockConfig, BlockModulation, TransformerBlock
from .builders import RoPEBuilder
from .runtime import TRUNK_PRECISION, deny_outer_autocast

# One cross-tower key/value source as a full stack reads it: `n_layers` `(k, v)` pairs plus one shared mask.
type TowerKvSource = tuple[list[tuple[Tensor, Tensor]], FlexMask]


@dataclass(frozen=True)
class StackConfig:
    block: BlockConfig
    n_layers: int
    rope: RoPEBuilder | None = None  # None builds a position-free stack


class TransformerStack(nn.Module):
    @property
    def n_layers(self) -> int:
        return len(self.blocks)

    def __init__(self, config: StackConfig, *, dtype: torch.dtype | None = None):
        super().__init__()
        self.config = config
        self.blocks = nn.ModuleList([TransformerBlock(config.block, dtype=dtype) for _ in range(config.n_layers)])
        self.rope = config.rope.build() if config.rope is not None else None

    def forward(
        self,
        x: Tensor,
        *,
        attn_mask: FlexMask,
        pos: Tensor | None = None,
        cross_kvs: Sequence[TowerKvSource] = (),
        modulations: Sequence[BlockModulation] | None = None,
        context: Tensor | None = None,
        context_mask: FlexMask | None = None,
        return_kv: bool = False,
        activation_checkpointing: bool = True,
    ) -> Tensor | tuple[Tensor, list[tuple[Tensor, Tensor]]]:
        """
        Args:
            x: (*arr_shape, dim) bf16
            attn_mask: self-attention mask with queries and keys over (*arr_shape)
            pos: (*pos_shape, n_axes) broadcastable to (*arr_shape, n_axes), required iff built with `rope`
            cross_kvs: sequence of `(layer_kv_list, mask)` entries; each `layer_kv_list` has `n_layers`
                `(k, v)` pairs of (*kv_arr_shape, kv_num_heads, head_dim / v_head_dim) and `mask` maps
                (*arr_shape) queries over (*kv_arr_shape) keys
            modulations: `n_layers` `BlockModulation` entries (each field broadcastable to x), or None
            context: (*context_arr_shape, context_dim) bf16, required iff blocks have `cross_attention`
            context_mask: cross-attention mask over (*arr_shape) x (*context_arr_shape)
            return_kv: return per-layer post-norm, post-RoPE `(k, v)` pairs (off by default to avoid
                retaining K/V across checkpointed backward passes)
        Returns:
            x: (*arr_shape, dim) bf16, or `(x, kv_caches)` when `return_kv=True` where `kv_caches` is
                `n_layers` `(k, v)` pairs of (*arr_shape, kv_num_heads, head_dim / v_head_dim) bf16.
        """
        deny_outer_autocast(type(self).__name__, x.device.type)
        if self.rope is None:
            assert pos is None, "pos given but the stack was built without a RoPE factory"
            rope = None
        else:
            assert pos is not None, "a stack built with a RoPE factory requires pos"
            rope = self.rope(pos)  # cos/sin: (*pos_shape, n_pairs) fp32
        cross_kvs = tuple(cross_kvs)
        for source_index, (source_kv_caches, _) in enumerate(cross_kvs):
            assert len(source_kv_caches) == self.n_layers, (
                f"cross_kvs[{source_index}] carries {len(source_kv_caches)} layers, expected n_layers={self.n_layers}"
            )
        assert modulations is None or len(modulations) == self.n_layers, (
            f"modulations carries {len(modulations)} layers, expected n_layers={self.n_layers}"
        )

        kv_caches: list[tuple[Tensor, Tensor]] = []
        for layer, block in enumerate(self.blocks):
            assert x.dtype == torch.bfloat16, f"{x.dtype}"
            out = block(
                x,
                attn_mask=attn_mask,
                rope=rope,
                cross_kvs=[(source_kv_caches[layer], mask) for source_kv_caches, mask in cross_kvs],
                modulation=modulations[layer] if modulations is not None else None,
                context=context,
                context_mask=context_mask,
                return_kv=return_kv,
                activation_checkpointing=activation_checkpointing,
            )
            if return_kv:
                x, kv = out
                if not torch.is_grad_enabled():
                    # `v` is a slice view of the wide fused QKV projection; compact it under no_grad
                    # so the Q/K slices of that fused buffer are freed immediately.
                    kv = (kv[0], kv[1].clone())
                kv_caches.append(kv)
                del out
            else:
                x = out
        return (x, kv_caches) if return_kv else x

    def init_weights(self) -> None:
        for block in self.blocks:
            block.init_weights()
        if self.rope is not None:
            target_device = next(self.blocks[0].parameters()).device if self.blocks else None
            self.rope.init_weights(device=target_device)

    # Required transform order when combining options: [use_fp8_train | quantize] -> compile_modules -> shard.
    def use_fp8_train(self) -> Self:
        assert not isinstance(self, FSDPModule), "use_fp8_train() must run before FSDP sharding"
        for block in self.blocks:
            block.use_fp8_train()
        return self

    def quantize(self, *, granularity=None) -> Self:
        assert not isinstance(self, FSDPModule), "quantize() must run before FSDP sharding"
        for block in self.blocks:
            block.quantize(granularity=granularity)
        return self

    def compile_modules(self, **compile_kwargs) -> Self:
        assert not isinstance(self, FSDPModule), "compile_modules() must run before FSDP sharding"
        for block in self.blocks:
            assert not isinstance(block, FSDPModule), "compile_modules() must run before FSDP sharding"
            # In-place Module.compile (not torch.compile wrapper) so FSDP2 fully_shard wraps the block directly.
            block.compile(**compile_kwargs)
        if self.rope is not None:
            self.rope.compile(**compile_kwargs)
        return self

    def shard(self, *, mesh: DeviceMesh, reshard_after_forward: bool = True) -> Self:
        assert isinstance(mesh, DeviceMesh), f"expected a DeviceMesh, got {type(mesh)}"
        for index, block in enumerate(self.blocks):
            self.blocks[index] = fully_shard(
                block, mesh=mesh, reshard_after_forward=reshard_after_forward, mp_policy=TRUNK_PRECISION
            )
        return fully_shard(self, mesh=mesh, reshard_after_forward=reshard_after_forward, mp_policy=TRUNK_PRECISION)
