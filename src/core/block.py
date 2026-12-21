# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

from collections.abc import Sequence
from dataclasses import dataclass
from typing_extensions import Self

import torch
import torch.utils.checkpoint as cp
from torch import Tensor, nn
from torch.distributed.fsdp import FSDPModule

from .attention.flex import FlexMask, attention
from .attention.mot import KvSource, mot_attention
from .builders import (
    AdaLNBuilder,
    AdaLSBuilder,
    CrossAttentionBuilder,
    FeedForwardBuilder,
    PlainNormBuilder,
    SelfAttentionBuilder,
)
from .norm import AdaLN
from .rope import RoPEApply
from .runtime import require_fp8_device


@dataclass(frozen=True)
class BlockConfig:
    dim: int
    attention: SelfAttentionBuilder
    feed_forward: FeedForwardBuilder
    norm: AdaLNBuilder | PlainNormBuilder = AdaLNBuilder()
    gate: AdaLSBuilder | None = AdaLSBuilder()
    cross_attention: CrossAttentionBuilder | None = None  # None: no separate cross-attention sublayer


@dataclass(frozen=True)
class BlockModulation:
    """Per-token conditioning of one block. Each field is `(*, dim)` broadcastable to `(*arr_shape, dim)`,
    evaluated inside the fp32 island of the norm or residual gate it conditions."""

    attn_scale: Tensor | None = None
    attn_shift: Tensor | None = None
    attn_gate: Tensor | None = None
    ffn_scale: Tensor | None = None
    ffn_shift: Tensor | None = None
    ffn_gate: Tensor | None = None


_UNMODULATED = BlockModulation()


class CrossAttention(nn.Module):
    def __init__(self, dim: int, builder: CrossAttentionBuilder, *, dtype: torch.dtype | None = None):
        super().__init__()
        self.input_norm = builder.build_norm(dim, dtype=dtype)
        self.qkv = builder.build_qkv(dim, dtype=dtype)
        self.out_proj = builder.build_out(dim, dtype=dtype)

    def init_weights(self) -> None:
        self.input_norm.init_weights()
        self.qkv.init_weights()
        self.out_proj.init_weights()

    def forward(self, x: Tensor, context: Tensor, *, mask: FlexMask) -> Tensor:
        """
        Args:
            x: (*arr_shape, dim) bf16
            context: (*context_arr_shape, context_dim) bf16
            mask: queries over (*arr_shape), keys over (*context_arr_shape)
        Returns:
            (*arr_shape, dim) bf16
        """
        q, k, v = self.qkv(x=self.input_norm(x), y=context)
        return self.out_proj(attention(q, k, v, mask=mask))


class TransformerBlock(nn.Module):
    def __init__(self, config: BlockConfig, *, dtype: torch.dtype | None = None):
        super().__init__()
        self.config = config
        dim = config.dim
        self.norm_attn = config.norm.build(dim, dtype=dtype)
        self.adals_attn = config.gate.build(dim, dtype=dtype) if config.gate is not None else None
        self.qkv = config.attention.build_qkv(dim, dtype=dtype)
        self.out_proj = config.attention.build_out(dim, dtype=dtype)
        self.cross_attn = (
            CrossAttention(dim, config.cross_attention, dtype=dtype) if config.cross_attention is not None else None
        )
        self.norm_ffn = config.norm.build(dim, dtype=dtype)
        self.adals_ffn = config.gate.build(dim, dtype=dtype) if config.gate is not None else None
        self.ffn = config.feed_forward.build(dim, dtype=dtype)

    def init_weights(self) -> None:
        self.norm_attn.init_weights()
        if self.adals_attn is not None:
            self.adals_attn.init_weights()
        self.qkv.init_weights()
        self.out_proj.init_weights()
        if self.cross_attn is not None:
            self.cross_attn.init_weights()
        self.norm_ffn.init_weights()
        if self.adals_ffn is not None:
            self.adals_ffn.init_weights()
        self.ffn.init_weights()

    def _forward_impl(
        self,
        x: Tensor,
        attn_mask: FlexMask,
        rope: RoPEApply | None,
        cross_kvs: tuple[KvSource, ...],
        modulation: BlockModulation,
        context: Tensor | None,
        context_mask: FlexMask | None,
        return_kv: bool,
    ) -> Tensor | tuple[Tensor, tuple[Tensor, Tensor]]:
        # Submodule types and optional sublayers are fixed at construction and resolve at trace time.
        if isinstance(self.norm_attn, AdaLN):
            h = self.norm_attn(x, scale=modulation.attn_scale, shift=modulation.attn_shift)  # (*arr_shape, dim) bf16
        else:
            assert modulation.attn_scale is None and modulation.attn_shift is None, (
                "attn_scale/attn_shift require an AdaLN block norm"
            )
            h = self.norm_attn(x)  # (*arr_shape, dim) bf16
        q, k, v = self.qkv(h, q_rope=rope, k_rope=rope)  # (*arr_shape, H_q/H_kv, head_dim / v_head_dim) bf16
        attn_out = mot_attention(q, ((k, v), attn_mask), *cross_kvs)  # (*arr_shape, num_heads, v_head_dim) bf16
        attn_res = self.out_proj(attn_out)  # (*arr_shape, dim) bf16
        if self.adals_attn is not None:
            x = self.adals_attn(attn_res, gate=modulation.attn_gate) + x
        else:
            assert modulation.attn_gate is None, "attn_gate requires an AdaLS block gate"
            x = attn_res + x

        if self.cross_attn is not None:
            x = self.cross_attn(x, context, mask=context_mask) + x

        if isinstance(self.norm_ffn, AdaLN):
            h = self.norm_ffn(x, scale=modulation.ffn_scale, shift=modulation.ffn_shift)  # (*arr_shape, dim) bf16
        else:
            assert modulation.ffn_scale is None and modulation.ffn_shift is None, (
                "ffn_scale/ffn_shift require an AdaLN block norm"
            )
            h = self.norm_ffn(x)  # (*arr_shape, dim) bf16
        ffn_res = self.ffn(h)  # (*arr_shape, dim) bf16
        if self.adals_ffn is not None:
            x = self.adals_ffn(ffn_res, gate=modulation.ffn_gate) + x
        else:
            assert modulation.ffn_gate is None, "ffn_gate requires an AdaLS block gate"
            x = ffn_res + x
        # Branch on `return_kv` inside the checkpointed region: checkpointing retains every tensor a
        # region returns across backward, so returning unused `(k, v)` would hold all layers' K/V in VRAM.
        return (x, (k, v)) if return_kv else x

    def forward(
        self,
        x: Tensor,
        *,
        attn_mask: FlexMask,
        rope: RoPEApply | None = None,
        cross_kvs: Sequence[KvSource] = (),
        modulation: BlockModulation | None = None,
        context: Tensor | None = None,
        context_mask: FlexMask | None = None,
        return_kv: bool = False,
        activation_checkpointing: bool = True,
    ) -> Tensor | tuple[Tensor, tuple[Tensor, Tensor]]:
        """
        Args:
            x: (*arr_shape, dim) bf16
            attn_mask: self-attention mask with queries and keys over (*arr_shape)
            rope: precomputed `RoPEApply` with cos/sin broadcastable to (*arr_shape, n_pairs), or None
            cross_kvs: disjoint `((k, v), mask)` sources merged into self-attention via LSE; each source
                may have its own `kv_arr_shape`
            modulation: per-token `BlockModulation` with fields broadcastable to (*arr_shape, dim), or None
            context: (*context_arr_shape, context_dim) bf16, required iff built with `cross_attention`
            context_mask: cross-attention mask over (*arr_shape) x (*context_arr_shape)
            return_kv: also return this layer's post-norm, post-RoPE self `(k, v)` (retains K/V under
                activation checkpointing; leave False unless another stack or cache consumes them)
        Returns:
            x: (*arr_shape, dim) bf16, or `(x, (k, v))` when `return_kv=True` where
                `k` is (*arr_shape, kv_num_heads, head_dim) and `v` is (*arr_shape, kv_num_heads, v_head_dim) bf16.
        """
        assert x.dtype == torch.bfloat16, f"x.dtype ({x.dtype}) must be bf16"
        assert (context is not None) == (context_mask is not None) == (self.cross_attn is not None), (
            "context and context_mask are required together, exactly when the block has a cross-attention sublayer"
        )
        if activation_checkpointing and torch.is_grad_enabled() and self._compiled_call_impl is None:
            raise RuntimeError(
                "activation_checkpointing=True on an uncompiled TransformerBlock under grad: compile the "
                "block first (TransformerStack.compile_modules) or pass activation_checkpointing=False."
            )
        cross_kvs = tuple(cross_kvs)  # fixed tuple type prevents Dynamo guard churn
        if modulation is None:
            modulation = _UNMODULATED
        if not activation_checkpointing:
            return self._forward_impl(x, attn_mask, rope, cross_kvs, modulation, context, context_mask, return_kv)
        return cp.checkpoint(
            self._forward_impl,
            x,
            attn_mask,
            rope,
            cross_kvs,
            modulation,
            context,
            context_mask,
            return_kv,
            use_reentrant=False,
        )

    def use_fp8_train(self) -> Self:
        from torchao.float8 import Float8GemmConfig, Float8LinearConfig, convert_to_float8_training

        assert self._compiled_call_impl is None, "use_fp8_train() must run before compile"
        assert not isinstance(self, FSDPModule), "use_fp8_train() must run before FSDP sharding"
        device = self.out_proj.o.weight.device
        if device.type != "meta":
            require_fp8_device(device, owner="TransformerBlock.use_fp8_train")
        # use_fast_accum=False enforces fp32 GEMM accumulation on all three FP8 matmuls; token counts must be multiples of 16.
        convert_to_float8_training(
            self,
            config=Float8LinearConfig(gemm_config_output=Float8GemmConfig(use_fast_accum=False)),
        )
        return self

    def quantize(self, *, granularity=None) -> Self:
        from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, PerTensor, quantize_

        assert self._compiled_call_impl is None, "quantize() must run before compile"
        assert not isinstance(self, FSDPModule), "quantize() must run before FSDP sharding"
        device = self.out_proj.o.weight.device
        assert device.type != "meta", "quantize() requires materialized weights (not meta)"
        require_fp8_device(device, owner="TransformerBlock.quantize")
        if granularity is None:
            granularity = PerTensor()
        # activation_value_lb=1e-12 prevents 0/0 -> NaN when PerRow() quantizes zero-padded static query rows.
        quantize_(
            self,
            Float8DynamicActivationFloat8WeightConfig(
                granularity=granularity,
                activation_value_lb=1e-12,
                set_inductor_config=False,
            ),
        )
        return self
