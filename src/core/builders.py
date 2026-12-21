# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

from dataclasses import dataclass
from typing import Literal, Protocol

import torch
from torch import nn

from .attention.qkv import CrossQKV, OutProjection, SelfQKV
from .attention.qkv.norm import QK_NORM_T
from .mlp import MLP2, SwiGLU
from .norm import AdaLN, AdaLS, LayerNorm, RMSNorm
from .rope import PairLayout, RoPE


@dataclass(frozen=True)
class AdaLNBuilder:
    eps: float = 1e-6
    use_rms_norm: bool = True  # False uses LayerNorm (mean and variance) statistics
    learnable_scale: bool = True
    learnable_shift: bool = False
    # Stored parameter is `effective_scale - scale_offset` so weight decay pulls toward `scale_offset`
    # while effective scale initializes to 1.0 regardless.
    scale_offset: float = 1.0

    def build(self, dim: int, *, dtype: torch.dtype | None = None) -> AdaLN:
        return AdaLN(
            dim,
            eps=self.eps,
            use_rms_norm=self.use_rms_norm,
            learnable_scale=self.learnable_scale,
            learnable_shift=self.learnable_shift,
            scale_offset=self.scale_offset,
            dtype=dtype,
        )


@dataclass(frozen=True)
class AdaLSBuilder:
    # `learnable_gate=False` fixes the base gate to 1.0 (unscaled residual when unmodulated);
    # `learnable_gate=True` initializes the effective base gate near 0.0 (N(0, 0.02)) so the residual
    # branch starts near-closed until opened by per-token `gate` modulation or training.
    learnable_gate: bool = False
    gate_offset: float = 1.0  # stored parameter is `effective_gate - gate_offset`

    def build(self, dim: int, *, dtype: torch.dtype | None = None) -> AdaLS:
        effective_gate = 0.0 if self.learnable_gate else 1.0
        return AdaLS(
            dim,
            learnable_gate=self.learnable_gate,
            gate_offset=self.gate_offset,
            init_val=effective_gate - self.gate_offset,
            dtype=dtype,
        )


class PlainNormBuilder(Protocol):
    def build(self, dim: int, *, dtype: torch.dtype | None = None) -> nn.Module: ...


@dataclass(frozen=True)
class RMSNormBuilder:
    eps: float = 1e-6

    def build(self, dim: int, *, dtype: torch.dtype | None = None) -> RMSNorm:
        return RMSNorm(dim, eps=self.eps, dtype=dtype)


@dataclass(frozen=True)
class LayerNormBuilder:
    eps: float = 1e-6
    elementwise_affine: bool = True

    def build(self, dim: int, *, dtype: torch.dtype | None = None) -> LayerNorm:
        return LayerNorm(dim, eps=self.eps, elementwise_affine=self.elementwise_affine, dtype=dtype)


class FeedForwardBuilder(Protocol):
    def build(self, dim: int, *, dtype: torch.dtype | None = None) -> nn.Module: ...


@dataclass(frozen=True)
class SwiGLUBuilder:
    mid_dim: int
    bias: bool = False

    def build(self, dim: int, *, dtype: torch.dtype | None = None) -> SwiGLU:
        return SwiGLU(dim, mid_dim=self.mid_dim, bias=self.bias, dtype=dtype)


@dataclass(frozen=True)
class MLPBuilder:
    mid_dim: int
    act: Literal["GELU", "GELU_approx", "SiLU"] = "GELU"
    bias_1: bool = True
    bias_2: bool = False

    def build(self, dim: int, *, dtype: torch.dtype | None = None) -> MLP2:
        return MLP2(dim, mid_dim=self.mid_dim, bias_1=self.bias_1, bias_2=self.bias_2, act=self.act, dtype=dtype)


@dataclass(frozen=True)
class SelfAttentionBuilder:
    num_heads: int
    kv_num_heads: int
    head_dim: int
    qk_norm_type: QK_NORM_T = "per-head-shared"
    bias: bool = False

    def build_qkv(self, dim: int, *, dtype: torch.dtype | None = None) -> SelfQKV:
        return SelfQKV(
            dim,
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            kv_num_heads=self.kv_num_heads,
            v_head_dim=self.head_dim,
            qk_norm_type=self.qk_norm_type,
            bias=self.bias,
            dtype=dtype,
        )

    def build_out(self, dim: int, *, dtype: torch.dtype | None = None) -> OutProjection:
        return OutProjection(dim, num_heads=self.num_heads, v_head_dim=self.head_dim, bias=self.bias, dtype=dtype)


@dataclass(frozen=True)
class CrossAttentionBuilder:
    context_dim: int
    num_heads: int
    kv_num_heads: int
    head_dim: int
    qk_norm_type: QK_NORM_T = "per-head-shared"
    bias: bool = False
    norm: PlainNormBuilder = LayerNormBuilder()

    def build_norm(self, dim: int, *, dtype: torch.dtype | None = None) -> nn.Module:
        return self.norm.build(dim, dtype=dtype)

    def build_qkv(self, dim: int, *, dtype: torch.dtype | None = None) -> CrossQKV:
        return CrossQKV(
            x_dim=dim,
            y_dim=self.context_dim,
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            kv_num_heads=self.kv_num_heads,
            v_head_dim=self.head_dim,
            qk_norm_type=self.qk_norm_type,
            bias=self.bias,
            dtype=dtype,
        )

    def build_out(self, dim: int, *, dtype: torch.dtype | None = None) -> OutProjection:
        return OutProjection(dim, num_heads=self.num_heads, v_head_dim=self.head_dim, bias=self.bias, dtype=dtype)


class RoPEBuilder(Protocol):
    def build(self) -> RoPE: ...


@dataclass(frozen=True)
class ChunkedRoPEBuilder:
    axis_dims: tuple[int, ...]
    base: float = 10_000.0
    layout: PairLayout = PairLayout.ADJACENT

    def build(self) -> RoPE:
        return RoPE.chunked(axis_dims=self.axis_dims, base=self.base, layout=self.layout)
