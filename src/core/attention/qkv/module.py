# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

from typing import Callable, Final

import torch
import torch.nn as nn
from torch import Tensor

from ...rope import RoPEApply
from .norm import QKNorm


def _resolve_heads(
    *,
    dim: int,
    num_heads: int | None,
    head_dim: int | None,
    kv_num_heads: int | None,
    v_head_dim: int | None,
) -> tuple[int, int, int, int]:
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}")
    if num_heads is None and head_dim is None:
        raise ValueError("at least one of num_heads or head_dim must be specified")
    if num_heads is None:
        assert head_dim is not None
        if head_dim <= 0 or dim % head_dim != 0:
            raise ValueError(f"dim ({dim}) must be divisible by positive head_dim ({head_dim})")
        num_heads = dim // head_dim
    elif head_dim is None:
        if num_heads <= 0 or dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by positive num_heads ({num_heads})")
        head_dim = dim // num_heads
    if v_head_dim is None:
        v_head_dim = head_dim
    if kv_num_heads is None:
        kv_num_heads = num_heads
    if num_heads <= 0 or head_dim <= 0 or kv_num_heads <= 0 or v_head_dim <= 0:
        raise ValueError(
            f"head dimensions and counts must be positive: "
            f"num_heads={num_heads}, head_dim={head_dim}, kv_num_heads={kv_num_heads}, v_head_dim={v_head_dim}"
        )
    if num_heads % kv_num_heads != 0:
        raise ValueError(f"num_heads ({num_heads}) must be divisible by kv_num_heads ({kv_num_heads})")
    return num_heads, head_dim, kv_num_heads, v_head_dim


class SelfQKV(nn.Module):
    dim: Final[int]
    num_heads: Final[int]
    head_dim: Final[int]
    kv_num_heads: Final[int]
    v_head_dim: Final[int]
    q_total: Final[int]
    k_total: Final[int]
    v_total: Final[int]

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def __init__(
        self,
        dim: int,
        *,
        num_heads: int | None = None,
        head_dim: int | None = None,
        kv_num_heads: int | None = None,
        v_head_dim: int | None = None,
        qk_norm_type: str = "per-head",
        bias: bool = False,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads, self.head_dim, self.kv_num_heads, self.v_head_dim = _resolve_heads(
            dim=dim,
            num_heads=num_heads,
            head_dim=head_dim,
            kv_num_heads=kv_num_heads,
            v_head_dim=v_head_dim,
        )
        self.q_total = self.num_heads * self.head_dim
        self.k_total = self.kv_num_heads * self.head_dim
        self.v_total = self.kv_num_heads * self.v_head_dim

        with torch.device("meta"):
            self.qkv = nn.Linear(self.dim, self.q_total + self.k_total + self.v_total, bias=bias, dtype=dtype)
            self.norm_q = QKNorm(n_heads=self.num_heads, head_dim=self.head_dim, qk_norm_type=qk_norm_type, dtype=dtype)
            self.norm_k = QKNorm(
                n_heads=self.kv_num_heads, head_dim=self.head_dim, qk_norm_type=qk_norm_type, dtype=dtype
            )
        self.init_weights()

    def init_weights(self):
        device = self.device if self.device.type != "meta" else torch.get_default_device()
        if self.device.type == "meta":
            self.to_empty(device=device)
        if device.type == "meta":
            return

        nn.init.xavier_uniform_(self.qkv.weight)
        if self.qkv.bias is not None:
            nn.init.zeros_(self.qkv.bias)
        self.norm_q.init_weights()  # resolves its own (just-materialized) device
        self.norm_k.init_weights()

    def to_qkv(
        self,
        x: Tensor,
        *,
        q_rope: RoPEApply | None = None,
        k_rope: RoPEApply | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """
        Args:
            x: (*arr_shape, dim)
            q_rope, k_rope: optional rotations broadcastable to `(*arr_shape, n_pairs)`
        Returns:
            q: (*arr_shape, num_heads, head_dim) bf16
            k: (*arr_shape, kv_num_heads, head_dim) bf16
            v: (*arr_shape, kv_num_heads, v_head_dim) bf16
        """
        with torch.autocast(x.device.type, dtype=torch.bfloat16):
            qkv = self.qkv(x)  # (*arr_shape, q_total + k_total + v_total) bf16
        q, k, v = qkv.split((self.q_total, self.k_total, self.v_total), dim=-1)
        # Keep q/k in fp32 across QKNorm -> RoPE so RoPE rotates exact normalized fp32 values
        # without an intermediate bf16 truncation; cast back to the attention stream dtype once.
        q, k = self.norm_q(q.float()), self.norm_k(k.float())  # (*arr_shape, H_q/H_kv, head_dim) fp32
        v = v.view(*x.shape[:-1], self.kv_num_heads, self.v_head_dim)  # (*arr_shape, kv_num_heads, v_head_dim) bf16

        if q_rope is not None:
            q = q_rope.forward(q)
        if k_rope is not None:
            k = k_rope.forward(k)
        return q.to(v.dtype), k.to(v.dtype), v

    def forward(
        self,
        x: Tensor,
        *,
        q_rope: RoPEApply | None = None,
        k_rope: RoPEApply | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """x: (*arr_shape, dim) -> (q, k, v) of (*arr_shape, H, head_dim / v_head_dim) bf16."""
        return self.to_qkv(x=x, q_rope=q_rope, k_rope=k_rope)


class CrossQKV(nn.Module):
    num_heads: Final[int]
    head_dim: Final[int]
    kv_num_heads: Final[int]
    v_head_dim: Final[int]
    q_total: Final[int]
    k_total: Final[int]
    v_total: Final[int]

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def __init__(
        self,
        x_dim: int,
        y_dim: int,
        *,
        num_heads: int | None = None,
        head_dim: int | None = None,
        kv_num_heads: int | None = None,
        v_head_dim: int | None = None,
        qk_norm_type: str = "per-head",
        bias: bool = False,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.x_dim, self.y_dim = x_dim, y_dim
        self.num_heads, self.head_dim, self.kv_num_heads, self.v_head_dim = _resolve_heads(
            dim=x_dim,
            num_heads=num_heads,
            head_dim=head_dim,
            kv_num_heads=kv_num_heads,
            v_head_dim=v_head_dim,
        )
        self.q_total = self.num_heads * self.head_dim
        self.k_total = self.kv_num_heads * self.head_dim
        self.v_total = self.kv_num_heads * self.v_head_dim

        with torch.device("meta"):
            self.q = nn.Linear(self.x_dim, self.q_total, bias=bias, dtype=dtype)
            self.kv = nn.Linear(self.y_dim, self.k_total + self.v_total, bias=bias, dtype=dtype)
            self.norm_q = QKNorm(n_heads=self.num_heads, head_dim=self.head_dim, qk_norm_type=qk_norm_type, dtype=dtype)
            self.norm_k = QKNorm(
                n_heads=self.kv_num_heads, head_dim=self.head_dim, qk_norm_type=qk_norm_type, dtype=dtype
            )
        self.init_weights()

    def init_weights(self):
        device = self.device if self.device.type != "meta" else torch.get_default_device()
        if self.device.type == "meta":
            self.to_empty(device=device)
        if device.type == "meta":
            return

        nn.init.xavier_uniform_(self.q.weight)
        nn.init.xavier_uniform_(self.kv.weight)
        if self.q.bias is not None:
            nn.init.zeros_(self.q.bias)
        if self.kv.bias is not None:
            nn.init.zeros_(self.kv.bias)
        self.norm_q.init_weights()  # resolves its own (just-materialized) device
        self.norm_k.init_weights()

    def to_q(
        self,
        x: Tensor,
        *,
        q_rope: RoPEApply | None = None,
    ) -> Tensor:
        """x: (*q_arr_shape, x_dim) -> q: (*q_arr_shape, num_heads, head_dim) bf16."""
        with torch.autocast(x.device.type, dtype=torch.bfloat16):
            q = self.q(x)  # (*q_arr_shape, q_total) bf16
        out_dtype = q.dtype
        q = self.norm_q(q.float())  # (*q_arr_shape, num_heads, head_dim) fp32
        if q_rope is not None:
            q = q_rope.forward(q)
        return q.to(out_dtype)

    def to_kv(
        self,
        y: Tensor,
        *,
        k_rope: RoPEApply | None = None,
    ) -> tuple[Tensor, Tensor]:
        """y: (*kv_arr_shape, y_dim) -> k: (*kv_arr_shape, kv_num_heads, head_dim), v: (*kv_arr_shape, kv_num_heads, v_head_dim) bf16."""
        with torch.autocast(y.device.type, dtype=torch.bfloat16):
            kv = self.kv(y)  # (*kv_arr_shape, k_total + v_total) bf16
        k, v = kv.split((self.k_total, self.v_total), dim=-1)
        k = self.norm_k(k.float())  # (*kv_arr_shape, kv_num_heads, head_dim) fp32
        v = v.view(*y.shape[:-1], self.kv_num_heads, self.v_head_dim)  # (*kv_arr_shape, kv_num_heads, v_head_dim) bf16
        if k_rope is not None:
            k = k_rope.forward(k)
        return k.to(v.dtype), v

    def forward(
        self,
        x: Tensor,
        y: Tensor,
        *,
        q_rope: RoPEApply | None = None,
        k_rope: RoPEApply | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """
        Args:
            x: (*q_arr_shape, x_dim)
            y: (*kv_arr_shape, y_dim)
        Returns:
            q: (*q_arr_shape, num_heads, head_dim) bf16
            k: (*kv_arr_shape, kv_num_heads, head_dim) bf16
            v: (*kv_arr_shape, kv_num_heads, v_head_dim) bf16
        """
        q = self.to_q(x=x, q_rope=q_rope)

        k, v = self.to_kv(y=y, k_rope=k_rope)
        return q, k, v


class OutProjection(nn.Module):
    dim: Final[int]
    num_heads: Final[int]
    v_head_dim: Final[int]

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def __init__(
        self, dim: int, num_heads: int, v_head_dim: int, *, bias: bool = False, dtype: torch.dtype | None = None
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.v_head_dim = v_head_dim
        with torch.device("meta"):
            self.o = nn.Linear(self.num_heads * self.v_head_dim, self.dim, bias=bias, dtype=dtype)
        self.init_weights()

    def init_weights(self):
        device = self.device if self.device.type != "meta" else torch.get_default_device()
        if self.device.type == "meta":
            self.to_empty(device=device)
        if device.type == "meta":
            return

        nn.init.xavier_uniform_(self.o.weight)
        if self.o.bias is not None:
            nn.init.zeros_(self.o.bias)

    def forward(self, x: Tensor) -> Tensor:
        """x: (*arr_shape, num_heads, v_head_dim) -> (*arr_shape, dim) bf16."""
        assert x.shape[-2:] == (self.num_heads, self.v_head_dim), (
            f"{[*x.shape]} vs (..., {self.num_heads}, {self.v_head_dim})"
        )
        with torch.autocast(x.device.type, dtype=torch.bfloat16):
            return self.o(x.flatten(start_dim=-2))  # (*arr_shape, num_heads * v_head_dim) -> (*arr_shape, dim)
