# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

from typing import Final, Literal

import torch
import torch.nn as nn
from torch import Tensor

QK_NORM_T = Literal["per-head", "per-head-shared", "full"]


class QKNorm(nn.Module):
    qk_norm_type: Final[QK_NORM_T]
    n_heads: Final[int]
    head_dim: Final[int]

    @property
    def device(self) -> torch.device:
        return self.weight.device

    def __init__(
        self,
        n_heads: int,
        head_dim: int,
        *,
        qk_norm_type: QK_NORM_T = "per-head",
        eps: float = 1e-6,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.eps = eps
        self.qk_norm_type = qk_norm_type

        with torch.device("meta"):
            match self.qk_norm_type:
                case "per-head":
                    self.weight = nn.Parameter(torch.ones(n_heads, head_dim, dtype=dtype))
                case "per-head-shared":
                    self.weight = nn.Parameter(torch.ones(head_dim, dtype=dtype))
                case "full":
                    self.weight = nn.Parameter(torch.ones(n_heads * head_dim, dtype=dtype))
                case _:
                    raise ValueError(f"Invalid qk_norm_type {qk_norm_type}.")
        self.init_weights()

    def init_weights(self):
        device = self.device if self.device.type != "meta" else torch.get_default_device()
        if self.device.type == "meta":
            self.to_empty(device=device)
        if device.type == "meta":
            return

        if self.weight is not None:
            nn.init.ones_(self.weight)

    def _norm(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: (*arr_shape, n_heads * head_dim)
        Returns:
            (*arr_shape, n_heads, head_dim) in `x.dtype` (normalized in fp32).
        """
        with torch.autocast(x.device.type, dtype=torch.float32):
            D = x.shape[-1]
            assert D == self.head_dim * self.n_heads, f"{[*x.shape]} vs [..., ({self.n_heads} x {self.head_dim})]"
            x_fp32 = x.float()
            if self.qk_norm_type == "full":
                output = self._norm(x_fp32) * self.weight.float()  # (*arr_shape, n_heads * head_dim)
                output = output.unflatten(-1, (self.n_heads, self.head_dim))  # (*arr_shape, n_heads, head_dim)
            else:
                heads = x_fp32.unflatten(-1, (self.n_heads, self.head_dim))  # (*arr_shape, n_heads, head_dim)
                output = self._norm(heads) * self.weight.float()
            return output.type_as(x)
