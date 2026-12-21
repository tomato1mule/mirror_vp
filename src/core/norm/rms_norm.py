# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

from typing import Final

import torch
from torch import Tensor, nn


def rms_normalize(x: Tensor, *, eps: float) -> Tensor:
    """Gain-free RMS normalization shared by `RMSNorm` and `AdaLN(use_rms_norm=True)`: `x` of (*arr_shape, dim) -> (*arr_shape, dim)."""
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


class RMSNorm(nn.Module):
    dim: Final[int]

    @property
    def device(self) -> torch.device:
        return self.weight.device if self.weight is not None else torch.get_default_device()

    def __init__(
        self,
        dim: int,
        *,
        eps: float = 1e-6,
        elementwise_affine: bool = True,
        bias: bool = False,  # RMSNorm convention is gain-only; bias is a rare explicit opt-in
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.elementwise_affine = elementwise_affine

        if self.elementwise_affine:
            with torch.device("meta"):
                self.weight = nn.Parameter(torch.empty(self.dim, dtype=dtype))
                if bias:
                    self.bias = nn.Parameter(torch.empty(self.dim, dtype=dtype))
                else:
                    self.bias = None
        else:
            self.weight = None
            self.bias = None
        self.init_weights()

    def init_weights(self):
        device = self.device if self.device.type != "meta" else torch.get_default_device()
        if self.device.type == "meta":
            self.to_empty(device=device)
        if device.type == "meta":
            return

        if self.weight is not None:
            nn.init.ones_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: (*arr_shape, dim)
        Returns:
            (*arr_shape, dim) with the same dtype as x.
        """
        assert x.shape[-1] == self.dim, f"{[*x.shape]} vs [..., {self.dim}]"
        with torch.autocast(x.device.type, dtype=torch.float32):
            out = rms_normalize(x.float(), eps=self.eps)
            out = out * self.weight.float() if self.weight is not None else out
            out = out + self.bias.float() if self.bias is not None else out
        return out.type_as(x)
