# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

from functools import partial
from typing import Final, Callable

import torch
from torch import Tensor, nn

from .layer_norm import LayerNorm
from .rms_norm import RMSNorm


class AdaLN(nn.Module):
    dim: Final[int]

    @property
    def device(self) -> torch.device:
        return self.scale_offset.device

    def __init__(
        self,
        dim: int,
        *,
        eps: float = 1e-6,
        use_rms_norm: bool = False,
        learnable_scale: bool = True,
        learnable_shift: bool = True,
        scale_offset: float = 1.0,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.use_rms_norm = use_rms_norm
        self.learnable_scale = learnable_scale
        self.learnable_shift = learnable_shift
        self._scale_offset = float(scale_offset)

        with torch.device("meta"):
            self.scale = (
                nn.Parameter(torch.empty(self.dim, dtype=dtype))
                if learnable_scale
                else nn.Buffer(torch.empty((), dtype=dtype), persistent=True)
            )
            self.scale_offset = nn.Buffer(
                torch.empty((), dtype=dtype), persistent=True
            )  # center of weight decay (0: layernorm-like, 1: adaln-like).
            self.shift = (
                nn.Parameter(torch.empty(self.dim, dtype=dtype))
                if learnable_shift
                else nn.Buffer(torch.empty((), dtype=dtype), persistent=True)
            )
            if use_rms_norm:
                self.ln = RMSNorm(self.dim, eps=eps, elementwise_affine=False, dtype=dtype)
            else:
                self.ln = LayerNorm(self.dim, eps=eps, elementwise_affine=False, dtype=dtype)
        self.init_weights()

    def init_weights(
        self,
        *,
        scale_init_fn: Callable[[Tensor], None] | None = None,
        shift_init_fn: Callable[[Tensor], None] | None = None,
        scale_offset: float | None = None,
    ):
        if scale_offset is not None:
            self._scale_offset = float(scale_offset)
        device = self.device if self.device.type != "meta" else torch.get_default_device()
        if self.device.type == "meta":
            self.to_empty(device=device)
        if device.type == "meta":
            return

        torch.nn.init.constant_(self.scale_offset, val=self._scale_offset)
        if scale_init_fn is None:
            scale_init_fn = partial(torch.nn.init.constant_, val=1.0 - self._scale_offset)
        if shift_init_fn is None:
            shift_init_fn = partial(torch.nn.init.constant_, val=0.0)
        scale_init_fn(self.scale)
        shift_init_fn(self.shift)

    def forward(
        self,
        x: Tensor,
        *,
        scale: Tensor | None,
        shift: Tensor | None,
    ) -> Tensor:
        """
        Args:
            x: (*arr_shape, dim)
            scale: (*, dim) broadcastable to x, or None
            shift: (*, dim) broadcastable to x, or None
        Returns:
            (*arr_shape, dim) with the same dtype as x.
        """
        assert x.shape[-1] == self.dim, f"{[*x.shape]} vs [..., {self.dim}]"
        with torch.autocast(x.device.type, dtype=torch.float32):
            scale = (
                scale.float() + (self.scale.float() + self.scale_offset.float())
                if scale is not None
                else (self.scale.float() + self.scale_offset.float())
            )
            shift = self.shift.float() + shift.float() if shift is not None else self.shift.float()
            x = (self.ln(x.float()) * scale + shift).type_as(x)
        return x
