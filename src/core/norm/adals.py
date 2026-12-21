# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

from functools import partial
from typing import Callable, Final

import torch
from torch import Tensor, nn


class AdaLS(nn.Module):
    dim: Final[int]

    @property
    def device(self) -> torch.device:
        return self.gate_offset.device

    def __init__(
        self,
        dim: int,
        *,
        learnable_gate: bool = True,
        gate_offset: float = 0.0,
        init_val: float | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.dim = dim
        self.learnable_gate = learnable_gate
        self._gate_offset = float(gate_offset)
        self._init_val = float(init_val) if init_val is not None else None

        with torch.device("meta"):
            self.gate = (
                nn.Parameter(torch.empty(self.dim, dtype=dtype))
                if learnable_gate
                else nn.Buffer(torch.empty((), dtype=dtype), persistent=True)
            )
            self.gate_offset = nn.Buffer(torch.empty((), dtype=dtype), persistent=True)  # center of weight decay.
        self.init_weights()

    def init_weights(
        self,
        *,
        init_fn: Callable[[Tensor], None] | None = None,
        gate_offset: float | None = None,
    ):
        if gate_offset is not None:
            self._gate_offset = float(gate_offset)
        device = self.device if self.device.type != "meta" else torch.get_default_device()
        if self.device.type == "meta":
            self.to_empty(device=device)
        if device.type == "meta":
            return

        torch.nn.init.constant_(self.gate_offset, val=self._gate_offset)
        if init_fn is None:
            if self._init_val is not None:
                init_fn = partial(torch.nn.init.constant_, val=self._init_val)
            elif self.learnable_gate:
                init_fn = partial(torch.nn.init.normal_, mean=0.0 - self._gate_offset, std=0.02)
            else:
                init_fn = partial(torch.nn.init.constant_, val=1.0 - self._gate_offset)
        init_fn(self.gate)

    def forward(self, x: Tensor, *, gate: Tensor | None) -> Tensor:
        """
        Args:
            x: (*arr_shape, dim)
            gate: (*, dim) broadcastable to x, or None
        Returns:
            (*arr_shape, dim) with the same dtype as x.
        """
        assert x.shape[-1] == self.dim, f"{[*x.shape]} vs [..., {self.dim}]"
        with torch.autocast(x.device.type, dtype=torch.float32):  # modulation runs in fp32
            gate = (
                gate.float() + (self.gate.float() + self.gate_offset.float())
                if gate is not None
                else (self.gate.float() + self.gate_offset.float())
            )
            x = (x.float() * gate).type_as(x)
        return x
