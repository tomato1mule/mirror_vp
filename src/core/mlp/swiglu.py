# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import torch
import torch.utils.checkpoint as cp
from torch import Tensor, nn


class SwiGLU(nn.Module):
    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def __init__(
        self,
        dim: int,
        *,
        mid_dim: int,
        bias: bool = False,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.dim = dim
        self.mid_dim = mid_dim
        self.act = nn.SiLU()
        with torch.device("meta"):
            self.gate_proj = nn.Linear(self.dim, self.mid_dim, bias=bias, dtype=dtype)
            self.up_proj = nn.Linear(self.dim, self.mid_dim, bias=bias, dtype=dtype)
            self.down_proj = nn.Linear(self.mid_dim, self.dim, bias=bias, dtype=dtype)
        self.init_weights()

    def init_weights(self):
        device = self.device if self.device.type != "meta" else torch.get_default_device()
        if self.device.type == "meta":
            self.to_empty(device=device)
        if device.type == "meta":
            return

        for lin in (self.gate_proj, self.up_proj, self.down_proj):
            nn.init.xavier_uniform_(lin.weight)
            if lin.bias is not None:
                nn.init.zeros_(lin.bias)

    def _act_down(self, gate: Tensor, up: Tensor) -> Tensor:
        with torch.autocast(gate.device.type, dtype=torch.bfloat16):
            return self.down_proj(self.act(gate) * up)

    def forward(self, x: Tensor) -> Tensor:
        """x: (*arr_shape, dim) -> (*arr_shape, dim) bf16."""
        with torch.autocast(x.device.type, dtype=torch.bfloat16):
            gate = self.gate_proj(x)  # (*arr_shape, mid_dim) bf16
            up = self.up_proj(x)  # (*arr_shape, mid_dim) bf16
        if not torch.is_grad_enabled():
            return self._act_down(gate, up)
        # Recompute SiLU + elementwise product in backward instead of retaining extra (*arr_shape, mid_dim) activations.
        return cp.checkpoint(self._act_down, gate, up, use_reentrant=False)
