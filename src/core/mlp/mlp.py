# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

from typing import Callable, Literal

import torch
from torch import Tensor, nn


class MLP2(nn.Module):
    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def __init__(
        self,
        dim: int,
        *,
        mid_dim: int | None = None,
        bias_1: bool = True,
        bias_2: bool = False,
        act: Literal["GELU", "GELU_approx", "SiLU"] | nn.Module = "GELU",
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.dim = dim
        self.mid_dim = mid_dim if mid_dim is not None else 4 * dim

        if isinstance(act, str):
            match act:
                case "GELU":
                    self.act = nn.GELU()
                case "GELU_approx":
                    self.act = nn.GELU(approximate="tanh")
                case "SiLU":
                    self.act = nn.SiLU()
                case _:
                    raise ValueError(f"Unsupported activation: {act}")
        elif isinstance(act, nn.Module):
            self.act = act
        else:
            raise ValueError(f"Unsupported activation: {act}")

        with torch.device("meta"):
            self.fc1 = nn.Linear(self.dim, self.mid_dim, bias=bias_1, dtype=dtype)
            self.fc2 = nn.Linear(self.mid_dim, self.dim, bias=bias_2, dtype=dtype)
        self.init_weights()

    def init_weights(self):
        device = self.device if self.device.type != "meta" else torch.get_default_device()
        if self.device.type == "meta":
            self.to_empty(device=device)
        if device.type == "meta":
            return

        nn.init.xavier_uniform_(self.fc1.weight)
        if self.fc1.bias is not None:
            nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight)
        if self.fc2.bias is not None:
            nn.init.zeros_(self.fc2.bias)

    def forward(self, x: Tensor) -> Tensor:
        """x: (*arr_shape, dim) -> (*arr_shape, dim) bf16."""
        with torch.autocast(x.device.type, dtype=torch.bfloat16):
            x = self.fc1(x)  # (*arr_shape, mid_dim) bf16
            x = self.act(x)
            x = self.fc2(x)  # (*arr_shape, dim) bf16
        return x
