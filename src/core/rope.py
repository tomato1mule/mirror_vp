# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

from dataclasses import dataclass
from enum import StrEnum
from typing import Final

import torch
import torch.nn as nn
from torch import Tensor


# Angles, cosines, and sines are always computed and stored in fp32 regardless of stream dtype:
# slow rotary frequencies lose mantissa precision in bf16 and accumulate phase drift across layers
# and denoising steps. `RoPE` precomputes one `RoPEApply` per forward so blocks do not repeat trig.
class PairLayout(StrEnum):
    ADJACENT = "adjacent"  # pair j = channels (2j, 2j + 1)
    HALF_SPLIT = "half_split"  # pair j = channels (j, j + head_dim // 2)


@dataclass(frozen=True)
class RoPEApply:
    cos: Tensor  # (*cos_shape, n_pairs) fp32
    sin: Tensor  # (*cos_shape, n_pairs) fp32
    layout: PairLayout

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: (*arr_shape, num_heads, head_dim) with `cos.shape[:-1]` broadcastable to `(*arr_shape)`
        Returns:
            (*arr_shape, num_heads, head_dim) in `x.dtype` (rotated in fp32).
        """
        return self._rotate(x, self.sin)

    def inverse(self, x: Tensor) -> Tensor:
        """Rotate each pair by `-angle`; same shapes, broadcasting, and dtype contract as `forward`."""
        return self._rotate(x, -self.sin)

    def _rotate(self, x: Tensor, sin: Tensor) -> Tensor:
        with torch.autocast(x.device.type, dtype=torch.float32):
            cos = self.cos.unsqueeze(-2)  # (*cos_shape, 1, n_pairs) fp32
            sin = sin.unsqueeze(-2)  # (*cos_shape, 1, n_pairs) fp32
            x_fp32 = x.float()
            # `layout` is fixed per stack, resolving at trace time without a graph break.
            if self.layout is PairLayout.ADJACENT:
                first, second = x_fp32.unflatten(-1, (-1, 2)).unbind(dim=-1)  # each: (*arr_shape, num_heads, n_pairs)
                rotated = torch.stack([first * cos - second * sin, first * sin + second * cos], dim=-1)
                return rotated.flatten(start_dim=-2).type_as(x)
            first, second = x_fp32.chunk(2, dim=-1)  # each: (*arr_shape, num_heads, n_pairs)
            rotated = torch.cat([first * cos - second * sin, second * cos + first * sin], dim=-1)
            return rotated.type_as(x)

    def __post_init__(self):
        assert self.cos.shape == self.sin.shape, f"{[*self.cos.shape]} vs {[*self.sin.shape]}"
        assert self.cos.dtype == self.sin.dtype == torch.float32, f"{self.cos.dtype} vs {self.sin.dtype}"
        assert isinstance(self.layout, PairLayout), f"layout must be a PairLayout, got {type(self.layout)}"


class RoPE(nn.Module):
    n_axes: Final[int]
    n_pairs: Final[int]
    layout: Final[PairLayout]

    def __init__(
        self,
        *,
        omega: Tensor,
        axis_of_pair: Tensor,
        n_axes: int,
        layout: PairLayout = PairLayout.ADJACENT,
    ):
        """
        Args:
            omega: (n_pairs,) floating angular frequency per channel pair
            axis_of_pair: (n_pairs,) integer in `[0, n_axes)` selecting each pair's coordinate axis
            n_axes: trailing coordinate count expected on `pos`
        """
        super().__init__()
        assert omega.ndim == 1 and omega.is_floating_point(), f"omega must be a floating [n_pairs], got {omega.shape}"
        assert axis_of_pair.shape == omega.shape, f"{[*axis_of_pair.shape]} vs {[*omega.shape]}"
        assert not axis_of_pair.is_floating_point(), f"axis_of_pair must be integer, got {axis_of_pair.dtype}"
        assert 0 <= int(axis_of_pair.min()) and int(axis_of_pair.max()) < n_axes, (
            f"axis_of_pair must lie in [0, {n_axes}), got [{int(axis_of_pair.min())}, {int(axis_of_pair.max())}]"
        )
        self.n_axes = n_axes
        self.n_pairs = omega.shape[0]
        self.layout = PairLayout(layout)
        # Keep host fp32 copies so `meta -> to_empty(device) -> init_weights()` restores exact CPU-computed
        # ladders without storing rotary tables in `state_dict()`.
        self._omega_cpu = omega.detach().to(device="cpu", dtype=torch.float32).clone()
        self._axis_of_pair_cpu = axis_of_pair.detach().to(device="cpu", dtype=torch.long).clone()
        build_device = torch.get_default_device()
        if build_device.type == "meta":
            build_device = self._omega_cpu.device
        self.register_buffer("omega", self._omega_cpu.to(device=build_device), persistent=False)
        self.register_buffer("axis_of_pair", self._axis_of_pair_cpu.to(device=build_device), persistent=False)

    def init_weights(self, *, device: torch.device | None = None) -> None:
        if device is None:
            device = self.omega.device if self.omega.device.type != "meta" else torch.get_default_device()
        device = torch.device(device)
        if device.type == "meta":
            return
        if self.omega.device != device:
            self.to_empty(device=device)
        with torch.no_grad():
            self.omega.copy_(self._omega_cpu.to(device=device, dtype=torch.float32))
            self.axis_of_pair.copy_(self._axis_of_pair_cpu.to(device=device, dtype=torch.long))

    @classmethod
    def chunked(
        cls,
        *,
        axis_dims: tuple[int, ...],
        base: float = 10_000.0,
        layout: PairLayout = PairLayout.ADJACENT,
    ) -> "RoPE":
        """Assign contiguous channel runs `axis_dims` (all even, summing to `head_dim`) to each axis
        with frequency ladder `base ** (-i / (d // 2))` for `i in [0, d // 2)`."""
        assert all(dim > 0 and dim % 2 == 0 for dim in axis_dims), f"axis_dims must be positive and even: {axis_dims}"
        # Compute frequency ladders on CPU even under `with torch.device(...)` so CPU/GPU/meta builds match bit-for-bit.
        host = torch.device("cpu")
        omega = torch.cat(
            [base ** (-torch.arange(dim // 2, dtype=torch.float32, device=host) / (dim // 2)) for dim in axis_dims]
        )
        axis_of_pair = torch.cat(
            [torch.full((dim // 2,), axis, dtype=torch.long, device=host) for axis, dim in enumerate(axis_dims)]
        )
        return cls(omega=omega, axis_of_pair=axis_of_pair, n_axes=len(axis_dims), layout=layout)

    def forward(self, pos: Tensor) -> RoPEApply:
        """pos: (*pos_shape, n_axes) int or float -> `RoPEApply` with fp32 `cos`/`sin` of (*pos_shape, n_pairs)."""
        assert pos.shape[-1] == self.n_axes, f"{[*pos.shape]} vs [..., {self.n_axes}]"
        assert pos.device == self.omega.device, f"pos on {pos.device} but the RoPE factory on {self.omega.device}"
        assert self.omega.dtype == torch.float32, f"omega must stay fp32, got {self.omega.dtype}"
        with torch.autocast(pos.device.type, dtype=torch.float32):
            angle = pos.to(torch.float32).index_select(-1, self.axis_of_pair) * self.omega  # (*pos_shape, n_pairs) fp32
            return RoPEApply(cos=angle.cos(), sin=angle.sin(), layout=self.layout)

    def _apply(self, fn, recurse: bool = True):
        # Prevent `.to(bfloat16)` on the parent stack from downcasting fp32 rotary frequencies.
        saved = self.omega
        super()._apply(fn, recurse=recurse)
        if not saved.is_meta and self.omega.dtype != torch.float32:
            self.omega = saved.to(device=self.omega.device)
        return self
