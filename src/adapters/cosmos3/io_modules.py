import math

import torch
import torch.nn as nn
from torch import Tensor

from ...core.norm import RMSNorm


class PatchProjIn(nn.Module):
    def __init__(self, patch_latent_dim: int, dim: int):
        super().__init__()
        self.proj = nn.Linear(patch_latent_dim, dim, bias=True)
        self.init_weights()

    def init_weights(self) -> None:
        if self.proj.weight.device.type == "meta":
            self.to_empty(device=torch.get_default_device())
        if self.proj.weight.device.type == "meta":
            return
        nn.init.xavier_uniform_(self.proj.weight, gain=0.1)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x_patch: Tensor) -> Tensor:
        """(*arr_shape, patch_latent_dim) -> (*arr_shape, dim) fp32."""
        with torch.autocast(x_patch.device.type, dtype=torch.float32):
            return self.proj(x_patch.float())


class TimestepEmbedder(nn.Module):
    def __init__(self, dim: int, *, frequency_dim: int, max_period: float):
        super().__init__()
        self.dim = dim
        self.frequency_dim = frequency_dim
        self.max_period = max_period
        self.linear_1 = nn.Linear(frequency_dim, dim, bias=True)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(dim, dim, bias=True)
        # Compute frequency ladder on CPU: `exp` rounds differently across CPU and GPU vendors, so
        # computing on whatever device the module sits on would cause last-bit drift between runs.
        frequencies = self._make_frequencies()
        build_device = torch.get_default_device()
        if build_device.type == "meta":
            build_device = frequencies.device
        self.register_buffer("frequencies", frequencies.to(build_device), persistent=False)  # (frequency_dim // 2,) fp32
        self.init_weights()

    def _make_frequencies(self) -> Tensor:
        half = self.frequency_dim // 2
        host = torch.device("cpu")
        return torch.exp(-math.log(self.max_period) * torch.arange(half, dtype=torch.float32, device=host) / half)

    def init_weights(self) -> None:
        device = self.linear_1.weight.device
        if device.type == "meta":
            device = torch.get_default_device()
            if device.type == "meta":
                return
            self.to_empty(device=device)
        for linear in (self.linear_1, self.linear_2):
            nn.init.normal_(linear.weight, std=1.0 / math.sqrt(linear.in_features))
            nn.init.zeros_(linear.bias)
        with torch.no_grad():
            self.frequencies.copy_(self._make_frequencies().to(device=self.frequencies.device, dtype=torch.float32))

    def _apply(self, fn, recurse: bool = True):
        # `.to(dtype=...)` must not downcast the fp32 ladder.
        saved = self.frequencies
        super()._apply(fn, recurse=recurse)
        if not saved.is_meta and self.frequencies.dtype != torch.float32:
            self.frequencies = saved.to(device=self.frequencies.device)
        return self

    def _sinusoidal_features(self, t: Tensor) -> Tensor:
        """[n] -> [n, frequency_dim], cosines then sines over a geometric frequency ladder."""
        assert self.frequencies.dtype == torch.float32, f"the ladder must stay fp32, got {self.frequencies.dtype}"
        angles = t.float()[:, None] * self.frequencies[None]
        features = torch.cat([angles.cos(), angles.sin()], dim=-1)
        if self.frequency_dim % 2:
            features = torch.cat([features, torch.zeros_like(features[:, :1])], dim=-1)
        return features

    def forward(self, t: Tensor) -> Tensor:
        """[*arr_shape, 1] -> [*arr_shape, dim], fp32."""
        assert t.shape[-1] == 1, f"expected a trailing dimension of 1, got {[*t.shape]}"
        with torch.autocast(t.device.type, dtype=torch.float32):
            arr_shape = t.shape[:-1]
            # The features take the array shape BEFORE the projections, so that the module returns the
            # projection's own output and not a view of it (a sharded module must not return a view).
            features = self._sinusoidal_features(t.reshape(-1)).reshape(*arr_shape, self.frequency_dim)
            return self.linear_2(self.act(self.linear_1(features)))


class VelocityHead(nn.Module):
    """Hidden state -> velocity prediction of one latent patch: final norm, then a projection.
    Returns fp64, the precision the diffusion arithmetic runs in."""

    def __init__(self, dim: int, patch_latent_dim: int, *, eps: float):
        super().__init__()
        self.norm = RMSNorm(dim, eps=eps)
        self.proj = nn.Linear(dim, patch_latent_dim, bias=True)
        self.init_weights()

    def init_weights(self) -> None:
        if self.proj.weight.device.type == "meta":
            self.to_empty(device=torch.get_default_device())
        if self.proj.weight.device.type == "meta":
            return
        self.norm.init_weights()
        nn.init.xavier_uniform_(self.proj.weight, gain=0.1)
        nn.init.zeros_(self.proj.bias)

    def forward(self, hidden: Tensor) -> Tensor:
        """[*arr_shape, dim] -> [*arr_shape, patch_latent_dim], fp64."""
        with torch.autocast(hidden.device.type, dtype=torch.float32):
            return self.proj(self.norm(hidden).float()).double()
