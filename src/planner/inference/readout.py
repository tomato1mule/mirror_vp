# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from ..bernstein import LogTimeBernsteinCurve


@dataclass(frozen=True)
class LikelihoodReadout:
    first_lf: int  # the latent frame of row 0, on the session's clock
    coefficient_sum: Tensor  # [n_lf, num_basis] fp64: per latent frame, the curve coefficients summed over its tokens
    tokens_per_lf: int
    patch_dim: int  # latent dimensions per token
    curve: LogTimeBernsteinCurve

    @property
    def n_lf(self) -> int:
        return int(self.coefficient_sum.shape[0])

    @property
    def support_t_min(self) -> float:
        return self.curve.support_t_min

    def _validated_cutoff(self, cutoff_t: float | int | Tensor) -> Tensor:
        device = self.coefficient_sum.device
        if isinstance(cutoff_t, bool):
            raise TypeError(f"cutoff_t must be a float, int, or floating Tensor, got {type(cutoff_t).__name__}")
        if isinstance(cutoff_t, Tensor):
            if not cutoff_t.is_floating_point():
                raise TypeError(f"cutoff_t Tensor must be floating point, got {cutoff_t.dtype}")
            if cutoff_t.device != device:
                raise ValueError(f"cutoff_t is on {cutoff_t.device}, readout is on {device}")
            t = cutoff_t.double()
            if not torch.isfinite(t).all() or not ((t >= self.curve.support_t_min) & (t <= 1.0)).all():
                raise ValueError(f"cutoff_t must be finite and lie in [{self.curve.support_t_min}, 1]")
            return t
        if not isinstance(cutoff_t, (int, float)):
            raise TypeError(f"cutoff_t must be a float, int, or floating Tensor, got {type(cutoff_t).__name__}")
        value = float(cutoff_t)
        if not math.isfinite(value) or not self.curve.support_t_min <= value <= 1.0:
            raise ValueError(f"cutoff_t={cutoff_t} must lie in [{self.curve.support_t_min}, 1]")
        return torch.tensor(value, dtype=torch.float64, device=device)

    def nll_per_lf(self, cutoff_t: float | int | Tensor, *, include_base_entropy: bool = False) -> Tensor:
        """[*cutoff_shape, n_lf] fp64 nats: each latent frame's negative log-likelihood above
        diffusion time `cutoff_t` (in `[curve.support_t_min, 1]`), summed over its tokens and latent
        dimensions.

        `include_base_entropy` adds the entropy of the Gaussian at the cutoff,
        `0.5 * log(2 pi e) + log(cutoff_t)` per dimension, which turns the truncated integral into
        the estimate of the frame's NLL at that noise level."""
        t = self._validated_cutoff(cutoff_t)
        if self.n_lf == 0:
            return torch.empty((*t.shape, 0), dtype=torch.float64, device=self.coefficient_sum.device)
        t_expanded = t.unsqueeze(-1)
        coeffs = self.coefficient_sum.reshape(*([1] * t.ndim), self.n_lf, -1)
        per_dim = self.curve.integrated(coeffs, t_expanded)  # [*cutoff_shape, n_lf] fp64, summed over tokens
        if include_base_entropy:
            per_dim = per_dim + self.tokens_per_lf * (0.5 * math.log(2.0 * math.pi * math.e) + t_expanded.log())
        return per_dim * self.patch_dim

    def nll(self, cutoff_t: float | int | Tensor, *, include_base_entropy: bool = False) -> Tensor:
        """[*cutoff_shape] fp64 nats (0-dim for a scalar cutoff): the whole observation."""
        return self.nll_per_lf(cutoff_t, include_base_entropy=include_base_entropy).sum(dim=-1)

    def __call__(self, cutoff_t: float | int | Tensor, *, include_base_entropy: bool = False) -> Tensor:
        """Evaluate whole-observation NLL at `cutoff_t` (scalar or broadcast Tensor)."""
        return self.nll(cutoff_t, include_base_entropy=include_base_entropy)

    def __post_init__(self):
        assert self.coefficient_sum.ndim == 2 and self.coefficient_sum.dtype == torch.float64, (
            f"coefficient_sum must be [n_lf, num_basis] fp64, got {[*self.coefficient_sum.shape]} "
            f"{self.coefficient_sum.dtype}"
        )
        assert self.coefficient_sum.shape[1] == self.curve.num_basis, (
            f"{self.coefficient_sum.shape[1]} coefficients for a curve of {self.curve.num_basis}"
        )
        assert not self.coefficient_sum.requires_grad, "a readout is detached from the forward that made it"
