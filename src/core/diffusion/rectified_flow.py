# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import math
from typing import Generator, Literal

import torch
from torch import Tensor, nn


def _broadcastable(x: Tensor, t: Tensor):
    try:
        assert x.shape == torch.broadcast_shapes(x.shape, t.shape), (
            f"t cannot be broadcasted to x: {[*x.shape]} vs {[*t.shape]}"
        )
    except Exception as e:
        raise ValueError(f"t cannot be broadcasted to x: {[*x.shape]} vs {[*t.shape]}") from e


# Convention: t in [0, 1] (0 = clean data, 1 = pure Gaussian noise),
#   x_t = (1 - t) * x + t * noise,   v = dx_t / dt = noise - x,   x = x_t - t * v.
# Interpolants, prediction conversions, sampling densities, and `(1 - t) / t^k` ELBO weights all run
# in fp64 regardless of input dtype: near t -> 0 and t -> 1 those weights span orders of magnitude
# where fp32 underflows or loses mantissa bits.
class RectifiedFlow(nn.Module):
    nn_pred_type: Literal["x-pred", "v-pred"]

    def __init__(self, nn_pred_type: Literal["x-pred", "v-pred"]):
        super().__init__()
        assert nn_pred_type in ["x-pred", "v-pred"], f"{nn_pred_type} must be one of ['x-pred', 'v-pred']"
        self.nn_pred_type = nn_pred_type

    def generate(
        self,
        denoiser: Generator[Tensor | None, tuple[Tensor, Tensor], None],
        solver: Generator[tuple[Tensor, Tensor], Tensor, Tensor],
    ) -> Tensor:
        """Drive `solver` (yielding `(x_t, t)`, receiving `x_pred`, returning `x_0`) against `denoiser`."""
        _ = next(denoiser)
        x_t, t = next(solver)

        while True:
            x_pred: Tensor = denoiser.send((x_t, t))
            try:
                x_t, t = solver.send(x_pred)
            except StopIteration as stop:
                x_pred = stop.value  # final x_0 at t -> 0
                break
        return x_pred

    def to_x_pred(self, nn_pred: Tensor, x_t: Tensor, t: Tensor) -> Tensor:
        """nn_pred, x_t: (*x_shape); t: (*t_shape) broadcastable to (*x_shape) -> fp64 clean prediction (*x_shape)."""
        _broadcastable(x_t, t)
        assert nn_pred.shape == x_t.shape, f"{[*nn_pred.shape]} vs {[*x_t.shape]}"

        nn_pred = nn_pred.double()
        match self.nn_pred_type:
            case "x-pred":
                x_pred = nn_pred
            case "v-pred":
                x_pred = x_t - (nn_pred * t)
            case _:
                raise ValueError(f"Invalid nn_pred_type: {self.nn_pred_type}")
        return x_pred

    def diffuse(self, x: Tensor, t: Tensor, *, noise: Tensor) -> Tensor:
        """x, noise: (*x_shape); t: (*t_shape) broadcastable to (*x_shape) in [0, 1] -> fp64 (*x_shape)."""
        _broadcastable(x, t)
        assert x.shape == noise.shape, f"{[*x.shape]} vs {[*noise.shape]}"

        x, t, noise = x.double(), t.double(), noise.double()
        return (1 - t) * x + t * noise

    def sample_t_logit_normal(
        self,
        u: Tensor,
        *,
        mu: float | Tensor = 0.0,
        std: float | Tensor = 1.0,
        eps: float = 1e-10,
    ) -> tuple[Tensor, Tensor]:
        """
        Args:
            u: (*t_shape) uniform draws in `[0, 1]`
            mu: logit-normal location (`mu = log(shift)`, `0.0` -> median `0.5`), scalar or broadcastable to `u`
            std: logit-normal scale (`> 0`), scalar or broadcastable to `u`
        Returns:
            t: (*t_shape) fp64 in `(0, 1)`
            log_prob: (*t_shape) fp64 `log p(t)`
        """
        assert isinstance(u, Tensor), f"u must be a Tensor drawn on the caller's device, got {type(u)}"
        u = u.double()
        n = math.sqrt(2) * torch.erfinv(2 * u.clamp(eps, 1 - eps) - 1)
        if isinstance(std, Tensor):
            std_t = std.to(dtype=torch.float64, device=u.device)
            if std_t.device.type == "cpu" and not torch.compiler.is_compiling():
                assert (std_t > 0).all(), "std must be positive"
            else:
                torch._assert_async((std_t > 0).all(), "std must be positive")
            log_std = std_t.log()
            std_mul = std_t
        else:
            std_f = float(std)
            assert math.isfinite(std_f) and std_f > 0, "std must be positive"
            log_std = math.log(std_f)
            std_mul = std_f
        mu_val = mu.to(dtype=torch.float64, device=u.device) if isinstance(mu, Tensor) else float(mu)

        normal_logp = -0.5 * n.square() - log_std - 0.5 * math.log(2 * math.pi)
        logit = (n * std_mul) + mu_val
        assert logit.shape == u.shape, f"logit {[*logit.shape]} vs u {[*u.shape]}"
        log_jac = torch.nn.functional.logsigmoid(logit) + torch.nn.functional.logsigmoid(-logit)
        log_prob = normal_logp - log_jac

        return logit.sigmoid(), log_prob

    def nll(
        self,
        log_mse: Tensor,
        *,
        t: Tensor,
        log_prob_t: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Single-draw Monte Carlo ELBO integrand (`v-pred`: `(1-t)/(t * p(t)) * mse`, `x-pred`: `(1-t)/(t^3 * p(t)) * mse`),
        evaluated in log-space (`t == 1` yields exact `0` via `log1p(-1) = -inf -> exp = 0`).

        Args:
            log_mse: (*err_shape) fp64 log mean squared prediction error
            t, log_prob_t: (*t_shape) fp64 sampled diffusion time and `log p(t)`, broadcastable to `(*err_shape)`
        Returns:
            nll: (*err_shape) fp64 importance-weighted integral ELBO estimate
            nll_grad: (*err_shape) fp64 pointwise `dF/ds(t)` target (without `1/p(t)`).
        """
        assert t.dtype == log_prob_t.dtype == log_mse.dtype == torch.float64, (
            f"t={t.dtype}, log_prob_t={log_prob_t.dtype}, log_mse={log_mse.dtype} must all be fp64"
        )
        assert t.shape == log_prob_t.shape, f"t.shape={[*t.shape]} vs log_prob_t.shape={[*log_prob_t.shape]}"
        _broadcastable(log_mse, t)

        k = 1.0 if self.nn_pred_type == "v-pred" else 3.0
        log_weight = torch.log1p(-t) - k * torch.log(t)  # log((1 - t) / t^k), (*t_shape) fp64
        # Integral ELBO estimate requires 1/p(t) importance weighting; pointwise conditional regression
        # target dF/ds(t) omits 1/p(t) so E[nll_grad | t] stays unbiased.
        nll = torch.exp(log_weight - log_prob_t + log_mse)
        nll_grad = t.reciprocal() - torch.exp(log_weight + log_mse)
        return nll, nll_grad

    def truncated_nll(
        self,
        nll: Tensor,
        *,
        t: Tensor,
        t_thr: Tensor,
    ) -> Tensor:
        """Truncated ELBO estimate above threshold `t_thr` (sampled independently of `t`), plus Gaussian
        base entropy `0.5 * log(2 * pi * e * t_thr^2)` per dimension.

        Args:
            nll: (*err_shape) fp64 from `nll()`
            t: (*t_shape) fp64 broadcastable to `(*err_shape)`
            t_thr: (*thr_shape) fp64 truncation cutoff(s), broadcastable with `(*err_shape)`
        Returns:
            fp64 Tensor of shape `broadcast(*err_shape, *thr_shape)`.
        """
        assert nll.dtype == t.dtype == t_thr.dtype == torch.float64, (
            f"nll={nll.dtype}, t={t.dtype}, t_thr={t_thr.dtype} must all be fp64"
        )
        t = torch.broadcast_to(t, nll.shape)
        base_entropy = math.log(2 * math.pi * math.e) / 2 + torch.log(t_thr)  # 0.5 * log(2*pi*e*t_thr^2)
        return torch.where(t >= t_thr, nll, torch.zeros_like(nll)) + base_entropy
