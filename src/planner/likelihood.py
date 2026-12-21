# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import math
from dataclasses import dataclass
from typing_extensions import Self

import torch
import torch.nn as nn
from torch import Tensor
from torch.distributed.device_mesh import DeviceMesh

from ..core.norm import RMSNorm
from ..core.runtime import compile_fp32_islands, shard_fp32_islands
from .bernstein import LogTimeBernsteinCurve

NUM_BASIS = 64
ACTIVE_COEFFICIENTS = NUM_BASIS - 1  # final Bernstein control point is pinned to 0 so c(t=1) = 0 identically
SUPPORT_T_MIN = 0.05
ALLOCATION_WEIGHT = 0.1
SQUAREPLUS_SCALE = 0.01


def scaled_squareplus(raw: Tensor) -> Tensor:
    # `s * exp(asinh(raw / (2s)))` avoids negative-branch cancellation and piecewise `torch.where` NaN gradients.
    if not isinstance(raw, Tensor) or not raw.is_floating_point():
        raise TypeError("raw must be a floating torch.Tensor")
    with torch.autocast(raw.device.type, dtype=torch.float32):
        raw_fp32 = raw.float()
        scale = raw_fp32.new_tensor(SQUAREPLUS_SCALE)
        return scale * torch.exp(torch.asinh(raw_fp32 / (2.0 * scale)))


def _scale_gradient(value: Tensor, scale: Tensor) -> Tensor:
    """Identity forward whose gradient into `value` is multiplied by `scale`."""

    detached = value.detach()
    return detached + scale * (value - detached)


def _validate_trunk_gradient_scale(scale: float) -> float:
    if (
        isinstance(scale, bool)
        or not isinstance(scale, (int, float))
        or not math.isfinite(float(scale))
        or not 0.0 <= float(scale) <= 1.0
    ):
        raise ValueError(f"trunk_gradient_scale must be a finite number in [0, 1], got {scale!r}")
    return float(scale)


@dataclass(frozen=True)
class LikelihoodSchedule:
    """When the likelihood head joins training, as a pure function of the global optimizer step.

    `active(step)` is 0 while `start_step is None` or `step <= start_step`, then 1.0: it gates the
    head's own learning rate so the zero-initialized head fits `clean_hidden` immediately once
    enabled. `scale(step)` is 0 through `start_step`, then rises linearly to 1 over `warmup_steps`
    (a warm-up of 0 steps is a warm-up of one: 1 from `start_step + 1` on): it ramps the head's
    gradient into the trunk. Being a function of the step alone, it needs no state of its own and
    resumes exactly.
    """

    start_step: int | None = None
    warmup_steps: int = 1_000

    def __post_init__(self):
        if self.start_step is not None and (
            not isinstance(self.start_step, int) or isinstance(self.start_step, bool) or self.start_step < 0
        ):
            raise ValueError(f"start_step must be None or a nonnegative integer, got {self.start_step!r}")
        if not isinstance(self.warmup_steps, int) or isinstance(self.warmup_steps, bool) or self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be a nonnegative integer, got {self.warmup_steps!r}")

    def active(self, step: int) -> float:
        """1.0 once the head is training (`step > start_step`), else 0.0."""
        if not isinstance(step, int) or isinstance(step, bool) or step < 0:
            raise ValueError(f"step must be a nonnegative integer, got {step!r}")
        if self.start_step is None or step <= self.start_step:
            return 0.0
        return 1.0

    def scale(self, step: int) -> float:
        if not isinstance(step, int) or isinstance(step, bool) or step < 0:
            raise ValueError(f"step must be a nonnegative integer, got {step!r}")
        if self.start_step is None:  # never: the one structural case
            return 0.0
        return min(1.0, max(0.0, (step - self.start_step) / max(self.warmup_steps, 1)))


@dataclass(frozen=True)
class LikelihoodLoss:
    """The head's objective and the scalar diagnostics it owns."""

    total: Tensor
    diagnostics: dict[str, Tensor]


class LikelihoodHead(nn.Module):
    """One positive log-time likelihood curve per clean latent-patch token.

    Projection weights and biases start at zero. Consequently every active coefficient starts at
    `SQUAREPLUS_SCALE` while the curve remains independent of the clean hidden state, and the zero
    projection also blocks the head's first backward pass from entering the trunk (and the head's
    own norm gain). A hot-added head is therefore a small constant readout that injects nothing into
    a mature trunk until its projection has moved.
    """

    def __init__(self, dim: int):
        super().__init__()
        if not isinstance(dim, int) or isinstance(dim, bool) or dim < 1:
            raise ValueError(f"dim must be a positive integer, got {dim!r}")
        self.dim = dim
        self.num_basis = NUM_BASIS
        self.allocation_weight = ALLOCATION_WEIGHT
        self.norm = RMSNorm(dim, eps=1e-6, dtype=torch.float32)
        self.projection = nn.Linear(dim, ACTIVE_COEFFICIENTS, bias=True, dtype=torch.float32)
        self.curve = LogTimeBernsteinCurve(num_basis=NUM_BASIS, support_t_min=SUPPORT_T_MIN)
        self.init_weights()

    def init_weights(self) -> None:
        if self.projection.weight.device.type == "meta":
            self.to_empty(device=torch.get_default_device())
        if self.projection.weight.device.type == "meta":
            return
        self.norm.init_weights()
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    @property
    def support_t_min(self) -> float:
        return self.curve.support_t_min

    def forward(self, clean_hidden: Tensor, *, trunk_gradient_scale: float = 1.0) -> Tensor:
        """[*arr_shape, dim] -> [*arr_shape, NUM_BASIS] fp32 curve coefficients.

        `trunk_gradient_scale` is the gate on the gradient that flows back into `clean_hidden`; the
        forward value never depends on it. The gate multiplies at every value, 0 included: there is
        no separate path for a head that is off.
        """
        if clean_hidden.ndim < 2 or clean_hidden.shape[-1] != self.dim or clean_hidden.numel() == 0:
            raise ValueError(f"clean_hidden must be non-empty and end in dim={self.dim}, got {[*clean_hidden.shape]}")
        trunk_gradient_scale = _validate_trunk_gradient_scale(trunk_gradient_scale)
        scale = torch.as_tensor(trunk_gradient_scale, device=clean_hidden.device, dtype=torch.float32)
        head_input = _scale_gradient(clean_hidden, scale)
        # The head readout is an explicit fp32 island. The curve immediately promotes these
        # coefficients to fp64, so ambient mixed precision cannot reduce either calculation.
        with torch.autocast(head_input.device.type, dtype=torch.float32):
            head_input_fp32 = head_input.float()
            raw = self.projection(self.norm(head_input_fp32).float())
        active = scaled_squareplus(raw)
        endpoint = torch.zeros_like(active[..., :1])
        return torch.cat((active, endpoint), dim=-1)

    def integrand(self, clean_hidden: Tensor, t: Tensor | float) -> Tensor:
        """Pointwise log-time integrand of each clean token's curve at `t`, fp64."""
        coefficients = self(clean_hidden)
        return self.curve(coefficients, t)

    def integrated(self, clean_hidden: Tensor, cutoff_t: Tensor | float) -> Tensor:
        """Integrate each clean token's curve over log time from `cutoff_t` to one, fp64."""
        coefficients = self(clean_hidden)
        return self.curve.integrated(coefficients, cutoff_t)

    def training_loss(
        self,
        clean_hidden: Tensor,
        *,
        target_to_clean: Tensor,
        error_per_token: Tensor,
        t_per_window: Tensor,
        token_to_window: Tensor,
        window_tokens_per_lf: Tensor,
        eligible_lf_count: int,
        eligible_windows: Tensor,
        diagnostic_cutoffs: tuple[float, ...],
        trunk_gradient_scale: float,
    ) -> LikelihoodLoss:
        """The objective of one already-sampled diffusion step.

        Args:
            clean_hidden: [n_clean, dim] — hidden states of the clean token rows.
            target_to_clean: [n_target] int64 — the clean row each target token reads, `n_clean`
                (the dummy row) where the target has no clean copy or is padding.
            error_per_token: [n_target] — per-dim mean squared velocity error; detached here.
            t_per_window: [n_windows] — the diffusion time of each window, in (0, 1).
            token_to_window: [n_target] int64 — window of each target token, `n_windows` on padding.
            window_tokens_per_lf: [n_windows] int64 — patch tokens per latent frame of each window.
            eligible_lf_count: the application's likelihood-eligible target latent frames; the one
                shared denominator of both loss terms.
            eligible_windows: [n_windows] bool — the caller's `distill_likelihood` flags.
            diagnostic_cutoffs: cutoffs of the integrated readout sums, each in [support_t_min, 1].
            trunk_gradient_scale: multiplier of the gradient into `clean_hidden`, in [0, 1].
        """
        trunk_gradient_scale = _validate_trunk_gradient_scale(trunk_gradient_scale)
        self._validate_training_inputs(
            clean_hidden,
            target_to_clean=target_to_clean,
            error_per_token=error_per_token,
            t_per_window=t_per_window,
            token_to_window=token_to_window,
            window_tokens_per_lf=window_tokens_per_lf,
            eligible_lf_count=eligible_lf_count,
            eligible_windows=eligible_windows,
            diagnostic_cutoffs=diagnostic_cutoffs,
        )
        n_clean = int(clean_hidden.shape[0])
        n_windows = int(t_per_window.shape[0])
        coefficients = self(clean_hidden, trunk_gradient_scale=trunk_gradient_scale)

        # Sentinels are one row beyond each real axis. Their values are inert and let every
        # operation stay budget-shaped without dynamic boolean-index tensors.
        coefficient_pad = torch.cat([coefficients, torch.zeros_like(coefficients[:1])], dim=0)
        window_t_pad = torch.cat([t_per_window.double(), t_per_window.new_ones(1).double()])
        eligible_pad = torch.cat(
            [
                eligible_windows.to(device=clean_hidden.device, dtype=torch.bool),
                torch.zeros(1, dtype=torch.bool, device=clean_hidden.device),
            ]
        )
        mapped = target_to_clean < n_clean
        real_window = token_to_window < n_windows
        token_t = window_t_pad[token_to_window]
        supported = token_t >= self.support_t_min
        token_eligible = mapped & real_window & eligible_pad[token_to_window] & supported

        # Unsupported times are evaluated at the support endpoint only to keep the vectorized
        # arithmetic finite. The exact token mask makes their contribution and gradient zero.
        safe_t = token_t.clamp(min=self.support_t_min, max=1.0)
        token_coefficients = coefficient_pad[target_to_clean]
        prediction = self.curve(token_coefficients, safe_t)
        target = (1.0 - token_t) * error_per_token.detach().double()
        valid_weight = token_eligible.to(torch.float64)
        residual = (prediction - target) * valid_weight

        bucket_count = n_windows + 1
        count = torch.zeros(bucket_count, dtype=torch.float64, device=clean_hidden.device).index_add_(
            0, token_to_window, valid_weight
        )
        residual_sum = torch.zeros_like(count).index_add_(0, token_to_window, residual)
        count_real = count[:n_windows]
        residual_sum_real = residual_sum[:n_windows]
        active = count_real > 0
        active_weight = active.to(torch.float64)
        tokens_per_lf = window_tokens_per_lf.to(device=clean_hidden.device, dtype=torch.float64)
        torch._assert_async(
            torch.eq(torch.remainder(count_real, tokens_per_lf), 0).all(),
            "every realized likelihood frame must contribute exactly tokens_per_lf patch tokens",
        )
        realized_lf_per_window = count_real / tokens_per_lf
        total_realized_lf = (realized_lf_per_window * active_weight).sum()
        torch._assert_async(
            total_realized_lf <= eligible_lf_count,
            "realized likelihood LFs cannot exceed the application's eligible LFs",
        )
        eligible_lf = residual.new_tensor(eligible_lf_count)
        normalization_lf = eligible_lf.clamp(min=1.0)

        # A token value is already a mean over the latent dimensions inside that patch token.
        # Dividing the additive window residual by its spatial patch count expresses it in units
        # of one LF's full latent dimensionality. Window totals remain additive: there is no
        # per-window length normalization. The squared window aggregates share one final
        # denominator: the application's total likelihood-eligible LF count. This is one outer
        # scale shared by all eligible windows, independent of how they are partitioned. It excludes
        # ineligible windows but does not renormalize around unsupported or unavailable samples,
        # which would make the objective scale depend on the sampled diffusion time.
        window_residual_per_lf_dim = residual_sum_real / tokens_per_lf
        window_per = window_residual_per_lf_dim.square()
        pointwise_window_loss = (window_per * active_weight).sum() / normalization_lf

        residual_mean = residual_sum_real / count_real.clamp(min=1.0)
        residual_mean_pad = torch.cat([residual_mean, residual_mean.new_zeros(1)])
        centered = (residual - residual_mean_pad[token_to_window]) * valid_weight
        centered_sq_sum = torch.zeros_like(count).index_add_(0, token_to_window, centered.square())[:n_windows]
        allocation_per_lf_dim = centered_sq_sum / tokens_per_lf
        pointwise_allocation_loss = (allocation_per_lf_dim * active_weight).sum() / normalization_lf
        log_time_span = residual.new_tensor(self.curve.log_time_span)
        window_loss = log_time_span * pointwise_window_loss
        allocation_loss = log_time_span * pointwise_allocation_loss
        total = window_loss + self.allocation_weight * allocation_loss

        valid_count = valid_weight.sum().clamp(min=1.0)
        detached_coefficients = coefficients.detach().double()
        used_clean_count = torch.zeros(
            n_clean + 1,
            dtype=torch.float64,
            device=clean_hidden.device,
        ).index_add_(0, target_to_clean, valid_weight)
        used_clean_weight = (used_clean_count[:n_clean] > 0).to(torch.float64)
        used_clean_total = used_clean_weight.sum().clamp(min=1.0)
        full_integral = self.curve.log_time_span * detached_coefficients.mean(dim=-1)
        requested_windows = eligible_windows.to(torch.float64).sum()
        below_support_windows = (eligible_windows & (t_per_window < self.support_t_min)).to(torch.float64).sum()
        coefficient_rms = detached_coefficients.square().mean().sqrt()
        coefficient_max = detached_coefficients.abs().amax()
        diagnostics = {
            "loss_window": window_loss,
            "loss_allocation": allocation_loss,
            "trunk_gradient_scale": torch.tensor(trunk_gradient_scale, dtype=torch.float32, device=clean_hidden.device),
            "window_realized_frac": active_weight.sum() / requested_windows.clamp(min=1.0),
            "lf_realized_frac": total_realized_lf / normalization_lf,
            "below_support_frac": below_support_windows / requested_windows.clamp(min=1.0),
            "prediction_rms": (prediction.square().mul(valid_weight).sum() / valid_count).sqrt(),
            "target_rms": (target.square().mul(valid_weight).sum() / valid_count).sqrt(),
            "residual_rms": (residual.square().sum() / valid_count).sqrt(),
            "negative_prediction_frac": ((prediction < 0).to(torch.float64) * valid_weight).sum() / valid_count,
            "negative_integrated_frac": (
                (full_integral < 0).to(torch.float64).mul(used_clean_weight).sum() / used_clean_total
            ),
            "coefficient_rms": coefficient_rms,
            "coefficient_max": coefficient_max,
        }
        diagnostics.update(
            self._integrated_readout_diagnostics(
                detached_coefficients,
                target_to_clean=target_to_clean,
                token_to_window=token_to_window,
                window_tokens_per_lf=tokens_per_lf,
                eligible_windows=eligible_windows,
                diagnostic_cutoffs=diagnostic_cutoffs,
            )
        )
        return LikelihoodLoss(total=total, diagnostics=diagnostics)

    def _integrated_readout_diagnostics(
        self,
        coefficients: Tensor,
        *,
        target_to_clean: Tensor,
        token_to_window: Tensor,
        window_tokens_per_lf: Tensor,
        eligible_windows: Tensor,
        diagnostic_cutoffs: tuple[float, ...],
    ) -> dict[str, Tensor]:
        """Return additive integral sufficient statistics on the scoreable LF subset.

        The public model readout remains the raw integral. These sums are divided only after
        accumulation and cross-rank reduction, so unequal eligible-LF counts cannot turn the
        reported value into a mean of rank means.
        """

        n_clean = int(coefficients.shape[0])
        n_windows = int(eligible_windows.shape[0])
        eligible_pad = torch.cat(
            (
                eligible_windows,
                torch.zeros(1, dtype=torch.bool, device=eligible_windows.device),
            )
        )
        mapped = target_to_clean < n_clean
        real_window = token_to_window < n_windows
        readout_token = mapped & real_window & eligible_pad[token_to_window]
        readout_weight = readout_token.to(torch.float64)
        tokens_per_lf_pad = torch.cat((window_tokens_per_lf, window_tokens_per_lf.new_ones(1)))
        token_spatial_weight = readout_weight / tokens_per_lf_pad[token_to_window]
        readout_lf_count = token_spatial_weight.sum()

        # Integration is linear in Bernstein coefficients, so accumulating weighted coefficients
        # first evaluates one curve instead of `n_clean` curves (exact to fp64 rounding).
        clean_weight = torch.zeros(n_clean + 1, dtype=torch.float64, device=coefficients.device).index_add_(
            0, target_to_clean, token_spatial_weight
        )[:n_clean]
        summed_coefficients = (coefficients * clean_weight[:, None]).sum(dim=0, keepdim=True)
        cutoffs = coefficients.new_tensor(diagnostic_cutoffs)
        integrated_sum = self.curve.integrated(summed_coefficients, cutoffs)

        diagnostics: dict[str, Tensor] = {"readout_lf_count": readout_lf_count}
        diagnostics.update(
            {
                f"readout_integral_sum@{cutoff:g}": value
                for cutoff, value in zip(diagnostic_cutoffs, integrated_sum.unbind(), strict=True)
            }
        )
        return diagnostics

    def _validate_training_inputs(
        self,
        clean_hidden: Tensor,
        *,
        target_to_clean: Tensor,
        error_per_token: Tensor,
        t_per_window: Tensor,
        token_to_window: Tensor,
        window_tokens_per_lf: Tensor,
        eligible_lf_count: int,
        eligible_windows: Tensor,
        diagnostic_cutoffs: tuple[float, ...],
    ) -> None:
        if clean_hidden.ndim != 2 or clean_hidden.shape[0] < 1 or clean_hidden.shape[-1] != self.dim:
            raise ValueError(
                f"clean_hidden must be [clean_tokens >= 1, {self.dim}], got {[*clean_hidden.shape]}"
            )
        n_target = int(error_per_token.numel())
        if error_per_token.ndim != 1:
            raise ValueError(f"error_per_token must be one-dimensional, got {[*error_per_token.shape]}")
        for name, value in (("target_to_clean", target_to_clean), ("token_to_window", token_to_window)):
            if value.shape != (n_target,) or value.dtype != torch.int64 or value.device != clean_hidden.device:
                raise ValueError(
                    f"{name} must be int64 [{n_target}] on {clean_hidden.device}, "
                    f"got {[*value.shape]} {value.dtype} {value.device}"
                )
        torch._assert_async(
            ((target_to_clean >= 0) & (target_to_clean <= clean_hidden.shape[0])).all(),
            "target_to_clean contains an invalid index",
        )
        if t_per_window.ndim != 1 or t_per_window.device != clean_hidden.device:
            raise ValueError(
                f"t_per_window must be one-dimensional on {clean_hidden.device}, "
                f"got {[*t_per_window.shape]} on {t_per_window.device}"
            )
        n_windows = int(t_per_window.shape[0])
        if n_windows < 1:
            raise ValueError("t_per_window must contain at least one window")
        torch._assert_async(
            (torch.isfinite(t_per_window) & (t_per_window > 0) & (t_per_window < 1)).all(),
            "t_per_window must contain finite values strictly between zero and one",
        )
        torch._assert_async(
            ((token_to_window >= 0) & (token_to_window <= n_windows)).all(),
            "token_to_window contains an invalid index",
        )
        if eligible_windows.shape != (n_windows,) or eligible_windows.dtype != torch.bool:
            raise ValueError(
                f"eligible_windows must be bool [{n_windows}], got {[*eligible_windows.shape]} {eligible_windows.dtype}"
            )
        if window_tokens_per_lf.shape != (n_windows,) or window_tokens_per_lf.dtype != torch.int64:
            raise ValueError(
                f"window_tokens_per_lf must be int64 [{n_windows}], "
                f"got {[*window_tokens_per_lf.shape]} {window_tokens_per_lf.dtype}"
            )
        if not isinstance(eligible_lf_count, int) or isinstance(eligible_lf_count, bool) or eligible_lf_count < 0:
            raise ValueError(f"eligible_lf_count must be a nonnegative integer, got {eligible_lf_count!r}")
        if not isinstance(diagnostic_cutoffs, tuple) or not diagnostic_cutoffs:
            raise ValueError("diagnostic_cutoffs must be a nonempty tuple")
        for cutoff in diagnostic_cutoffs:
            if (
                isinstance(cutoff, bool)
                or not isinstance(cutoff, (int, float))
                or not math.isfinite(float(cutoff))
                or not self.support_t_min <= float(cutoff) <= 1.0
            ):
                raise ValueError(f"diagnostic cutoff must lie in [{self.support_t_min}, 1], got {cutoff!r}")
        for name, value in (
            ("error_per_token", error_per_token),
            ("eligible_windows", eligible_windows),
            ("window_tokens_per_lf", window_tokens_per_lf),
        ):
            if value.device != clean_hidden.device:
                raise ValueError(f"{name} is on {value.device}, clean_hidden on {clean_hidden.device}")
        torch._assert_async((window_tokens_per_lf >= 1).all(), "window_tokens_per_lf must be positive")

    # ===========================================================================================
    # Runtime: the head is one fp32 island.
    # ===========================================================================================
    def compile_modules(self, **compile_kwargs) -> Self:
        compile_fp32_islands(self.norm, self.projection, self.curve, **compile_kwargs)
        return self

    def shard(self, mesh: DeviceMesh, *, reshard_after_forward: bool = True) -> Self:
        shard_fp32_islands(self, mesh=mesh, reshard_after_forward=reshard_after_forward)
        return self
