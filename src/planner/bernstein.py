# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import math

import torch
from torch import Tensor, nn

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _validate_tensor(tensor: Tensor, *, name: str) -> None:
    if not isinstance(tensor, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(f"{name} must have a real floating dtype, got {tensor.dtype}")


def _validate_values(condition: Tensor, message: str) -> None:
    """Keep eager CPU errors typed while avoiding device-to-host syncs on accelerators and in compiled graphs."""

    if torch.compiler.is_compiling() or condition.device.type != "cpu":
        torch._assert_async(condition, message)
    elif not bool(condition):
        raise ValueError(message)


def _working_dtype(left: torch.dtype, right: torch.dtype) -> torch.dtype:
    promoted = torch.promote_types(left, right)
    return torch.float64 if promoted == torch.float64 else torch.float32


def _broadcast_inputs(coefficients: Tensor, position: Tensor) -> tuple[Tensor, Tensor]:
    try:
        leading_shape = torch.broadcast_shapes(coefficients.shape[:-1], position.shape)
    except RuntimeError as error:
        raise ValueError(
            f"coefficient leading shape {[*coefficients.shape[:-1]]} and position shape "
            f"{[*position.shape]} are not broadcastable"
        ) from error

    dtype = _working_dtype(coefficients.dtype, position.dtype)
    coefficients = coefficients.to(dtype=dtype).expand(*leading_shape, coefficients.shape[-1])
    position = position.to(dtype=dtype).expand(leading_shape)
    return coefficients, position


def _de_casteljau(coefficients: Tensor, position: Tensor) -> Tensor:
    """Evaluate already-validated, already-broadcast Bernstein control points."""

    work = coefficients
    position = position.unsqueeze(-1)
    for width in range(coefficients.shape[-1] - 1, 0, -1):
        work = torch.lerp(work[..., :width], work[..., 1 : width + 1], position)
    return work[..., 0]


class BernsteinPolynomial(nn.Module):
    """Fixed-degree (`num_basis - 1`) Bernstein polynomial evaluated via de Casteljau interpolation and
    integrated analytically via exact antiderivative control points (no numerical quadrature).

    Coefficients occupy the trailing axis `(*coeff_lead, num_basis)` and broadcast jointly with position
    axes `(*pos_shape)` (e.g., `[B, T, 1, K]` with `[1, T, Q]` -> `[B, T, Q]`). Half/bf16 inputs promote
    to fp32; any fp64 input promotes computation and output to fp64.
    """

    def __init__(self, num_basis: int):
        super().__init__()
        if not isinstance(num_basis, int) or isinstance(num_basis, bool):
            raise TypeError(f"num_basis must be an integer, got {type(num_basis).__name__}")
        if num_basis < 1:
            raise ValueError(f"num_basis must be positive, got {num_basis}")
        self.num_basis = num_basis

    @property
    def degree(self) -> int:
        return self.num_basis - 1

    def _prepare(self, coefficients: Tensor, position: Tensor, *, position_name: str) -> tuple[Tensor, Tensor]:
        _validate_tensor(coefficients, name="coefficients")
        _validate_tensor(position, name=position_name)
        if coefficients.ndim < 1:
            raise ValueError("coefficients must have a final basis axis")
        if coefficients.shape[-1] != self.num_basis:
            raise ValueError(
                f"coefficients final axis must have num_basis={self.num_basis}, got {[*coefficients.shape]}"
            )
        if coefficients.device != position.device:
            raise ValueError(
                f"coefficients and {position_name} must share a device, got {coefficients.device} and {position.device}"
            )

        coefficients, position = _broadcast_inputs(coefficients, position)
        _validate_values(torch.isfinite(coefficients).all(), "coefficients must contain only finite values")
        _validate_values(torch.isfinite(position).all(), f"{position_name} must contain only finite values")
        _validate_values(
            ((position >= 0) & (position <= 1)).all(),
            f"{position_name} must lie in the closed interval [0, 1]",
        )
        return coefficients, position

    def forward(self, coefficients: Tensor, position: Tensor) -> Tensor:
        """coefficients: (*coeff_lead, num_basis), position: (*pos_shape) in [0, 1] -> broadcast(*coeff_lead, *pos_shape)."""
        coefficients, position = self._prepare(coefficients, position, position_name="position")
        return _de_casteljau(coefficients, position)

    def derivative(self, coefficients: Tensor, position: Tensor) -> Tensor:
        """coefficients: (*coeff_lead, num_basis), position: (*pos_shape) in [0, 1] -> broadcast(*coeff_lead, *pos_shape)."""
        coefficients, position = self._prepare(coefficients, position, position_name="position")
        if self.degree == 0:
            return _de_casteljau(coefficients * 0, position) + position * 0
        derivative_coefficients = self.degree * (coefficients[..., 1:] - coefficients[..., :-1])
        return _de_casteljau(derivative_coefficients, position)

    def integral(self, coefficients: Tensor, lower: Tensor, upper: Tensor) -> Tensor:
        """coefficients: (*coeff_lead, num_basis), lower/upper: (*lower_shape)/(*upper_shape) in [0, 1]
        with `lower <= upper` -> `broadcast(*coeff_lead, *lower_shape, *upper_shape)`."""

        coefficients, lower = self._prepare(coefficients, lower, position_name="lower")
        _validate_tensor(upper, name="upper")
        if coefficients.device != upper.device:
            raise ValueError(
                f"coefficients and upper must share a device, got {coefficients.device} and {upper.device}"
            )
        try:
            output_shape = torch.broadcast_shapes(coefficients.shape[:-1], upper.shape)
        except RuntimeError as error:
            raise ValueError(
                f"coefficient/lower shape {[*coefficients.shape[:-1]]} and upper shape "
                f"{[*upper.shape]} are not broadcastable"
            ) from error

        dtype = _working_dtype(coefficients.dtype, upper.dtype)
        coefficients = coefficients.to(dtype=dtype).expand(*output_shape, self.num_basis)
        lower = lower.to(dtype=dtype).expand(output_shape)
        upper = upper.to(dtype=dtype).expand(output_shape)
        _validate_values(torch.isfinite(upper).all(), "upper must contain only finite values")
        _validate_values(((upper >= 0) & (upper <= 1)).all(), "upper must lie in the closed interval [0, 1]")
        _validate_values((lower <= upper).all(), "lower must be less than or equal to upper")

        zero = torch.zeros_like(coefficients[..., :1])
        antiderivative = torch.cat(
            (zero, coefficients.cumsum(dim=-1) / self.num_basis),
            dim=-1,
        )
        return _de_casteljau(antiderivative, upper) - _de_casteljau(antiderivative, lower)


class LogTimeBernsteinCurve(nn.Module):
    """Bernstein evaluation and analytic integration on `log(t) in [log(support_t_min), 0]`.

    The normalized position of diffusion time `t` is `(log t - log t_min) / -log t_min`, so
    `t = t_min` maps to 0 and `t = 1` to 1. An integral over position is converted to an integral
    over `log t` by the constant Jacobian `log_time_span = -log t_min`. All arithmetic runs in fp64.
    """

    def __init__(self, *, num_basis: int, support_t_min: float):
        super().__init__()
        if not isinstance(num_basis, int) or isinstance(num_basis, bool) or num_basis < 1:
            raise ValueError(f"num_basis must be a positive integer, got {num_basis!r}")
        if (
            isinstance(support_t_min, bool)
            or not isinstance(support_t_min, (int, float))
            or not math.isfinite(float(support_t_min))
            or not 0.0 < float(support_t_min) < 1.0
        ):
            raise ValueError(f"support_t_min must lie strictly between zero and one, got {support_t_min!r}")
        self.num_basis = num_basis
        self.support_t_min = float(support_t_min)
        self._z_min = math.log(self.support_t_min)
        self.polynomial = BernsteinPolynomial(num_basis)

    def _position(self, t: Tensor | float, *, reference: Tensor) -> Tensor:
        value = torch.as_tensor(t, device=reference.device, dtype=reference.dtype)
        torch._assert_async(torch.isfinite(value).all(), "diffusion time must be finite")
        torch._assert_async(
            ((value >= self.support_t_min) & (value <= 1.0)).all(),
            f"diffusion time must lie in [{self.support_t_min}, 1]",
        )
        return (value.log() - self._z_min) / -self._z_min

    def forward(self, coefficients: Tensor, t: Tensor | float) -> Tensor:
        """Pointwise curve value at diffusion time `t`, fp64."""
        coefficients = coefficients.double()
        return self.polynomial(coefficients, self._position(t, reference=coefficients))

    def integrated(self, coefficients: Tensor, cutoff_t: Tensor | float) -> Tensor:
        """Integral of the curve over `log t` from `log cutoff_t` to 0, fp64."""
        coefficients = coefficients.double()
        lower = self._position(cutoff_t, reference=coefficients)
        upper = torch.ones_like(lower)
        return self.log_time_span * self.polynomial.integral(coefficients, lower, upper)

    @property
    def log_time_span(self) -> float:
        return -self._z_min
