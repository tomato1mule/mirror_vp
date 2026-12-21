# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

from collections.abc import Generator
from typing import Literal

import torch
from torch import Tensor


class UniPCFlowSolver:
    """Data-prediction (`x0`) UniPC solver (orders 1-3) for flow matching (`alpha_t = 1 - t, sigma_t = t`).

    `t_schedule` is either 1-D `(num_steps + 1,)` (auto-broadcast to `x_init.ndim`) or per-element
    `(num_steps + 1, *sched)` with `(*sched)` broadcastable to `(*x_shape)` (e.g., Diffusion-Forcing
    per-frame schedules or frozen frames with constant `t`). Internal solver state runs in fp64.
    """

    @property
    def num_steps(self) -> int:
        return len(self.t_schedule) - 1

    def __init__(
        self,
        t_schedule: Tensor,
        *,
        order: Literal[1, 2, 3] | None = None,
    ):
        self.t_schedule = t_schedule
        assert self.t_schedule.ndim >= 1, f"t_schedule must have at least 1 dimension: {[*self.t_schedule.shape]}"
        self.order = 2 if order is None else order
        assert not isinstance(self.order, bool) and self.order in (1, 2, 3), (
            f"order must be 1, 2, or 3: got {self.order!r}"
        )

    @staticmethod
    def shifted_schedule(num_steps: int, *, shift: float = 1.0, device: torch.device) -> Tensor:
        """1-D schedule from `t = 1` to `t = 0` (`shift > 1` concentrates steps near high noise) -> fp64 `(num_steps + 1,)`."""
        base = torch.linspace(1.0, 0.0, num_steps + 1, device=device, dtype=torch.float64)  # (num_steps + 1,)
        return shift * base / (1.0 + (shift - 1.0) * base)

    @classmethod
    def from_num_steps(
        cls,
        num_steps: int,
        *,
        device: torch.device,
        shift: float = 1.0,
        order: Literal[1, 2, 3] | None = None,
    ) -> "UniPCFlowSolver":
        return cls(t_schedule=cls.shifted_schedule(num_steps, shift=shift, device=device), order=order)

    def get_generator(
        self,
        x_init: Tensor,
    ) -> Generator[tuple[Tensor, Tensor], Tensor, Tensor]:
        """
        Args:
            x_init: (*x_shape) initial noisy sample; `t_schedule` is `(num_steps + 1,)` or
                `(num_steps + 1, *sched)` with `(*sched)` broadcastable to `(*x_shape)`
        Yields:
            `(x_t, t)` in `(x_init.dtype, t_schedule.dtype)` of shapes `(*x_shape)` and `(*sched)`;
            receives clean prediction `xhat` of `(*x_shape)`; returns final `x_0` of `(*x_shape)` in `x_init.dtype`.
        """
        x_dtype, t_dtype = x_init.dtype, self.t_schedule.dtype
        x_init, t_schedule = x_init.double(), self.t_schedule.double()

        assert t_schedule.ndim >= 1, f"t_schedule must have at least 1 dimension: {[*t_schedule.shape]}"
        assert t_schedule.device == x_init.device, f"x_init on {x_init.device}, t_schedule on {t_schedule.device}"
        assert t_schedule.shape[0] >= 2, f"t_schedule needs at least 1 step (len >= 2), got {t_schedule.shape[0]}"
        if t_schedule.ndim == 1:
            t_schedule = t_schedule.view([len(t_schedule)] + ([1] * x_init.ndim))  # (num_steps + 1, 1, ..., 1)

        num_steps, t_shape = t_schedule.shape[0] - 1, t_schedule.shape[1:]
        assert len(t_shape) == len(x_init.shape), f"len({[*t_shape]}) does not match with len({[*x_init.shape]})."
        try:
            assert x_init.shape == torch.broadcast_shapes(x_init.shape, t_shape), (
                f"t.shape cannot be broadcasted to x.shape : {[*x_init.shape]} vs {[*t_shape]}"
            )
        except RuntimeError:
            raise ValueError(f"t.shape cannot be broadcasted to x.shape : {[*x_init.shape]} vs {[*t_shape]}")

        # Step order is selected from the global step index (dropping to 1st-order on the final clamped t=0 step).
        # At order > 1, elements that reach 0 early or pause mid-run would take a multi-step update onto the clamp
        # or divide by a zero log-SNR delta without raising, so every element must either decrease strictly at all
        # steps or stay constant throughout.
        in_bounds = (
            torch.isfinite(t_schedule).all(dim=0) & (t_schedule >= 0.0).all(dim=0) & (t_schedule <= 1.0).all(dim=0)
        )
        delta = t_schedule[1:] - t_schedule[:-1]  # (num_steps, *sched)
        if self.order == 1:
            valid = in_bounds & (delta <= 0).all(dim=0)
        else:
            moves_every_step, never_moves = (delta < 0).all(dim=0), (delta == 0).all(dim=0)
            valid = in_bounds & (moves_every_step | never_moves)
        assert bool(valid.all()), (
            "t_schedule must contain finite values in [0, 1] and each element must decrease at every "
            f"step or stay constant for the whole run (or be non-increasing at order=1); "
            f"{int((~valid).sum())} of {valid.numel()} elements fail"
        )

        x = x_init  # (*x_shape) fp64
        model_outputs: list[Tensor] = []  # last <= order clean predictions, each (*x_shape) fp64
        last_sample: Tensor | None = None  # (*x_shape) fp64
        n_filled = 0
        prev_p = 0
        for i in range(num_steps):
            t = t_schedule[i]  # (*sched) fp64
            xhat = (yield x.to(x_dtype), t.to(t_dtype)).double()  # (*x_shape) fp64

            c_order = min(prev_p, n_filled)
            if i > 0 and c_order >= 1:
                x = self._uni_c(xhat, last_sample, model_outputs, t_schedule, c_order, i)

            model_outputs.append(xhat)
            if len(model_outputs) > self.order:
                model_outputs.pop(0)
            n_filled += 1
            last_sample = x

            p_order = min(self.order, n_filled, num_steps - i)
            x = self._uni_p(x, model_outputs, t_schedule, p_order, i)
            prev_p = p_order
        return x.to(x_dtype)

    @staticmethod
    def _lam(t: Tensor) -> Tensor:  # (*sched) -> (*sched) fp64 log-SNR
        return torch.log((1.0 - t).clamp(min=1e-9)) - torch.log(t.clamp(min=1e-9))

    @staticmethod
    def _cvec(h: Tensor, deg: int) -> list[Tensor]:  # h: (*sched) -> deg + 1 tensors of (*sched)
        hc = h.clamp(min=1e-6)
        E = torch.exp(-h)
        small = hc < 1e-3
        # Taylor expansion in fp64 avoids catastrophic cancellation in (1 - phi_k) / h for small h.
        phi1 = torch.where(
            small,
            1.0 - hc * (0.5 - hc * (1.0 / 6.0 - hc * (1.0 / 24.0 - hc / 120.0))),
            (1.0 - E) / hc,
        )
        c = [1.0 - E]
        if deg >= 1:
            c.append(1.0 - phi1)
            phi2 = torch.where(
                small,
                0.5 - hc * (1.0 / 6.0 - hc * (1.0 / 24.0 - hc * (1.0 / 120.0 - hc / 720.0))),
                (1.0 - phi1) / hc,
            )
        if deg >= 2:
            c.append(1.0 - 2.0 * phi2)
            phi3 = torch.where(
                small,
                1.0 / 6.0 - hc * (1.0 / 24.0 - hc * (1.0 / 120.0 - hc * (1.0 / 720.0 - hc / 5040.0))),
                (0.5 - phi2) / hc,
            )
        if deg >= 3:
            c.append(1.0 - 6.0 * phi3)
        return c

    @staticmethod
    def _poly_coeffs(
        taus: list[Tensor],  # each: (*sched)
        Ds: list[Tensor],  # each: (*x_shape)
    ) -> list[Tensor]:  # each: (*x_shape)
        def _safe_div(num: Tensor, denom: Tensor) -> Tensor:
            safe = torch.where(denom != 0, denom, torch.ones_like(denom))
            return torch.where(denom != 0, num / safe, torch.zeros_like(num))

        q = [_safe_div(Ds[j], taus[j]) for j in range(len(taus))]  # each: (*x_shape)
        if len(taus) == 1:
            return [q[0]]
        if len(taus) == 2:
            t1, t2 = taus
            d = t2 - t1
            return [_safe_div(q[0] * t2 - q[1] * t1, d), _safe_div(q[1] - q[0], d)]
        t1, t2, t3 = taus
        dd12 = _safe_div(q[1] - q[0], t2 - t1)
        dd23 = _safe_div(q[2] - q[1], t3 - t2)
        dd123 = _safe_div(dd23 - dd12, t3 - t1)
        return [q[0] - dd12 * t1 + dd123 * t1 * t2, dd12 - dd123 * (t1 + t2), dd123]

    @classmethod
    def _step(
        cls,
        x: Tensor,  # (*x_shape)
        m0: Tensor,  # (*x_shape)
        t0: Tensor,  # (*sched)
        t1: Tensor,  # (*sched)
        taus: list[Tensor],  # each: (*sched)
        Ds: list[Tensor],  # each: (*x_shape)
        deg: int,
    ) -> Tensor:  # (*x_shape)
        c = cls._cvec(cls._lam(t1) - cls._lam(t0), deg)
        upd = c[0] * m0  # (*x_shape)
        if deg >= 1:
            a = cls._poly_coeffs(taus, Ds)
            for n in range(1, deg + 1):
                upd = upd + c[n] * a[n - 1]
        safe_t0 = torch.where(t1 < t0, t0, torch.ones_like(t0))
        x_t = (t1 / safe_t0) * x + (1.0 - t1) * upd
        return torch.where(t1 < t0, x_t, x)  # frozen elements (t1 == t0) stay exact identity

    @classmethod
    def _uni_p(
        cls,
        x: Tensor,  # (*x_shape)
        m_outs: list[Tensor],  # each: (*x_shape)
        t_sched: Tensor,  # (num_steps + 1, *sched)
        order: int,
        i: int,
    ) -> Tensor:  # (*x_shape)
        m0 = m_outs[-1]  # x0 at t_sched[i], (*x_shape)
        t0, t1 = t_sched[i], t_sched[i + 1]  # (*sched)
        lam0 = cls._lam(t0)  # (*sched)
        h = cls._lam(t1) - lam0  # (*sched)
        safe_h = torch.where(h != 0, h, torch.ones_like(h))
        taus: list[Tensor] = []
        Ds: list[Tensor] = []
        for k in range(1, order):
            taus.append((cls._lam(t_sched[i - k]) - lam0) / safe_h)  # (*sched)
            Ds.append(m_outs[-(k + 1)] - m0)  # (*x_shape)
        return cls._step(x, m0, t0, t1, taus, Ds, order - 1)

    @classmethod
    def _uni_c(
        cls,
        xhat: Tensor,  # (*x_shape)
        last_sample: Tensor,  # (*x_shape)
        m_outs: list[Tensor],  # each: (*x_shape)
        t_sched: Tensor,  # (num_steps + 1, *sched)
        order: int,
        i: int,
    ) -> Tensor:  # (*x_shape)
        m0 = m_outs[-1]  # x0 at t_sched[i - 1], (*x_shape)
        t0, t1 = t_sched[i - 1], t_sched[i]  # (*sched)
        lam0 = cls._lam(t0)  # (*sched)
        h = cls._lam(t1) - lam0  # (*sched)
        safe_h = torch.where(h != 0, h, torch.ones_like(h))
        taus: list[Tensor] = []
        Ds: list[Tensor] = []
        for k in range(1, order):
            taus.append((cls._lam(t_sched[i - 1 - k]) - lam0) / safe_h)  # (*sched)
            Ds.append(m_outs[-(k + 1)] - m0)  # (*x_shape)
        taus.append(torch.ones_like(h))  # endpoint at tau = 1, (*sched)
        Ds.append(xhat - m0)  # (*x_shape)
        return cls._step(last_sample, m0, t0, t1, taus, Ds, order)
