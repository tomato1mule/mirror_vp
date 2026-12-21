# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor
from torch.distributed.checkpoint.state_dict import (
    get_optimizer_state_dict,
    set_optimizer_state_dict,
    StateDictOptions,
)
from torch.distributed.tensor import DTensor

from ...core.profiling import SegmentTimers

from ..likelihood import LikelihoodSchedule
from ..net import PlannerNet

# Two disjoint fused-AdamW optimizers (`generator` clipped to `grad_clip`; `likelihood_head` unclipped and
# gated by `LikelihoodSchedule.active(step)`). Both step on every update: while `lr == 0` before `start_step`,
# decoupled weight decay `p *= 1 - lr * wd` leaves head weights bit-identical while warming Adam moments.
# On `load_state_dict`, launch hyperparameters (`lr`, `weight_decay`, `betas`, `eps`) overwrite checkpointed
# `param_groups` because the first resumed update executes before `scheduler.step()` rewrites them.
GENERATOR_GROUP = "generator"
LIKELIHOOD_GROUP = "likelihood_head"
GROUP_NAMES = (GENERATOR_GROUP, LIKELIHOOD_GROUP)
_SHARDED_STATE = StateDictOptions(full_state_dict=False, cpu_offload=False)


@dataclass(frozen=True)
class OptimizerConfig:
    """`cosine_start_step` and `total_steps` are absolute step numbers, even on resume.
    By default, cosine decay starts at the end of warm-up."""

    lr: float
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    weight_decay: float = 0.01
    warmup_steps: int = 0
    schedule: Literal["constant", "cosine"] = "constant"
    total_steps: int | None = None
    grad_clip: float = 3.0
    cosine_start_step: int | None = None

    def __post_init__(self):
        for name in ("lr", "eps", "weight_decay", "grad_clip"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite nonnegative number, got {value!r}")
        if self.grad_clip <= 0:
            raise ValueError(f"grad_clip must be positive, got {self.grad_clip!r}")
        if len(self.betas) != 2 or not all(0.0 <= beta < 1.0 for beta in self.betas):
            raise ValueError(f"betas must be two numbers in [0, 1), got {self.betas!r}")
        if not isinstance(self.warmup_steps, int) or isinstance(self.warmup_steps, bool) or self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be a nonnegative integer, got {self.warmup_steps!r}")
        if self.schedule not in ("constant", "cosine"):
            raise ValueError(f"schedule must be 'constant' or 'cosine', got {self.schedule!r}")
        if self.total_steps is not None and (
            not isinstance(self.total_steps, int) or isinstance(self.total_steps, bool) or self.total_steps < 1
        ):
            raise ValueError(f"total_steps must be None or a positive integer, got {self.total_steps!r}")
        if self.cosine_start_step is not None:
            if self.schedule != "cosine":
                raise ValueError("cosine_start_step requires a cosine schedule")
            start = self.cosine_start_step
            if not isinstance(start, int) or isinstance(start, bool) or start < self.warmup_steps:
                raise ValueError(f"cosine_start_step must be an integer >= warmup_steps ({self.warmup_steps})")
        if self.schedule == "cosine" and (self.total_steps is None or self.total_steps <= self._cosine_start):
            raise ValueError(
                f"the cosine schedule needs total_steps > cosine start, got {self.total_steps=} start={self._cosine_start}"
            )

    @property
    def _cosine_start(self) -> int:
        return self.warmup_steps if self.cosine_start_step is None else self.cosine_start_step

    def multiplier(self, scheduler_step: int) -> float:
        """The recipe's learning-rate multiplier at LambdaLR's `last_epoch == scheduler_step`, i.e.
        for the update with 1-based index `scheduler_step + 1`."""
        if self.schedule == "constant":
            return min(1.0, (scheduler_step + 1) / max(self.warmup_steps, 1))
        if scheduler_step < self.warmup_steps:
            return (scheduler_step + 1) / self.warmup_steps
        start = self._cosine_start
        progress = min(max((scheduler_step - start) / (self.total_steps - start), 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))


@dataclass(frozen=True)
class GradientReceipt:
    """What one update measured. Norms are the UNCLIPPED global norms over all ranks, 0-dim fp32
    tensors on the parameters' device (no host sync); `lr` is the rate each group's update used."""

    generator_grad_norm: Tensor
    likelihood_grad_norm: Tensor
    generator_clip_coefficient: Tensor  # min(1, grad_clip / (norm + 1e-6)): the factor the clip applied
    lr: dict[str, float]


class NonFiniteGradientError(RuntimeError):
    """A gradient norm was not finite. Raised before the clip and the optimizer touch any weight;
    the caller dumps its batch and stops. Never recover: AdamW would write NaN into every parameter
    and the next reduce-scatter would erase which one was the culprit."""

    def __init__(self, step: int, parameter_names: list[str]):
        self.step = step
        self.parameter_names = parameter_names
        super().__init__(
            f"non-finite gradient at step {step}; parameters with a non-finite local gradient "
            f"on this rank: {parameter_names[:8]}{' ...' if len(parameter_names) > 8 else ''}"
        )


class OptimizerPlan:
    def __init__(self, net: PlannerNet, config: OptimizerConfig, likelihood: LikelihoodSchedule):
        """Build after `net` is compiled and sharded: the optimizer holds the DTensor parameters."""
        if not isinstance(net, PlannerNet):
            raise TypeError(f"net must be a PlannerNet, got {type(net).__name__}")
        self.net = net
        self.config = config
        self.likelihood = likelihood
        self._names = {id(parameter): name for name, parameter in net.named_parameters()}
        self.generator_parameters = [p for p in net.generator.parameters() if p.requires_grad]
        self.likelihood_parameters = [p for p in net.likelihood_head.parameters() if p.requires_grad]
        grouped = self.generator_parameters + self.likelihood_parameters
        if len({id(p) for p in grouped}) != len(grouped):
            raise RuntimeError("generator and likelihood parameter groups overlap")
        trainable = {id(p) for p in net.parameters() if p.requires_grad}
        if {id(p) for p in grouped} != trainable:
            raise RuntimeError("the parameter groups do not cover every trainable parameter of the net")

        recipe = config.multiplier
        lr_lambdas: dict[str, Callable[[int], float]] = {
            GENERATOR_GROUP: lambda scheduler_step: recipe(scheduler_step),
            LIKELIHOOD_GROUP: lambda scheduler_step: recipe(scheduler_step) * likelihood.active(scheduler_step + 1),
        }
        parameters = {GENERATOR_GROUP: self.generator_parameters, LIKELIHOOD_GROUP: self.likelihood_parameters}
        # One optimizer and one scheduler per name, in GROUP_NAMES order everywhere below.
        self.optimizers: dict[str, torch.optim.AdamW] = {
            name: torch.optim.AdamW(
                parameters[name],
                lr=config.lr,
                betas=config.betas,
                eps=config.eps,
                weight_decay=config.weight_decay,
                fused=True,
            )
            for name in GROUP_NAMES
        }
        self.schedulers: dict[str, torch.optim.lr_scheduler.LambdaLR] = {
            name: torch.optim.lr_scheduler.LambdaLR(self.optimizers[name], lr_lambdas[name]) for name in GROUP_NAMES
        }

    @property
    def last_step(self) -> int:
        """1-based index of the last update taken (0 before the first)."""
        return self.schedulers[GENERATOR_GROUP].last_epoch

    def group_lr(self, name: str) -> float:
        """The learning rate the named optimizer's NEXT update will use."""
        (group,) = self.optimizers[name].param_groups
        return group["lr"]

    def moments(self, parameter: torch.nn.Parameter) -> dict:
        """The AdamW state of one parameter (`exp_avg`, `exp_avg_sq`, `step`), from whichever
        optimizer holds it; empty before that optimizer's first update."""
        for optimizer in self.optimizers.values():
            if parameter in optimizer.state:
                return optimizer.state[parameter]
        return {}

    # ===========================================================================================
    # One update.
    # ===========================================================================================
    def update(self, step: int, *, timers: SegmentTimers | None = None) -> GradientReceipt:
        """Measure, guard, clip, step, schedule, zero the gradients: the same at every step.
        `timers` receives the sections `grad_clip` (measure, guard, clip) and `optimizer` (step,
        schedule, zero).

        Collective under FSDP2: every rank calls it once per step."""
        if step != self.last_step + 1:
            raise ValueError(f"update(step={step}) but the optimizer's clock expects step {self.last_step + 1}")
        if timers is None:
            timers = SegmentTimers(enabled=False, device=self.generator_parameters[0].device)
        with timers.section("grad_clip"):
            generator_norm = _total_norm(self.generator_parameters)
            likelihood_norm = _total_norm(self.likelihood_parameters)
            generator_norm_full = _full(generator_norm)
            likelihood_norm_full = _full(likelihood_norm)
            if not (torch.isfinite(generator_norm_full) & torch.isfinite(likelihood_norm_full)):
                raise NonFiniteGradientError(step, self._non_finite_parameter_names())
            torch.nn.utils.clip_grads_with_norm_(self.generator_parameters, self.config.grad_clip, generator_norm)
            clip_coefficient = torch.clamp(self.config.grad_clip / (generator_norm_full + 1e-6), max=1.0)

        with timers.section("optimizer"):
            lr = {name: self.group_lr(name) for name in GROUP_NAMES}
            for name in GROUP_NAMES:
                self.optimizers[name].step()
            for name in GROUP_NAMES:
                self.schedulers[name].step()
            for name in GROUP_NAMES:
                self.optimizers[name].zero_grad(set_to_none=True)
        return GradientReceipt(
            generator_grad_norm=generator_norm_full,
            likelihood_grad_norm=likelihood_norm_full,
            generator_clip_coefficient=clip_coefficient,
            lr=lr,
        )

    def _non_finite_parameter_names(self) -> list[str]:
        return [
            self._names[id(parameter)]
            for parameter in self.generator_parameters + self.likelihood_parameters
            if parameter.grad is not None and not torch.isfinite(_local(parameter.grad)).all()
        ]

    # ===========================================================================================
    # State. Sharded (rank-local DTensor) state dicts keyed by parameter name.
    # ===========================================================================================
    def state_dict(self) -> dict:
        """`{"optimizer": {name: ...}, "scheduler": {name: ...}}`, one entry per optimizer, the live
        tensors (not copies).

        On an optimizer that has not stepped yet, torch materializes the state first by one
        zero-gradient step at learning rate 0: zero moments, step counters at 1, weights untouched.
        That is what a load destination needs, and the load overwrites it; a fresh run must not
        call this before its first update."""
        return {
            "optimizer": {
                name: get_optimizer_state_dict(self.net, self.optimizers[name], options=_SHARDED_STATE)
                for name in GROUP_NAMES
            },
            "scheduler": {name: self.schedulers[name].state_dict() for name in GROUP_NAMES},
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore moments and the schedulers' clock, then let the launch values win."""
        for kind in ("optimizer", "scheduler"):
            saved_names = list(state[kind])
            if saved_names != list(GROUP_NAMES):
                raise ValueError(f"checkpoint {kind}s are {saved_names}, expected {list(GROUP_NAMES)}")
        for name in GROUP_NAMES:
            optimizer, scheduler = self.optimizers[name], self.schedulers[name]
            set_optimizer_state_dict(
                self.net, optimizer, optim_state_dict=state["optimizer"][name], options=_SHARDED_STATE
            )
            scheduler.load_state_dict(state["scheduler"][name])
            scheduler.base_lrs = [self.config.lr] * len(scheduler.base_lrs)
            for group, base_lr, lr_lambda in zip(
                optimizer.param_groups, scheduler.base_lrs, scheduler.lr_lambdas, strict=True
            ):
                group["lr"] = base_lr * lr_lambda(scheduler.last_epoch)
                group["initial_lr"] = base_lr
                group["weight_decay"] = self.config.weight_decay
                group["betas"] = self.config.betas
                group["eps"] = self.config.eps
        clocks = {name: self.schedulers[name].last_epoch for name in GROUP_NAMES}
        if len(set(clocks.values())) != 1:
            raise ValueError(f"the checkpoint's schedulers disagree on the step: {clocks}")


def _local(tensor: Tensor) -> Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def _full(tensor: Tensor) -> Tensor:
    return tensor.full_tensor() if isinstance(tensor, DTensor) else tensor


def _total_norm(parameters: list[torch.nn.Parameter]) -> Tensor:
    """Global L2 norm of the gradients, the computation `clip_grad_norm_` performs before it clips."""
    return torch.nn.utils.get_total_norm(
        [p.grad for p in parameters if p.grad is not None], norm_type=2.0, error_if_nonfinite=False
    )
