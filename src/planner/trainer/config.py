# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import math
from dataclasses import dataclass

from ...adapters.cosmos3.config import GEN_TIME_UNITS_PER_SECOND
from ..likelihood import LikelihoodSchedule
from .optim import OptimizerConfig


@dataclass(frozen=True)
class BudgetConfig:
    max_clean_tokens: int = 160 * 60  # the clean segment: context latent frames of all videos
    max_target_tokens: int = 320 * 60  # the noisy segment: denoised latent frames of all windows
    max_text_tokens: int = 6144  # the whole step's text axis
    max_video_lf: int = 160  # the longest clean stream of ONE video, in latent frames

    def __post_init__(self):
        for name in ("max_clean_tokens", "max_target_tokens", "max_text_tokens", "max_video_lf"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")

    @property
    def max_total_tokens(self) -> int:
        """The self-attention axis: clean segment followed by noisy segment."""
        return self.max_clean_tokens + self.max_target_tokens

    @classmethod
    def from_lf_budgets(
        cls,
        *,
        max_clean_lf: int,
        max_target_lf: int,
        tokens_per_lf: int,
        max_text_tokens: int,
        max_video_lf: int | None = None,
    ) -> "BudgetConfig":
        """Latent-frame budgets at ONE resolution. `max_video_lf` defaults to `max_clean_lf`."""
        return cls(
            max_clean_tokens=max_clean_lf * tokens_per_lf,
            max_target_tokens=max_target_lf * tokens_per_lf,
            max_text_tokens=max_text_tokens,
            max_video_lf=max_clean_lf if max_video_lf is None else max_video_lf,
        )


@dataclass(frozen=True)
class TrainerConfig:
    budget: BudgetConfig = BudgetConfig()  # ONE slot
    global_batch: int = 8  # slots over all ranks; must divide by the world size
    fps: float = 20.0
    stream_window_lf: int = 60  # the clean stream's sliding window, own latent frame included
    position_units_per_second: float = GEN_TIME_UNITS_PER_SECOND  # rope time units per second of the backbone
    train_shift: float = 2.0
    logit_normal_prob: float = 0.9
    sample_posterior: bool = True  # pixel samples are encoded by a posterior draw, not its mean
    likelihood: LikelihoodSchedule = LikelihoodSchedule()
    likelihood_loss_weight: float = 1.0
    optimizer: OptimizerConfig = OptimizerConfig(lr=1.5e-5)
    ema_decay: float = 0.9999
    fp8: bool = False
    activation_checkpointing: bool = True
    profile_segments: bool = False  # per-section device times (`time/*_s`); one device wait per step
    seed: int = 0

    def __post_init__(self):
        if not isinstance(self.budget, BudgetConfig):
            raise TypeError(f"budget must be a BudgetConfig, got {type(self.budget).__name__}")
        for name in ("global_batch", "stream_window_lf"):
            _require_int(name, getattr(self, name), minimum=1)
        _require_int("seed", self.seed, minimum=0)
        for name in ("fps", "position_units_per_second", "train_shift"):
            value = getattr(self, name)
            if not _is_real(value) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a finite positive number, got {value!r}")
        if (
            not _is_real(self.likelihood_loss_weight)
            or not math.isfinite(self.likelihood_loss_weight)
            or self.likelihood_loss_weight < 0
        ):
            raise ValueError(
                f"likelihood_loss_weight must be finite and nonnegative, got {self.likelihood_loss_weight!r}"
            )
        # Importance-weighted NLL distillation requires a positive uniform support floor (p < 1);
        # pure uniform (p == 0) is valid everywhere, and pure logit-normal (p == 1) when likelihood_loss_weight == 0.
        upper_ok = self.logit_normal_prob <= 1.0 if self.likelihood_loss_weight == 0 else self.logit_normal_prob < 1.0
        if not _is_real(self.logit_normal_prob) or not math.isfinite(self.logit_normal_prob) or self.logit_normal_prob < 0.0 or not upper_ok:
            bound = "[0, 1]" if self.likelihood_loss_weight == 0 else "[0, 1)"
            raise ValueError(f"logit_normal_prob must lie in {bound}, got {self.logit_normal_prob!r}")
        if not isinstance(self.ema_decay, float) or not 0.0 < self.ema_decay < 1.0:
            raise ValueError(f"ema_decay must be a float in (0, 1), got {self.ema_decay!r}")
        if not isinstance(self.likelihood, LikelihoodSchedule):
            raise TypeError(f"likelihood must be a LikelihoodSchedule, got {type(self.likelihood).__name__}")
        if not isinstance(self.optimizer, OptimizerConfig):
            raise TypeError(f"optimizer must be an OptimizerConfig, got {type(self.optimizer).__name__}")
        for name in (
            "sample_posterior",
            "fp8",
            "activation_checkpointing",
            "profile_segments",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool, got {getattr(self, name)!r}")

    def position_units_per_lf(self, temporal_stride: int) -> float:
        """Rope time units between two consecutive latent frames."""
        _require_int("temporal_stride", temporal_stride, minimum=1)
        return self.position_units_per_second * temporal_stride / self.fps


def _is_real(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _require_int(name: str, value, *, minimum: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
