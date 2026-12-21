# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

from collections.abc import Mapping
from dataclasses import dataclass

from torch import Tensor

from .admission import PackReceipt
from .loss import VideoVisualization, finalize_loss_scalars
from .optim import GradientReceipt
from .text import TextReceipt, pooled_caption_budget_ratios


# The timed sections of one update (`core.profiling.SegmentTimers`), in step order. `train_step`
# spans all the others; a section a step did not enter (no pixels to encode) reads 0.
SEGMENTS = (
    "train_step",
    "admission",
    "vae_encode",
    "text_encode",
    "packing",
    "generator_forward",
    "loss_terms",
    "backward",
    "grad_clip",  # the gradient norms, the non-finite guard, the clip
    "optimizer",  # the optimizers' step, the schedules, the moving average
)


@dataclass(frozen=True)
class StepReceipt:
    step: int  # the 1-based index of the update this step took
    pack: PackReceipt
    text: TextReceipt
    gradient: GradientReceipt
    loss_scale: Tensor  # 0-dim fp64: world_size * local_target_lf / global_target_lf
    likelihood_loss_scale: Tensor  # 0-dim fp64: world_size * local_eligible_lf / global_eligible_lf (0 when none)
    scalars: dict[str, Tensor]  # `LossOutput.scalars`
    visualization: tuple[VideoVisualization, ...]  # per sample, in order: the step's own latents, for panels
    segment_seconds: dict[str, float] | None = None  # per `SEGMENTS` name, when the trainer profiles segments


def pack_entries(receipt: PackReceipt) -> dict[str, float]:
    """Host counts and fill fractions of one admission."""
    return {
        "pack/videos": float(receipt.videos),
        "pack/windows": float(receipt.windows),
        "pack/latent_frames_unused": float(receipt.latent_frames_unused),
        "pack/clean_tokens_used": float(receipt.clean_tokens_used),
        "pack/target_tokens_used": float(receipt.target_tokens_used),
        "pack/fill_frac_clean": receipt.clean_fill,
        "pack/fill_frac_target": receipt.target_fill,
    }


def accumulator_entries(receipt: StepReceipt) -> tuple[dict[str, Tensor | float], dict[str, Tensor | float]]:
    """-> `(mean, maximum)` for `ScalarAccumulator.add`. Every step yields the same keys."""
    gradient = receipt.gradient
    # Each term is logged with the exact cross-rank scale applied before backward, so its rank mean
    # is the global per-frame objective the reduced gradient descends.
    scaled_video = receipt.scalars["loss_video"] * receipt.loss_scale
    scaled_likelihood = receipt.scalars["loss_likelihood"] * receipt.likelihood_loss_scale
    scaled_losses = {
        "loss_video": scaled_video,
        "loss_likelihood": scaled_likelihood,
        "loss_total": scaled_video + scaled_likelihood,
    }
    mean: dict[str, Tensor | float] = {
        **receipt.scalars,
        **scaled_losses,
        **pack_entries(receipt.pack),
        **{f"text/{key}": value for key, value in receipt.text.counters().items()},
        "grad/generator_norm": gradient.generator_grad_norm,
        "grad/likelihood_norm": gradient.likelihood_grad_norm,
        "grad/generator_clip_coefficient": gradient.generator_clip_coefficient,
        **{f"lr/{name}": value for name, value in gradient.lr.items()},
        "loss_scale": receipt.loss_scale,
        "likelihood_loss_scale": receipt.likelihood_loss_scale,
    }
    if receipt.segment_seconds is not None:
        mean |= {f"time/{name}_s": receipt.segment_seconds[name] for name in SEGMENTS}
        # Generator forward and backward together: the part of a step the trunk's speed decides.
        mean["time/vp_s"] = receipt.segment_seconds["generator_forward"] + receipt.segment_seconds["backward"]
    maximum: dict[str, Tensor | float] = {
        "grad/generator_norm_max": gradient.generator_grad_norm,
        "grad/likelihood_norm_max": gradient.likelihood_grad_norm,
        "loss_scale_max": receipt.loss_scale,  # the imbalance of target frames over ranks
        "likelihood_loss_scale_max": receipt.likelihood_loss_scale,
    }
    return mean, maximum


def finalize_scalars(pooled: Mapping[str, float]) -> dict[str, float]:
    """The loss core's ratios (`finalize_loss_scalars`) and the caption-budget ratios, from the
    pooled entries of `accumulator_entries`."""
    metrics = finalize_loss_scalars(pooled)
    text_counters = {key.removeprefix("text/"): value for key, value in pooled.items() if key.startswith("text/")}
    metrics |= {f"text/{key}": value for key, value in pooled_caption_budget_ratios(text_counters).items()}
    return metrics
