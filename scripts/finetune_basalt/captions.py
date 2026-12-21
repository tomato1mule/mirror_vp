# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import dataclasses
from collections.abc import Mapping

import torch

from mirror_vp.planner.captions import GlobalCaption, WindowCaption
from mirror_vp.planner.trainer.windows import PredictionWindow, window_seconds
from scripts.finetune_basalt.data import FPS
from scripts.finetune_basalt.windows import SampledWindows

P_DROP_RESUME = 0.5
P_DROP_TIME = 0.5

CAPTION_STAT_KEYS = ("clip", "global_resume", "window", "window_time")


def draw_caption(
    info: dict,
    windows: SampledWindows,
    *,
    rng: torch.Generator,
    temporal_stride: int,
    p_drop_resume: float = P_DROP_RESUME,
    p_drop_time: float = P_DROP_TIME,
) -> tuple[GlobalCaption, tuple[PredictionWindow, ...], dict[str, float]]:
    """The regime of the module docstring for one clip (`info` from the loader).

    Returns the global caption, the windows with their captions and likelihood flags (in the order
    given), and the statistics over `CAPTION_STAT_KEYS`."""
    for name, value in (("p_drop_resume", p_drop_resume), ("p_drop_time", p_drop_time)):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must lie in [0, 1], got {value}")
    clip_start_s = float(info["start_s"])
    keep_resume = float(torch.rand((), generator=rng)) >= p_drop_resume
    global_caption = GlobalCaption(resume_s=clip_start_s if keep_resume else None)
    stats = dict.fromkeys(CAPTION_STAT_KEYS, 0.0) | {"clip": 1.0, "global_resume": float(keep_resume)}
    captioned: list[PredictionWindow] = []
    for window in windows.windows:
        keep_time = float(torch.rand((), generator=rng)) >= p_drop_time
        relative_start_s, relative_end_s = window_seconds(window, fps=FPS, temporal_stride=temporal_stride)
        caption = (
            WindowCaption(start_s=clip_start_s + relative_start_s, end_s=clip_start_s + relative_end_s)
            if keep_time
            else WindowCaption()
        )
        captioned.append(dataclasses.replace(window, caption=caption, distill_likelihood=True))
        stats["window"] += 1.0
        stats["window_time"] += float(keep_time)
    return global_caption, tuple(captioned), stats


def caption_ratios(totals: Mapping[str, float]) -> dict[str, float]:
    """The logged ratios from caption statistics summed over clips (and reduced over ranks)."""
    return {
        "caption/global_resume_frac": totals["global_resume"] / max(totals["clip"], 1.0),
        "caption/window_time_frac": totals["window_time"] / max(totals["window"], 1.0),
    }
