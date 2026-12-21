# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import colorsys
import textwrap

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import Tensor

from mirror_vp.planner.trainer.windows import PredictionWindow
from scripts.finetune_diamond import subgoals
from scripts.finetune_diamond.captions import window_target_frames

TOP, BOTTOM = 64, 48  # 64 + 192 + 48 = 304: a multiple of the encoder's 16-pixel macroblock
# One bright colour per subgoal, consecutive subgoals 5/16 of the hue circle apart.
COLORS = [
    tuple(int(255 * c) for c in colorsys.hsv_to_rgb(((5 * goal) % 16) / 16, 0.7, 1.0))
    for goal in range(len(subgoals.GOALS))
]
VPT_COLOR, NO_TEXT_COLOR = (150, 150, 150), (60, 60, 60)
CAPTION_GOAL = {caption: subgoals.GOAL_INDEX[goal] for goal, caption in subgoals.CAPTIONS.items()}


def caption_color(caption: str | None) -> tuple[int, int, int]:
    if caption is None:
        return NO_TEXT_COLOR
    return COLORS[CAPTION_GOAL[caption]] if caption in CAPTION_GOAL else VPT_COLOR


def annotate(
    panel: Tensor, *, cover: tuple[PredictionWindow, ...], info: dict, title: str, temporal_stride: int
) -> Tensor:
    """uint8 `[T, H, W, 3]` plan-panel row -> uint8 `[T, TOP + H + BOTTOM, W, 3]` on the same device.

    `cover` is the dense cover the row was built from, in its left-to-right order; `info` is the
    clip's loader info (`start`, `subgoal_events`, `targeted_goal`)."""
    T, H, W, _C = panel.shape
    start = info["start"]
    events = info["subgoal_events"]
    n_px = 1 + temporal_stride * sum(window.num_lf for window in cover)
    # Output frame -> (window index, phase, clip frame of the playing pane), as the row lays them out.
    timeline = []
    for index, window in enumerate(cover):
        first, last = window_target_frames(window, clip_start_frame=0, temporal_stride=temporal_stride)
        for phase in ("PLAN plays", "ACTUAL plays"):
            timeline += [(index, phase, frame) for frame in range(first, last + 1)]
    assert len(timeline) == T, f"panel has {T} frames, the cover lays out {len(timeline)}: bands would desync"

    def frame_x(frame: float) -> int:
        return int(np.clip(frame / n_px * W, 0, W))

    # Static tracks: rows 2..12 subgoal labels, rows 14..24 the caption each frame carries, rows 26..30 boundaries.
    strip = np.zeros((BOTTOM, W, 3), dtype=np.uint8)
    for goal, support_start, core_start, end, tau, alternative in events:
        color = np.asarray(COLORS[goal], dtype=np.float32)
        for frame in range(max(support_start - start, 0), min(core_start - start, n_px)):
            alpha = subgoals.P_APPROACH * np.exp(-(core_start - start - frame) / tau)
            x0, x1 = frame_x(frame), max(frame_x(frame + 1), frame_x(frame) + 1)
            strip[2:13, x0:x1] = np.maximum(strip[2:13, x0:x1], (alpha * color).astype(np.uint8))
        x0, x1 = frame_x(max(core_start - start, 0)), frame_x(min(end - start, n_px))
        if x1 > x0:
            strip[2:13, x0:x1] = np.maximum(strip[2:13, x0:x1], color.astype(np.uint8))
            if alternative >= 0:  # read as the alternative half the time: lower half in its colour
                strip[8:13, x0:x1] = np.asarray(COLORS[alternative], dtype=np.uint8)
    for window in cover:
        first, last = window_target_frames(window, clip_start_frame=0, temporal_stride=temporal_stride)
        strip[14:25, frame_x(first) : max(frame_x(last + 1), frame_x(first) + 1)] = caption_color(
            window.caption.caption
        )
        strip[26:31, min(frame_x(first), W - 1)] = 255

    # Pillow's built-in scalable font: no system font is needed.
    font = ImageFont.load_default(size=14)
    small = ImageFont.load_default(size=12)
    window_bottoms, tops = [], {}
    for index, window in enumerate(cover):
        caption = window.caption.caption
        first, last = window_target_frames(window, clip_start_frame=start, temporal_stride=temporal_stride)
        cores, approaches = subgoals.window_labels(events, first, last)
        if cores:
            label = "task intervals: " + ", ".join(
                f"{subgoals.GOALS[goal]} ({frames:.0f} fr)" for goal, frames in sorted(cores.items())
            )
        elif approaches:
            label = "approach: " + ", ".join(
                f"{subgoals.GOALS[goal]} (p={subgoals.P_APPROACH * weight:.2f})"
                for goal, (_frames, weight) in sorted(approaches.items())
            )
        else:
            label = "outside every subgoal label"
        bottom = Image.fromarray(strip.copy())
        ImageDraw.Draw(bottom).text((6, 32), label, font=small, fill=(255, 255, 255))
        window_bottoms.append(np.asarray(bottom))
        if caption is None:
            text = "(no text)"
        elif caption in CAPTION_GOAL:
            text = caption
        else:
            text = f"[VPT] {caption}"
        for phase in ("PLAN plays", "ACTUAL plays"):
            top = Image.new("RGB", (W, TOP))
            draw = ImageDraw.Draw(top)
            header = f"{title} | target {info['targeted_goal']} | window {index + 1}/{len(cover)} | {phase}"
            draw.text((6, 2), header, font=small, fill=(255, 255, 255))
            for line_index, line in enumerate(textwrap.wrap(text, 80)[:2]):
                draw.text((6, 20 + 18 * line_index), line, font=font, fill=caption_color(caption))
            tops[index, phase] = np.asarray(top)

    top_band = np.empty((T, TOP, W, 3), dtype=np.uint8)
    bottom_band = np.empty((T, BOTTOM, W, 3), dtype=np.uint8)
    for t, (index, phase, frame) in enumerate(timeline):
        top_band[t] = tops[index, phase]
        bottom_band[t] = window_bottoms[index]
        x = min(frame_x(frame), W - 1)
        bottom_band[t, :31, max(x - 1, 0) : x + 1] = 255
    return torch.cat(
        [torch.from_numpy(top_band).to(panel.device), panel, torch.from_numpy(bottom_band).to(panel.device)], dim=1
    )
