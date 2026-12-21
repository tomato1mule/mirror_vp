# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

# Frames are CPU uint8 `[T, H, W, 3]` throughout; `render_native` mutates its input in place.
# Order at native 360x640: 3x nearest-neighbor magnification of the 184x24 hotbar (shifting status icons
# above it) -> 2x coral outlined cursor on GUI-open frames (reading only `isGuiOpen` and `mouse.{x,y}`) ->
# one antialiased bilinear downscale to 192x320. VPT `.jsonl` logs have `F - 1` transition rows for `F`
# frames (the terminal frame reuses row `F - 2`). Inference controllers must apply the exact same render.

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter
from torch import Tensor

NATIVE_HW = (360, 640)  # the corpus resolution; the sprite is defined at this resolution only
RECORDER_HW = (720, 1280)  # the coordinate space of `mouse.x` / `mouse.y` in the recorder file
CURSOR_PNG = Path(__file__).resolve().parent / "assets" / "mouse_cursor_white_16x16.png"
RESIZE_CHUNK_FRAMES = 16  # frames resized per interpolate call, which bounds the fp32 working set
HOTBAR_SCALE = 3
CURSOR_SCALE = 2
CURSOR_COLOR = (239, 143, 134)  # coral
CURSOR_PAD = 4  # room for the outlines around the magnified sprite
CURSOR_BLACK_DILATION, CURSOR_WHITE_DILATION = 5, 9  # MaxFilter sizes of the two outline alphas
# The black outline's tip sits on the pointer, not the outer white one: the tip of the magnified
# sprite is at the pad, and the black outline reaches 2 pixels beyond it.
CURSOR_HOTSPOT = 2


@lru_cache(maxsize=1)
def _cursor_sprite() -> tuple[np.ndarray, np.ndarray]:
    """-> (rgb `[40, 40, 3]` fp32 in [0, 255], alpha `[40, 40, 1]` fp32 in [0, 1]): the coral
    outlined cursor. The released file is a 256x256 canvas whose top-left 16x16 holds the white VPT
    sprite; the VPT data loader crops the same corner."""
    with Image.open(CURSOR_PNG) as image:
        rgba = np.asarray(image.convert("RGBA"))[:16, :16].copy()
    rgba = rgba.repeat(CURSOR_SCALE, axis=0).repeat(CURSOR_SCALE, axis=1)
    coral = np.asarray(CURSOR_COLOR, dtype=np.float32) / 255
    rgba[..., :3] = (rgba[..., :3].astype(np.float32) * coral).astype(np.uint8)
    rgba = np.pad(rgba, ((CURSOR_PAD, CURSOR_PAD), (CURSOR_PAD, CURSOR_PAD), (0, 0)))
    alpha = Image.fromarray(rgba[..., 3])
    black = np.zeros_like(rgba)
    black[..., 3] = np.asarray(alpha.filter(ImageFilter.MaxFilter(CURSOR_BLACK_DILATION)))
    white = np.full_like(rgba, 255)
    white[..., 3] = np.asarray(alpha.filter(ImageFilter.MaxFilter(CURSOR_WHITE_DILATION)))
    background = Image.alpha_composite(Image.fromarray(white), Image.fromarray(black))
    rgba = np.asarray(Image.alpha_composite(background, Image.fromarray(rgba)))
    return rgba[..., :3].astype(np.float32), rgba[..., 3:].astype(np.float32) / 255.0


def enlarge_bottom(frames: Tensor, scale: int) -> Tensor:
    """Magnify the hotbar of native frames in place by `scale` (1, 2 or 3) and move the status row
    (hearts, hunger, experience) above it at its original size. Scale 1 is the identity; this task
    renders at `HOTBAR_SCALE`."""
    if scale not in (1, 2, 3):
        raise ValueError(f"hotbar scale must be 1, 2 or 3, got {scale}")
    _check_native(frames)
    if scale == 1:
        return frames
    pixels = frames.numpy()
    # The box includes the selected-slot border; the 182-pixel bar background alone cuts it off.
    bar = pixels[:, 336:360, 228:412]
    status = pixels[:, 312:336, 228:412].copy()
    large = np.repeat(np.repeat(bar, scale, axis=1), scale, axis=2)
    height, width = large.shape[1:3]
    left, top = (NATIVE_HW[1] - width) // 2, NATIVE_HW[0] - height
    pixels[:, top:, left : left + width] = large
    pixels[:, top - 24 : top, 228:412] = status
    return frames


def composite_cursor(frame: np.ndarray, x: float, y: float) -> None:
    """Alpha-composite the cursor onto ONE native uint8 `[360, 640, 3]` frame in place, its black
    outline's tip at the recorder position `(x, y)` (1280x720 coordinates). A cursor partly off
    screen is clipped; one entirely off screen draws nothing."""
    height, width = frame.shape[:2]
    if (height, width) != NATIVE_HW:
        raise ValueError(f"the cursor sprite is defined at {NATIVE_HW}, got a frame of {(height, width)}")
    rgb, alpha = _cursor_sprite()
    px = int(x * width / RECORDER_HW[1]) - CURSOR_HOTSPOT
    py = int(y * height / RECORDER_HW[0]) - CURSOR_HOTSPOT
    x0, y0 = max(px, 0), max(py, 0)
    x1, y1 = min(px + rgb.shape[1], width), min(py + rgb.shape[0], height)
    if x1 <= x0 or y1 <= y0:
        return
    a = alpha[y0 - py : y1 - py, x0 - px : x1 - px]
    c = rgb[y0 - py : y1 - py, x0 - px : x1 - px]
    frame[y0:y1, x0:x1] = (a * c + (1 - a) * frame[y0:y1, x0:x1]).astype(np.uint8)


def _parse_cursor_line(
    raw: bytes, jsonl_path, gui_open: np.ndarray, mouse_xy: np.ndarray, slot: int
) -> None:
    line = json.loads(raw)
    if not isinstance(line, dict):
        raise ValueError(f"{jsonl_path}: recorder line is not a JSON object")
    gui_open[slot] = bool(line.get("isGuiOpen", False))
    mouse = line.get("mouse")
    if mouse is None:
        mouse = {}
    elif not isinstance(mouse, dict):
        raise ValueError(f"{jsonl_path}: recorder mouse field is not a JSON object")
    x, y = mouse.get("x", np.nan), mouse.get("y", np.nan)
    mouse_xy[slot] = (np.nan if x is None else float(x), np.nan if y is None else float(y))


def read_cursor_states(jsonl_path, start: int, length: int) -> tuple[np.ndarray, np.ndarray]:
    """The recorder lines of video frames `[start, start + length)` -> (`gui_open [length]` bool,
    `mouse_xy [length, 2]` float32 in recorder coordinates). Only these two fields are parsed.

    Raises `ValueError` when the file does not cover the frames (only the terminal frame may reuse
    the last line), and when a GUI-open frame has no finite mouse position: a GUI frame without its
    cursor would be silently wrong, so the clip is unusable."""
    if start < 0 or length < 1:
        raise ValueError(f"invalid cursor frame range: start={start}, length={length}")
    gui_open = np.zeros(length, dtype=bool)
    mouse_xy = np.zeros((length, 2), dtype=np.float32)
    end = start + length
    last_raw: bytes | None = None
    filled = 0
    line_count = 0
    with open(jsonl_path, "rb") as handle:
        for raw in handle:
            line_index = line_count
            line_count += 1
            if start <= line_index < end:
                last_raw = raw
                _parse_cursor_line(raw, jsonl_path, gui_open, mouse_xy, line_index - start)
                filled += 1
                if filled == length:
                    break
            elif line_index < start:
                last_raw = raw
    if filled < length:
        if filled == length - 1 and last_raw is not None and line_count == end - 1:
            _parse_cursor_line(last_raw, jsonl_path, gui_open, mouse_xy, length - 1)
        else:
            raise ValueError(f"{jsonl_path}: {line_count} recorder lines do not cover frames [{start}, {end})")
    if (gui_open & ~np.isfinite(mouse_xy).all(axis=-1)).any():
        raise ValueError(f"{jsonl_path}: a GUI-open frame in [{start}, {end}) has no finite mouse position")
    return gui_open, mouse_xy


def render_native(frames: Tensor, gui_open: np.ndarray, mouse_xy: np.ndarray) -> Tensor:
    """Steps 1 and 2 on native frames, in place: the hotbar, then the cursor on GUI-open frames.

    Args:
        frames: CPU uint8 `[T, 360, 640, 3]`.
        gui_open, mouse_xy: `read_cursor_states` of exactly these frames.
    """
    _check_native(frames)
    if gui_open.shape != (len(frames),) or mouse_xy.shape != (len(frames), 2):
        raise ValueError(f"cursor states {gui_open.shape} / {mouse_xy.shape} do not align with {len(frames)} frames")
    frames = enlarge_bottom(frames, HOTBAR_SCALE)
    pixels = frames.numpy()
    for index in np.flatnonzero(gui_open):
        composite_cursor(pixels[index], float(mouse_xy[index, 0]), float(mouse_xy[index, 1]))
    return frames


def resize_to_model(frames: Tensor, model_hw: tuple[int, int]) -> Tensor:
    """Step 3: uint8 `[T, H, W, 3]` -> uint8 `[T, *model_hw, 3]`, bilinear with antialiasing, rounded."""
    parts = []
    for chunk in frames.split(RESIZE_CHUNK_FRAMES):
        pixels = chunk.moveaxis(-1, 1).float()  # [t, 3, H, W] fp32 in [0, 255]
        pixels = F.interpolate(pixels, size=model_hw, mode="bilinear", align_corners=False, antialias=True)
        parts.append(pixels.round_().clamp_(0, 255).to(torch.uint8).moveaxis(1, -1))
    return torch.cat(parts)


def render_clip(frames: Tensor, jsonl_path, start: int, *, model_hw: tuple[int, int]) -> Tensor:
    """The three steps for a decoded crop that starts at video frame `start`:
    native uint8 `[T, 360, 640, 3]` (changed in place) -> uint8 `[T, *model_hw, 3]`."""
    gui_open, mouse_xy = read_cursor_states(jsonl_path, start, len(frames))
    return resize_to_model(render_native(frames, gui_open, mouse_xy), model_hw)


def _check_native(frames: Tensor) -> None:
    if frames.device.type != "cpu" or frames.dtype != torch.uint8 or tuple(frames.shape[1:]) != (*NATIVE_HW, 3):
        raise ValueError(
            f"expected native CPU uint8 [T, {NATIVE_HW[0]}, {NATIVE_HW[1]}, 3], got {frames.dtype} "
            f"{[*frames.shape]} on {frames.device}"
        )
