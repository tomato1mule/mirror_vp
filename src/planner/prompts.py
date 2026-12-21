# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import json
import math

from pydantic import BaseModel, ConfigDict

from .captions import GlobalCaption, WindowCaption

_STRICT = ConfigDict(extra="forbid")


class Action(BaseModel):
    model_config = _STRICT
    time: str | None = None
    description: str | None = None


class Resolution(BaseModel):
    model_config = _STRICT
    H: int
    W: int


class WindowPrompt(BaseModel):
    # Field declaration order must match Cosmos3's StructuredCaption order (`context` -> `actions` ->
    # `temporal_caption` -> `resolution` -> `aspect_ratio` -> `duration` -> `fps`), serialized with
    # default `json.dumps` spacing (`", "`, `": "`) so tokenization matches pretraining.
    # Two intentional sub-second adaptations: `duration` carries 1 decimal ("2.4s" so <1s windows do not
    # collapse to "0s") and action spans use 1-decimal "M:SS.d" timestamps. Metadata fields are always
    # retained (acting as the attention sink and unconditional CFG branch).
    model_config = _STRICT

    context: str | None = None  # global semantics when no resume clock is present
    actions: list[Action] | None = None  # single window action with optional time span and/or description
    temporal_caption: str | None = None  # ordered global text when a resume clock is present
    resolution: Resolution
    aspect_ratio: str
    duration: str  # e.g. "32.0s" / "2.4s" (one decimal)
    fps: int


def to_prompt(prompt: WindowPrompt) -> str:
    # Default spaced json.dumps separators are intentional: compact separators alter the pretrained token stream.
    return json.dumps(prompt.model_dump(exclude_none=True, mode="json"), ensure_ascii=False)


def mmss(seconds: float) -> str:
    """Seconds -> the dialect's "M:SS.d". Round to tenths FIRST, then split: formatting
    seconds%60 directly rounds 59.95 up to "M:60.0" without carrying the minute."""
    tenths = round(seconds * 10)
    return f"{tenths // 600}:{(tenths % 600) / 10:04.1f}"


def global_caption_fields(caption: GlobalCaption) -> tuple[str | None, str | None]:
    """Return ``(context, temporal_caption)`` for the ordered global components."""
    parts = []
    if caption.prefix is not None:
        parts.append(caption.prefix.strip())
    if caption.resume_s is not None:
        parts.append(f"The clip resumes at {mmss(caption.resume_s)}.")
    if caption.postfix is not None:
        parts.append(caption.postfix.strip())
    joined = " ".join(parts) or None
    return (joined, None) if caption.resume_s is None else (None, joined)


def window_time(span_s: tuple[float, float]) -> str:
    """Render one resolved window range in the shared timestamp dialect."""
    start_s, end_s = span_s
    return f"{mmss(start_s)}-{mmss(end_s)}"


def _metadata(*, duration_s: float, frame_hw: tuple[int, int], fps: float) -> dict:
    """Every metadata field, derived, never taken from a caption (which would be free to disagree
    with the tensors)."""
    height, width = frame_hw
    divisor = math.gcd(width, height)
    return {
        "resolution": Resolution(H=height, W=width),
        "aspect_ratio": f"{width // divisor},{height // divisor}",
        "duration": f"{duration_s:.1f}s",
        "fps": round(fps),
    }


# ===================================================================================================
# The two blocks.
# ===================================================================================================
def global_prompt_text(
    caption: GlobalCaption, *, duration_s: float, frame_hw: tuple[int, int], fps: float, with_content: bool = True
) -> str:
    """The text of a video's global block. `duration_s` is the duration of the video's clean
    stream; `with_content=False` is the metadata-only form."""
    context, temporal_caption = global_caption_fields(caption) if with_content else (None, None)
    return to_prompt(
        WindowPrompt(
            context=context,
            temporal_caption=temporal_caption,
            **_metadata(duration_s=duration_s, frame_hw=frame_hw, fps=fps),
        )
    )


def window_prompt_text(
    caption: WindowCaption,
    *,
    duration_s: float,
    frame_hw: tuple[int, int],
    fps: float,
    with_caption: bool = True,
    with_time: bool = True,
) -> str:
    """The text of one window's block: one Action whose time and description are each optional.
    `duration_s` is the window's duration; `with_caption=False` drops the semantic caption,
    `with_time=False` the clock, and both together give the metadata-only form."""
    resolved_span = caption.resolve_span(duration_s)
    description = caption.caption.strip() if with_caption and caption.caption is not None else None
    time = window_time(resolved_span) if with_time and resolved_span is not None else None
    actions = None
    if time is not None or description is not None:
        actions = [Action(time=time, description=description)]
    return to_prompt(WindowPrompt(actions=actions, **_metadata(duration_s=duration_s, frame_hw=frame_hw, fps=fps)))
