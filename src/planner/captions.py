# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import math
from dataclasses import dataclass


def _validate_text(name: str, value: str | None) -> None:
    if value is None:
        return
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string or None, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must be non-empty when supplied")


def _validate_seconds(name: str, value: float | None) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number or None, got {value!r}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative, got {value!r}")


@dataclass(frozen=True)
class GlobalCaption:
    """One video's global text block, in ``prefix -> resume -> postfix`` order.

    ``prefix`` and ``postfix`` are caller-written strings. ``resume_s`` is a convenience clock;
    the renderer owns its fixed sentence and timestamp format. Each component is independently
    optional, and ``GlobalCaption()`` is the metadata-only global block.
    """

    prefix: str | None = None
    resume_s: float | None = None
    postfix: str | None = None

    def __post_init__(self) -> None:
        _validate_text("prefix", self.prefix)
        _validate_seconds("resume_s", self.resume_s)
        _validate_text("postfix", self.postfix)


@dataclass(frozen=True)
class WindowCaption:
    """One generator window's optional time range and optional merged semantic caption.

    Explicit endpoints are caller content and are kept even when their difference is not the
    window duration. When exactly one endpoint is absent, ``resolve_span`` infers it from that
    duration. ``WindowCaption()`` is the metadata-only window block.
    """

    start_s: float | None = None
    end_s: float | None = None
    caption: str | None = None

    def __post_init__(self) -> None:
        _validate_seconds("start_s", self.start_s)
        _validate_seconds("end_s", self.end_s)
        _validate_text("caption", self.caption)
        if self.start_s is not None and self.end_s is not None and self.end_s < self.start_s:
            raise ValueError(f"window time ends before it starts: {self.start_s} -> {self.end_s}")

    def resolve_span(self, duration_s: float) -> tuple[float, float] | None:
        """Resolve the optional time range using the tensor-derived window duration."""
        if isinstance(duration_s, bool) or not isinstance(duration_s, (int, float)):
            raise TypeError(f"duration_s must be a real number, got {duration_s!r}")
        if not math.isfinite(duration_s) or duration_s <= 0:
            raise ValueError(f"duration_s must be finite and positive, got {duration_s!r}")

        if self.start_s is None and self.end_s is None:
            return None
        if self.start_s is None:
            assert self.end_s is not None
            start_s = self.end_s - duration_s
            if start_s < 0:
                raise ValueError(
                    f"end_s={self.end_s} is earlier than the window duration {duration_s}; "
                    f"the inferred start_s={start_s} would be negative"
                )
            return start_s, float(self.end_s)
        if self.end_s is None:
            return float(self.start_s), self.start_s + duration_s
        return float(self.start_s), float(self.end_s)
