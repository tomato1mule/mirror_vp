# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

from dataclasses import dataclass

from torch import Tensor

from ..captions import GlobalCaption, WindowCaption


@dataclass(frozen=True)
class PredictionWindow:
    """One denoising window `[start_lf, start_lf + num_lf)` seeing up to `context_lf` preceding clean LFs
    (clamped at LF 0 when `start_lf < context_lf`; `context_lf = 0` is unconditional of clean history).
    LF 0 corresponds to pixel frame 0 alone; LF `k >= 1` covers `temporal_stride` pixel frames."""

    start_lf: int
    num_lf: int
    context_lf: int
    # Optional clock values and one optional semantic string, as the caller drew them.
    # `WindowCaption()` is the metadata-only caption: the unconditional branch.
    caption: WindowCaption = WindowCaption()
    # Caller-declared supervision policy: whether this window's denoising error is a target of the
    # likelihood estimator. Never inferred from the caption or from the order of the windows.
    distill_likelihood: bool = False

    def __post_init__(self):
        assert self.start_lf >= 0, f"start_lf={self.start_lf} must be >= 0"
        assert self.num_lf >= 1, f"num_lf={self.num_lf} must be >= 1"
        assert self.context_lf >= 0, f"context_lf={self.context_lf} must be >= 0"
        assert isinstance(self.distill_likelihood, bool), (
            f"distill_likelihood must be bool, got {type(self.distill_likelihood).__name__}"
        )

    @property
    def end_lf(self) -> int:
        """One past the last denoised latent frame."""
        return self.start_lf + self.num_lf


@dataclass(eq=False, frozen=True)
class VideoSample:
    """One video and the windows to predict over it.

    `frames` is either pixels, uint8 `[1 + temporal_stride * n, H, W, 3]`, or already-encoded
    latents, floating `[n + 1, h, w, latent_channels]`. Both are channel-last; the dtype says which.
    """

    frames: Tensor
    windows: tuple[PredictionWindow, ...]
    caption: GlobalCaption = GlobalCaption()  # read by the clean stream of this video only

    def __post_init__(self):
        assert isinstance(self.windows, tuple), f"windows must be a tuple, got {type(self.windows).__name__}"


def latent_frame_end_s(lf: int, *, fps: float, temporal_stride: int) -> float:
    """When latent frame `lf` ends, in seconds from the video's first frame. LF 0 is the first pixel
    frame alone and ends at 0; LF f >= 1 ends at `temporal_stride * f / fps`."""
    assert lf >= 0, f"lf={lf} must be >= 0"
    return temporal_stride * lf / fps


def window_seconds(window: PredictionWindow, *, fps: float, temporal_stride: int) -> tuple[float, float]:
    """A window's span in video-relative seconds: it starts where the latent frame before it ends
    (at 0 for a window that starts at LF 0) and ends where its last latent frame ends. Add the
    video's own offset to move the span into another clock; that offset is the caller's to know."""
    start_s = latent_frame_end_s(max(window.start_lf - 1, 0), fps=fps, temporal_stride=temporal_stride)
    return start_s, latent_frame_end_s(window.end_lf - 1, fps=fps, temporal_stride=temporal_stride)
