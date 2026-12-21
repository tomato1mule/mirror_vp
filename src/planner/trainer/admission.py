# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

from collections.abc import Sequence
from dataclasses import dataclass

from .config import BudgetConfig
from .windows import PredictionWindow


@dataclass(frozen=True)
class VideoGeometry:
    """What admission knows about one sample before it is encoded."""

    n_latent_frames: int  # latent frames the sample's `frames` can supply: LF [0, n_latent_frames)
    tokens_per_lf: int
    windows: tuple[PredictionWindow, ...]


@dataclass(frozen=True)
class AdmittedVideo:
    """What one sample costs. `Admission.videos[v]` is the caller's sample `v`."""

    n_clean_lf: int  # the clean stream is LF [0, n_clean_lf)
    n_latent_frames: int  # latent frames to encode: LF [0, n_latent_frames)
    tokens_per_lf: int
    target_lf: int  # target latent frames, summed over the windows

    @property
    def clean_tokens(self) -> int:
        return self.n_clean_lf * self.tokens_per_lf

    @property
    def target_tokens(self) -> int:
        return self.target_lf * self.tokens_per_lf


@dataclass(frozen=True)
class PackReceipt:
    """How full the budget of one step is."""

    videos: int
    windows: int
    latent_frames_unused: int  # latent frames the caller supplied that lie after a video's last window
    clean_tokens_used: int
    clean_tokens_budget: int
    target_tokens_used: int
    target_tokens_budget: int

    @property
    def clean_fill(self) -> float:
        return self.clean_tokens_used / self.clean_tokens_budget if self.clean_tokens_budget else 0.0

    @property
    def target_fill(self) -> float:
        return self.target_tokens_used / self.target_tokens_budget


@dataclass(frozen=True)
class Admission:
    videos: tuple[AdmittedVideo, ...]  # one per sample, in the caller's order
    receipt: PackReceipt


def admit(videos: Sequence[VideoGeometry], budget: BudgetConfig) -> Admission:
    if not videos:
        raise ValueError("a step needs at least one sample: every rank passes at least one video with a window")
    admitted: list[AdmittedVideo] = []
    clean_tokens = 0
    target_tokens = 0
    for index, video in enumerate(videos):
        assert video.tokens_per_lf >= 1, f"samples[{index}]: tokens_per_lf={video.tokens_per_lf}"
        if not video.windows:
            raise ValueError(f"samples[{index}] has no window: a video without a prediction window trains nothing")
        for window_index, window in enumerate(video.windows):
            if window.end_lf > video.n_latent_frames:
                raise ValueError(
                    f"samples[{index}].windows[{window_index}]: latent frames [{window.start_lf}, {window.end_lf}) "
                    f"reach past the video's {video.n_latent_frames} latent frames"
                )
        n_latent_frames = max(window.end_lf for window in video.windows)
        n_clean_lf = n_latent_frames - 1
        target_lf = sum(window.num_lf for window in video.windows)
        if n_clean_lf > budget.max_video_lf:
            raise ValueError(
                f"samples[{index}]: its windows reach latent frame {n_latent_frames}, a clean stream of {n_clean_lf} "
                f"latent frames; one video holds at most max_video_lf={budget.max_video_lf}. Nothing is cut: pass "
                "a shorter video or windows that end earlier"
            )
        clean_tokens += n_clean_lf * video.tokens_per_lf
        if clean_tokens > budget.max_clean_tokens:
            raise ValueError(
                f"samples[{index}]: the clean streams of samples[0..{index}] need {clean_tokens} tokens, the clean "
                f"budget holds {budget.max_clean_tokens} (this video: {n_clean_lf} latent frames of "
                f"{video.tokens_per_lf} tokens). Nothing is cut: pass videos that fit together"
            )
        target_tokens += target_lf * video.tokens_per_lf
        if target_tokens > budget.max_target_tokens:
            raise ValueError(
                f"samples[{index}]: the windows of samples[0..{index}] need {target_tokens} target tokens, the target "
                f"budget holds {budget.max_target_tokens} (this video: {target_lf} target latent frames of "
                f"{video.tokens_per_lf} tokens). Nothing is cut: pass windows that fit together"
            )
        admitted.append(
            AdmittedVideo(
                n_clean_lf=n_clean_lf,
                n_latent_frames=n_latent_frames,
                tokens_per_lf=video.tokens_per_lf,
                target_lf=target_lf,
            )
        )

    return Admission(
        videos=tuple(admitted),
        receipt=PackReceipt(
            videos=len(videos),
            windows=sum(len(video.windows) for video in videos),
            latent_frames_unused=sum(
                given.n_latent_frames - kept.n_latent_frames for given, kept in zip(videos, admitted, strict=True)
            ),
            clean_tokens_used=clean_tokens,
            clean_tokens_budget=budget.max_clean_tokens,
            target_tokens_used=target_tokens,
            target_tokens_budget=budget.max_target_tokens,
        ),
    )
