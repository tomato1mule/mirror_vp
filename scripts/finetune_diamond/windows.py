# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from mirror_vp.planner.trainer.windows import PredictionWindow

PIECE_MAX_LF = 20  # the longest piece of the pretraining sampler: 4 s at 20 fps
SUBGOAL_PIECE_MIN_LF, SUBGOAL_PIECE_MAX_LF = 2, 10  # the subgoal sampler's windows: 0.4-2.0 s
N_COVERS = 2
CONTEXT_LF = 40  # 8 s of clean history per window


@dataclass(frozen=True)
class SampledWindows(Sequence[PredictionWindow]):
    """The windows of one clip and, aligned with them, the index of the cover each belongs to."""

    windows: tuple[PredictionWindow, ...]
    cover_indices: tuple[int, ...]

    def __post_init__(self):
        if len(self.windows) != len(self.cover_indices):
            raise ValueError(f"{len(self.windows)} windows, {len(self.cover_indices)} cover indices")

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index):
        return self.windows[index]


def sample_windows(
    *,
    n_lf: int,
    rng: torch.Generator,
    piece_max_lf: int = PIECE_MAX_LF,
    n_covers: int = N_COVERS,
    context_lf: int = CONTEXT_LF,
) -> SampledWindows:
    """`n_covers` independent exact covers of LF 1..`n_lf`, drawn from `rng` (a CPU generator)."""
    if n_lf < 1 or piece_max_lf < 1 or n_covers < 1 or context_lf < 0:
        raise ValueError(f"invalid geometry: {n_lf=}, {piece_max_lf=}, {n_covers=}, {context_lf=}")
    windows: list[PredictionWindow] = []
    cover_indices: list[int] = []

    def emit(start_lf: int, num_lf: int, cover: int) -> None:
        windows.append(PredictionWindow(start_lf=start_lf, num_lf=num_lf, context_lf=context_lf))
        cover_indices.append(cover)

    for cover in range(n_covers):
        lengths: list[int] = []
        for low in range(1, n_lf + 1, piece_max_lf):
            base = min(piece_max_lf, n_lf + 1 - low)
            cut = int(torch.randint(0, base + 1, (), generator=rng))
            lengths += [piece for piece in (cut, base - cut) if piece > 0]
        shift = int(torch.randint(0, n_lf, (), generator=rng))
        laid_out = 0
        for index in torch.randperm(len(lengths), generator=rng).tolist():
            start = (laid_out + shift) % n_lf + 1
            overhang = start + lengths[index] - (n_lf + 1)
            if overhang <= 0:
                emit(start, lengths[index], cover)
            else:  # the piece crosses LF n: its tail wraps to LF 1
                emit(start, lengths[index] - overhang, cover)
                emit(1, overhang, cover)
            laid_out += lengths[index]
        assert laid_out == n_lf, f"cover {cover} laid out {laid_out} latent frames, the clip has {n_lf}"
    return SampledWindows(tuple(windows), tuple(cover_indices))


def sample_subgoal_windows(
    *,
    n_lf: int,
    rng: torch.Generator,
    piece_min_lf: int = SUBGOAL_PIECE_MIN_LF,
    piece_max_lf: int = SUBGOAL_PIECE_MAX_LF,
    n_covers: int = N_COVERS,
    context_lf: int = CONTEXT_LF,
) -> SampledWindows:
    """`n_covers` independent exact covers of LF 1..`n_lf` by windows of `piece_min_lf` to
    `piece_max_lf` latent frames, drawn from `rng` (a CPU generator)."""
    # Every remainder above `piece_max_lf` must leave a tileable option: `piece_max_lf + 1 >= 2 * piece_min_lf`.
    if (
        not 1 <= piece_min_lf <= piece_max_lf <= n_lf
        or piece_max_lf + 1 < 2 * piece_min_lf
        or n_covers < 1
        or context_lf < 0
    ):
        raise ValueError(f"invalid geometry: {n_lf=}, {piece_min_lf=}, {piece_max_lf=}, {n_covers=}, {context_lf=}")
    windows: list[PredictionWindow] = []
    cover_indices: list[int] = []
    for cover in range(n_covers):
        lengths: list[int] = []
        remaining = n_lf
        while remaining > piece_max_lf:
            options = [k for k in range(piece_min_lf, piece_max_lf + 1) if remaining - k >= piece_min_lf]
            length = options[int(torch.randint(len(options), (), generator=rng))]
            lengths.append(length)
            remaining -= length
        lengths.append(remaining)
        start = 1
        for index in torch.randperm(len(lengths), generator=rng).tolist():
            windows.append(PredictionWindow(start_lf=start, num_lf=lengths[index], context_lf=context_lf))
            cover_indices.append(cover)
            start += lengths[index]
        assert start == n_lf + 1, f"cover {cover} laid out {start - 1} latent frames, the clip has {n_lf}"
    return SampledWindows(tuple(windows), tuple(cover_indices))
