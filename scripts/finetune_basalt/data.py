# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

# Episodes ending with Escape on the final recorder row are demonstrator-declared completions and
# are extended by GRAY_TAIL_FRAMES (3.0 s) so the planner learns to generate a termination tail.

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import av
import torch
from torch import Tensor
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from scripts.finetune_basalt.rendering import append_gray_tail, render_clip

FPS = 20.0
MIN_EPISODE_LF = 25
MIN_CLIP_LF = 25
GRAY_TAIL_FRAMES = 60  # 3.0 s after a declared ending
OVERRUN_PROBABILITY = 0.10  # how often a declared episode's clip may run off the end of its video
ESCAPE_KEY = "key.keyboard.escape"
MAX_CONSECUTIVE_FAILURES = 200
# Every way a drawn episode can turn out unusable. A FIXED tuple: the script logs one fraction per
# reason through a cross-rank reduce, which needs the same keys on every rank.
SKIP_REASONS = ("video_decode", "sidecar_corrupt", "too_short")
# Errors one corrupt or odd mp4 can raise.
DECODE_ERRORS = (av.error.FFmpegError, OSError, ValueError, IndexError, ZeroDivisionError, EOFError)

LOADER_STATE_VERSION = 2
_RECORDER_TAIL_BYTES = 8192  # recorder lines run a few hundred bytes; the last one fits many times


# ===============================================================================================
# Decoding and the recorder file.
# ===============================================================================================
def frame_count(path) -> int:
    """Frame count from the container metadata, without decoding; 0 when the container has none."""
    with av.open(str(path)) as container:
        return container.streams.video[0].frames or 0


def read_clip(path, start: int, length: int) -> Tensor:
    """Decode frames `[start, start + length)` -> uint8 `[length, H, W, 3]` RGB.

    Seeks to the keyframe at or before `start` and decodes forward, so only that group of pictures
    and the crop are read, never the whole file. Raises `ValueError` when fewer frames decode."""
    if length < 1:
        raise ValueError(f"clip length must be positive, got {length}")
    out: Tensor | None = None
    written = 0
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        if get_worker_info() is not None:
            stream.thread_count = 1
        fps = stream.average_rate
        if fps is None or fps <= 0:
            raise ValueError(f"{path}: missing video frame rate")
        container.seek(int(start / fps / stream.time_base), stream=stream, backward=True)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            index = round(float(frame.pts * stream.time_base * fps))  # the frame's index (constant rate)
            if index < start:
                continue
            if index >= start + length:
                break
            arr = frame.to_ndarray(format="rgb24")
            if out is None:
                out = torch.empty((length, *arr.shape), dtype=torch.uint8)
            out[written] = torch.from_numpy(arr)
            written += 1
            if written == length:
                break
    if out is None or written < length:
        raise ValueError(f"decoded {written} < {length} frames at start={start} from {path}")
    return out


def ends_with_escape(jsonl_path) -> bool:
    """Whether the recorder file's FINAL line holds Escape: the demonstrator's declared ending. Reads
    the file's tail only, expanding if the last line exceeds `_RECORDER_TAIL_BYTES`. Raises
    `ValueError` on an empty or byte-corrupt tail (the episode is unusable); a line without
    `keyboard.keys` is a schema break and raises `KeyError`, which stops the run rather than reading
    as an undeclared ending."""
    with open(jsonl_path, "rb") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        if size == 0:
            raise ValueError(f"empty recorder file: {jsonl_path}")
        chunk = _RECORDER_TAIL_BYTES
        while True:
            pos = max(0, size - chunk)
            handle.seek(pos)
            buf = handle.read(size - pos)
            # Strip trailing newlines; once a newline precedes the final line (or we reached BOF),
            # lines[-1] is guaranteed to be the complete final line.
            trimmed = buf.rstrip(b"\r\n")
            if pos == 0 or b"\n" in trimmed:
                lines = trimmed.splitlines()
                break
            chunk *= 2
    if not lines:
        raise ValueError(f"empty recorder file: {jsonl_path}")
    doc = json.loads(lines[-1])
    if not isinstance(doc, dict):
        raise ValueError(f"recorder tail is not a JSON object: {jsonl_path}")
    return ESCAPE_KEY in doc["keyboard"]["keys"]


# ===============================================================================================
# Episodes.
# ===============================================================================================
def list_episodes(episode_dir) -> list[str]:
    """The stems of every `<stem>.mp4` in `episode_dir` with a recorder file beside it, sorted."""
    root = Path(episode_dir)
    episodes = sorted(path.stem for path in root.glob("*.mp4") if path.with_suffix(".jsonl").is_file())
    if not episodes:
        raise ValueError(f"no (mp4, jsonl) pair under {root}")
    return episodes


@dataclass(frozen=True)
class ClipGeometry:
    """One clip of the gray-extended episode in pixel frames (`clip_frames == 1 + 4n`; the real-to-gray
    boundary may land on any latent-frame phase). `StepLoader` holds overrunning multi-clip draws intact
    for the next step so declared-ending gray tails are not truncated."""

    start: int  # first recorded pixel frame
    real_frames: int  # recorded pixel frames in the clip
    gray_frames: int  # appended gray tail frames (0 when clip does not reach declared ending)
    may_overrun: bool  # draw took the 10% overrun arm allowing clips to run off the video end
    short_episode: bool  # entire extended episode fits in a single clip

    @property
    def long_episode(self) -> bool:
        return not self.short_episode

    @property
    def clip_frames(self) -> int:
        return self.real_frames + self.gray_frames


def sample_clip_geometry(
    n_frames: int,
    *,
    ends_with_escape: bool,
    max_clip_lf: int,
    temporal_stride: int,
    rng: torch.Generator,
    min_episode_lf: int = MIN_EPISODE_LF,
) -> ClipGeometry | None:
    budget_frames = 1 + temporal_stride * max_clip_lf
    min_real_frames = 1 + temporal_stride * min_episode_lf
    if budget_frames < min_real_frames + GRAY_TAIL_FRAMES:
        # A whole clip that ends with the tail would hold less footage than the episode floor.
        raise ValueError(
            f"max_clip_lf={max_clip_lf} cannot hold the floor's {min_real_frames} real frames and the "
            f"{GRAY_TAIL_FRAMES}-frame tail"
        )
    if (n_frames - 1) // temporal_stride < min_episode_lf:
        return None
    extended = n_frames + (GRAY_TAIL_FRAMES if ends_with_escape else 0)
    whole_clip = min(budget_frames, 1 + temporal_stride * ((extended - 1) // temporal_stride))
    may_overrun = ends_with_escape and float(torch.rand((), generator=rng)) < OVERRUN_PROBABILITY
    if may_overrun:  # past the last whole-clip start, while the floor's worth of footage remains
        max_start = min(extended - (1 + GRAY_TAIL_FRAMES), n_frames - min_real_frames)
    else:
        max_start = extended - whole_clip
    start = int(torch.randint(max_start + 1, (), generator=rng))
    clip_frames = min(whole_clip, 1 + temporal_stride * ((extended - start - 1) // temporal_stride))
    real_frames = min(clip_frames, n_frames - start)
    assert real_frames >= min_real_frames, (n_frames, ends_with_escape, start, clip_frames, real_frames)
    return ClipGeometry(
        start=start,
        real_frames=real_frames,
        gray_frames=clip_frames - real_frames,
        may_overrun=may_overrun,
        short_episode=extended <= budget_frames,
    )


# ===============================================================================================
# One clip.
# ===============================================================================================
@dataclass(frozen=True)
class Clip:
    frames: Tensor  # uint8 [1 + temporal_stride * n, H, W, 3] at the model's frame size, on the CPU
    info: dict  # where it came from and how it was drawn; plain values


@dataclass(frozen=True)
class Corpus:
    """What a worker needs to turn an episode into a clip; plain, picklable values."""

    episode_dir: str  # `<data_root>/<task>`
    model_hw: tuple[int, int]


def draw_geometry(
    corpus: Corpus, episode: str, generator: torch.Generator, *, max_clip_lf: int, temporal_stride: int
) -> tuple[ClipGeometry, int, bool] | str:
    """-> (the clip of `episode` drawn from `generator`, the recording's frame count, its declared
    ending), or the skip reason. Reads the container's frame count and the recorder file's tail;
    decodes nothing."""
    mp4 = Path(corpus.episode_dir, f"{episode}.mp4")
    try:
        n_frames = frame_count(mp4)
    except DECODE_ERRORS:
        return "video_decode"
    if n_frames <= 0:  # no frame count in the container: a container defect, not a short episode
        return "video_decode"
    try:
        declared = ends_with_escape(mp4.with_suffix(".jsonl"))
    except (ValueError, OSError):  # a byte-corrupt or unreadable tail is skipped and counted, never repaired
        return "sidecar_corrupt"
    geometry = sample_clip_geometry(
        n_frames, ends_with_escape=declared, max_clip_lf=max_clip_lf, temporal_stride=temporal_stride, rng=generator
    )
    return "too_short" if geometry is None else (geometry, n_frames, declared)


def load_clip(corpus: Corpus, episode: str, geometry: ClipGeometry) -> Clip | str:
    """Decode and render the real frames of `geometry`, then append its gray frames; or return the
    skip reason (one of `SKIP_REASONS`) when the episode is unusable."""
    mp4 = Path(corpus.episode_dir, f"{episode}.mp4")
    try:
        frames = read_clip(mp4, geometry.start, geometry.real_frames)  # [real, 360, 640, 3] uint8
    except DECODE_ERRORS:
        return "video_decode"
    # A byte-corrupt recorder file is a corpus defect of the same class as an undecodable mp4: the
    # clip is unusable. It is skipped and counted, never repaired (`errors="replace"` would turn
    # corruption into plausible cursor positions).
    try:
        frames = render_clip(frames, mp4.with_suffix(".jsonl"), geometry.start, model_hw=corpus.model_hw)
    except (ValueError, OSError):
        return "sidecar_corrupt"
    frames = append_gray_tail(frames, geometry.gray_frames)
    info = {
        "episode": episode,
        "task": Path(corpus.episode_dir).name,
        "start": geometry.start,  # the clip's first recorded frame
        "start_s": geometry.start / FPS,  # on the episode's clock
        "n_frames": geometry.clip_frames,
        "real_frames": geometry.real_frames,
        "gray_frames": geometry.gray_frames,
        "may_overrun": geometry.may_overrun,
        "short_episode": geometry.short_episode,
        "long_episode": geometry.long_episode,
    }
    return Clip(frames=frames, info=info)


# ===============================================================================================
# The stream.
# ===============================================================================================
def worker_seed(seed: int, job_name: str, rank: int, worker: int, start_step: int) -> int:
    """A 63-bit seed that is a function of these five values alone. `start_step` is the step at which
    the stream began: a stream that begins at another step of the same job (a checkpoint that carries
    no loader state) is another stream, and never the stream of step 0 again. The job name enters so
    that a run forked into a new job directory draws a new data order. A resume restores the saved
    state of the stream it continues, with the step that stream began at."""
    digest = hashlib.sha256(f"basalt.data/{seed}/{job_name}/{rank}/{worker}/{start_step}".encode()).digest()
    return int.from_bytes(digest[:8], "little") & (2**63 - 1)


class ClipStream(IterableDataset):
    """An endless stream of `(frames, info)` from one logical worker per DataLoader worker."""

    def __init__(self, corpus: Corpus, episodes: list[str], *, max_clip_lf: int, temporal_stride: int, state: dict):
        super().__init__()
        if not episodes:
            raise ValueError("no episode to draw from")
        self.corpus, self.episodes, self.state = corpus, episodes, state
        self.max_clip_lf, self.temporal_stride = max_clip_lf, temporal_stride

    def _draw(self, generator: torch.Generator) -> Clip | str:
        episode = self.episodes[int(torch.randint(len(self.episodes), (), generator=generator))]
        drawn = draw_geometry(
            self.corpus, episode, generator, max_clip_lf=self.max_clip_lf, temporal_stride=self.temporal_stride
        )
        if isinstance(drawn, str):
            return drawn
        geometry, n_frames, declared = drawn
        clip = load_clip(self.corpus, episode, geometry)
        if isinstance(clip, str):
            return clip
        return Clip(frames=clip.frames, info={**clip.info, "n_frames_native": n_frames, "ends_with_escape": declared})

    def __iter__(self):
        worker_info = get_worker_info()
        n_workers = 1 if worker_info is None else worker_info.num_workers
        physical = 0 if worker_info is None else worker_info.id
        if n_workers != len(self.state["worker_states"]):
            raise ValueError(f"{n_workers} workers run a stream saved with {len(self.state['worker_states'])}")
        worker = (self.state["next_worker"] + physical) % n_workers
        generator = torch.Generator().manual_seed(
            worker_seed(
                self.state["seed"], self.state["job_name"], self.state["rank"], worker, self.state["start_step"]
            )
        )
        if self.state["worker_states"][worker] is not None:
            generator.set_state(self.state["worker_states"][worker])
        skips, failures = dict.fromkeys(SKIP_REASONS, 0), 0
        while True:
            clip = self._draw(generator)
            if isinstance(clip, str):
                skips[clip] += 1
                failures += 1
                if failures >= MAX_CONSECUTIVE_FAILURES:
                    raise RuntimeError(f"{failures} consecutive unusable episodes: the data path is broken")
                continue
            failures = 0
            info = {**clip.info, "skips": skips, "_worker": worker, "_worker_state": generator.get_state()}
            skips = dict.fromkeys(SKIP_REASONS, 0)
            yield clip.frames, info


@dataclass
class StepLoader:
    batches: object
    frames_per_step: int
    min_clip_lf: int
    temporal_stride: int
    state: dict
    _held: tuple[Tensor, dict] | None = None

    def next_step(self) -> list[Clip]:
        clips: list[Clip] = []
        remaining = self.frames_per_step
        while remaining >= self.min_clip_lf:
            if self._held is not None:
                frames, info = self._held
                self._held = None
            else:
                frames, info = next(self.batches)
            n_lf = (frames.shape[0] - 1) // self.temporal_stride
            if n_lf > remaining:
                if clips:  # hold the overflowing clip intact for the next step; commit only on delivery
                    self._held = (frames, info)
                    break
                n_frames = 1 + self.temporal_stride * remaining
                info = {
                    **info,
                    "n_frames": n_frames,
                    "real_frames": min(info["real_frames"], n_frames),
                    "gray_frames": max(0, n_frames - info["real_frames"]),
                    "cut_from_frames": frames.shape[0],
                }
                frames = frames[:n_frames]
                n_lf = remaining
            self._commit(info)
            clips.append(Clip(frames=frames, info=info))
            remaining -= n_lf
        return clips

    def _commit(self, info: dict) -> None:
        worker = info.pop("_worker")
        worker_state = info.pop("_worker_state")
        if worker != self.state["next_worker"]:
            raise RuntimeError(
                f"clip from logical worker {worker}, expected {self.state['next_worker']}: delivery out of order"
            )
        self.state["worker_states"][worker] = worker_state.clone()
        self.state["next_worker"] = (worker + 1) % len(self.state["worker_states"])

    def state_dict(self) -> dict:
        return _copy_state(self.state)


def _worker_init(_worker_id: int) -> None:
    torch.set_num_threads(1)


def _copy_state(state: dict) -> dict:
    return {**state, "worker_states": [None if s is None else s.clone() for s in state["worker_states"]]}


def build_loader(
    corpus: Corpus,
    episodes: list[str],
    *,
    max_clip_lf: int,
    frames_per_step: int,
    temporal_stride: int,
    num_workers: int,
    seed: int,
    job_name: str,
    rank: int,
    start_step: int,
    min_clip_lf: int = MIN_CLIP_LF,
    resume_state: dict | None = None,
) -> StepLoader:
    """The rank's step loader over `episodes`, drawing clips of at most `max_clip_lf` latent frames.

    Args:
        frames_per_step: latent frames per step (the rank's slots times the per-video budget).
        temporal_stride: pixel frames per latent frame after the first (the video tokenizer's).
        start_step: the step this launch starts from. A stream that begins here (no `resume_state`)
            is seeded with it; a resumed stream keeps the step it began at.
        resume_state: a `StepLoader.state_dict()` saved by this rank of this job, or None.
    """
    if max_clip_lf < MIN_EPISODE_LF:
        raise ValueError(f"max_clip_lf={max_clip_lf} is below the episode floor {MIN_EPISODE_LF}")
    if not 1 <= min_clip_lf <= max_clip_lf:
        raise ValueError(f"min_clip_lf={min_clip_lf} must lie in [1, max_clip_lf={max_clip_lf}]")
    if frames_per_step < min_clip_lf:
        raise ValueError(f"frames_per_step={frames_per_step} is below min_clip_lf={min_clip_lf}: no clip would fit")
    count = max(1, num_workers)
    if resume_state is None:
        state = {
            "version": LOADER_STATE_VERSION,
            "seed": seed,
            "job_name": job_name,
            "rank": rank,
            "start_step": start_step,
            "next_worker": 0,
            "worker_states": [None] * count,
        }
    else:
        state = _copy_state(resume_state)
        expected = {"version": LOADER_STATE_VERSION, "seed": seed, "job_name": job_name, "rank": rank}
        for key, value in expected.items():
            if state.get(key) != value:
                raise ValueError(f"loader state {key}={state.get(key)!r}, this launch has {value!r}")
        if len(state["worker_states"]) != count:
            raise ValueError(f"loader state of {len(state['worker_states'])} workers, this launch runs {count}")
    stream = ClipStream(
        corpus, episodes, max_clip_lf=max_clip_lf, temporal_stride=temporal_stride, state=_copy_state(state)
    )
    loader = DataLoader(
        stream,
        batch_size=None,
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=2 if num_workers > 0 else None,
        persistent_workers=num_workers > 0,
        multiprocessing_context="spawn" if num_workers > 0 else None,
        worker_init_fn=_worker_init if num_workers > 0 else None,
    )
    return StepLoader(
        batches=iter(loader),
        frames_per_step=frames_per_step,
        min_clip_lf=min_clip_lf,
        temporal_stride=temporal_stride,
        state=state,
    )
