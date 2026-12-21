# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from scripts.finetune_diamond import subgoals
from scripts.finetune_diamond.curation.manifest import EventManifest, crop_events
from scripts.finetune_diamond.rendering import HOTBAR_SCALE, render_clip

FPS = 20.0
_SOURCE_ARMS = {
    "vpt_6_10_11": 0.08,
    "vpt_6_12_13": 0.07,
    "vpt_7x": 0.25,
    "vpt_8x": 0.20,
    "vpt_9x": 0.15,
    "vpt_10x": 0.20,
}
VERSION_ARMS = {arm: weight / sum(_SOURCE_ARMS.values()) for arm, weight in _SOURCE_ARMS.items()}
MIN_CLIP_LF = 25
MAX_CONSECUTIVE_FAILURES = 200
# Every way a drawn crop can turn out unusable. A FIXED tuple: the script logs one fraction per
# reason through a cross-rank reduce, which needs the same keys on every rank.
SKIP_REASONS = ("video_decode", "sidecar_corrupt")
# Errors one corrupt or odd mp4 can raise.
DECODE_ERRORS = (av.error.FFmpegError, OSError, ValueError, IndexError, ZeroDivisionError, EOFError)

INDEX_VERSION = 1
SNAPSHOT_VERSION = 1
LOADER_STATE_VERSION = 2
_INDEX_THREADS = 32
_MEMBERSHIP_KEYS = frozenset({"task_id", "task_ids", "control_id", "control_ids"})


def arm_of_version(version: str) -> str | None:
    """The version arm of a corpus version, or None for a version this task does not admit (6.0 to
    6.9, and any version outside 6.x to 10.x)."""
    if version in ("6.10", "6.11"):
        return "vpt_6_10_11"
    if version in ("6.12", "6.13"):
        return "vpt_6_12_13"
    major = version.split(".", 1)[0]
    return f"vpt_{major}x" if major in ("7", "8", "9", "10") else None


# ===============================================================================================
# Decoding.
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


# ===============================================================================================
# The video index.
# ===============================================================================================
def build_video_index(data_root) -> dict:
    """Every `<version>/<stem>.mp4` under `data_root` with a recorder file beside it, and its frame
    count. A file whose container cannot be read, or reports no frame count, is left out."""
    root = Path(data_root).resolve()
    candidates = sorted(path for path in root.glob("*/*.mp4") if path.with_suffix(".jsonl").is_file())

    def count(path: Path) -> int:
        try:
            return frame_count(path)
        except DECODE_ERRORS:
            return 0

    with ThreadPoolExecutor(max_workers=_INDEX_THREADS) as pool:
        counts = list(pool.map(count, candidates))
    videos = [[path.relative_to(root).as_posix(), n] for path, n in zip(candidates, counts, strict=True) if n > 0]
    return {"version": INDEX_VERSION, "root": str(root), "videos": videos}


def load_video_index(path, *, data_root) -> list[tuple[str, int]]:
    """The index at `path`, after checking that it was built for `data_root`."""
    index = json.loads(Path(path).read_text())
    if index.get("version") != INDEX_VERSION:
        raise ValueError(f"{path}: index version {index.get('version')!r}, expected {INDEX_VERSION}")
    if index["root"] != str(Path(data_root).resolve()):
        raise ValueError(f"{path} indexes {index['root']}, not {Path(data_root).resolve()}; rebuild it")
    return [(rel_path, int(n_frames)) for rel_path, n_frames in index["videos"]]


# ===============================================================================================
# Annotations and the snapshot.
# ===============================================================================================
def parse_annotation(raw: bytes, rel_no_ext: str, *, pipeline_version: str | None) -> dict:
    """One annotation file -> `{video, facts, controls, task_covers, provenance}` with plain values.

    Strict: a missing field, a blank text, an invalid span, a duplicate id, a membership field
    (tasks own no facts or controls), a video identity that is not the file's own, or a pipeline
    version other than `pipeline_version` (None accepts any) raises `ValueError`. Task covers are
    kept as separate lists; whether each is a partition of the video is the caption regime's
    question, not the loader's."""
    doc = json.loads(raw)
    if not isinstance(doc, dict):
        raise ValueError(f"{rel_no_ext}: annotation root must be an object")
    membership = {"task_ids", "control_ids"}.intersection(doc)
    if membership:
        raise ValueError(f"{rel_no_ext}: membership fields are forbidden: {sorted(membership)}")
    missing = [key for key in ("video", "facts", "controls", "task_covers", "provenance") if key not in doc]
    if missing:
        raise ValueError(f"{rel_no_ext}: annotation missing {missing}")
    if not isinstance(doc["facts"], list) or not isinstance(doc["controls"], list):
        raise ValueError(f"{rel_no_ext}: facts and controls must be lists")
    if not isinstance(doc["task_covers"], list) or not all(isinstance(cover, list) for cover in doc["task_covers"]):
        raise ValueError(f"{rel_no_ext}: task_covers must be a list of lists")
    provenance = doc["provenance"]
    if not isinstance(provenance, dict):
        raise ValueError(f"{rel_no_ext}: provenance must be an object")
    if pipeline_version is not None and provenance.get("pipeline_version") != pipeline_version:
        raise ValueError(
            f"{rel_no_ext}: pipeline_version {provenance.get('pipeline_version')!r}, the snapshot holds "
            f"{pipeline_version!r}"
        )
    if provenance.get("n_covers") != len(doc["task_covers"]):
        raise ValueError(
            f"{rel_no_ext}: provenance n_covers={provenance.get('n_covers')!r}, actual {len(doc['task_covers'])}"
        )
    if provenance.get("n_tasks") != [len(cover) for cover in doc["task_covers"]]:
        raise ValueError(f"{rel_no_ext}: provenance n_tasks={provenance.get('n_tasks')!r} disagrees with the covers")

    shard, stem = rel_no_ext.split("/", 1)
    video = doc["video"]
    if not isinstance(video, dict) or any(key not in video for key in ("path", "shard", "stem", "duration_s")):
        raise ValueError(f"{rel_no_ext}: video must be an object with path, shard, stem and duration_s")
    # `video.path` names the machine the annotations were made on; only its last two components,
    # which must be this file's own video, are meaningful here.
    if (video["shard"], video["stem"]) != (shard, stem) or Path(video["path"]).parts[-2:] != (shard, f"{stem}.mp4"):
        raise ValueError(f"{rel_no_ext}: annotation describes {video['path']} ({video['shard']}/{video['stem']})")
    duration_s = float(video["duration_s"])
    if not duration_s > 0 or duration_s == float("inf"):
        raise ValueError(f"{rel_no_ext}: invalid video duration {duration_s}")

    def span(record: dict, kind: str) -> tuple[float, float]:
        start_s, end_s = float(record["start_s"]), float(record["end_s"])
        if not (0 <= start_s <= end_s < float("inf")):
            raise ValueError(f"{rel_no_ext}: invalid {kind} span [{start_s}, {end_s}]")
        return start_s, end_s

    def records(raw_records: list, kind: str, fields: tuple[str, ...], text_key: str) -> list[dict]:
        out = []
        for record in raw_records:
            if not isinstance(record, dict):
                raise ValueError(f"{rel_no_ext}: {kind} must be an object")
            forbidden = _MEMBERSHIP_KEYS.intersection(record) | (
                {"controls"} & set(record) if kind == "task" else set()
            )
            if forbidden:
                raise ValueError(f"{rel_no_ext}: {kind} membership fields are forbidden: {sorted(forbidden)}")
            absent = [key for key in ("id", "start_s", "end_s", text_key, *fields) if key not in record]
            if absent:
                raise ValueError(f"{rel_no_ext}: {kind} missing {absent}")
            start_s, end_s = span(record, kind)
            text = str(record[text_key]).strip()
            if not text:
                raise ValueError(f"{rel_no_ext}: {kind} {text_key} must be nonblank")
            out.append(
                {
                    "id": str(record["id"]),
                    "start_s": start_s,
                    "end_s": end_s,
                    text_key: text,
                    **{key: str(record[key]) for key in fields},
                }
            )
        return out

    facts = records(doc["facts"], "fact", ("src",), "text")
    controls = records(doc["controls"], "control", ("src", "from_fact_id"), "text")
    task_covers = [records(cover, "task", (), "intent") for cover in doc["task_covers"]]
    for kind, group in (("fact", facts), ("task", [t for cover in task_covers for t in cover]), ("control", controls)):
        ids = [record["id"] for record in group]
        if len(ids) != len(set(ids)):
            raise ValueError(f"{rel_no_ext}: duplicate {kind} ids")
    return {
        "video": {"shard": shard, "stem": stem, "duration_s": duration_s},
        "facts": facts,
        "controls": controls,
        "task_covers": task_covers,
        "provenance": provenance,
    }


def _annotation_files(caption_root) -> list[Path]:
    return sorted(Path(caption_root).glob("*/*.json"))


def _snapshot_digest(entries) -> str:
    """One digest over `(rel_no_ext, file sha256)` pairs in name order."""
    digest = hashlib.sha256()
    for rel_no_ext, file_sha256 in entries:
        encoded = rel_no_ext.encode()
        digest.update(len(encoded).to_bytes(4, "big"))
        digest.update(encoded)
        digest.update(bytes.fromhex(file_sha256))
    return digest.hexdigest()


def build_annotation_snapshot(caption_root) -> dict:
    """Hash and parse every annotation under `caption_root`. Raises on an unparsable record, on
    records of more than one pipeline version, and on a tree that changes while it is read."""
    root = Path(caption_root).resolve()
    files = _annotation_files(root)
    if not files:
        raise ValueError(f"no annotations under {root}")

    def load(path: Path) -> tuple[str, str, str, tuple[int, ...]]:
        before = path.stat()
        raw = path.read_bytes()
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError(f"annotation changed while it was read: {path}")
        rel_no_ext = path.relative_to(root).with_suffix("").as_posix()
        annotation = parse_annotation(raw, rel_no_ext, pipeline_version=None)
        task_counts = tuple(len(cover) for cover in annotation["task_covers"])
        return (
            rel_no_ext,
            hashlib.sha256(raw).hexdigest(),
            str(annotation["provenance"].get("pipeline_version")),
            task_counts,
        )

    with ThreadPoolExecutor(max_workers=_INDEX_THREADS) as pool:
        loaded = list(pool.map(load, files))
    if _annotation_files(root) != files:
        raise RuntimeError(f"the annotation file set under {root} changed while it was read")
    versions = sorted({version for _rel, _sha, version, _counts in loaded})
    if len(versions) != 1:
        raise ValueError(f"annotations under {root} carry several pipeline versions: {versions}")
    entries = sorted((rel_no_ext, sha) for rel_no_ext, sha, _version, _counts in loaded)
    task_counts = [counts for _rel, _sha, _version, counts in loaded]
    cover_counts = [len(counts) for counts in task_counts]
    return {
        "version": SNAPSHOT_VERSION,
        "caption_root": str(root),
        "pipeline_version": versions[0],
        "n_annotations": len(entries),
        "snapshot_sha256": _snapshot_digest(entries),
        "annotations": dict(entries),
        "task_covers": {
            "n_taskless": sum(not any(counts) for counts in task_counts),
            "n_taskful": sum(any(counts) for counts in task_counts),
            "n_task_records": sum(sum(counts) for counts in task_counts),
            "max_tasks_per_cover": max((n for counts in task_counts for n in counts), default=0),
            "cover_count": {str(n): cover_counts.count(n) for n in sorted(set(cover_counts))},
        },
    }


def load_annotation_snapshot(path, *, caption_root=None) -> dict:
    """The snapshot at `path`, after checking its digest and, when `caption_root` is given, that it
    describes `caption_root` as it is now: the same root and as many annotation files."""
    snapshot = json.loads(Path(path).read_text())
    if snapshot.get("version") != SNAPSHOT_VERSION:
        raise ValueError(f"{path}: snapshot version {snapshot.get('version')!r}, expected {SNAPSHOT_VERSION}")
    if _snapshot_digest(sorted(snapshot["annotations"].items())) != snapshot["snapshot_sha256"]:
        raise ValueError(f"{path}: the snapshot's digest does not match its entries")
    if caption_root is not None:
        root = Path(caption_root).resolve()
        if snapshot["caption_root"] != str(root):
            raise ValueError(f"{path} snapshots {snapshot['caption_root']}, not {root}; rebuild it")
        n_files = len(_annotation_files(root))
        if n_files != snapshot["n_annotations"]:
            raise ValueError(
                f"{root} holds {n_files} annotations, the snapshot {snapshot['n_annotations']}: the tree changed "
                "after the snapshot was built; rebuild it"
            )
    return snapshot


def read_annotation(caption_root, rel_no_ext: str, *, expected_sha256: str, pipeline_version: str) -> dict:
    """One annotation, checked against its snapshot digest, parsed."""
    path = Path(caption_root, f"{rel_no_ext}.json")
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected_sha256:
        raise RuntimeError(f"annotation changed after the snapshot: {path} has {actual}, expected {expected_sha256}")
    return parse_annotation(raw, rel_no_ext, pipeline_version=pipeline_version)


# ===============================================================================================
# Eligible videos.
# ===============================================================================================
@dataclass(frozen=True)
class VideoItem:
    rel_path: str  # `<version>/<stem>.mp4` under the data root
    n_frames: int
    annotation_sha256: str


def eligible_videos(index, snapshot: dict, *, min_frames: int) -> tuple[list[VideoItem], dict[str, int]]:
    """Every indexed video of an admitted version, annotated, and at least `min_frames` long.
    Raises when an annotation has no indexed video (the two files describe different corpora)."""
    annotations = snapshot["annotations"]
    indexed = {rel_path.removesuffix(".mp4") for rel_path, _ in index}
    orphans = sorted(set(annotations) - indexed)
    if orphans:
        raise ValueError(f"{len(orphans)} annotations have no indexed video, for example {orphans[:3]}")
    items: list[VideoItem] = []
    stats = {"n_indexed": len(index), "n_excluded_version": 0, "n_missing_annotation": 0, "n_too_short": 0}
    for rel_path, n_frames in index:
        sha = annotations.get(rel_path.removesuffix(".mp4"))
        if arm_of_version(rel_path.split("/", 1)[0]) is None:
            stats["n_excluded_version"] += 1
        elif sha is None:
            stats["n_missing_annotation"] += 1
        elif n_frames < min_frames:
            stats["n_too_short"] += 1
        else:
            items.append(VideoItem(rel_path, n_frames, sha))
    if not items:
        raise ValueError("no eligible video")
    stats["n_eligible"] = len(items)
    return items, stats


# ===============================================================================================
# One clip.
# ===============================================================================================
@dataclass(frozen=True)
class Clip:
    frames: Tensor  # uint8 [1 + temporal_stride * n, H, W, 3] at the model's frame size, on the CPU
    info: dict  # where it came from and the video's annotation records; plain values


@dataclass(frozen=True)
class Corpus:
    """What a worker needs to turn a (video, start) into a clip; plain, picklable values."""

    data_root: str
    caption_root: str
    pipeline_version: str
    snapshot_sha256: str
    model_hw: tuple[int, int]


def load_clip(corpus: Corpus, item: VideoItem, start: int, n_frames: int, *, extra: dict | None = None) -> Clip | str:
    """Decode, render and annotate frames `[start, start + n_frames)` of `item`, or return the skip
    reason (one of `SKIP_REASONS`) when the crop is unusable. `extra` (what the sampler knows about
    the crop: its arm, or its subgoal and events) is merged into `info`.

    The annotation is read here, per clip, rather than held in memory: every spawned worker would
    otherwise hold a copy of the whole corpus's text. Its digest pins it to the snapshot. The
    returned records are the video's complete records: the caption regime selects by time (the
    history before the clip, the task episode around it) and needs records outside the clip."""
    mp4 = Path(corpus.data_root, item.rel_path)
    try:
        frames = read_clip(mp4, start, n_frames)  # [n_frames, 360, 640, 3] uint8
    except DECODE_ERRORS:
        return "video_decode"
    # A byte-corrupt recorder file is a corpus defect of the same class as an undecodable mp4: the
    # crop is unusable. It is skipped and counted, never repaired (`errors="replace"` would turn
    # corruption into plausible cursor positions).
    try:
        frames = render_clip(frames, mp4.with_suffix(".jsonl"), start, model_hw=corpus.model_hw)
    except (ValueError, OSError):
        return "sidecar_corrupt"
    annotation = read_annotation(
        corpus.caption_root,
        item.rel_path.removesuffix(".mp4"),
        expected_sha256=item.annotation_sha256,
        pipeline_version=corpus.pipeline_version,
    )
    info = {
        "path": item.rel_path,
        "start": start,  # the clip's first video frame
        "start_s": start / FPS,
        "n_frames": n_frames,
        **annotation,
        "annotation_sha256": item.annotation_sha256,
        "snapshot_sha256": corpus.snapshot_sha256,
        "hotbar_scale": HOTBAR_SCALE,
        **(extra or {}),
    }
    return Clip(frames=frames, info=info)


# ===============================================================================================
# Which crops.
# ===============================================================================================
@dataclass(frozen=True)
class Crop:
    item: VideoItem
    start: int  # the crop's first video frame
    extra: dict  # what the sampler knows about the crop; merged into the clip's `info`


class ArmMixture:
    """The GUI adaptation's draw: a version arm by `probabilities`, then a video uniformly within
    it, then a start uniformly over the video's whole frame range. Plain, picklable values."""

    def __init__(self, items: list[VideoItem], *, clip_frames: int, probabilities: dict = VERSION_ARMS):
        if abs(sum(probabilities.values()) - 1.0) > 1e-9:
            raise ValueError(f"arm probabilities must sum to one, got {probabilities}")
        self.clip_frames = clip_frames
        self.arms = tuple(probabilities)
        self.groups: dict[str, list[VideoItem]] = {arm: [] for arm in self.arms}
        for item in items:
            arm = arm_of_version(item.rel_path.split("/", 1)[0])
            if arm not in self.groups:
                raise ValueError(f"{item.rel_path} belongs to no arm of {self.arms}")
            if item.n_frames < clip_frames:
                raise ValueError(f"{item.rel_path} is shorter than {clip_frames} frames")
            self.groups[arm].append(item)
        empty = [arm for arm in self.arms if probabilities[arm] > 0 and not self.groups[arm]]
        if empty:
            raise ValueError(f"arms {empty} have a positive probability and no video")
        self.cumulative = np.cumsum([probabilities[arm] for arm in self.arms])
        self.contract = {
            "sampler": "arm_mixture",
            "clip_frames": clip_frames,
            "arms": {
                arm: [
                    float(probabilities[arm]),
                    hashlib.sha256("\n".join(item.rel_path for item in self.groups[arm]).encode()).hexdigest(),
                ]
                for arm in self.arms
            },
        }

    def draw_arm(self, generator: torch.Generator) -> int:
        u = float(torch.rand((), generator=generator))
        return min(int(np.searchsorted(self.cumulative, u, side="right")), len(self.arms) - 1)

    def draw_crop(self, arm: int, generator: torch.Generator) -> Crop:
        group = self.groups[self.arms[arm]]
        item = group[int(torch.randint(len(group), (), generator=generator))]
        start = int(torch.randint(item.n_frames - self.clip_frames + 1, (), generator=generator))
        return Crop(item, start, {"arm": self.arms[arm]})


class EventCrops:
    """The subgoal finetune's draw: a subgoal by the manifest's probabilities, then a recording
    uniformly among those with a legal start for it, then a start uniformly over its legal starts.

    Every manifest recording must be an eligible video of this corpus with the indexed frame count
    (`items`)."""

    def __init__(self, manifest: EventManifest, items: list[VideoItem], *, clip_frames: int):
        if clip_frames != manifest.clip_frames:
            raise ValueError(
                f"the manifest's legal starts are for {manifest.clip_frames}-frame clips, not {clip_frames}"
            )
        self.clip_frames = clip_frames
        by_rel = {item.rel_path: item for item in items}
        self.items: list[VideoItem] = []
        for entry in manifest.files:
            item = by_rel.get(entry["rel"])
            if item is None or item.n_frames != entry["frames"]:
                raise ValueError(f"manifest recording {entry['rel']} is not an eligible video of this corpus")
            self.items.append(item)
        self.events = manifest.events
        # Per subgoal: (file index, inclusive [low, high] rows, cumulative range lengths).
        self.pools: list[list[tuple[int, np.ndarray, np.ndarray]]] = [[] for _ in subgoals.GOALS]
        for file_index, ranges in enumerate(manifest.starts):
            for goal, rows in sorted(ranges.items()):
                self.pools[goal].append((file_index, rows, np.cumsum(rows[:, 1] - rows[:, 0] + 1)))
        probabilities = manifest.goal_probabilities
        empty = [subgoals.GOALS[g] for g in range(len(subgoals.GOALS)) if probabilities[g] > 0 and not self.pools[g]]
        if empty:
            raise ValueError(f"subgoals {empty} have a positive probability and no legal start to draw")
        self.cumulative = np.cumsum(probabilities)
        self.contract = {"sampler": "event_crops", **manifest.contract}

    def draw_arm(self, generator: torch.Generator) -> int:
        u = float(torch.rand((), generator=generator))
        return min(int(np.searchsorted(self.cumulative, u, side="right")), len(self.cumulative) - 1)

    def draw_crop(self, goal: int, generator: torch.Generator) -> Crop:
        pool = self.pools[goal]
        file_index, ranges, cumulative = pool[int(torch.randint(len(pool), (), generator=generator))]
        offset = int(torch.randint(int(cumulative[-1]), (), generator=generator))
        which = int(np.searchsorted(cumulative, offset, side="right"))
        start = int(ranges[which, 0]) + offset - (int(cumulative[which - 1]) if which > 0 else 0)
        return self.crop(file_index, start, goal)

    def crop(self, file_index: int, start: int, goal: int) -> Crop:
        events = crop_events(self.events[file_index], start, self.clip_frames)
        return Crop(self.items[file_index], start, {"targeted_goal": subgoals.GOALS[goal], "subgoal_events": events})


# ===============================================================================================
# The stream.
# ===============================================================================================
def worker_seed(seed: int, job_name: str, rank: int, worker: int, start_step: int) -> int:
    """A 63-bit seed that is a function of these five values alone. `start_step` is the step at which
    the stream began: a stream that begins at another step of the same job (a checkpoint that carries
    no loader state) is another stream, and never the stream of step 0 again. The job name enters so
    that a run forked into a new job directory draws a new data order. A resume restores the saved
    state of the stream it continues, with the step that stream began at."""
    digest = hashlib.sha256(f"diamond.data/{seed}/{job_name}/{rank}/{worker}/{start_step}".encode()).digest()
    return int.from_bytes(digest[:8], "little") & (2**63 - 1)


class ClipStream(IterableDataset):
    """An endless stream of `(frames, info)` from one logical worker per DataLoader worker."""

    def __init__(self, corpus: Corpus, sampler: ArmMixture | EventCrops, *, state: dict):
        super().__init__()
        self.corpus, self.sampler, self.state = corpus, sampler, state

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
        skips, failures, arm = dict.fromkeys(SKIP_REASONS, 0), 0, None
        while True:
            if arm is None:  # kept across unusable crops: a skip never reweights the arms
                arm = self.sampler.draw_arm(generator)
            crop = self.sampler.draw_crop(arm, generator)
            clip = load_clip(self.corpus, crop.item, crop.start, self.sampler.clip_frames, extra=crop.extra)
            if isinstance(clip, str):
                skips[clip] += 1
                failures += 1
                if failures >= MAX_CONSECUTIVE_FAILURES:
                    raise RuntimeError(f"{failures} consecutive unusable crops: the data path is broken")
                continue
            failures, arm = 0, None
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

    def next_step(self) -> list[Clip]:
        clips: list[Clip] = []
        remaining = self.frames_per_step
        while remaining >= self.min_clip_lf:
            frames, info = next(self.batches)
            self._commit(info)
            n_lf = (frames.shape[0] - 1) // self.temporal_stride
            if n_lf > remaining:  # cut the clip that would overrun to what the step has left
                info = {**info, "n_frames": 1 + self.temporal_stride * remaining, "cut_from_frames": frames.shape[0]}
                frames = frames[: info["n_frames"]]
                n_lf = remaining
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
    sampler: ArmMixture | EventCrops,
    *,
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
    """The rank's step loader over the crops `sampler` draws (clips of `sampler.clip_frames`).

    Args:
        frames_per_step: latent frames per step (the rank's slots times the per-video budget).
        temporal_stride: pixel frames per latent frame after the first (the video tokenizer's).
        start_step: the step this launch starts from. A stream that begins here (no `resume_state`)
            is seeded with it; a resumed stream keeps the step it began at.
        resume_state: a `StepLoader.state_dict()` saved by this rank of this job, or None.
    """
    clip_lf = (sampler.clip_frames - 1) // temporal_stride
    if not 1 <= min_clip_lf <= clip_lf:
        raise ValueError(f"min_clip_lf={min_clip_lf} must lie in [1, clip_lf={clip_lf}]")
    if frames_per_step < min_clip_lf:
        raise ValueError(f"frames_per_step={frames_per_step} is below min_clip_lf={min_clip_lf}: no clip would fit")
    count = max(1, num_workers)
    expected = {
        "version": LOADER_STATE_VERSION,
        "seed": seed,
        "job_name": job_name,
        "rank": rank,
        "sampler": sampler.contract,
    }
    if resume_state is None:
        state = {**expected, "start_step": start_step, "next_worker": 0, "worker_states": [None] * count}
    else:
        state = _copy_state(resume_state)
        for key, value in expected.items():
            if state.get(key) != value:
                raise ValueError(f"loader state {key}={state.get(key)!r}, this launch has {value!r}")
        if len(state["worker_states"]) != count:
            raise ValueError(f"loader state of {len(state['worker_states'])} workers, this launch runs {count}")
    stream = ClipStream(corpus, sampler, state=_copy_state(state))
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
