# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import bisect
import dataclasses
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import torch

from mirror_vp.planner.captions import GlobalCaption, WindowCaption
from mirror_vp.planner.trainer.windows import PredictionWindow, window_seconds
from scripts.finetune_diamond import subgoals
from scripts.finetune_diamond.data import FPS
from scripts.finetune_diamond.windows import N_COVERS, SampledWindows

HISTORY_WINDOW_S = 10.0
HISTORY_MAX_WORDS = 100
MAX_TASKS_PER_EPISODE = 8
SEMANTIC_SLOTS_PER_WINDOW = 3
SOURCE_PRIORS = {"fact": 0.5, "control": 0.4, "task": 0.1}
SOURCES = ("fact", "control", "task")
TASK_BOUNDARY_ATOL_S = 1e-6


@dataclass(frozen=True)
class Regime:
    """The probabilities of one caption regime (the steps of the module docstring)."""

    p_drop_history: float
    p_drop_task: float
    p_drop_resume: float
    p_drop_time: float
    p_clip_semantic_unconditional: float
    p_semantic_slot_empty: float = 0.7
    source_priors: Mapping[str, float] = field(default_factory=lambda: dict(SOURCE_PRIORS))

    def __post_init__(self):
        for name in (
            "p_drop_history",
            "p_drop_task",
            "p_drop_resume",
            "p_drop_time",
            "p_clip_semantic_unconditional",
            "p_semantic_slot_empty",
        ):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1], got {getattr(self, name)}")


GUI_ADAPT = Regime(
    p_drop_history=0.5, p_drop_task=0.5, p_drop_resume=0.5, p_drop_time=0.5, p_clip_semantic_unconditional=0.10
)
SUBGOAL = Regime(
    p_drop_history=1.0, p_drop_task=1.0, p_drop_resume=1.0, p_drop_time=1.0, p_clip_semantic_unconditional=0.0
)
SUBGOAL_LABEL_KINDS = ("core", "support")

GLOBAL_GATE_STATE_KEYS = tuple(
    f"global_gate_state_h{history}_r{resume}_t{task}" for history in (0, 1) for resume in (0, 1) for task in (0, 1)
)
WINDOW_REALIZED_STATE_KEYS = (
    "window_state_semantics_time",
    "window_state_semantics_only",
    "window_state_time_only",
    "window_state_metadata_only",
)
WINDOW_REQUESTED_STATE_KEYS = tuple(
    key.replace("window_state_", "window_requested_state_") for key in WINDOW_REALIZED_STATE_KEYS
)
CAPTION_DROP_REASONS = ("task_partition", "task_clock", "episode_lf0")
CAPTION_STAT_KEYS = (
    "clip",
    "caption_compatible",
    "caption_dropped",
    *(f"caption_drop_{reason}" for reason in CAPTION_DROP_REASONS),
    "taskful",
    "taskless",
    "task_cover_count",
    "global_task_cover_selected",
    "window_cover_count",
    "local_unconditional_cover_selected",
    *(f"local_unconditional_cover_index_{index}" for index in range(N_COVERS)),
    "local_unconditional_window",
    "local_conditional_window",
    "likelihood_window_eligible",
    "episode_task_count",
    *(f"episode_n_{n}" for n in range(MAX_TASKS_PER_EPISODE + 1)),
    *(f"episode_slot_{slot}" for slot in range(MAX_TASKS_PER_EPISODE)),
    "global_history_gate_keep",
    "global_task_gate_keep",
    "global_resume_gate_keep",
    *GLOBAL_GATE_STATE_KEYS,
    "clip_semantic_unconditional_arm_requested",
    "clip_semantic_unconditional_arm_active",
    "global_task_requested",
    "global_history_requested",
    "global_task_realized",
    "global_history_realized",
    "global_resume",
    "window",
    "window_semantic_requested",
    "window_semantic_realized",
    "semantic_slot",
    "semantic_slot_requested_empty",
    "semantic_slot_requested_occupied",
    "semantic_slot_exhausted",
    "semantic_slot_empty_pool",
    "semantic_slot_duplicate_exhausted",
    "semantic_text",
    "semantic_text_realized",
    *(f"selected_{source}" for source in SOURCES),
    *(f"realized_{source}" for source in SOURCES),
    *(f"pool_{source}_nonempty" for source in SOURCES),
    "time_present",
    *WINDOW_REQUESTED_STATE_KEYS,
    *WINDOW_REALIZED_STATE_KEYS,
    # Subgoal captions: conditional windows with a subgoal label, whether it came from a core or a
    # decaying support, windows with two or more candidate subgoals, and the caption each requested.
    "subgoal_window",
    *(f"subgoal_label_{kind}" for kind in SUBGOAL_LABEL_KINDS),
    "subgoal_multi_goal_window",
    "subgoal_caption",
    *(f"subgoal_{goal}" for goal in subgoals.GOALS),
)


class CaptionCompatibilityError(ValueError):
    """A video whose task annotations this regime cannot use: the caption falls back to metadata
    only; the clip, its windows and its video supervision are kept."""

    def __init__(self, reason: str, message: str):
        if reason not in CAPTION_DROP_REASONS:
            raise ValueError(f"unknown caption compatibility reason {reason!r}")
        super().__init__(message)
        self.reason = reason


# ===============================================================================================
# Task covers and episodes.
# ===============================================================================================
def validate_task_covers(task_covers: list[list[dict]], *, duration_s: float, context: str) -> None:
    """Each nonempty cover must partition `[0, duration_s]` without gaps, on the 20 fps frame
    clock. A taskless cover (or video) is valid."""
    for cover_index, tasks in enumerate(task_covers):
        expected_start_s = 0.0
        for index, task in enumerate(tasks):
            start_s, end_s = float(task["start_s"]), float(task["end_s"])
            where = f"{context}: cover {cover_index} task {index}"
            if end_s <= start_s:
                raise CaptionCompatibilityError("task_partition", f"{where} has no duration: [{start_s}, {end_s}]")
            if not math.isclose(start_s, expected_start_s, rel_tol=0.0, abs_tol=TASK_BOUNDARY_ATOL_S):
                raise CaptionCompatibilityError(
                    "task_partition", f"{where} starts at {start_s}, not {expected_start_s}"
                )
            for boundary_s in (start_s, end_s):
                if not math.isclose(boundary_s * FPS, round(boundary_s * FPS), rel_tol=0.0, abs_tol=1e-5):
                    raise CaptionCompatibilityError("task_clock", f"{where}: {boundary_s} is off the {FPS:g} Hz clock")
            expected_start_s = end_s
        if tasks and not math.isclose(expected_start_s, duration_s, rel_tol=0.0, abs_tol=TASK_BOUNDARY_ATOL_S):
            raise CaptionCompatibilityError(
                "task_partition",
                f"{context}: cover {cover_index} ends at {expected_start_s}, the video at {duration_s}",
            )


@dataclass(frozen=True)
class TaskEpisode:
    """A contiguous run of tasks that contains the clip's first frame."""

    tasks: tuple[dict, ...]
    lf0_slot: int | None  # the position of the task holding the first frame; None when taskless
    origin_s: float  # the rendered clock's zero, in video seconds
    resume_s: float  # the clip's first frame on that clock

    @property
    def n_tasks(self) -> int:
        return len(self.tasks)


def sample_task_episode(tasks: Sequence[dict], *, clip_start_frame: int, rng: torch.Generator) -> TaskEpisode:
    """Draw the episode around the clip's first frame (step 2 of the module docstring). Drawing N
    and then a feasible slot uniformly is the same as drawing uniformly among the length-N
    contiguous runs that contain the frame; no slot is clamped."""
    clip_start_s = clip_start_frame / FPS
    if not tasks:
        return TaskEpisode((), None, 0.0, clip_start_s)
    start_frames: list[int] = []
    for index, task in enumerate(tasks):
        start_float = float(task["start_s"]) * FPS
        start_frame = round(start_float)
        if not math.isclose(start_float, start_frame, rel_tol=0.0, abs_tol=1e-5):
            raise CaptionCompatibilityError("task_clock", f"task {index} starts off the {FPS:g} Hz clock")
        if start_frames and start_frame <= start_frames[-1]:
            raise CaptionCompatibilityError("task_partition", f"task starts are not increasing at index {index}")
        start_frames.append(start_frame)
    containing = bisect.bisect_right(start_frames, clip_start_frame) - 1
    if containing < 0 or clip_start_s >= float(tasks[containing]["end_s"]) - TASK_BOUNDARY_ATOL_S:
        raise CaptionCompatibilityError("episode_lf0", f"the clip's first frame at {clip_start_s} s is in no task")
    max_tasks = min(MAX_TASKS_PER_EPISODE, len(tasks))
    weights = torch.arange(1, max_tasks + 1, dtype=torch.float64).reciprocal()
    n_tasks = int(torch.multinomial(weights, 1, generator=rng)) + 1
    slot_low, slot_high = max(0, n_tasks - len(tasks) + containing), min(n_tasks - 1, containing)
    slot = int(torch.randint(slot_low, slot_high + 1, (), generator=rng))
    selected = tuple(tasks[containing - slot : containing - slot + n_tasks])
    origin_s = float(selected[0]["start_s"])
    assert clip_start_s - origin_s >= -1e-8, f"episode origin {origin_s} s lies after the clip's start {clip_start_s} s"
    return TaskEpisode(selected, slot, origin_s, max(0.0, clip_start_s - origin_s))


def history_prefix(facts: Sequence[dict], *, clip_start_s: float) -> str | None:
    """The facts that end within the `HISTORY_WINDOW_S` before the clip (a fact crossing its first
    frame is excluded), in time order, oldest dropped first above `HISTORY_MAX_WORDS`."""
    lower = max(0.0, clip_start_s - HISTORY_WINDOW_S)
    records = sorted(
        (float(fact["start_s"]), float(fact["end_s"]), str(fact["text"]).strip())
        for fact in facts
        if float(fact["start_s"]) < clip_start_s and lower < float(fact["end_s"]) <= clip_start_s
    )
    texts = [text for _start, _end, text in records if text]
    while texts and sum(len(text.split()) for text in texts) > HISTORY_MAX_WORDS:
        texts.pop(0)
    return " ".join(texts) or None


def task_sequence_postfix(tasks: Sequence[dict]) -> str | None:
    intents = [" ".join(str(task["intent"]).split()) for task in tasks]
    if any(not intent for intent in intents):
        raise ValueError("a task episode holds a blank intent")
    return "Task sequence: " + "; then ".join(intents) if intents else None


def format_time(seconds: float) -> str:
    """`M:SS.d`, for panel captions."""
    tenths = round(seconds * 10)
    return f"{tenths // 600}:{(tenths % 600) / 10:04.1f}"


# ===============================================================================================
# Window semantics.
# ===============================================================================================
def _overlap_s(a: tuple[float, float], b: tuple[float, float]) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def draw_window_semantics(
    *,
    facts: Sequence[dict],
    controls: Sequence[dict],
    tasks: Sequence[dict],
    span_s: tuple[float, float],
    rng: torch.Generator,
    p_empty: float,
    source_priors: Mapping[str, float] = SOURCE_PRIORS,
    n_slots: int = SEMANTIC_SLOTS_PER_WINDOW,
) -> tuple[str | None, dict[str, float]]:
    """The semantic slots of one window over the video span `span_s` (step 5)."""
    if set(source_priors) != set(SOURCES) or min(source_priors.values()) < 0 or sum(source_priors.values()) <= 0:
        raise ValueError(f"source priors must be nonnegative fact / control / task weights, got {source_priors}")
    records = {"fact": facts, "control": controls, "task": tasks}
    pools = {
        source: [
            (record, text)
            for record in records[source]
            if _overlap_s((float(record["start_s"]), float(record["end_s"])), span_s) > 0.0
            if (text := " ".join(str(record["intent" if source == "task" else "text"]).split()))
        ]
        for source in SOURCES
    }
    stats = {
        "semantic_slot": float(n_slots),
        "semantic_slot_requested_empty": 0.0,
        "semantic_slot_requested_occupied": 0.0,
        "semantic_slot_exhausted": 0.0,
        "semantic_slot_empty_pool": 0.0,
        "semantic_slot_duplicate_exhausted": 0.0,
        "semantic_text": 0.0,
        **{f"selected_{source}": 0.0 for source in SOURCES},
        **{f"pool_{source}_nonempty": float(bool(pools[source])) for source in SOURCES},
    }
    used_records: set[tuple[str, str]] = set()
    used_texts: set[str] = set()
    selected: list[tuple[float, float, str, str, str]] = []
    for _slot in range(n_slots):
        occupied = float(torch.rand((), generator=rng)) >= p_empty
        stats[f"semantic_slot_requested_{'occupied' if occupied else 'empty'}"] += 1.0
        if not occupied:
            continue
        available = {}
        for source in SOURCES:
            candidates = [
                (record, text)
                for record, text in pools[source]
                if (source, str(record["id"])) not in used_records and text not in used_texts
            ]
            if candidates and source_priors[source] > 0:
                available[source] = candidates
        if not available:
            stats["semantic_slot_exhausted"] += 1.0
            had_pool = any(pools[source] and source_priors[source] > 0 for source in SOURCES)
            stats["semantic_slot_duplicate_exhausted" if had_pool else "semantic_slot_empty_pool"] += 1.0
            continue
        sources = [source for source in SOURCES if source in available]
        priors = torch.tensor([source_priors[source] for source in sources], dtype=torch.float64)
        source = sources[int(torch.multinomial(priors, 1, generator=rng))]
        candidates = available[source]
        record, text = candidates[int(torch.randint(len(candidates), (), generator=rng))]
        used_records.add((source, str(record["id"])))
        used_texts.add(text)
        stats[f"selected_{source}"] += 1.0
        stats["semantic_text"] += 1.0
        selected.append((float(record["start_s"]), float(record["end_s"]), source, str(record["id"]), text))
    selected.sort(key=lambda item: item[:4])
    return "; ".join(item[4] for item in selected) or None, stats


# ===============================================================================================
# The clip.
# ===============================================================================================
def _window_state_key(caption: WindowCaption, *, requested: bool) -> str:
    has_semantics = caption.caption is not None
    has_time = caption.start_s is not None or caption.end_s is not None
    state = {(True, True): "semantics_time", (True, False): "semantics_only", (False, True): "time_only"}.get(
        (has_semantics, has_time), "metadata_only"
    )
    return f"{'window_requested_state' if requested else 'window_state'}_{state}"


def window_target_frames(window: PredictionWindow, *, clip_start_frame: int, temporal_stride: int) -> tuple[int, int]:
    """The video frames `(first, last)`, inclusive, a window denoises: latent frame `f >= 1` is clip
    frames `temporal_stride * (f - 1) + 1 .. temporal_stride * f`."""
    first = clip_start_frame + temporal_stride * (window.start_lf - 1) + 1
    return first, clip_start_frame + temporal_stride * (window.end_lf - 1)


def draw_caption(
    info: dict,
    windows: SampledWindows,
    *,
    rng: torch.Generator,
    temporal_stride: int,
    regime: Regime,
    select_local_unconditional_cover: bool = True,
) -> tuple[GlobalCaption, tuple[PredictionWindow, ...], dict[str, float]]:
    """The regime of the module docstring for one clip (`info` from the loader).

    Returns the global caption, the windows with their captions and likelihood flags (in the
    order given), and the statistics over `CAPTION_STAT_KEYS`. `select_local_unconditional_cover`
    exists for the control panel, which captions every window; training keeps it on."""
    start_frame = int(info["start"])
    clip_start_s = start_frame / FPS
    task_covers = [cover for cover in info["task_covers"] if cover]
    stats = dict.fromkeys(CAPTION_STAT_KEYS, 0.0)
    stats |= {
        "clip": 1.0,
        "taskful": float(bool(task_covers)),
        "taskless": float(not task_covers),
        "task_cover_count": float(len(task_covers)),
    }

    # ---- 1-2: the cover and the episode ----
    try:
        validate_task_covers(
            info["task_covers"], duration_s=float(info["video"]["duration_s"]), context=str(info["path"])
        )
        cover_index = None
        if task_covers:
            cover_index = 0 if len(task_covers) == 1 else int(torch.randint(len(task_covers), (), generator=rng))
        episode = sample_task_episode(
            [] if cover_index is None else task_covers[cover_index], clip_start_frame=start_frame, rng=rng
        )
    except CaptionCompatibilityError as error:
        stats |= {"caption_dropped": 1.0, f"caption_drop_{error.reason}": 1.0, "window": float(len(windows))}
        stats["window_requested_state_metadata_only"] = stats["window_state_metadata_only"] = float(len(windows))
        fallback = tuple(dataclasses.replace(w, caption=WindowCaption(), distill_likelihood=False) for w in windows)
        return GlobalCaption(), fallback, stats
    stats["caption_compatible"] = 1.0
    stats["global_task_cover_selected"] = float(cover_index is not None)

    # ---- 3: the global gates, drawn after the episode ----
    prefix = history_prefix(info["facts"], clip_start_s=clip_start_s)
    postfix = task_sequence_postfix(episode.tasks)
    use_history = float(torch.rand((), generator=rng)) >= regime.p_drop_history
    use_task = float(torch.rand((), generator=rng)) >= regime.p_drop_task
    use_resume = float(torch.rand((), generator=rng)) >= regime.p_drop_resume
    global_caption = GlobalCaption(
        prefix=prefix if use_history else None,
        resume_s=episode.resume_s if use_resume else None,
        postfix=postfix if use_task else None,
    )
    stats |= {
        "episode_task_count": float(episode.n_tasks),
        f"episode_n_{episode.n_tasks}": 1.0,
        "global_history_gate_keep": float(use_history),
        "global_task_gate_keep": float(use_task),
        "global_resume_gate_keep": float(use_resume),
        "global_history_requested": float(prefix is not None and use_history),
        "global_task_requested": float(postfix is not None and use_task),
        "global_resume": float(use_resume),
        f"global_gate_state_h{int(use_history)}_r{int(use_resume)}_t{int(use_task)}": 1.0,
    }
    if episode.lf0_slot is not None:
        stats[f"episode_slot_{episode.lf0_slot}"] = 1.0

    # ---- 4: the metadata-only cover ----
    task_union = [task for cover in info["task_covers"] for task in cover]
    covers = tuple(sorted(set(windows.cover_indices)))
    unconditional_cover = None
    if select_local_unconditional_cover and covers:
        unconditional_cover = covers[0 if len(covers) == 1 else int(torch.randint(len(covers), (), generator=rng))]
        stats["window_cover_count"] = float(len(covers))
        stats["local_unconditional_cover_selected"] = 1.0
        if f"local_unconditional_cover_index_{unconditional_cover}" in stats:
            stats[f"local_unconditional_cover_index_{unconditional_cover}"] = 1.0

    # ---- 5-6: the other windows ----
    subgoal_events = info.get("subgoal_events")
    captioned: list[PredictionWindow] = []
    surviving_semantic_text = 0.0
    surviving_by_source = dict.fromkeys(SOURCES, 0.0)
    for window, cover in zip(windows.windows, windows.cover_indices, strict=True):
        stats["window"] += 1.0
        if cover == unconditional_cover:
            stats["local_unconditional_window"] += 1.0
            stats["likelihood_window_eligible"] += 1.0
            stats["window_requested_state_metadata_only"] += 1.0
            captioned.append(dataclasses.replace(window, caption=WindowCaption(), distill_likelihood=True))
            continue
        stats["local_conditional_window"] += 1.0
        relative_start_s, relative_end_s = window_seconds(window, fps=FPS, temporal_stride=temporal_stride)
        span_s = (clip_start_s + relative_start_s, clip_start_s + relative_end_s)
        keep_time = float(torch.rand((), generator=rng)) >= regime.p_drop_time
        semantic, semantic_stats = draw_window_semantics(
            facts=info["facts"],
            controls=info["controls"],
            tasks=task_union,
            span_s=span_s,
            rng=rng,
            p_empty=regime.p_semantic_slot_empty,
            source_priors=regime.source_priors,
        )
        stats["time_present"] += float(keep_time)
        for key, value in semantic_stats.items():
            stats[key] += value
        caption = WindowCaption(
            start_s=max(0.0, span_s[0] - episode.origin_s) if keep_time else None,
            end_s=max(0.0, span_s[1] - episode.origin_s) if keep_time else None,
            caption=semantic,
        )
        subgoal_replaced = False
        if subgoal_events:
            before_subgoal_count = stats["subgoal_caption"]
            caption = _subgoal_caption(
                caption,
                window,
                subgoal_events,
                clip_start_frame=start_frame,
                temporal_stride=temporal_stride,
                rng=rng,
                stats=stats,
            )
            subgoal_replaced = stats["subgoal_caption"] > before_subgoal_count
        if not subgoal_replaced:
            surviving_semantic_text += semantic_stats["semantic_text"]
            for source in SOURCES:
                surviving_by_source[source] += semantic_stats[f"selected_{source}"]
        stats["window_semantic_requested"] += float(caption.caption is not None)
        stats[_window_state_key(caption, requested=True)] += 1.0
        captioned.append(dataclasses.replace(window, caption=caption, distill_likelihood=False))

    # ---- 7: the clip-level semantic-unconditional arm, drawn last ----
    stats["clip_semantic_unconditional_arm_requested"] = 1.0
    unconditional = float(torch.rand((), generator=rng)) < regime.p_clip_semantic_unconditional
    stats["clip_semantic_unconditional_arm_active"] = float(unconditional)
    if unconditional:
        global_caption = GlobalCaption(resume_s=global_caption.resume_s)
        captioned = [
            dataclasses.replace(w, caption=WindowCaption(start_s=w.caption.start_s, end_s=w.caption.end_s))
            for w in captioned
        ]
    stats["global_history_realized"] = float(global_caption.prefix is not None)
    stats["global_task_realized"] = float(global_caption.postfix is not None)
    if not unconditional:
        stats["semantic_text_realized"] = surviving_semantic_text
        for source in SOURCES:
            stats[f"realized_{source}"] = surviving_by_source[source]
    for window in captioned:
        stats["window_semantic_realized"] += float(window.caption.caption is not None)
        stats[_window_state_key(window.caption, requested=False)] += 1.0
    return global_caption, tuple(captioned), stats


def _subgoal_caption(
    caption: WindowCaption,
    window: PredictionWindow,
    events: Sequence[Sequence[int]],
    *,
    clip_start_frame: int,
    temporal_stride: int,
    rng: torch.Generator,
    stats: dict[str, float],
) -> WindowCaption:
    """Step 6 for one conditional window: `caption` (step 5's) or a subgoal caption in its place."""
    first, last = window_target_frames(window, clip_start_frame=clip_start_frame, temporal_stride=temporal_stride)
    cores, approaches = subgoals.window_labels(events, first, last)
    frames_in_window = cores or {goal: frames for goal, (frames, _weight) in approaches.items()}
    if not frames_in_window:
        return caption
    candidates = sorted(frames_in_window)
    shares = torch.tensor([float(frames_in_window[goal]) for goal in candidates], dtype=torch.float64)
    goal = candidates[int(torch.multinomial(shares, 1, generator=rng))]
    in_core = bool(cores)
    keep_u = float(torch.rand((), generator=rng))
    stats["subgoal_window"] += 1.0
    stats["subgoal_multi_goal_window"] += float(len(candidates) > 1)
    stats[f"subgoal_label_{'core' if in_core else 'support'}"] += 1.0
    if not (in_core or keep_u < subgoals.P_APPROACH * approaches[goal][1]):
        return caption
    name = subgoals.GOALS[goal]
    stats["subgoal_caption"] += 1.0
    stats[f"subgoal_{name}"] += 1.0
    return dataclasses.replace(caption, caption=subgoals.CAPTIONS[name])


def caption_ratios(totals: Mapping[str, float]) -> dict[str, float]:
    """The logged ratios of the regime's steps 1-5 and 7 from caption statistics summed over clips:
    each a count over the count it is a fraction of. The subgoal counts of step 6 are pooled over
    ranks before their ratios are formed, by the subgoal finetune's script (`train.py`)."""

    def ratio(numerator: str, denominator: str) -> float:
        return totals[numerator] / max(totals[denominator], 1.0)

    out = {
        "caption/compatibility_drop_frac": ratio("caption_dropped", "clip"),
        **{f"caption/compatibility_drop_{r}_frac": ratio(f"caption_drop_{r}", "clip") for r in CAPTION_DROP_REASONS},
        "caption/taskful_frac": ratio("taskful", "clip"),
        "caption/task_cover_count_mean": ratio("task_cover_count", "clip"),
        "caption/global_task_cover_selected_frac": ratio("global_task_cover_selected", "clip"),
        "caption/clip_semantic_unconditional_arm_requested_frac": ratio(
            "clip_semantic_unconditional_arm_requested", "clip"
        ),
        "caption/clip_semantic_unconditional_arm_active_frac": ratio(
            "clip_semantic_unconditional_arm_active", "clip_semantic_unconditional_arm_requested"
        ),
        **{
            f"caption/global_{key}_{stage}_frac": ratio(f"global_{key}_{stage}", "caption_compatible")
            for key in ("task", "history")
            for stage in ("requested", "realized")
        },
        "caption/global_resume_frac": ratio("global_resume", "caption_compatible"),
        **{
            f"caption/global_{key}_gate_keep_frac": ratio(f"global_{key}_gate_keep", "caption_compatible")
            for key in ("task", "history", "resume")
        },
        **{f"caption/{state}_frac": ratio(state, "caption_compatible") for state in GLOBAL_GATE_STATE_KEYS},
        "caption/window_cover_count_mean": ratio("window_cover_count", "caption_compatible"),
        "caption/local_unconditional_cover_selected_frac": ratio(
            "local_unconditional_cover_selected", "caption_compatible"
        ),
        "caption/episode_mean_n": ratio("episode_task_count", "caption_compatible"),
        **{
            f"caption/episode_n_{n}_frac": ratio(f"episode_n_{n}", "caption_compatible")
            for n in range(MAX_TASKS_PER_EPISODE + 1)
        },
        "caption/local_unconditional_window_frac": ratio("local_unconditional_window", "window"),
        "caption/local_conditional_window_frac": ratio("local_conditional_window", "window"),
        "caption/likelihood_window_eligible_frac": ratio("likelihood_window_eligible", "window"),
        "caption/semantic_slot_empty_frac": ratio("semantic_slot_requested_empty", "semantic_slot"),
        "caption/semantic_slot_exhausted_frac": ratio("semantic_slot_exhausted", "semantic_slot_requested_occupied"),
        "caption/semantic_slot_empty_pool_frac": ratio("semantic_slot_empty_pool", "semantic_slot_requested_occupied"),
        "caption/semantic_slot_duplicate_exhausted_frac": ratio(
            "semantic_slot_duplicate_exhausted", "semantic_slot_requested_occupied"
        ),
        "caption/window_semantic_requested_frac": ratio("window_semantic_requested", "window"),
        "caption/window_semantic_realized_frac": ratio("window_semantic_realized", "window"),
        **{f"caption/semantic_requested_{s}_frac": ratio(f"selected_{s}", "semantic_text") for s in SOURCES},
        **{f"caption/semantic_realized_{s}_frac": ratio(f"realized_{s}", "semantic_text_realized") for s in SOURCES},
        **{f"caption/window_pool_{s}_nonempty_frac": ratio(f"pool_{s}_nonempty", "window") for s in SOURCES},
        "caption/window_time_frac": ratio("time_present", "window"),
        **{f"caption/{state}_frac": ratio(state, "window") for state in WINDOW_REQUESTED_STATE_KEYS},
        **{f"caption/{state}_frac": ratio(state, "window") for state in WINDOW_REALIZED_STATE_KEYS},
    }
    return out
