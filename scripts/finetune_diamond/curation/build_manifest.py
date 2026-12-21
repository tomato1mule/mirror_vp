# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import argparse
import gzip
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.finetune_diamond import subgoals
from scripts.finetune_diamond.build_video_index import ANNOTATION_SNAPSHOT
from scripts.finetune_diamond.curation.manifest import MANIFEST_VERSION, digest, rules_receipt
from scripts.finetune_diamond.data import arm_of_version, load_annotation_snapshot
from scripts.finetune_diamond.subgoals import CLIP_FRAMES, CLIP_TARGET_FRAMES, FPS, GOALS

GOAL_WEIGHT_EXPONENT = 0.25  # probability ~ distinct clip hours ** exponent
CLIPS_PER_30K_STEPS = 30_000 * 16  # the repeat statistics: 30,000 steps of 16 clips
DENSITY_SWEEP = (0.3, 0.5, 0.7, 0.8)
IDLE_SWEEP = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99)
LAG_SAMPLE = 200  # per (recording, mechanism), enough for corpus quantiles
DEFAULT_WORKERS = 24


def runs(mask: np.ndarray) -> list[list[int]]:
    """Inclusive [low, high] runs of True."""
    if not mask.any():
        return []
    padded = np.concatenate([[False], mask, [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return [[int(low), int(high) - 1] for low, high in zip(edges[::2], edges[1::2])]


def start_cover_counts(ok: np.ndarray, frames: int) -> np.ndarray:
    """How many True starts s have frame f among their targets s+1..s+640; shape [frames] int64."""
    diff = np.zeros(frames + 1, dtype=np.int64)
    starts = np.flatnonzero(ok)
    np.add.at(diff, starts + 1, 1)
    np.add.at(diff, starts + 1 + CLIP_TARGET_FRAMES, -1)
    return np.cumsum(diff[:frames])


def process(line: str) -> dict:
    """One timeline -> its events, legal starts and statistics, or the reason it is excluded."""
    timeline = json.loads(line)
    rel = timeline["rel"]
    version = rel.split("/", 1)[0]
    result = {"rel": rel, "version": version, "arm": arm_of_version(version)}
    if timeline.get("missing"):
        return {**result, "excluded": "sidecar"}
    frames, rows = int(timeline["frames"]), int(timeline["rows"])
    result["frames"] = frames
    if timeline["bad_rows"] or rows != frames - 1 or frames < CLIP_FRAMES:
        return {**result, "excluded": "sidecar"}
    extraction = subgoals.extract_events(timeline)
    events = sorted(extraction.events, key=lambda e: (e.support_start, e.end, e.goal))
    result["diagnostics"] = {
        "matched": extraction.diagnostics["matched"],
        "unmatched": extraction.diagnostics["unmatched"],
        "unclaimed_rises": extraction.diagnostics["unclaimed_rises"],
        "no_interval": extraction.diagnostics["no_interval"],
        "lags": {k: v[:LAG_SAMPLE] for k, v in extraction.diagnostics["lags"].items()},
    }
    core = subgoals.core_masks(events, frames)  # [G, frames]
    any_core = core.any(axis=0)
    active = subgoals.decode_bits(timeline["active_corrected"], rows).astype(np.int64)
    s = np.arange(frames - CLIP_FRAMES + 1)
    cum_any = np.concatenate([[0], np.cumsum(any_core, dtype=np.int64)])
    density = (cum_any[s + CLIP_FRAMES] - cum_any[s + 1]) / CLIP_TARGET_FRAMES  # targets s+1 .. s+640
    cum_active = np.concatenate([[0], np.cumsum(active)])
    idle = 1.0 - (cum_active[s + CLIP_TARGET_FRAMES] - cum_active[s]) / CLIP_TARGET_FRAMES  # actions s .. s+639
    idle_ok = idle <= subgoals.IDLE_FRACTION_MAX
    density_ok = density >= subgoals.DENSITY_MIN
    starts: dict[str, list[list[int]]] = {}
    goal_stats: dict[int, dict] = {}
    any_ok = np.zeros(len(s), dtype=bool)
    any_overlap = np.zeros(len(s), dtype=bool)
    for goal in sorted({event.goal for event in events}):
        cum_core = np.concatenate([[0], np.cumsum(core[goal], dtype=np.int64)])
        overlap = (cum_core[s + CLIP_FRAMES] - cum_core[s + 1]) > 0
        ok = overlap & idle_ok & density_ok
        any_ok |= ok
        any_overlap |= overlap
        if ok.any():
            starts[str(goal)] = runs(ok)
        counts = start_cover_counts(ok, frames)
        sweep = {}
        for threshold in DENSITY_SWEEP:
            passing = overlap & idle_ok & (density >= threshold)
            covered = start_cover_counts(passing, frames) > 0
            sweep[str(threshold)] = [int(covered.sum()), int((covered & core[goal]).sum())]
        goal_stats[goal] = {
            "events": int(sum(1 for event in events if event.goal == goal)),
            "core_frames": int(core[goal].sum()),
            "overlap_starts": int(overlap.sum()),
            "idle_rejected": int((overlap & ~idle_ok).sum()),
            "density_rejected": int((overlap & idle_ok & ~density_ok).sum()),
            "legal_starts": int(ok.sum()),
            "reachable_clip_frames": int((counts > 0).sum()),
            "reachable_core_frames": int(((counts > 0) & core[goal]).sum()),
            "density_sum": float(density[ok].sum()),
            "max_cover": int(counts.max()) if ok.any() else 0,
            "density_sweep": sweep,
        }
    covered_any = start_cover_counts(any_ok, frames) > 0
    result["events"] = [value for event in events for value in event.as_list()]
    result["starts"] = starts
    result["goal_stats"] = {str(goal): stats for goal, stats in goal_stats.items()}
    result["reachable_frames"] = int(covered_any.sum())
    result["effective_frames"] = int((covered_any & any_core).sum())
    result["any_core_frames"] = int(any_core.sum())
    result["idle_hist"] = {
        "corrected": [int((any_overlap & (idle > t)).sum()) for t in IDLE_SWEEP],
        "overlap_starts": int(any_overlap.sum()),
    }
    result["stuck_rows"] = int(timeline["stuck_until"])
    return result


def _hours(frames: int) -> float:
    return round(frames / FPS / 3600, 2)


def build(lines, snapshot: dict, *, workers: int = DEFAULT_WORKERS) -> tuple[dict, dict]:
    """Timeline lines (in their file's order) and the annotation snapshot -> (manifest, statistics)."""
    annotations = snapshot["annotations"]
    files, excluded = [], {"arm": 0, "sidecar": 0, "annotation": 0, "no_legal_start": 0}
    summed_keys = (
        "events",
        "core_frames",
        "overlap_starts",
        "idle_rejected",
        "density_rejected",
        "legal_starts",
        "reachable_clip_frames",
        "reachable_core_frames",
    )
    per_goal = {goal: {**dict.fromkeys(summed_keys, 0), "files": 0, "legal_files": 0} for goal in GOALS}
    # Per legal recording: max cover / legal starts (the peak per-frame draw share) and its mean crop density.
    peak_share: dict[str, list[float]] = {goal: [] for goal in GOALS}
    file_density: dict[str, list[float]] = {goal: [] for goal in GOALS}
    sweep_totals = {goal: {str(t): [0, 0] for t in DENSITY_SWEEP} for goal in GOALS}
    per_arm: dict[str, dict] = {}
    matched: dict[str, int] = {}
    unmatched: dict[str, int] = {}
    unclaimed: dict[str, int] = {}
    no_interval = dict.fromkeys(GOALS, 0)
    lags: dict[str, list[int]] = {}
    idle_corrected = np.zeros(len(IDLE_SWEEP), dtype=np.int64)
    idle_overlap = 0
    totals = {
        "admitted_files": 0,
        "admitted_frames": 0,
        "reachable_frames": 0,
        "effective_frames": 0,
        "any_core_frames": 0,
        "legal_files": 0,
        "stuck_files": 0,
        "stuck_rows": 0,
    }
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for count, result in enumerate(pool.map(process, lines, chunksize=8), start=1):
            if count % 2000 == 0:
                print(f"  {count} timelines in {time.monotonic() - started:.0f} s", flush=True)
            if result["arm"] is None:
                excluded["arm"] += 1
                continue
            if result.get("excluded"):
                excluded[result["excluded"]] += 1
                continue
            if result["rel"].removesuffix(".mp4") not in annotations:
                excluded["annotation"] += 1
                continue
            arm = per_arm.setdefault(
                result["arm"],
                {
                    "files": 0,
                    "frames": 0,
                    "legal_files": 0,
                    "reachable_frames": 0,
                    "effective_frames": 0,
                    "core_frames": dict.fromkeys(GOALS, 0),
                },
            )
            totals["admitted_files"] += 1
            totals["admitted_frames"] += result["frames"]
            for key in ("reachable_frames", "effective_frames", "any_core_frames"):
                totals[key] += result[key]
            totals["stuck_files"] += int(result["stuck_rows"] > 0)
            totals["stuck_rows"] += result["stuck_rows"]
            arm["files"] += 1
            arm["frames"] += result["frames"]
            arm["reachable_frames"] += result["reachable_frames"]
            arm["effective_frames"] += result["effective_frames"]
            diagnostics = result["diagnostics"]
            for key, value in diagnostics["matched"].items():
                matched[key] = matched.get(key, 0) + value
            for key, value in diagnostics["unmatched"].items():
                unmatched[key] = unmatched.get(key, 0) + value
            for key, value in diagnostics["unclaimed_rises"].items():
                unclaimed[key] = unclaimed.get(key, 0) + value
            for key, value in diagnostics["no_interval"].items():
                no_interval[key] += value
            for key, values in diagnostics["lags"].items():
                lags.setdefault(key, []).extend(values)
            hist = result["idle_hist"]
            idle_corrected += np.asarray(hist["corrected"])
            idle_overlap += hist["overlap_starts"]
            for goal_key, stats in result["goal_stats"].items():
                goal = GOALS[int(goal_key)]
                totals_goal = per_goal[goal]
                totals_goal["files"] += 1
                for key in summed_keys:
                    totals_goal[key] += stats[key]
                if stats["legal_starts"] > 0:
                    totals_goal["legal_files"] += 1
                    peak_share[goal].append(stats["max_cover"] / stats["legal_starts"])
                    file_density[goal].append(stats["density_sum"] / stats["legal_starts"])
                arm["core_frames"][goal] += stats["core_frames"]
                for threshold, (clip_frames, core_frames) in stats["density_sweep"].items():
                    sweep_totals[goal][threshold][0] += clip_frames
                    sweep_totals[goal][threshold][1] += core_frames
            if not result["starts"]:
                excluded["no_legal_start"] += 1
                continue
            totals["legal_files"] += 1
            arm["legal_files"] += 1
            files.append(
                {
                    "rel": result["rel"],
                    "version": result["version"],
                    "frames": result["frames"],
                    "events": result["events"],
                    "starts": result["starts"],
                }
            )
    clip_hours = np.asarray([per_goal[goal]["reachable_clip_frames"] / FPS / 3600 for goal in GOALS])
    if not (clip_hours > 0).any():
        raise ValueError("no subgoal has a legal crop: there is nothing to curate")
    raw_weights = np.where(clip_hours > 0, clip_hours**GOAL_WEIGHT_EXPONENT, 0.0)
    goal_probabilities = raw_weights / raw_weights.sum()
    per_goal_out = {}
    sampled_density = 0.0
    for goal, probability in zip(GOALS, goal_probabilities, strict=True):
        values = per_goal[goal]
        clips = probability * CLIPS_PER_30K_STEPS
        legal_files = max(values["legal_files"], 1)
        peaks = np.asarray(peak_share[goal] or [0.0])
        mean_density = float(np.mean(file_density[goal])) if file_density[goal] else 0.0
        sampled_density += probability * mean_density
        per_goal_out[goal] = {
            **values,
            "core_hours": _hours(values["core_frames"]),
            "reachable_clip_hours": _hours(values["reachable_clip_frames"]),
            "reachable_core_hours": _hours(values["reachable_core_frames"]),
            "probability": float(probability),
            "mean_crop_density": round(mean_density, 4),
            "clips_per_30k_steps": round(clips),
            "clips_per_file_30k": round(clips / legal_files, 1),
            # Trained target frames over distinct reachable frames.
            "avg_repeats_30k": round(clips * CLIP_TARGET_FRAMES / max(values["reachable_clip_frames"], 1), 2),
            # The most-covered frame of a recording: (draws per recording) x (share of its starts covering it).
            "max_repeats_30k": round(clips / legal_files * float(peaks.max()), 1),
            "p99_file_repeats_30k": round(clips / legal_files * float(np.quantile(peaks, 0.99)), 1),
        }
    lag_quantiles = {
        key: {q: int(np.quantile(values, q / 100)) for q in (1, 5, 50, 95, 99)}
        for key, values in sorted(lags.items())
        if values
    }
    statistics = {
        "totals": {
            **totals,
            "admitted_hours": _hours(totals["admitted_frames"]),
            "reachable_hours": _hours(totals["reachable_frames"]),
            "effective_hours": _hours(totals["effective_frames"]),
            "any_core_hours": _hours(totals["any_core_frames"]),
            "sampled_mean_density": round(sampled_density, 4),
        },
        "excluded": excluded,
        "per_goal": per_goal_out,
        "density_sweep": {
            goal: {
                threshold: {"reachable_clip_hours": _hours(clip_frames), "reachable_core_hours": _hours(core_frames)}
                for threshold, (clip_frames, core_frames) in sweep.items()
            }
            for goal, sweep in sweep_totals.items()
        },
        "per_arm": {
            arm: {
                **{k: v for k, v in values.items() if k != "core_frames"},
                "hours": _hours(values["frames"]),
                "reachable_hours": _hours(values["reachable_frames"]),
                "effective_hours": _hours(values["effective_frames"]),
                "core_hours": {goal: _hours(f) for goal, f in values["core_frames"].items()},
            }
            for arm, values in sorted(per_arm.items())
        },
        "matching": {
            "matched": matched,
            "unmatched": unmatched,
            "unclaimed_inventory_rises": unclaimed,
            "gains_without_interval": no_interval,
            "lag_rows_quantiles": lag_quantiles,
        },
        "idle": {
            "thresholds": list(IDLE_SWEEP),
            "overlap_starts": idle_overlap,
            "rejected_frac_corrected": [round(float(v) / max(idle_overlap, 1), 4) for v in idle_corrected],
        },
    }
    manifest = {
        "version": MANIFEST_VERSION,
        "goals": list(GOALS),
        "captions": dict(subgoals.CAPTIONS),
        "rules": rules_receipt(),
        "clip_frames": CLIP_FRAMES,
        "goal_probabilities": [float(p) for p in goal_probabilities],
        "goal_weight_exponent": GOAL_WEIGHT_EXPONENT,
        "annotation_snapshot": snapshot["snapshot_sha256"],
        "statistics": {"totals": statistics["totals"], "per_goal": statistics["per_goal"]},
        "files": files,
    }
    manifest["sha256"] = digest(manifest)
    return manifest, statistics


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text)
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--timelines", type=Path, required=True)
    parser.add_argument("--index-dir", type=Path, default=os.environ.get("VPT_INDEX_DIR") or None)
    parser.add_argument("--out", type=Path, required=True, help="the manifest JSON")
    parser.add_argument("--stats", type=Path, required=True, help="the statistics receipt JSON")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    args = parser.parse_args()
    if args.index_dir is None:
        parser.error("--index-dir is required (or VPT_INDEX_DIR)")
    started = time.monotonic()
    snapshot = load_annotation_snapshot(args.index_dir / ANNOTATION_SNAPSHOT)
    with gzip.open(args.timelines, "rt") as handle:
        manifest, statistics = build(handle, snapshot, workers=args.workers)
    _write(args.out, json.dumps(manifest, separators=(",", ":")))
    _write(args.stats, json.dumps({**statistics, "seconds": round(time.monotonic() - started, 1)}, indent=1))
    print(
        json.dumps(
            {
                "manifest": str(args.out),
                "sha256": manifest["sha256"],
                "files": len(manifest["files"]),
                "goal_probabilities": dict(zip(GOALS, manifest["goal_probabilities"])),
                "totals": statistics["totals"],
                "excluded": statistics["excluded"],
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
