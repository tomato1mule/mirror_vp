# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.finetune_diamond import subgoals

MANIFEST_VERSION = 1


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def rules_receipt() -> dict:
    """Every constant that changes which frames carry which subgoal; pinned by the manifest."""
    return {
        "captions_sha256": digest(subgoals.CAPTIONS),
        "mine_match": list(subgoals.MINE_MATCH),
        "craft_match": list(subgoals.CRAFT_MATCH),
        "place_match": list(subgoals.PLACE_MATCH),
        "pickup_match": list(subgoals.PICKUP_MATCH),
        "furnace_open_match": list(subgoals.FURNACE_OPEN_MATCH),
        "mining_lookback_s": dict(subgoals.MINING_LOOKBACK_S),
        "no_attack_core_s": subgoals.NO_ATTACK_CORE_S,
        "diamond_core_s": subgoals.DIAMOND_CORE_S,
        "iron_ore_core_s": subgoals.IRON_ORE_CORE_S,
        "gui_core_max_s": subgoals.GUI_CORE_MAX_S,
        "place_core_s": subgoals.PLACE_CORE_S,
        "pickup_max_gap_s": subgoals.PICKUP_MAX_GAP_S,
        "craft_session_slack": subgoals.CRAFT_SESSION_SLACK,
        "gather_tier": dict(subgoals.GATHER_TIER),
        "alternative_targets": [list(pair) for pair in subgoals.ALTERNATIVE_TARGETS],
        "q_alternative": subgoals.Q_ALTERNATIVE,
        "approach_s": dict(subgoals.APPROACH_S),
        "p_approach": subgoals.P_APPROACH,
        "event_fields": list(subgoals.EVENT_FIELDS),
        "density_min": subgoals.DENSITY_MIN,
        "idle_fraction_max": subgoals.IDLE_FRACTION_MAX,
        "clip_frames": subgoals.CLIP_FRAMES,
    }


class EventManifest:
    """A checked, read-only manifest: its files, their events and legal start ranges."""

    def __init__(self, path):
        snapshot = json.loads(Path(path).read_text())
        expected = snapshot.pop("sha256", None)
        if snapshot.get("version") != MANIFEST_VERSION or digest(snapshot) != expected:
            raise ValueError(f"invalid or modified event manifest: {path}")
        if snapshot["goals"] != list(subgoals.GOALS) or snapshot["captions"] != subgoals.CAPTIONS:
            raise ValueError(f"{path}: the subgoal vocabulary differs from subgoals.py")
        if snapshot["rules"] != rules_receipt():
            raise ValueError(f"{path} was built under other subgoal rules; rebuild it")
        self.sha256 = expected
        self.clip_frames = int(snapshot["clip_frames"])
        self.annotation_snapshot = snapshot["annotation_snapshot"]
        self.statistics = snapshot["statistics"]
        self.goal_probabilities = np.asarray(snapshot["goal_probabilities"], dtype=np.float64)
        if self.goal_probabilities.shape != (len(subgoals.GOALS),) or abs(self.goal_probabilities.sum() - 1) > 1e-9:
            raise ValueError(f"{path}: subgoal probabilities must cover every subgoal and sum to one")
        self.files = snapshot["files"]
        self.events = [
            np.asarray(entry["events"], dtype=np.int64).reshape(-1, len(subgoals.EVENT_FIELDS)) for entry in self.files
        ]
        self.starts: list[dict[int, np.ndarray]] = []  # per file: goal -> inclusive [low, high] rows
        for entry in self.files:
            ranges = {int(goal): np.asarray(r, dtype=np.int64).reshape(-1, 2) for goal, r in entry["starts"].items()}
            for goal, rows in ranges.items():
                if (rows[:, 1] < rows[:, 0]).any() or rows.min() < 0 or rows.max() > entry["frames"] - self.clip_frames:
                    raise ValueError(f"{path}: illegal start range for goal {goal} in {entry['rel']}")
            self.starts.append(ranges)

    @property
    def contract(self) -> dict:
        return {
            "event_manifest": self.sha256,
            "goal_probabilities": [float(p) for p in self.goal_probabilities],
            "files": len(self.files),
        }


def crop_events(events: np.ndarray, start: int, clip_frames: int) -> list[list[int]]:
    """Of one recording's events `[n, len(EVENT_FIELDS)]`, those whose label (support or core)
    overlaps the crop's targets `start + 1 .. start + clip_frames - 1`, as lists."""
    first, last = start + 1, start + clip_frames - 1
    keep = (events[:, 1] <= last) & (events[:, 3] > first)
    return events[keep].tolist()
