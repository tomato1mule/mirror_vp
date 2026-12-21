# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import base64
import math
from dataclasses import dataclass

import numpy as np

# `extract_events(timeline)` emits `(goal, support_start, core_start, end, tau, alternative)` in video frames:
#   - `end` (exclusive): first frame whose inventory reflects completion (when the live controller switches subgoal).
#   - `[core_start, end)`: active task interval (counted toward `DENSITY_MIN` in `build_manifest.py`).
#   - `[support_start, core_start)`: approach window for gathering subgoals (caption probability `P_APPROACH * exp(-d / tau)`).
#   - `alternative`: secondary goal index (e.g. cobblestone mined with stone/iron pickaxe toward iron_ore/diamond), or -1.
FPS = 20

# Plan order. Repeated plan steps (placing and picking up the crafting table) share one subgoal.
GOALS = (
    "log",
    "planks",
    "stick",
    "crafting_table",
    "place_crafting_table",
    "wooden_pickaxe",
    "pick_up_crafting_table",
    "cobblestone",
    "stone_pickaxe",
    "furnace",
    "iron_ore",
    "place_furnace",
    "load_furnace",
    "iron_ingot",
    "iron_pickaxe",
    "diamond",
)
GOAL_INDEX = {goal: index for index, goal in enumerate(GOALS)}
# "Current subgoal: {item}." plus one short instruction phrased like the VPT pretraining control
# captions it echoes. No plan position and no quantity: the inference controller owns both.
CAPTION_INSTRUCTIONS = {
    "log": "Approach a tree trunk and chop it to collect logs.",
    "planks": "Open the inventory and craft wood planks from logs.",
    "stick": "Craft sticks using wood planks in the crafting grid.",
    "crafting_table": "Open the inventory and craft a crafting table using wood planks.",
    "place_crafting_table": "Place the crafting table on the ground.",
    "wooden_pickaxe": "Open the crafting table interface and craft a wooden pickaxe.",
    "pick_up_crafting_table": "Break the crafting table and pick it up.",
    "cobblestone": "Mine stone blocks with the pickaxe to collect cobblestone.",
    "stone_pickaxe": "Craft a stone pickaxe using cobblestone and sticks in the crafting grid.",
    "furnace": "Craft a furnace using cobblestone in the crafting grid.",
    "iron_ore": "Mine the iron ore block with the stone pickaxe.",
    "place_furnace": "Place the furnace on the ground.",
    "load_furnace": "Open the furnace interface and place iron ore and fuel inside.",
    "iron_ingot": "Open the furnace interface and take the iron ingots from the output slot.",
    "iron_pickaxe": "Craft an iron pickaxe using iron ingots and sticks in the crafting grid.",
    "diamond": "Mine the diamond ore block with the iron pickaxe.",
}
CAPTIONS = {goal: f"Current subgoal: {goal.replace('_', ' ')}. {CAPTION_INSTRUCTIONS[goal]}" for goal in GOALS}

# Columns of the timeline's inventory ladder (`curation/timelines.INVENTORY_LADDER`).
PHASE_COLUMN = {
    "log": 0,
    "planks": 1,
    "stick": 2,
    "crafting_table": 3,
    "wooden_pickaxe": 4,
    "cobblestone": 5,
    "stone_pickaxe": 6,
    "furnace": 7,
    "iron_ore": 10,
    "iron_ingot": 11,
    "iron_pickaxe": 12,
    "diamond": 13,
}
# Mechanism statistic -> (goal, inventory column). Mining codes list every source block of the drop.
MINE_GOALS = {
    "mine:log": ("log", "log"),
    "mine:stone": ("cobblestone", "cobblestone"),
    "mine:cobblestone": ("cobblestone", "cobblestone"),
    "mine:iron_ore": ("iron_ore", "iron_ore"),
    "mine:diamond_ore": ("diamond", "diamond"),
}
CRAFT_GOALS = {
    "craft:planks": "planks",
    "craft:stick": "stick",
    "craft:crafting_table": "crafting_table",
    "craft:wooden_pickaxe": "wooden_pickaxe",
    "craft:stone_pickaxe": "stone_pickaxe",
    "craft:furnace": "furnace",
    "craft:iron_ingot": "iron_ingot",
    "craft:iron_pickaxe": "iron_pickaxe",
}
PLACE_GOALS = {
    "use:crafting_table": ("place_crafting_table", "crafting_table"),
    "use:furnace": ("place_furnace", "furnace"),
}
GUI_GOALS = frozenset(CRAFT_GOALS.values())  # the crafts and the ingot take happen inside a GUI session

# Match windows, in rows relative to the statistic's row (inclusive). A statistic can trail or lead
# the inventory by about a second; a dropped block reaches the inventory after at least the 10-tick
# pickup delay and, if it rolls away, up to several seconds later.
MINE_MATCH = (-20, 200)
CRAFT_MATCH = (-20, 60)
PLACE_MATCH = (-20, 5)
PICKUP_MATCH = (-20, 200)
FURNACE_OPEN_MATCH = (-10, 20)  # interact_with_furnace rows relative to a GUI session's open

# Task intervals (seconds).
MINING_LOOKBACK_S = {"log": 8.0, "cobblestone": 6.0}
NO_ATTACK_CORE_S = 2.0  # a mining gain with no attack inside its lookback
DIAMOND_CORE_S = 30.0
IRON_ORE_CORE_S = 15.0
GUI_CORE_MAX_S = 30.0  # a GUI core never reaches further back than this (minutes-long GUI stays)
PLACE_CORE_S = 5.0
PICKUP_MAX_GAP_S = 10.0  # GUI close -> pickup
CRAFT_SESSION_SLACK = 20  # rows after a GUI close in which an inventory change still belongs to that session
# Gathering tiers: where gathering subgoals meet in one window the highest tier takes it. Crafting,
# placement, pickup and furnace subgoals are not gathering and are never overridden.
GATHER_TIER = {"log": 0, "cobblestone": 1, "iron_ore": 2, "diamond": 3}
GATHER_TIER_BY_INDEX = {GOAL_INDEX[goal]: tier for goal, tier in GATHER_TIER.items()}
# Cobblestone mined with a stone or iron pickaxe may be collecting cobblestone or digging toward
# that tool's next target: its frames are read as the alternative with probability Q_ALTERNATIVE.
ALTERNATIVE_TARGETS = (("iron_pickaxe", "diamond"), ("stone_pickaxe", "iron_ore"))  # best pickaxe first
Q_ALTERNATIVE = 0.5
# Approach supports (2 tau, seconds). The caption probability decays from P_APPROACH at the core's
# edge with scale tau = APPROACH_S / 2: 0.90, 0.33 at tau, 0.12 at 2 tau.
APPROACH_S = {"log": 10.0, "cobblestone": 10.0, "iron_ore": 10.0, "diamond": 20.0}
P_APPROACH = 0.9

# The curated clip (`curation/build_manifest.py`): one first frame and 640 target frames. A legal
# crop for a subgoal touches one of its cores with at least one target frame, at least DENSITY_MIN
# of its targets lie in some subgoal's core, and at most IDLE_FRACTION_MAX of the actions producing
# them are idle.
CLIP_FRAMES = 641
CLIP_TARGET_FRAMES = 640
DENSITY_MIN = 0.5
IDLE_FRACTION_MAX = 0.5
EVENT_FIELDS = ("goal", "support_start", "core_start", "end", "tau", "alternative")


@dataclass(frozen=True)
class Event:
    goal: int  # index into GOALS
    support_start: int
    core_start: int
    end: int  # the completion frame (exclusive end of the label)
    tau: int  # decay scale in frames; 0 for a subgoal without a support
    alternative: int = -1  # another goal this event may serve (ALTERNATIVE_TARGETS), -1 if none

    def as_list(self) -> list[int]:
        return [self.goal, self.support_start, self.core_start, self.end, self.tau, self.alternative]


def expand_change_points(points: list, rows: int) -> np.ndarray:
    """`[[row, value], ...]` -> per-row values; shape [rows] or [rows, width]."""
    change_rows = np.asarray([int(row) for row, _ in points], dtype=np.int64)
    values = np.asarray([value for _, value in points], dtype=np.int64)
    if len(change_rows) == 0 or change_rows[0] != 0 or (np.diff(change_rows) <= 0).any() or change_rows[-1] >= rows:
        raise ValueError(f"change points must start at row 0 and increase within {rows} rows")
    index = np.searchsorted(change_rows, np.arange(rows), side="right") - 1
    return values[index]


def decode_bits(encoded: str, rows: int) -> np.ndarray:
    bits = np.unpackbits(np.frombuffer(base64.b64decode(encoded), dtype=np.uint8), bitorder="little")
    return bits[:rows].astype(bool)


def gui_sessions(gui: list, rows: int) -> list[tuple[int, int]]:
    """`[open, close)` row intervals of an open GUI; a session open at the end closes at `rows`."""
    sessions, opened = [], None
    for row, is_open, _inventory in gui:
        if is_open and opened is None:
            opened = row
        elif not is_open and opened is not None:
            sessions.append((opened, row))
            opened = None
    if opened is not None:
        sessions.append((opened, rows))
    return sessions


def _changes(totals: np.ndarray) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """(rises, falls) of one inventory column: lists of (row, amount)."""
    delta = np.diff(totals, prepend=totals[:1])
    rises = [(int(r), int(delta[r])) for r in np.flatnonzero(delta > 0)]
    falls = [(int(r), int(-delta[r])) for r in np.flatnonzero(delta < 0)]
    return rises, falls


def _claim(changes: list[tuple[int, int]], claimed: set[int], low: int, high: int, amount: int) -> list[int]:
    """First come first served: unclaimed change rows in [low, high], until `amount` units are covered."""
    rows, covered = [], 0
    for row, size in changes:
        if row < low:
            continue
        if row > high or covered >= amount:
            break
        if row in claimed:
            continue
        claimed.add(row)
        rows.append(row)
        covered += size
    return rows


@dataclass
class Extraction:
    events: list[Event]
    diagnostics: dict  # per mechanism: matched / unmatched counts, lags; unclaimed rises; gains without an interval


def extract_events(timeline: dict) -> Extraction:
    """One timeline -> subgoal events (unsorted) and matching diagnostics."""
    rows = int(timeline["rows"])
    totals = expand_change_points(timeline["phase_totals"], rows)  # [rows, 15]
    deaths = sorted(int(r) for r in timeline["deaths"])
    sessions = gui_sessions(timeline["gui"], rows)
    gui_open = np.zeros(rows, dtype=bool)
    for opened, closed in sessions:
        gui_open[opened:closed] = True
    mining = expand_change_points(timeline["attack"], rows).astype(bool) & ~gui_open  # [rows]
    session_open = np.full(rows + CRAFT_SESSION_SLACK + 1, -1, dtype=np.int64)
    for opened, closed in sessions:
        session_open[opened : min(closed + CRAFT_SESSION_SLACK, len(session_open))] = opened
    closes = np.asarray([closed for _opened, closed in sessions], dtype=np.int64)
    changes = {name: _changes(totals[:, column]) for name, column in PHASE_COLUMN.items()}
    claimed: dict[str, set[int]] = {name: set() for name in PHASE_COLUMN}
    stats = sorted((int(row), code, int(delta)) for row, code, delta in timeline["ext"])
    diagnostics: dict = {
        "matched": {},
        "unmatched": {},
        "lags": {},
        "unclaimed_rises": {},
        "no_interval": dict.fromkeys(GOALS, 0),
    }

    def note(mechanism: str, lags: list[int]) -> None:
        if lags:
            diagnostics["matched"][mechanism] = diagnostics["matched"].get(mechanism, 0) + 1
            diagnostics["lags"].setdefault(mechanism, []).append(lags[0])
        else:
            diagnostics["unmatched"][mechanism] = diagnostics["unmatched"].get(mechanism, 0) + 1

    raw: list[tuple[str, int]] = []  # (goal, completion frame)
    # Crafts first: they claim crafting-table rises before the pickup may.
    for row, code, delta in stats:
        goal = CRAFT_GOALS.get(code)
        if goal is None:
            continue
        hits = _claim(changes[goal][0], claimed[goal], row + CRAFT_MATCH[0], row + CRAFT_MATCH[1], delta)
        note(code, [hit - row for hit in hits])
        raw += [(goal, hit) for hit in hits]
    for row, code, delta in stats:
        if code in MINE_GOALS:
            goal, column = MINE_GOALS[code]
            hits = _claim(changes[column][0], claimed[column], row + MINE_MATCH[0], row + MINE_MATCH[1], delta)
            note(code, [hit - row for hit in hits])
            raw += [(goal, hit) for hit in hits]
        elif code == "mine:crafting_table":
            hits = _claim(
                changes["crafting_table"][0],
                claimed["crafting_table"],
                row + PICKUP_MATCH[0],
                row + PICKUP_MATCH[1],
                delta,
            )
            note(code, [hit - row for hit in hits])
            raw += [("pick_up_crafting_table", hit) for hit in hits]
    placed: dict[str, set[int]] = {"crafting_table": set(), "furnace": set()}
    for row, code, delta in stats:
        if code in PLACE_GOALS:
            goal, column = PLACE_GOALS[code]
            hits = _claim(changes[column][1], placed[column], row + PLACE_MATCH[0], row + PLACE_MATCH[1], delta)
            note(code, [hit - row for hit in hits])
            raw += [(goal, hit) for hit in hits]
    for name, column_changes in changes.items():
        diagnostics["unclaimed_rises"][name] = sum(
            1 for row, _ in column_changes[0] if row not in claimed[name] and row > 0
        )

    cores: list[tuple[str, int, int, int | None]] = []  # (goal, core start, completion, GUI session open)
    for goal, end in raw:
        if end <= 0:
            continue
        if goal in MINING_LOOKBACK_S:
            low = max(end - int(MINING_LOOKBACK_S[goal] * FPS), 0)
            attacking = np.flatnonzero(mining[low:end])
            if len(attacking):
                run_start = int(attacking[-1])
                while run_start > 0 and mining[low + run_start - 1]:
                    run_start -= 1
                core_start = low + run_start
            else:
                core_start = end - int(NO_ATTACK_CORE_S * FPS)
        elif goal == "diamond":
            core_start = end - int(DIAMOND_CORE_S * FPS)
        elif goal == "iron_ore":
            core_start = end - int(IRON_ORE_CORE_S * FPS)
        elif goal in GUI_GOALS:
            opened = int(session_open[end]) if end < len(session_open) else -1
            if not 0 <= opened < end:
                diagnostics["no_interval"][goal] += 1
                continue
            core_start = max(opened, end - int(GUI_CORE_MAX_S * FPS))
            cores.append((goal, core_start, end, opened))
            continue
        elif goal in ("place_crafting_table", "place_furnace"):
            station = "crafting_table" if goal == "place_crafting_table" else "furnace"
            arrived = [row for row, _amount in changes[station][0] if row < end]
            core_start = max(end - int(PLACE_CORE_S * FPS), arrived[-1] if arrived else 0)
        elif goal == "pick_up_crafting_table":
            earlier = closes[closes <= end]
            if not len(earlier) or end - int(earlier[-1]) > int(PICKUP_MAX_GAP_S * FPS):
                diagnostics["no_interval"][goal] += 1
                continue
            core_start = int(earlier[-1])
        else:
            raise AssertionError(f"no task interval rule for {goal}")
        cores.append((goal, core_start, end, None))

    furnace_opens = np.asarray([row for row, code, _delta in stats if code == "interact:furnace"], dtype=np.int64)
    iron_ore = totals[:, PHASE_COLUMN["iron_ore"]]
    items_total = expand_change_points(timeline["items_total"], rows)  # [rows] whole-inventory item count
    for opened, closed in sessions:
        near = (furnace_opens >= opened + FURNACE_OPEN_MATCH[0]) & (furnace_opens <= opened + FURNACE_OPEN_MATCH[1])
        if not near.any():
            continue
        falls = np.flatnonzero(np.diff(iron_ore[opened : min(closed + CRAFT_SESSION_SLACK, rows)]) < 0)
        if len(falls):
            loaded = opened + int(falls[0]) + 1
            decreases = np.flatnonzero(np.diff(items_total[opened : min(closed, rows)]) < 0)
            if len(decreases):
                loaded = max(loaded, opened + int(decreases[-1]) + 1)
            cores.append(("load_furnace", opened, loaded, opened))

    # Chain the subgoals of one GUI session: each starts no earlier than the session's previous completion.
    completions: dict[int, list[int]] = {}
    for _goal, _core_start, end, opened in cores:
        if opened is not None:
            completions.setdefault(opened, []).append(end)
    chained = []
    for goal, core_start, end, opened in cores:
        if opened is not None:
            earlier = [done for done in completions[opened] if done < end]
            if earlier:
                core_start = max(core_start, max(earlier))
        chained.append((goal, core_start, end))

    events: list[Event] = []
    for goal, core_start, end in chained:
        last_death = max((d for d in deaths if d < end), default=0)
        core_start = max(core_start, last_death, 0)
        if core_start >= end:
            continue
        tau = int(APPROACH_S[goal] / 2 * FPS) if goal in APPROACH_S else 0
        support_start = max(core_start - 2 * tau, last_death, 0)
        alternative = -1
        held = totals[min(end, rows - 1)]
        if goal == "cobblestone":
            for pickaxe, target in ALTERNATIVE_TARGETS:
                if held[PHASE_COLUMN[pickaxe]] > 0:
                    alternative = GOAL_INDEX[target]
                    break
        events.append(Event(GOAL_INDEX[goal], support_start, core_start, end, tau, alternative))
    return Extraction(events, diagnostics)


def core_masks(events: list[Event], frames: int) -> np.ndarray:
    """Per-subgoal task-interval frames; shape [len(GOALS), frames] bool."""
    masks = np.zeros((len(GOALS), frames), dtype=bool)
    for event in events:
        masks[event.goal, event.core_start : min(event.end, frames)] = True
    return masks


def window_labels(
    events: list[list[int]], first_frame: int, last_frame: int
) -> tuple[dict[int, float], dict[int, tuple[float, float]]]:
    """The subgoal labels a window touches, for its target frames [first, last] (inclusive).

    Returns `(cores, approaches)`:
    - cores: for every subgoal whose task interval the window touches, its frames inside the window;
    - approaches: for every subgoal whose approach support alone the window touches, its support
      frames inside the window and the largest `exp(-(core_start - last_frame) / tau)` over its
      events. Empty whenever `cores` is non-empty after gathering-tier filtering.
    An event with an alternative goal splits its frames: `Q_ALTERNATIVE` to the alternative, the
    rest to its own goal. Where gathering subgoals meet across task intervals or approaches, the
    highest gathering tier among the window's touched events takes the window and lower gathering
    shares leave both `cores` and `approaches`; non-gathering subgoals are unaffected. The caller
    draws one subgoal in proportion to these frame shares.
    """
    cores: dict[int, float] = {}
    approaches: dict[int, tuple[float, float]] = {}
    touched: set[int] = set()
    for goal, support_start, core_start, end, tau, alternative in events:
        if last_frame < support_start or first_frame >= end:
            continue
        core_frames = min(last_frame + 1, end) - max(first_frame, core_start)
        if core_frames > 0:
            touched.add(goal)
            for share_goal, share in _frame_shares(goal, alternative, core_frames):
                cores[share_goal] = cores.get(share_goal, 0.0) + share
            continue
        # The window lies in [support_start, core_start): a support exists, so tau > 0.
        support_frames = min(last_frame + 1, core_start) - max(first_frame, support_start)
        if support_frames > 0:
            touched.add(goal)
            weight = math.exp(-(core_start - last_frame) / tau)
            for share_goal, share in _frame_shares(goal, alternative, support_frames):
                frames, best = approaches.get(share_goal, (0.0, 0.0))
                approaches[share_goal] = (frames + share, max(best, weight))
    tiers = [GATHER_TIER_BY_INDEX[goal] for goal in touched if goal in GATHER_TIER_BY_INDEX]
    if tiers:  # the highest gathering tier takes the window; lower gathering subgoals do not compete
        top = max(tiers)
        cores = {goal: n for goal, n in cores.items() if GATHER_TIER_BY_INDEX.get(goal, top) >= top}
        approaches = {goal: v for goal, v in approaches.items() if GATHER_TIER_BY_INDEX.get(goal, top) >= top}
    return cores, ({} if cores else approaches)


def _frame_shares(goal: int, alternative: int, frames: int) -> tuple[tuple[int, float], ...]:
    if alternative < 0:
        return ((goal, float(frames)),)
    return ((goal, (1.0 - Q_ALTERNATIVE) * frames), (alternative, Q_ALTERNATIVE * frames))
