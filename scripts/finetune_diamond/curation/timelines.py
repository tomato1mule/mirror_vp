# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

# Compresses each admitted recording's raw VPT `.jsonl` into a change-point timeline JSON line:
#   - Row `i` (0-based non-blank line) is the transition `frame i -> i + 1`. The first row carrying a
#     `stats` dict sets the baseline (never emitted as a positive delta).
#   - Stuck-attack fix: recordings starting with `newButtons == [0]` on row 0 had button 0 stuck from
#     prior gameplay; button 0 is stripped from `attack` and `active_corrected` (base64 activity bitset)
#     through `stuck_until` (until genuinely pressed again).
#   - Emitted keys: `rel`, `version`, `frames`, `rows`, `bad_rows`, `phase_totals` (`[[row, [15 ints]]]`),
#     `items_total`, `gui`, `attack`, `ext` (`[[row, code, delta]]`), `deaths`, `active_corrected`, `stuck_until`.

import argparse
import base64
import gzip
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts.finetune_diamond.build_video_index import ANNOTATION_SNAPSHOT, VIDEO_INDEX
from scripts.finetune_diamond.data import arm_of_version, load_annotation_snapshot, load_video_index
from scripts.finetune_diamond.subgoals import CLIP_FRAMES

# The inventory ladder of `phase_totals` (the VPT reward-table items; `subgoals.PHASE_COLUMN` reads
# twelve of its columns).
INVENTORY_LADDER = (
    "log",
    "planks",
    "stick",
    "crafting_table",
    "wooden_pickaxe",
    "cobblestone",
    "stone_pickaxe",
    "furnace",
    "coal",
    "torch",
    "iron_ore",
    "iron_ingot",
    "iron_pickaxe",
    "diamond",
    "diamond_pickaxe",
)
LADDER_INDEX = {name: index for index, name in enumerate(INVENTORY_LADDER)}
EXACT_ITEM = {
    "stick": "stick",
    "crafting_table": "crafting_table",
    "wooden_pickaxe": "wooden_pickaxe",
    "cobblestone": "cobblestone",
    "stone_pickaxe": "stone_pickaxe",
    "furnace": "furnace",
    "coal": "coal",
    "torch": "torch",
    "iron_ore": "iron_ore",
    "iron_ingot": "iron_ingot",
    "iron_pickaxe": "iron_pickaxe",
    "diamond": "diamond",
    "diamond_pickaxe": "diamond_pickaxe",
    "diamond_shovel": "diamond_pickaxe",
}

MINE_PREFIX = "minecraft.mine_block:minecraft."
CRAFT_PREFIX = "minecraft.craft_item:minecraft."
PICKUP_PREFIX = "minecraft.pickup:minecraft."
EXT_EXACT = {
    "minecraft.mine_block:minecraft.stone": "mine:stone",
    "minecraft.mine_block:minecraft.cobblestone": "mine:cobblestone",
    "minecraft.mine_block:minecraft.iron_ore": "mine:iron_ore",
    "minecraft.mine_block:minecraft.diamond_ore": "mine:diamond_ore",
    "minecraft.mine_block:minecraft.crafting_table": "mine:crafting_table",
    "minecraft.mine_block:minecraft.furnace": "mine:furnace",
    "minecraft.craft_item:minecraft.stick": "craft:stick",
    "minecraft.craft_item:minecraft.crafting_table": "craft:crafting_table",
    "minecraft.craft_item:minecraft.wooden_pickaxe": "craft:wooden_pickaxe",
    "minecraft.craft_item:minecraft.stone_pickaxe": "craft:stone_pickaxe",
    "minecraft.craft_item:minecraft.furnace": "craft:furnace",
    "minecraft.craft_item:minecraft.iron_ingot": "craft:iron_ingot",
    "minecraft.craft_item:minecraft.iron_pickaxe": "craft:iron_pickaxe",
    "minecraft.use_item:minecraft.crafting_table": "use:crafting_table",
    "minecraft.use_item:minecraft.furnace": "use:furnace",
    "minecraft.pickup:minecraft.cobblestone": "pickup:cobblestone",
    "minecraft.pickup:minecraft.iron_ore": "pickup:iron_ore",
    "minecraft.pickup:minecraft.diamond": "pickup:diamond",
    "minecraft.pickup:minecraft.crafting_table": "pickup:crafting_table",
    "minecraft.pickup:minecraft.furnace": "pickup:furnace",
    "minecraft.custom:minecraft.interact_with_crafting_table": "interact:crafting_table",
    "minecraft.custom:minecraft.interact_with_furnace": "interact:furnace",
    "minecraft.custom:minecraft.deaths": "deaths",
}
EXT_CODES = tuple(sorted(set(EXT_EXACT.values()) | {"mine:log", "craft:planks", "pickup:log"}))
DEFAULT_WORKERS = 24


def ladder_index(name: str) -> int | None:
    """One inventory item id -> its ladder column; every wood type is a log or planks."""
    name = name.removeprefix("minecraft:")
    if name == "log" or name.endswith("_log"):
        return LADDER_INDEX["log"]
    if name == "planks" or name.endswith("_planks"):
        return LADDER_INDEX["planks"]
    item = EXACT_ITEM.get(name)
    return None if item is None else LADDER_INDEX[item]


def ext_code(key: str) -> str | None:
    """Statistic key -> tracked code; logs and planks match every wood type like `ladder_index`."""
    code = EXT_EXACT.get(key)
    if code is not None:
        return code
    for prefix, kind, family in (
        (MINE_PREFIX, "mine", "log"),
        (CRAFT_PREFIX, "craft", "planks"),
        (PICKUP_PREFIX, "pickup", "log"),
    ):
        if key.startswith(prefix):
            item = key[len(prefix) :]
            return f"{kind}:{family}" if item == family or item.endswith(f"_{family}") else None
    return None


def pack_bits(bits: bytearray) -> str:
    packed = bytearray((len(bits) + 7) // 8)
    for position, bit in enumerate(bits):
        if bit:
            packed[position >> 3] |= 1 << (position & 7)
    return base64.b64encode(bytes(packed)).decode("ascii")


def read_rows(lines):
    """Yield `(row, bad)`: blank lines skipped, an unparsable or undecodable line repeats the previous row."""
    previous_row = None
    for line in lines:
        if not line.strip():
            continue
        try:
            text = line.decode("utf-8") if isinstance(line, (bytes, bytearray)) else line
            row = json.loads(text)
            if not isinstance(row, dict):
                raise ValueError("row is not an object")
            bad = False
        except UnicodeDecodeError, ValueError:
            row = previous_row if previous_row is not None else {}
            bad = True
        previous_row = row
        yield row, bad


def extract_rows(rows_iter, *, rel: str, frames: int) -> dict:
    """One recording's rows -> its timeline (the fields of the module docstring)."""
    phase_totals, gui, attack, items_total, ext, deaths = [], [], [], [], [], []
    corrected_bits = bytearray()
    previous_stats: dict = {}
    tracked: dict[str, str] = {}
    previous_totals = previous_gui = previous_attack = previous_items = None
    rows = bad_rows = 0
    attack_is_stuck = False
    stuck_until = 0
    for row, bad in rows_iter:
        bad_rows += int(bad)
        index = rows
        rows += 1
        totals = [0] * len(INVENTORY_LADDER)
        items = 0
        for stack in row.get("inventory") or []:
            name = str(stack.get("type") or "")
            quantity = int(stack.get("quantity") or 0)
            if not name or name == "none" or quantity <= 0:
                continue
            items += quantity
            column = ladder_index(name)
            if column is not None:
                totals[column] += quantity
        if totals != previous_totals:
            phase_totals.append([index, totals])
            previous_totals = totals
        if items != previous_items:
            items_total.append([index, items])
            previous_items = items
        gui_state = (bool(row.get("isGuiOpen")), bool(row.get("isGuiInventory")))
        if gui_state != previous_gui:
            gui.append([index, int(gui_state[0]), int(gui_state[1])])
            previous_gui = gui_state
        mouse = row.get("mouse") or {}
        new_buttons = mouse.get("newButtons") or []
        if index == 0:
            attack_is_stuck = new_buttons == [0]
        elif attack_is_stuck and 0 in new_buttons:
            attack_is_stuck = False
        buttons = list(mouse.get("buttons") or [])
        if attack_is_stuck:
            buttons = [button for button in buttons if button != 0]
            stuck_until = index + 1
        keyboard = row.get("keyboard") or {}
        active = bool(keyboard.get("keys")) or bool(mouse.get("dx", 0) or mouse.get("dy", 0)) or bool(buttons)
        corrected_bits.append(1 if active else 0)
        attack_held = 0 in buttons
        if attack_held != previous_attack:
            attack.append([index, int(attack_held)])
            previous_attack = attack_held
        stats = row.get("stats") or {}
        if not stats:
            continue
        if len(stats) != len(previous_stats):  # statistics only accumulate: a new key changes the count
            for key in stats:
                if key not in tracked and (code := ext_code(key)) is not None:
                    tracked[key] = code
        if previous_stats:
            increases: dict[str, int] = {}
            for key, code in tracked.items():
                delta = int(stats.get(key, 0)) - int(previous_stats.get(key, 0))
                if delta > 0:
                    increases[code] = increases.get(code, 0) + delta
            for code in sorted(increases):
                ext.append([index, code, increases[code]])
            if "deaths" in increases:
                deaths.append(index)
        previous_stats = stats
    return {
        "rel": rel,
        "version": rel.split("/", 1)[0],
        "frames": int(frames),
        "rows": rows,
        "bad_rows": bad_rows,
        "phase_totals": phase_totals,
        "items_total": items_total,
        "gui": gui,
        "attack": attack,
        "ext": ext,
        "deaths": deaths,
        "active_corrected": pack_bits(corrected_bits),
        "stuck_until": stuck_until,
    }


def extract_file(data_root: str, rel: str, frames: int) -> dict:
    """The timeline of `<data_root>/<rel>`'s recorder file; `{"rel", "missing": True}` without one."""
    path = Path(data_root, rel).with_suffix(".jsonl")
    try:
        # Strict UTF-8 per line inside `read_rows`: undecodable bytes count as bad rows instead of silently mutating strings.
        with open(path, "rb") as handle:
            return extract_rows(read_rows(handle), rel=rel, frames=frames)
    except FileNotFoundError:
        return {"rel": rel, "missing": True}


def candidates(index: list[tuple[str, int]], annotations) -> list[tuple[str, int]]:
    """The recordings worth a timeline, in path order: admitted version, annotated, one clip long."""
    return sorted(
        (rel, n_frames)
        for rel, n_frames in index
        if arm_of_version(rel.split("/", 1)[0]) is not None
        and rel.removesuffix(".mp4") in annotations
        and n_frames >= CLIP_FRAMES
    )


def write_timelines(data_root, items: list[tuple[str, int]], out: Path, *, workers: int = DEFAULT_WORKERS) -> int:
    """Extract `items` in order into the gzip JSON lines file `out` (no timestamp in the header)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    started, count = time.monotonic(), 0
    with ProcessPoolExecutor(max_workers=workers) as pool, open(temporary, "wb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as handle:
            rels, frames = [rel for rel, _ in items], [n for _, n in items]
            for timeline in pool.map(extract_file, [str(data_root)] * len(items), rels, frames, chunksize=4):
                handle.write((json.dumps(timeline, separators=(",", ":")) + "\n").encode())
                count += 1
                if count % 1000 == 0:
                    print(f"  {count}/{len(items)} timelines in {time.monotonic() - started:.0f} s", flush=True)
    os.replace(temporary, out)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=os.environ.get("VPT_DATA_ROOT") or None)
    parser.add_argument("--index-dir", type=Path, default=os.environ.get("VPT_INDEX_DIR") or None)
    parser.add_argument("--out", type=Path, required=True, help="timelines.jsonl.gz")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    args = parser.parse_args()
    for name in ("data_root", "index_dir"):
        if getattr(args, name) is None:
            parser.error(f"--{name.replace('_', '-')} is required (or its environment variable)")
    index = load_video_index(args.index_dir / VIDEO_INDEX, data_root=args.data_root)
    annotations = load_annotation_snapshot(args.index_dir / ANNOTATION_SNAPSHOT)["annotations"]
    items = candidates(index, annotations)
    print(f"[timelines] {len(items)} of {len(index)} indexed recordings", flush=True)
    started = time.monotonic()
    count = write_timelines(args.data_root, items, args.out, workers=args.workers)
    print(f"[timelines] {count} -> {args.out} in {time.monotonic() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
