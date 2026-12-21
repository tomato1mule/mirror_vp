# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import json
import math

import jsonschema

FPS = 20.0  # the recorder's frame clock; every task boundary is a whole number of these frames
CLOCK_ATOL_FRAMES = 1e-5  # the training loader's tolerance for "on the clock"
BOUNDARY_ATOL_S = 1e-6  # the training loader's tolerance for contiguity and the final end
# The record contract the training loader checks for (`provenance.pipeline_version`). It names the
# FORMAT of the final record, which this pipeline writes unchanged, not a particular generation run.
RECORD_VERSION = "captions-final-v1"

# ----------------------------------------------------------------------------- model outputs
FACT_SCHEMA = {
    "type": "object",
    "properties": {
        "facts": {
            "type": "array",
            "maxItems": 6,
            "items": {
                "type": "object",
                "properties": {
                    "start_s": {"type": "number"},
                    "end_s": {"type": "number"},
                    "text": {"type": "string"},
                },
                "required": ["start_s", "end_s", "text"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["facts"],
    "additionalProperties": False,
}

CONTROL_SCHEMA = {
    "type": "object",
    "properties": {
        "controls": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"index": {"type": "integer"}, "text": {"type": "string"}},
                "required": ["index", "text"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["controls"],
    "additionalProperties": False,
}


def task_schema(fact_ids: list[str]) -> dict:
    """A segment carries only its END.

    With no start to disagree with the previous end, a gap, an overlap and a run that stops before
    the video does are unrepresentable rather than discouraged; `close_tiling` in
    `segment_tasks.py` pins the two ends of the timeline. `supporting_fact_ids` is an enum of the
    ids actually shown in the prompt, so a citation can only name a fact the model was given.
    """
    return {
        "type": "object",
        "properties": {
            "segments": {
                "type": "array",
                "minItems": 1,
                "maxItems": 8,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["end_s", "intent", "supporting_fact_ids", "confidence"],
                    "properties": {
                        "end_s": {"type": "number"},
                        "intent": {"type": "string"},
                        "supporting_fact_ids": {
                            "type": "array",
                            "maxItems": 8,
                            "items": {"type": "string", "enum": list(fact_ids)},
                        },
                        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
                    },
                },
            }
        },
        "required": ["segments"],
        "additionalProperties": False,
    }


# ----------------------------------------------------------------------------- records on disk
_SPAN = {"start_s": {"type": "number", "minimum": 0}, "end_s": {"type": "number", "minimum": 0}}
_NONBLANK = {"type": "string", "pattern": r"\S"}

VIDEO_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["path", "shard", "stem", "duration_s"],
    "properties": {
        "path": {"type": "string"},  # `<shard>/<stem>.mp4`, relative to the video root
        "shard": {"type": "string"},
        "stem": {"type": "string"},
        "duration_s": {"type": "number", "exclusiveMinimum": 0},
    },
}

DESCRIPTION_RECORD_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["video", "generator", "windows"],
    "properties": {
        "video": VIDEO_SCHEMA,
        "generator": {"type": "object"},
        "windows": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["start_s", "end_s", "kind", "n_frames", "parse_failed", "facts"],
                "properties": {
                    **_SPAN,
                    "kind": {"type": "string"},
                    "n_frames": {"type": "integer", "minimum": 2},
                    "parse_failed": {"type": "boolean"},
                    "facts": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["start_s", "end_s", "text"],
                            "properties": {**_SPAN, "text": {"type": "string"}},
                        },
                    },
                },
            },
        },
    },
}

_FACT = {
    "type": "object",
    "additionalProperties": False,
    "required": ["id", "start_s", "end_s", "text", "src"],
    "properties": {"id": {"type": "string"}, **_SPAN, "text": _NONBLANK, "src": {"type": "string"}},
}
_CONTROL = {
    "type": "object",
    "additionalProperties": False,
    "required": ["id", "start_s", "end_s", "text", "src", "from_fact_id"],
    "properties": {
        "id": {"type": "string"},
        **_SPAN,
        "text": _NONBLANK,
        "src": {"type": "string"},
        "from_fact_id": {"type": "string"},
    },
}
_TASK = {
    "type": "object",
    "additionalProperties": False,
    "required": ["id", "start_s", "end_s", "intent"],
    "properties": {"id": {"type": "string"}, **_SPAN, "intent": _NONBLANK},
}

INSTRUCTION_RECORD_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["video", "facts", "controls", "provenance"],
    "properties": {
        "video": VIDEO_SCHEMA,
        "facts": {"type": "array", "items": _FACT},
        "controls": {"type": "array", "items": _CONTROL},
        "provenance": {"type": "object"},
    },
}

CAPTION_RECORD_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["video", "facts", "controls", "task_covers", "provenance"],
    "properties": {
        "video": VIDEO_SCHEMA,
        "facts": {"type": "array", "items": _FACT},
        "controls": {"type": "array", "items": _CONTROL},
        "task_covers": {"type": "array", "items": {"type": "array", "items": _TASK}},
        "provenance": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "pipeline_version",
                "model",
                "model_revision",
                "n_facts",
                "n_controls",
                "n_covers",
                "n_tasks",
                "cover_seeds",
            ],
            "properties": {
                "pipeline_version": {"const": RECORD_VERSION},
                "model": {"type": "string"},
                "model_revision": {"type": ["string", "null"]},
                "n_facts": {"type": "integer", "minimum": 0},
                "n_controls": {"type": "integer", "minimum": 0},
                "n_covers": {"type": "integer", "minimum": 0},
                "n_tasks": {"type": "array", "items": {"type": "integer", "minimum": 0}},
                "cover_seeds": {"type": "array", "items": {"type": "integer", "minimum": 0}},
            },
        },
    },
}


# ----------------------------------------------------------------------------- validators
def validate(instance, schema: dict, *, context: str = "") -> None:
    """Raise `ValueError` naming the first violation of `schema`."""
    try:
        jsonschema.validate(instance, schema)
    except jsonschema.ValidationError as err:
        where = "/".join(str(p) for p in err.absolute_path) or "<root>"
        raise ValueError(f"{context + ': ' if context else ''}{where}: {err.message}") from None


def parse_model_output(text: str, schema: dict) -> dict | None:
    """The decoded object, or None when the text is not a complete instance of `schema`.

    Under grammar decoding the only way to get None is truncation at `max_tokens`; the caller
    records the request as unparsed and keeps nothing from it.
    """
    try:
        doc = json.loads(text)
        jsonschema.validate(doc, schema)
    except (json.JSONDecodeError, jsonschema.ValidationError):
        return None
    return doc


def on_frame_clock(seconds: float) -> bool:
    frames = seconds * FPS
    return math.isclose(frames, round(frames), rel_tol=0.0, abs_tol=CLOCK_ATOL_FRAMES)


def validate_cover(tasks: list[dict], duration_s: float) -> None:
    """Raise unless `tasks` is empty or an ordered, gapless partition of `[0, duration_s]` on the clock.

    An empty cover is a real answer (no persistent purpose found, or the request was truncated) and
    the training loader skips it.
    """
    if not tasks:
        return
    prev = 0.0
    for i, task in enumerate(tasks):
        start_s, end_s = float(task["start_s"]), float(task["end_s"])
        if not math.isclose(start_s, prev, rel_tol=0.0, abs_tol=BOUNDARY_ATOL_S):
            raise ValueError(f"task {i} starts at {start_s}, previous ended at {prev}")
        if end_s <= start_s:
            raise ValueError(f"task {i} has no duration: [{start_s}, {end_s}]")
        for name, value in (("start_s", start_s), ("end_s", end_s)):
            if not on_frame_clock(value):
                raise ValueError(f"task {i} {name}={value} is not on the {FPS:g} Hz clock")
        prev = end_s
    if not math.isclose(prev, duration_s, rel_tol=0.0, abs_tol=BOUNDARY_ATOL_S):
        raise ValueError(f"cover ends at {prev}, video is {duration_s} s")


def validate_caption_record(record: dict) -> None:
    """Raise `ValueError` unless `record` is a final caption record the training loader accepts."""
    validate(record, CAPTION_RECORD_SCHEMA, context="caption record")
    video = record["video"]
    where = f"{video['shard']}/{video['stem']}"
    duration_s = float(video["duration_s"])
    if not on_frame_clock(duration_s):
        raise ValueError(f"{where}: duration {duration_s} is not on the {FPS:g} Hz clock")
    for kind in ("facts", "controls"):
        for item in record[kind]:
            if not item["start_s"] < item["end_s"] <= duration_s + BOUNDARY_ATOL_S:
                raise ValueError(f"{where}: {kind} {item['id']} span [{item['start_s']}, {item['end_s']}]")
    covers = record["task_covers"]
    for k, tasks in enumerate(covers):
        try:
            validate_cover(tasks, duration_s)
        except ValueError as err:
            raise ValueError(f"{where}: task cover {k}: {err}") from None
    all_tasks = [t for tasks in covers for t in tasks]
    for kind, items in (("fact", record["facts"]), ("control", record["controls"]), ("task", all_tasks)):
        ids = [item["id"] for item in items]
        if len(ids) != len(set(ids)):
            raise ValueError(f"{where}: duplicate {kind} ids")
    fact_ids = {f["id"] for f in record["facts"]}
    dangling = [c["id"] for c in record["controls"] if c["from_fact_id"] not in fact_ids]
    if dangling:
        raise ValueError(f"{where}: controls {dangling[:5]} name no fact")
    prov = record["provenance"]
    counts = {
        "n_facts": len(record["facts"]),
        "n_controls": len(record["controls"]),
        "n_covers": len(covers),
        "n_tasks": [len(tasks) for tasks in covers],
    }
    for key, actual in counts.items():
        if prov[key] != actual:
            raise ValueError(f"{where}: provenance {key}={prov[key]!r}, actual {actual!r}")
    if len(prov["cover_seeds"]) != len(covers):
        raise ValueError(f"{where}: {len(prov['cover_seeds'])} cover seeds for {len(covers)} covers")
