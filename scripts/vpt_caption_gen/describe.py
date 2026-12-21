# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import argparse
import json
import os
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

import claims
import schema

# ----------------------------------------------------------------------------- domain constants
NATIVE_FPS = 20.0  # VPT recordings and their recorder log tick at 20 Hz
NATIVE_W, NATIVE_H = 640, 360  # VPT native resolution; salient windows are sent at this size
SMALL_W, SMALL_H = 320, 192  # every pyramid layer is sent at this size (cost scales with pixels)
LATTICE_STRIDE = 5  # keep every 5th native frame: a 4 fps lattice that every window slices
LATTICE_FPS = NATIVE_FPS / LATTICE_STRIDE

# Recorder sidecar `<stem>.jsonl`, one object per tick. Only these fields are read.
REC_MOUSE, REC_BUTTONS, ATTACK_BUTTON = "mouse", "buttons", 0  # left button = attack / mine
REC_KEYBOARD, REC_KEYS, JUMP_KEY = "keyboard", "keys", "key.keyboard.space"
REC_GUI_OPEN = "isGuiOpen"
REC_YAW = "yaw"  # degrees
REC_Y = "ypos"  # blocks

MAX_WIN_FRAMES = 48  # frames per request; a longer window stretches its step instead of truncating
MIN_WIN_FRAMES = 2  # a temporal pair is the model's smallest video unit
MAX_TOKENS_OUT = 400  # six facts of 6-20 words fit with margin
GENERATOR_VERSION = "describe-v1"


@dataclass(frozen=True)
class Layer:
    """One scale of the pyramid: `window_s` windows every `stride_s`, every `lattice_step`-th lattice frame."""

    name: str
    window_s: float
    stride_s: float
    lattice_step: int  # 1 = 4 fps, 4 = 1 fps, 8 = 0.5 fps
    min_tail_s: float  # a window starts only while more than this much video remains after its start


PYRAMID = (
    Layer("fine", 8.0, 4.0, 1, 2.0),  # 50 % overlap: two independent views of every moment
    Layer("mid", 24.0, 12.0, 4, 8.0),
    Layer("vcoarse", 64.0, 32.0, 8, 16.0),
)

# Salient windows: events of the recorder log, padded, at native resolution and 4 fps.
SALIENT_PAD_S = 0.5
SALIENT_MIN_S = 0.5  # a padded salient window shorter than this is not requested
SALIENT_EVENT_MIN_S, SALIENT_EVENT_MAX_S = 0.4, 9.0  # event durations outside this band are not events
# Per-kind caps, longest events first: an uncapped list would be dozens of camera turns and nothing else.
SALIENT_CAPS = {"attack": 24, "gui": 12, "turn": 18, "jump": 12, "descend": 9, "ascend": 9}
TURN_WINDOW_TICKS, TURN_HOP_TICKS, TURN_MIN_DEG, TURN_MERGE_S = 20, 5, 55.0, 0.6
CLIMB_WINDOW_TICKS, CLIMB_MIN_BLOCKS = 80, 4.0  # vertical change over 4 s, sampled every 2 s
JUMP_MERGE_S = 1.2

INSTRUCTION = (
    "This is a clip from a Minecraft gameplay recording; each frame is preceded by its "
    "<t seconds> timestamp within the full episode. List the distinct things the player "
    "OBSERVABLY does, as separate facts. For each fact give start_s and end_s in those same "
    "episode seconds, read from the frame timestamps. Rules: describe only what is visible on "
    "screen — never goals, purposes or attempts (no 'trying to', 'in order to', 'prepares to', "
    "'searching for'); one atomic action or event per fact; repeated actions separated in time "
    "are separate facts; name blocks/items/mobs/GUI screens concretely when identifiable "
    "(hotbar, inventory, crafting table, crosshair target); 6-20 words per fact. If nothing "
    "notable happens, return one fact describing the ongoing state (movement direction, terrain)."
)
PROMPT = (
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
    "<|im_start|>user\n<|vision_start|><|video_pad|><|vision_end|>" + INSTRUCTION + "<|im_end|>\n"
    "<|im_start|>assistant\n"
)
# The reasoner's non-reasoning sampling row with the presence penalty at zero: under a JSON grammar
# a positive presence penalty empties string fields.
SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.0, presence_penalty=0.0)


# ----------------------------------------------------------------------------- salient events
def _runs(flags: list[bool], min_len: int, max_gap: int) -> list[tuple[int, int]]:
    """`(first, last)` tick of every run of True at least `min_len` long, bridging gaps up to `max_gap`."""
    out, cur, gap = [], None, 0
    for i, on in enumerate(flags):
        if on:
            if cur is None:
                cur = [i, i]
            else:
                cur[1] = i
            gap = 0
        elif cur is not None:
            gap += 1
            if gap > max_gap:
                if cur[1] - cur[0] >= min_len:
                    out.append(tuple(cur))
                cur, gap = None, 0
    if cur and cur[1] - cur[0] >= min_len:
        out.append(tuple(cur))
    return out


def _merge(spans: list[tuple[float, float]], gap_s: float) -> list[tuple[float, float]]:
    if not spans:
        return []
    spans = sorted(spans)
    out = [list(spans[0])]
    for s, e in spans[1:]:
        if s - out[-1][1] <= gap_s:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [tuple(x) for x in out]


def salient_events(jsonl_path: str, duration_s: float) -> list[tuple[str, float, float]]:
    """`(kind, start_s, end_s)` of the recorder log's attacks, menus, jumps, turns, climbs and descents.

    These are timed, agent-caused events the fixed grid can split or miss. The model is not told why
    a window was chosen: a salient window carries the same prompt as every other.
    """
    recs = []
    with open(jsonl_path, errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                obj = {}
            recs.append(obj if isinstance(obj, dict) else {})  # keeps the tick count, so later ticks keep their times
    if not recs:
        return []
    n = len(recs)

    def buttons(r):
        return (r.get(REC_MOUSE) or {}).get(REC_BUTTONS) or []

    def keys(r):
        return (r.get(REC_KEYBOARD) or {}).get(REC_KEYS) or []

    cand = []
    for a, b in _runs([ATTACK_BUTTON in buttons(r) for r in recs], 4, 6):
        cand.append(("attack", a / NATIVE_FPS, b / NATIVE_FPS))
    for a, b in _runs([bool(r.get(REC_GUI_OPEN)) for r in recs], 4, 4):
        cand.append(("gui", a / NATIVE_FPS, b / NATIVE_FPS))
    jumps = [(a / NATIVE_FPS, b / NATIVE_FPS) for a, b in _runs([JUMP_KEY in keys(r) for r in recs], 1, 8)]
    for a, b in _merge(jumps, JUMP_MERGE_S):
        cand.append(("jump", a, b))

    turns = []
    for i in range(0, n - TURN_WINDOW_TICKS, TURN_HOP_TICKS):
        y0, y1 = recs[i].get(REC_YAW), recs[i + TURN_WINDOW_TICKS].get(REC_YAW)
        if y0 is None or y1 is None:
            continue
        if abs((y1 - y0 + 180) % 360 - 180) > TURN_MIN_DEG:
            turns.append((i / NATIVE_FPS, (i + TURN_WINDOW_TICKS) / NATIVE_FPS))
    for a, b in _merge(turns, TURN_MERGE_S):
        cand.append(("turn", a, b))

    for i in range(0, n - CLIMB_WINDOW_TICKS, CLIMB_WINDOW_TICKS // 2):
        y0, y1 = recs[i].get(REC_Y), recs[i + CLIMB_WINDOW_TICKS].get(REC_Y)
        if y0 is None or y1 is None:
            continue
        span = (i / NATIVE_FPS, (i + CLIMB_WINDOW_TICKS) / NATIVE_FPS)
        if y1 - y0 <= -CLIMB_MIN_BLOCKS:
            cand.append(("descend", *span))
        elif y1 - y0 >= CLIMB_MIN_BLOCKS:
            cand.append(("ascend", *span))

    cand = [c for c in cand if SALIENT_EVENT_MIN_S <= c[2] - c[1] <= SALIENT_EVENT_MAX_S]
    by_kind: dict[str, list] = {}
    for c in cand:
        by_kind.setdefault(c[0], []).append(c)
    picked = []
    for kind, events in by_kind.items():
        events.sort(key=lambda c: -(c[2] - c[1]))
        picked.extend(events[: SALIENT_CAPS[kind]])
    picked.sort(key=lambda c: c[1])
    return [(k, round(s, 1), round(min(e, duration_s), 1)) for k, s, e in picked if min(e, duration_s) > s]


# ----------------------------------------------------------------------------- window plan
@dataclass(frozen=True)
class Window:
    start_s: float
    end_s: float
    lattice_step: int
    kind: str  # the layer name, or `salient:<event kind>`
    native_res: bool


def plan_windows(duration_s: float, events: list[tuple[str, float, float]]) -> list[Window]:
    """Every window of every pyramid layer over `[0, duration_s]`, then one per salient event."""
    plan = []
    for layer in PYRAMID:
        t = 0.0
        while t < duration_s - layer.min_tail_s:
            plan.append(Window(t, min(t + layer.window_s, duration_s), layer.lattice_step, layer.name, False))
            t += layer.stride_s
    for kind, ev_start, ev_end in events:
        s, e = max(0.0, ev_start - SALIENT_PAD_S), min(duration_s, ev_end + SALIENT_PAD_S)
        if e - s >= SALIENT_MIN_S:
            plan.append(Window(s, e, 1, f"salient:{kind}", True))
    return plan


def lattice_indices(start_s: float, end_s: float, step: int, n_lattice: int) -> list[int]:
    """Lattice frames of `[start_s, end_s]` every `step`, at most `MAX_WIN_FRAMES`; [] under two frames."""
    i0, i1 = int(start_s * LATTICE_FPS), min(int(end_s * LATTICE_FPS) + 1, n_lattice)
    idx = list(range(i0, i1, step))
    if len(idx) > MAX_WIN_FRAMES:  # stretch the step rather than truncate the span
        idx = idx[:: -(-len(idx) // MAX_WIN_FRAMES)]
    return idx if len(idx) >= MIN_WIN_FRAMES else []


def video_metadata(idx: list[int], n_source: int) -> dict:
    """vLLM's video metadata. `frames_indices` are NATIVE frame numbers, hence episode-absolute times."""
    return {
        "total_num_frames": n_source,
        "fps": NATIVE_FPS,
        "duration": n_source / NATIVE_FPS,
        "video_backend": "pyav",
        "frames_indices": [i * LATTICE_STRIDE for i in idx],
    }


def build_requests(full, small, n_source: int, plan: list[Window]) -> tuple[list[dict], list[dict]]:
    """One request per window that spans at least two lattice frames, and that window's record entry."""
    requests, metas = [], []
    for w in plan:
        lattice = full if w.native_res else small
        idx = lattice_indices(w.start_s, w.end_s, w.lattice_step, len(lattice))
        if not idx:
            continue
        requests.append(
            {
                "prompt": PROMPT,
                "multi_modal_data": {"video": (lattice[idx], video_metadata(idx, n_source))},
                "mm_processor_kwargs": {"do_sample_frames": False},
            }
        )
        metas.append({"start_s": round(w.start_s, 2), "end_s": round(w.end_s, 2), "kind": w.kind, "n_frames": len(idx)})
    return requests, metas


# ----------------------------------------------------------------------------- decode
def decode_lattice(mp4_path: str):
    """One sequential decode -> (native lattice [N,H,W,3] u8, small lattice [N,SMALL_H,SMALL_W,3] u8, n_source)."""
    import av
    import cv2
    import numpy as np

    frames = []
    n = 0
    with av.open(mp4_path) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for frame in container.decode(stream):
            if n % LATTICE_STRIDE == 0:
                frames.append(frame.to_ndarray(format="rgb24"))
            n += 1
    if len(frames) < MIN_WIN_FRAMES:
        raise ValueError(f"{len(frames)} lattice frames decoded from {mp4_path}")
    full = np.stack(frames)
    small = np.stack([cv2.resize(f, (SMALL_W, SMALL_H), interpolation=cv2.INTER_AREA) for f in full])
    return full, small, n


def prepare_video(video_root: str, shard: str, stem: str) -> tuple[list[dict], list[dict], float]:
    """Decode, plan and build every request of one video. Runs on a prefetch thread."""
    full, small, n_source = decode_lattice(os.path.join(video_root, shard, stem + ".mp4"))
    duration_s = n_source / NATIVE_FPS
    sidecar = os.path.join(video_root, shard, stem + ".jsonl")
    try:
        events = salient_events(sidecar, duration_s)
    except Exception as err:  # noqa: BLE001 -- a missing or unreadable log costs the salient windows only
        print(f"  {shard}/{stem}: no salient windows ({type(err).__name__}: {err})", flush=True)
        events = []
    requests, metas = build_requests(full, small, n_source, plan_windows(duration_s, events))
    return requests, metas, duration_s


# ----------------------------------------------------------------------------- record
def clean_facts(meta: dict, doc: dict | None) -> list[dict]:
    """The window's facts with times clamped into the window and inverted ends swapped."""
    facts = []
    for f in (doc or {}).get("facts", []):
        s = min(max(float(f["start_s"]), meta["start_s"]), meta["end_s"])
        e = min(max(float(f["end_s"]), meta["start_s"]), meta["end_s"])
        facts.append({"start_s": round(min(s, e), 2), "end_s": round(max(s, e), 2), "text": str(f["text"]).strip()})
    return facts


def assemble_record(shard: str, stem: str, duration_s: float, metas, texts, generator: dict) -> dict:
    windows = []
    for meta, text in zip(metas, texts, strict=True):
        doc = schema.parse_model_output(text, schema.FACT_SCHEMA)
        windows.append({**meta, "parse_failed": doc is None, "facts": clean_facts(meta, doc)})
    record = {
        "video": {"path": f"{shard}/{stem}.mp4", "shard": shard, "stem": stem, "duration_s": round(duration_s, 2)},
        "generator": generator,
        "windows": windows,
    }
    schema.validate(record, schema.DESCRIPTION_RECORD_SCHEMA, context=f"{shard}/{stem}")
    return record


def generator_info(model: str, revision: str | None) -> dict:
    return {
        "version": GENERATOR_VERSION,
        "model": model,
        "model_revision": revision,
        "lattice_fps": LATTICE_FPS,
        "small_res": [SMALL_W, SMALL_H],
        "layers": [asdict(layer) for layer in PYRAMID],
        "salient_pad_s": SALIENT_PAD_S,
        "max_window_frames": MAX_WIN_FRAMES,
    }


# ----------------------------------------------------------------------------- model client
def load_generate(
    model: str, revision: str | None, max_model_len: int, gpu_mem: float
) -> Callable[[list[dict]], list[str]]:
    """The stage's one model call: requests in, one decoded string per request out, in order."""
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    llm = LLM(
        model=model,
        revision=revision,
        # Only the reasoner tower of the checkpoint is loaded; the generator tower is not needed.
        hf_overrides={"architectures": ["Cosmos3ReasonerForConditionalGeneration"]},
        tensor_parallel_size=1,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_mem,
        # The dict form also bounds the memory-profiling dummy input (a bare count profiles 2048 frames).
        limit_mm_per_prompt={
            "image": 0,
            "video": {"count": 1, "num_frames": MAX_WIN_FRAMES, "width": NATIVE_W, "height": NATIVE_H},
        },
        trust_remote_code=True,
    )
    params = SamplingParams(
        max_tokens=MAX_TOKENS_OUT, **SAMPLING, structured_outputs=StructuredOutputsParams(json=schema.FACT_SCHEMA)
    )

    def generate(requests: list[dict]) -> list[str]:
        if not requests:
            return []
        return [o.outputs[0].text for o in llm.generate(requests, sampling_params=params, use_tqdm=False)]

    return generate


# ----------------------------------------------------------------------------- worker
PREFETCH = 2  # videos decoded ahead of the one on the GPU


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 1: generate multi-scale video fact descriptions.")
    ap.add_argument("--index", required=True, help="index.jsonl written by index.py")
    ap.add_argument("--video-root", required=True, help="directory holding <shard>/<stem>.mp4 and .jsonl")
    ap.add_argument("--out", required=True, help="stage root; writes annotations/<shard>/<stem>.json and claims/")
    ap.add_argument("--model", required=True, help="Hugging Face id or local snapshot of the VLM")
    ap.add_argument("--revision", default=None, help="model revision when --model is a hub id")
    ap.add_argument("--max-model-len", type=int, default=10240)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--claim-ttl-s", type=float, default=1800.0, help="a claim not renewed for this long is dead")
    ap.add_argument("--bench", type=int, default=0, help="describe N pending videos without claiming, then exit")
    args = ap.parse_args()

    annot_dir, claim_dir = os.path.join(args.out, "annotations"), os.path.join(args.out, "claims")

    def out_path(shard: str, stem: str) -> str:
        return os.path.join(annot_dir, shard, stem + ".json")

    def is_pending(shard: str, stem: str) -> bool:
        return not os.path.exists(out_path(shard, stem))

    entries = claims.read_index(args.index)
    print(f"DESCRIBE: {len(entries)} videos, blocks of {claims.BLOCK_VIDEOS}", flush=True)
    generate = load_generate(args.model, args.revision, args.max_model_len, args.gpu_mem)
    generator = generator_info(args.model, args.revision)
    pool = ThreadPoolExecutor(max_workers=PREFETCH)

    def run_videos(videos: list[tuple[str, str]], claim: claims.Claim | None, tag: str) -> None:
        t0, n_done, n_win = time.time(), 0, 0
        queue = iter(videos)
        # range first: zip stops on it without drawing (and losing) one more video from the queue
        ahead = deque((v, pool.submit(prepare_video, args.video_root, *v)) for _, v in zip(range(PREFETCH), queue))
        while ahead:
            (shard, stem), future = ahead.popleft()
            nxt = next(queue, None)
            if nxt is not None:
                ahead.append((nxt, pool.submit(prepare_video, args.video_root, *nxt)))
            try:
                requests, metas, duration_s = future.result()
            except Exception as err:  # noqa: BLE001 -- a corrupt mp4 costs one video, loudly
                print(f"[{tag}] {shard}/{stem}: DECODE FAIL {type(err).__name__}: {err}", flush=True)
            else:
                texts = generate(requests)
                record = assemble_record(shard, stem, duration_s, metas, texts, generator)
                claims.write_json_atomic(out_path(shard, stem), record)
                n_done, n_win = n_done + 1, n_win + len(requests)
            if claim is not None and not claim.heartbeat():
                print(f"[{tag}] claim taken over; leaving the block", flush=True)
                for _, f in ahead:
                    f.cancel()
                break
        dt = max(time.time() - t0, 1e-9)
        print(f"[{tag}] {n_done} videos, {n_win} windows in {dt:.0f}s | {3600 * n_done / dt:.0f} vid/h", flush=True)

    if args.bench:
        run_videos([e for e in entries if is_pending(*e)][: args.bench], None, "bench")
        return
    worker = claims.worker_id_from_env()
    for claim, todo in claims.claimed_blocks(entries, claim_dir, worker, args.claim_ttl_s, is_pending):
        run_videos(todo, claim, f"w{worker} b{claim.block_id}")
    print("FINISHED", flush=True)


if __name__ == "__main__":
    main()
