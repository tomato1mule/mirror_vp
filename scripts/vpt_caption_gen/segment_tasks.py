# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import argparse
import json
import math
import os
import time
import zlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import claims
import schema

FPS = 20.0  # the frame clock task boundaries are snapped to (VPT ticks at 20 Hz)
TASK_FACTS_SHOWN = 110  # enough temporal resolution to place a boundary without filling the context
MAX_TOKENS_OUT = 1600  # eight segments with their citations, with margin
DEFAULT_COVERS = 5

SYSTEM = (
    "You are a precise annotator of MINECRAFT gameplay. Every session, task and "
    "control below comes from a recording of a human playing Minecraft, and every "
    "word you write must be Minecraft vocabulary."
)
TASK_INSTRUCTION = """\
You are splitting one Minecraft recording into its TASKS.

A TASK answers exactly one question:

    What ongoing purpose makes this stretch of the trajectory coherent?

It is NOT a summary of what happened in order.

  BAD  (activity summary): "Walks around, gathers wood, opens the inventory, and mines."
  GOOD (intent hypothesis): "Prepare equipment for underground exploration."

The segments run back to back and together they cover the WHOLE recording, from the
first frame to the last. You give only the END of each segment: the first starts at
0 s, every later one starts where the previous ended, and the last one ends at the
video duration. Give the ends in increasing order.

Rules:

- A segment should normally cover at least 30 seconds.
- Split where the player's PURPOSE changes, not where the scenery changes.
- Name the intent that makes each whole segment coherent, in 6-20 words of concrete
  Minecraft vocabulary, grounded in the facts.
- Do not add narrative detail the evidence does not support.
- Cite the fact ids that support each segment.
"""
SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.0, presence_penalty=0.0)


def cover_seed(stem: str, cover_index: int) -> int:
    """Deterministic per (video, cover) and distinct across a video's covers."""
    return zlib.crc32(f"{stem}#cover{cover_index}".encode()) & 0x7FFFFFFF


def snap_to_frame_clock(seconds: float) -> float:
    """The nearest 20 Hz frame boundary, as a two-decimal number (a frame is 0.05 s)."""
    return round(round(seconds * FPS) / FPS, 2)


def shown_facts(facts: list[dict]) -> list[dict]:
    """At most `TASK_FACTS_SHOWN` facts, evenly spaced; the ceiling step makes the sample reach the end."""
    return facts[:: max(1, -(-len(facts) // TASK_FACTS_SHOWN))]


def build_prompt(duration_s: float, shown: list[dict]) -> str:
    body = (
        f"VIDEO DURATION: {duration_s:.1f} s\n\n"
        "FACTS (intent-neutral observations, video-relative seconds):\n"
        + "\n".join(f"  [{f['id']}] {f['start_s']:.1f}-{f['end_s']:.1f}s  {f['text']}" for f in shown)
        + "\n\nReturn the JSON object with your segments."
    )
    return (
        "<|im_start|>system\n"
        + SYSTEM
        + "<|im_end|>\n<|im_start|>user\n"
        + TASK_INSTRUCTION
        + "\n\n"
        + "=" * 70
        + "\n"
        + body
        + "<|im_end|>\n<|im_start|>assistant\n"
    )


def build_requests(record: dict, n_covers: int) -> list[tuple[str, dict, int]]:
    """`(prompt, schema, seed)` per cover; the prompt is identical across covers, so it is prefix-cached.

    Shown facts are numbered canonically `f0..f{k-1}` in the prompt and output schema so every video
    with the same count of shown facts reuses one compiled JSON grammar.
    """
    shown = shown_facts(record["facts"])
    if not shown:
        return []
    canonical = [{**f, "id": f"f{i}"} for i, f in enumerate(shown)]
    prompt = build_prompt(record["video"]["duration_s"], canonical)
    output_schema = schema.task_schema([f["id"] for f in canonical])
    return [(prompt, output_schema, cover_seed(record["video"]["stem"], k)) for k in range(n_covers)]


def close_tiling(doc: dict | None, duration_s: float, cover_index: int) -> list[dict]:
    """The model's end-only segments closed into an exact partition of `[0, duration_s]` on the clock.

    The last end is pinned to `duration_s` and never snapped: `duration_s` is a whole number of
    frames already. A segment whose clamped end does not advance is dropped without moving the
    running start, so the next segment absorbs its span.
    """
    segments = [s for s in (doc or {}).get("segments", []) if s["intent"].strip()]
    tasks, prev = [], 0.0
    for i, segment in enumerate(segments):
        if i == len(segments) - 1:
            end = duration_s
        else:
            raw_end = float(segment["end_s"])
            if not math.isfinite(raw_end):
                continue
            end = min(max(snap_to_frame_clock(raw_end), prev), duration_s)
        if end <= prev:
            continue
        tasks.append(
            {
                "id": f"c{cover_index}t{len(tasks)}",
                "start_s": round(prev, 2),
                "end_s": round(end, 2),
                "intent": segment["intent"].strip(),
            }
        )
        prev = end
    return tasks


def assemble_record(
    instructions: dict, texts: list[str], requests, n_covers: int, model: str, revision: str | None
) -> dict:
    """The final record. `texts[k]` answers cover `k`; with no request (no facts) every cover is empty."""
    video = instructions["video"]
    covers = []
    for k in range(n_covers):
        doc = schema.parse_model_output(texts[k], requests[k][1]) if requests else None
        covers.append(close_tiling(doc, float(video["duration_s"]), k))
    record = {
        "video": video,
        "facts": instructions["facts"],
        "controls": instructions["controls"],
        "task_covers": covers,
        "provenance": {
            "pipeline_version": schema.RECORD_VERSION,
            "model": model,
            "model_revision": revision,
            "n_facts": len(instructions["facts"]),
            "n_controls": len(instructions["controls"]),
            "n_covers": len(covers),
            "n_tasks": [len(tasks) for tasks in covers],
            "cover_seeds": [cover_seed(video["stem"], k) for k in range(n_covers)],
        },
    }
    schema.validate_caption_record(record)
    return record


# ----------------------------------------------------------------------------- model client
def load_generate(
    model: str, revision: str | None, max_model_len: int, gpu_mem: float
) -> Callable[[list[tuple[str, dict, int]]], list[str]]:
    """The stage's one model call: `(prompt, schema, seed)` in, one decoded string per request out."""
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    llm = LLM(
        model=model,
        revision=revision,
        hf_overrides={"architectures": ["Cosmos3ReasonerForConditionalGeneration"]},
        tensor_parallel_size=1,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_mem,
        enable_prefix_caching=True,
        trust_remote_code=True,
    )

    def generate(requests: list[tuple[str, dict, int]]) -> list[str]:
        if not requests:
            return []
        params = [
            SamplingParams(
                max_tokens=MAX_TOKENS_OUT,
                seed=seed,
                **SAMPLING,
                structured_outputs=StructuredOutputsParams(json=output_schema),
            )
            for _, output_schema, seed in requests
        ]
        outs = llm.generate([{"prompt": p} for p, _, _ in requests], sampling_params=params, use_tqdm=False)
        return [o.outputs[0].text for o in outs]

    return generate


# ----------------------------------------------------------------------------- worker
def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 3: partition recordings into N seeded task covers.")
    ap.add_argument("--index", required=True, help="index.jsonl written by index.py")
    ap.add_argument("--instructions", required=True, help="stage-2 root (the --out of instruct.py)")
    ap.add_argument("--out", required=True, help="corpus root; writes annotations/<shard>/<stem>.json and claims/")
    ap.add_argument("--model", required=True, help="Hugging Face id or local snapshot of the VLM")
    ap.add_argument("--revision", default=None, help="model revision when --model is a hub id")
    ap.add_argument("--covers", type=int, default=DEFAULT_COVERS, help="independent task covers per video")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--claim-ttl-s", type=float, default=1800.0, help="a claim not renewed for this long is dead")
    ap.add_argument("--bench", type=int, default=0, help="segment N pending videos without claiming, then exit")
    args = ap.parse_args()
    if args.covers < 1:
        raise SystemExit(f"--covers must be >= 1, got {args.covers}")

    src_dir = os.path.join(args.instructions, "annotations")
    annot_dir, claim_dir = os.path.join(args.out, "annotations"), os.path.join(args.out, "claims")

    def out_path(shard: str, stem: str) -> str:
        return os.path.join(annot_dir, shard, stem + ".json")

    def is_pending(shard: str, stem: str) -> bool:
        return os.path.exists(os.path.join(src_dir, shard, stem + ".json")) and not os.path.exists(
            out_path(shard, stem)
        )

    def load(shard: str, stem: str) -> dict:
        with open(os.path.join(src_dir, shard, stem + ".json")) as fh:
            return json.load(fh)

    entries = claims.read_index(args.index)
    print(f"SEGMENT: {len(entries)} videos, blocks of {claims.BLOCK_VIDEOS}, {args.covers} covers each", flush=True)
    generate = load_generate(args.model, args.revision, args.max_model_len, args.gpu_mem)
    pool = ThreadPoolExecutor(max_workers=8)

    def run_videos(videos: list[tuple[str, str]], claim: claims.Claim | None, tag: str) -> None:
        """One generate call for the whole block; the lease must outlast one block's generation."""
        t0 = time.time()
        futures = [pool.submit(load, shard, stem) for shard, stem in videos]
        loaded, all_requests = [], []
        for (shard, stem), future in zip(videos, futures):
            try:
                record = future.result()
            except Exception as err:  # noqa: BLE001 -- an unreadable stage-2 record costs one video, loudly
                print(f"[{tag}] {shard}/{stem}: LOAD FAIL {type(err).__name__}: {err}", flush=True)
                continue
            requests = build_requests(record, args.covers)
            loaded.append((record, requests, len(all_requests)))
            all_requests.extend(requests)
        if claim is not None and not claim.heartbeat():
            print(f"[{tag}] claim taken over; leaving the block", flush=True)
            return
        texts = generate(all_requests)
        if claim is not None and not claim.heartbeat():
            print(f"[{tag}] claim taken over during generation; discarding block writes", flush=True)
            return
        n_tasks = 0
        for record, requests, at in loaded:
            final = assemble_record(
                record, texts[at : at + len(requests)], requests, args.covers, args.model, args.revision
            )
            claims.write_json_atomic(out_path(final["video"]["shard"], final["video"]["stem"]), final)
            n_tasks += sum(final["provenance"]["n_tasks"])
        dt = max(time.time() - t0, 1e-9)
        print(
            f"[{tag}] {len(loaded)} videos, {len(all_requests)} requests in {dt:.0f}s | "
            f"{3600 * len(loaded) / dt:.0f} vid/h | {n_tasks / max(1, len(loaded)):.1f} tasks/vid",
            flush=True,
        )

    if args.bench:
        run_videos([e for e in entries if is_pending(*e)][: args.bench], None, "bench")
        return
    worker = claims.worker_id_from_env()
    for claim, todo in claims.claimed_blocks(entries, claim_dir, worker, args.claim_ttl_s, is_pending):
        run_videos(todo, claim, f"w{worker} b{claim.block_id}")
    print("FINISHED", flush=True)


if __name__ == "__main__":
    main()
