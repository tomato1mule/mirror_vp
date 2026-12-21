# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import argparse
import json
import os
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import claims
import schema

# ----------------------------------------------------------------------------- domain constants
NATIVE_FPS = 20.0  # VPT recordings tick at 20 Hz
SMALL_W, SMALL_H = 320, 192  # every request's video is sent at this size
LATTICE_STRIDE = 5  # the 4 fps lattice of stage 1
LATTICE_FPS = NATIVE_FPS / LATTICE_STRIDE

MAX_WIN_FRAMES = 48  # frames per request; a batch spanning more stretches its step
MIN_WIN_FRAMES = 2
BATCH_FACTS = 40  # facts per request: the model rewrites a numbered list in one shot
MAX_TOKENS_OUT = 2400  # forty controls of 3-14 words with their indices, with margin
GENERATOR_VERSION = "instruct-v1"

SYSTEM = "You are a precise Minecraft gameplay annotator."
INSTRUCTION = (
    "Below are OBSERVATIONS of what a Minecraft player did, each on its own line with an "
    "index. Rewrite EVERY observation as a CONTROL: the instruction a coach could have given "
    "just before it, which that behaviour then obeys.\n"
    "Rules for each control:\n"
    "- Imperative, 3-14 words, concrete Minecraft vocabulary. Command the ACTION, not the "
    "scene: 'Mine the coal seam in the left wall', not 'The player mines coal'.\n"
    "- Say only what the observation says. Add no goals, no reasons, no purpose clauses "
    "('to get wood', 'so that...'), no outcomes the player could not know in advance.\n"
    "- A coach speaks before the fact, so drop discoveries and results from the wording: "
    "'Open the furnace' rather than 'Open the furnace, revealing an iron ingot'.\n"
    "- Keep the affirmative form; never write 'Don't', 'Avoid' or 'Stop'.\n"
    "- Return one control per index, for every index given, in the same order."
)
SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.0, presence_penalty=0.0)


def build_prompt(chunk: list[dict]) -> str:
    body = "\n".join(f"  [{j}] ({f['start_s']:.1f}-{f['end_s']:.1f}s) {f['text']}" for j, f in enumerate(chunk))
    return (
        "<|im_start|>system\n" + SYSTEM + "<|im_end|>\n<|im_start|>user\n"
        "<|vision_start|><|video_pad|><|vision_end|>"
        + INSTRUCTION
        + "\n\n"
        + "=" * 70
        + "\nOBSERVATIONS:\n"
        + body
        + "<|im_end|>\n<|im_start|>assistant\n"
    )


# ----------------------------------------------------------------------------- facts
def load_facts(description: dict) -> list[dict]:
    """Every window's facts, span-sorted and numbered `f<i>`; the window's layer travels as `src`."""
    facts = []
    for window in description["windows"]:
        src = window["kind"].split(":")[0]  # `salient:attack` -> `salient`
        for f in window["facts"]:
            text = f["text"].strip()
            if f["end_s"] > f["start_s"] and text:
                facts.append(
                    {"start_s": round(f["start_s"], 2), "end_s": round(f["end_s"], 2), "text": text, "src": src}
                )
    facts.sort(key=lambda f: (f["start_s"], f["end_s"]))
    return [{"id": f"f{i}", **f} for i, f in enumerate(facts)]


# ----------------------------------------------------------------------------- video
def decode_small_lattice(mp4_path: str):
    """One sequential decode -> (lattice [N,SMALL_H,SMALL_W,3] u8 at 4 fps, n_source)."""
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
                frames.append(
                    cv2.resize(frame.to_ndarray(format="rgb24"), (SMALL_W, SMALL_H), interpolation=cv2.INTER_AREA)
                )
            n += 1
    if len(frames) < MIN_WIN_FRAMES:
        raise ValueError(f"{len(frames)} lattice frames decoded from {mp4_path}")
    return np.stack(frames), n


def span_indices(lo_s: float, hi_s: float, n_lattice: int) -> list[int]:
    """Lattice frames covering `[lo_s, hi_s]`: at least two, all inside the lattice, at most `MAX_WIN_FRAMES`."""
    i0 = min(max(0, int(lo_s * LATTICE_FPS)), n_lattice - MIN_WIN_FRAMES)
    i1 = min(int(hi_s * LATTICE_FPS) + 1, n_lattice)
    idx = list(range(i0, max(i1, i0 + MIN_WIN_FRAMES)))
    if len(idx) > MAX_WIN_FRAMES:
        idx = idx[:: -(-len(idx) // MAX_WIN_FRAMES)]
    return idx


def video_metadata(idx: list[int], n_source: int) -> dict:
    """`frames_indices` are native frame numbers, so the `<t seconds>` markers are episode seconds."""
    return {
        "total_num_frames": n_source,
        "fps": NATIVE_FPS,
        "duration": n_source / NATIVE_FPS,
        "video_backend": "pyav",
        "frames_indices": [i * LATTICE_STRIDE for i in idx],
    }


def build_requests(facts: list[dict], lattice, n_source: int) -> tuple[list[dict], list[list[dict]]]:
    """One request per batch of `BATCH_FACTS` facts, with the video the batch spans; and each batch."""
    requests, batches = [], []
    for i in range(0, len(facts), BATCH_FACTS):
        chunk = facts[i : i + BATCH_FACTS]
        idx = span_indices(min(f["start_s"] for f in chunk), max(f["end_s"] for f in chunk), len(lattice))
        requests.append(
            {
                "prompt": build_prompt(chunk),
                "multi_modal_data": {"video": (lattice[idx], video_metadata(idx, n_source))},
                "mm_processor_kwargs": {"do_sample_frames": False},
            }
        )
        batches.append(chunk)
    return requests, batches


# ----------------------------------------------------------------------------- record
def controls_from_outputs(batches: list[list[dict]], texts: list[str]) -> list[dict]:
    """One control per fact the model answered with a non-empty text; span and `src` are the fact's."""
    controls = []
    for chunk, text in zip(batches, texts, strict=True):
        doc = schema.parse_model_output(text, schema.CONTROL_SCHEMA)
        by_index: dict[int, str] = {}
        for c in (doc or {}).get("controls", []):
            by_index.setdefault(c["index"], c["text"])  # the first answer to an index stands
        for j, fact in enumerate(chunk):
            rewritten = by_index.get(j, "").strip()
            if rewritten:
                controls.append(
                    {
                        "start_s": fact["start_s"],
                        "end_s": fact["end_s"],
                        "text": rewritten,
                        "src": fact["src"],
                        "from_fact_id": fact["id"],
                    }
                )
    controls.sort(key=lambda c: (c["start_s"], c["end_s"]))
    return [{"id": f"c{i}", **c} for i, c in enumerate(controls)]


def assemble_record(video: dict, facts: list[dict], controls: list[dict], model: str, revision: str | None) -> dict:
    record = {
        "video": video,
        "facts": facts,
        "controls": controls,
        "provenance": {
            "version": GENERATOR_VERSION,
            "model": model,
            "model_revision": revision,
            "n_facts": len(facts),
            "n_controls": len(controls),
        },
    }
    schema.validate(record, schema.INSTRUCTION_RECORD_SCHEMA, context=f"{video['shard']}/{video['stem']}")
    return record


def prepare_video(descriptions_dir: str, video_root: str, shard: str, stem: str):
    """(video, facts, requests, batches) of one video. A video without facts needs no decode."""
    with open(os.path.join(descriptions_dir, shard, stem + ".json")) as fh:
        description = json.load(fh)
    facts = load_facts(description)
    if not facts:
        return description["video"], facts, [], []
    lattice, n_source = decode_small_lattice(os.path.join(video_root, shard, stem + ".mp4"))
    requests, batches = build_requests(facts, lattice, n_source)
    return description["video"], facts, requests, batches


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
        hf_overrides={"architectures": ["Cosmos3ReasonerForConditionalGeneration"]},
        tensor_parallel_size=1,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_mem,
        limit_mm_per_prompt={
            "image": 0,
            "video": {"count": 1, "num_frames": MAX_WIN_FRAMES, "width": SMALL_W, "height": SMALL_H},
        },
        trust_remote_code=True,
    )
    params = SamplingParams(
        max_tokens=MAX_TOKENS_OUT, **SAMPLING, structured_outputs=StructuredOutputsParams(json=schema.CONTROL_SCHEMA)
    )

    def generate(requests: list[dict]) -> list[str]:
        if not requests:
            return []
        return [o.outputs[0].text for o in llm.generate(requests, sampling_params=params, use_tqdm=False)]

    return generate


# ----------------------------------------------------------------------------- worker
def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 2: rewrite stage-1 facts into imperative control instructions.")
    ap.add_argument("--index", required=True, help="index.jsonl written by index.py")
    ap.add_argument("--video-root", required=True, help="directory holding <shard>/<stem>.mp4")
    ap.add_argument("--descriptions", required=True, help="stage-1 root (the --out of describe.py)")
    ap.add_argument("--out", required=True, help="stage root; writes annotations/<shard>/<stem>.json and claims/")
    ap.add_argument("--model", required=True, help="Hugging Face id or local snapshot of the VLM")
    ap.add_argument("--revision", default=None, help="model revision when --model is a hub id")
    ap.add_argument("--max-model-len", type=int, default=12288)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--claim-ttl-s", type=float, default=1800.0, help="a claim not renewed for this long is dead")
    ap.add_argument("--bench", type=int, default=0, help="rewrite N pending videos without claiming, then exit")
    args = ap.parse_args()

    src_dir = os.path.join(args.descriptions, "annotations")
    annot_dir, claim_dir = os.path.join(args.out, "annotations"), os.path.join(args.out, "claims")

    def out_path(shard: str, stem: str) -> str:
        return os.path.join(annot_dir, shard, stem + ".json")

    def is_pending(shard: str, stem: str) -> bool:
        return os.path.exists(os.path.join(src_dir, shard, stem + ".json")) and not os.path.exists(
            out_path(shard, stem)
        )

    entries = claims.read_index(args.index)
    print(f"INSTRUCT: {len(entries)} videos, blocks of {claims.BLOCK_VIDEOS}", flush=True)
    generate = load_generate(args.model, args.revision, args.max_model_len, args.gpu_mem)
    with ThreadPoolExecutor(max_workers=4) as pool:

        def run_videos(videos: list[tuple[str, str]], claim: claims.Claim | None, tag: str) -> None:
            """One generate call for the whole block, so the engine batches across its videos."""
            t0 = time.time()
            futures = [pool.submit(prepare_video, src_dir, args.video_root, shard, stem) for shard, stem in videos]
            loaded, all_requests = [], []
            for (shard, stem), future in zip(videos, futures, strict=True):
                try:
                    video, facts, requests, batches = future.result()
                except Exception as err:  # noqa: BLE001 -- a corrupt mp4 or record costs one video, loudly
                    print(f"[{tag}] {shard}/{stem}: LOAD FAIL {type(err).__name__}: {err}", flush=True)
                    continue
                loaded.append((video, facts, batches, len(all_requests)))
                all_requests.extend(requests)
            if claim is not None and not claim.heartbeat():
                print(f"[{tag}] claim taken over; leaving the block", flush=True)
                return
            texts = generate(all_requests)
            if claim is not None and not claim.heartbeat():
                print(f"[{tag}] claim taken over during generation; discarding block writes", flush=True)
                return
            n_controls = 0
            for video, facts, batches, at in loaded:
                controls = controls_from_outputs(batches, texts[at : at + len(batches)])
                record = assemble_record(video, facts, controls, args.model, args.revision)
                claims.write_json_atomic(out_path(video["shard"], video["stem"]), record)
                n_controls += len(controls)
            dt = max(time.time() - t0, 1e-9)
            print(
                f"[{tag}] {len(loaded)} videos, {len(all_requests)} requests, {n_controls} controls in {dt:.0f}s | "
                f"{3600 * len(loaded) / dt:.0f} vid/h",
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
