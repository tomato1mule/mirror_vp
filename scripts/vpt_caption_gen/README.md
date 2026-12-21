# caption_gen: the three-stage caption pipeline of the VPT corpus

Offline generation of the language annotation the video planner trains on: for every VPT recording,
**descriptions** (intent-free facts with spans), **instructions** (each fact restated as an
imperative control with the same span) and **task covers** (independent partitions of the
recording into purposeful segments). One vision-language model, Cosmos3-Nano served by vLLM,
writes every string under a JSON-schema grammar. The pipeline runs in its own environment and
imports nothing from `mirror_vp` or any other task.

```
index.py          the video list: one {"shard", "stem"} line per <video_root>/<shard>/<stem>.mp4
describe.py       stage 1  video -> descriptions/annotations/<shard>/<stem>.json
instruct.py       stage 2  video + descriptions -> instructions/annotations/<shard>/<stem>.json
segment_tasks.py  stage 3  instructions -> captions/annotations/<shard>/<stem>.json   (the final record)
schema.py         every model-output schema and record schema, and the validators
claims.py         the claim queue every stage drains, and the atomic write
launch.sh         one worker per visible GPU
install.sh, pyproject.toml   the environment
```

## Doctrine: no quality filtering

Every gate, verifier, deduplication pass, polarity label and "quality" heuristic that was tried on
this corpus narrowed its distribution while every metric read green, and the recipe that survived
deletes all of them. The pipeline therefore does only what has no content to judge:

- every model call decodes under a JSON schema;
- fact times are clamped into the window that produced them (inverted ends swapped);
- a zero-length or blank fact, and an empty control, is not an item and is dropped;
- the task segments are closed into an exact tiling of the recording and snapped to the 20 Hz clock
  (a segment with a blank intent, or whose end does not advance, is absorbed by the next).

Nothing else is removed. Overlapping and mutually contradicting facts are all kept. A quality
preference belongs in a prompt, never in a filter.

## Stage 1: descriptions (`describe.py`)

Each video is decoded **once**: every 5th native frame is kept (a 4 fps lattice) at the native
640x360 and as a 320x192 copy (area filter). Every window is a slice of that lattice:

| layer | window | stride | rate | resolution |
|---|---|---|---|---|
| `fine` | 8 s | 4 s | 4 fps | 320x192 |
| `mid` | 24 s | 12 s | 1 fps | 320x192 |
| `vcoarse` | 64 s | 32 s | 0.5 fps | 320x192 |
| `salient` | recorder event +-0.5 s | - | 4 fps | 640x360 |

The pyramid is the `PYRAMID` table at the top of the script; a layer starts windows while more than
`min_tail_s` (2, 8, 16 s) of video remains. Salient events come from the recorder sidecar
(`<stem>.jsonl`, 20 Hz): held attacks, open menus, jumps, camera swings over 55 degrees within 1 s,
and climbs or descents of at least 4 blocks within 4 s, each kept between 0.4 and 9 s and capped per
kind (longest first). A missing or unreadable sidecar costs the salient windows only. The model is
not told why a window was chosen. A window spans at most 48 frames (a longer one stretches its step)
and at least two.

**Episode-absolute timestamps.** A request carries `frames_indices`, the native frame number of
each frame, with `do_sample_frames=False`. vLLM renders `<t seconds>` per temporal frame pair from
`frames_indices / fps`, so the model reads, and cites, seconds since the first frame of the
recording; no coordinate conversion exists anywhere.

System prompt `You are a helpful assistant.`, then the video, then:

```text
This is a clip from a Minecraft gameplay recording; each frame is preceded by its <t seconds> timestamp within the full episode. List the distinct things the player OBSERVABLY does, as separate facts. For each fact give start_s and end_s in those same episode seconds, read from the frame timestamps. Rules: describe only what is visible on screen — never goals, purposes or attempts (no 'trying to', 'in order to', 'prepares to', 'searching for'); one atomic action or event per fact; repeated actions separated in time are separate facts; name blocks/items/mobs/GUI screens concretely when identifiable (hotbar, inventory, crafting table, crosshair target); 6-20 words per fact. If nothing notable happens, return one fact describing the ongoing state (movement direction, terrain).
```

Output schema (`schema.FACT_SCHEMA`): `{"facts": [{"start_s": number, "end_s": number, "text": string}]}`,
at most 6 items, 400 output tokens. A window whose output is truncated is kept with
`parse_failed: true` and no facts.

## Stage 2: instructions (`instruct.py`)

All facts of a video are sorted by span and numbered `f0, f1, ...` (zero-length and blank facts
dropped first); each carries its layer as `src` (`fine`, `mid`, `vcoarse`, `salient`). They are
rewritten in batches of 40, each request carrying the batch as an indexed list and the 320x192
lattice frames spanning the batch (at most 48, the same episode-absolute `frames_indices`). A
control takes its fact's span and `src` and names it in `from_fact_id`; an index the model omits or
answers with an empty string yields no control.

System prompt `You are a precise Minecraft gameplay annotator.`, then the video, then:

```text
Below are OBSERVATIONS of what a Minecraft player did, each on its own line with an index. Rewrite EVERY observation as a CONTROL: the instruction a coach could have given just before it, which that behaviour then obeys.
Rules for each control:
- Imperative, 3-14 words, concrete Minecraft vocabulary. Command the ACTION, not the scene: 'Mine the coal seam in the left wall', not 'The player mines coal'.
- Say only what the observation says. Add no goals, no reasons, no purpose clauses ('to get wood', 'so that...'), no outcomes the player could not know in advance.
- A coach speaks before the fact, so drop discoveries and results from the wording: 'Open the furnace' rather than 'Open the furnace, revealing an iron ingot'.
- Keep the affirmative form; never write 'Don't', 'Avoid' or 'Stop'.
- Return one control per index, for every index given, in the same order.

======================================================================
OBSERVATIONS:
  [0] (3.0-5.5s) <fact text>
  [1] ...
```

Output schema (`schema.CONTROL_SCHEMA`): `{"controls": [{"index": integer, "text": string}]}`,
2400 output tokens. The stage writes the flat record `{video, facts, controls, provenance}`.

## Stage 3: task covers (`segment_tasks.py`)

Text only. The prompt carries the video duration and at most 110 facts, every `ceil(n / 110)`-th, so
the sample reaches the end. A segment declares only its **end**: a gap or an overlap between
segments cannot be expressed. The code pins the first start to 0 and the last end to the duration,
clamps interior ends monotone and snaps them to the 20 Hz clock, so every cover is an exact
partition of `[0, duration_s]` on the clock by construction, and validates the record before it is
written. Including the video duration line in the prompt is essential: without it the model crowds every segment into the
first facts it sees.

`--covers N` (default 5) draws N covers, cover `k` with the sampling seed
`crc32(f"{stem}#cover{k}") & 0x7FFFFFFF`: reproducible, distinct across a video's covers, and
independent of batch composition. Several covers exist because a training clip renders a run of one
cover's tasks as its caption; with a single cover that string recurs often enough to act as a
memorisation key.

System prompt `You are a precise annotator of MINECRAFT gameplay. Every session, task and control
below comes from a recording of a human playing Minecraft, and every word you write must be
Minecraft vocabulary.`, then (no video):

```text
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


======================================================================
VIDEO DURATION: <duration> s

FACTS (intent-neutral observations, video-relative seconds):
  [f12] 3.0-5.5s  <fact text>
  ...

Return the JSON object with your segments.
```

Output schema (`schema.task_schema(shown_ids)`): `{"segments": [{"end_s": number, "intent": string,
"supporting_fact_ids": [<one of the shown ids>], "confidence": "low"|"medium"|"high"}]}`, 1 to 8
segments, at most 8 citations each, 1600 output tokens. The citations and the confidence shape the
generation (the prompt asks for them) and are not stored: the record carries only what the
training loader reads.

## The final record

One JSON per video at `<out>/annotations/<shard>/<stem>.json`, mirroring the mp4 tree. Times are
seconds from the first frame; task boundaries lie on the 20 Hz clock. `schema.CAPTION_RECORD_SCHEMA`
and `schema.validate_caption_record` state it exactly.

```json
{"video":       {"path": "<shard>/<stem>.mp4", "shard", "stem", "duration_s"},
 "facts":       [{"id": "f0", "start_s", "end_s", "text", "src"}],
 "controls":    [{"id": "c0", "start_s", "end_s", "text", "src", "from_fact_id"}],
 "task_covers": [[{"id": "c0t0", "start_s", "end_s", "intent"}, ...], ...],
 "provenance":  {"pipeline_version": "captions-final-v1", "model", "model_revision",
                 "n_facts", "n_controls", "n_covers", "n_tasks", "cover_seeds"}}
```

- `facts` and `controls` overlap freely and by design; there is no membership between controls and
  tasks, and a control need not fall inside any task.
- `task_covers` is a list of covers, each an ordered, gapless partition of `[0, duration_s]` or
  empty (truncated output, or a video without facts); ids `c<k>t<i>` are unique across the record.
- `video.path` is relative to the video root.
- `pipeline_version` names the record format the training loader checks, not a generation run.

## Model and sampling

`nvidia/Cosmos3-Nano` at revision `fea6e03ac3d7884b4105ed8ee79fc480fca70965`, loaded with
`hf_overrides={"architectures": ["Cosmos3ReasonerForConditionalGeneration"]}` so only the reasoner
tower is built (16.97 GiB of weights; about 19 GB of GPU memory before the KV cache, so a 24 GB card
does not suffice). Sampling in every stage: temperature 0.7, top-p 0.8, top-k 20, repetition penalty
1.0, presence penalty 0.0 (under a JSON grammar a positive presence penalty empties string fields).
Context lengths: 10240 (stage 1), 12288 (stage 2), 8192 (stage 3). A truncated output is almost
always a `max_tokens` cut. One over-long prompt raises out of a whole `generate` call; the context
lengths above fit every request of the VPT corpus.

## Environment

Python 3.12 (vLLM 0.21.0's cu130 wheels are CPython 3.12), `vllm==0.21.0` with the torch build of the
driver's CUDA (cu130 was used: torch 2.11.0, transformers 5.15.1), and two NVIDIA plugins that
teach transformers and vLLM the Cosmos3 architecture: `transformers-cosmos3` and `vllm-cosmos3`.
Both are packages of the public NVIDIA cosmos-framework repository, which this repository carries as
the git submodule `ext/cosmos-framework`, pinned at commit `d222090192ef54f0b7eed7c0e3d8e983a0205f42`
(the head of its branch `release/2026-08-03-ef38800e`):

```bash
git submodule update --init ext/cosmos-framework
./scripts/vpt_caption_gen/install.sh
```

`install.sh` builds `scripts/vpt_caption_gen/.venv` with `uv`: vLLM and the direct imports of
`pyproject.toml` (`uv pip install --torch-backend=$TORCH_BACKEND -r pyproject.toml`), then
`transformers-cosmos3`, then `vllm-cosmos3 --no-deps` (a full resolution fights vLLM's pins; the
order matters because `vllm-cosmos3` path-depends on `transformers-cosmos3`). `COSMOS_FRAMEWORK`
points it at another checkout and `TORCH_BACKEND` selects another CUDA build. Nothing is vendored.

Batch machines commonly need the settings `launch.sh` applies: per-worker Triton, Inductor, vLLM and
flashinfer cache directories on local disk (concurrent writers to one shared cache corrupt it), the
flashinfer sampler off (`VLLM_USE_FLASHINFER_SAMPLER=0`: its import-time JIT needs a writable home
and a recent `libstdc++`), and staggered worker starts (concurrent reads of the same weights from one
network export stall every reader). Where vLLM's JIT paths need `nvcc`, `CUDA_HOME` must point at a
CUDA toolkit and the venv's `bin` must be on `PATH` (torch's JIT runs a bare `ninja`).

## Running

Every stage is one worker per GPU over a claim queue in the stage's output directory
(`claims.py`): any number of machines sharing that directory cooperate on one list and finish
together. A worker renews its claim after each unit of work; a claim not renewed for `--claim-ttl-s`
(default 1800 s) belongs to a dead worker and is taken over by the next worker that reaches it, and
a slow holder that was overtaken stops at its next renewal. The lease must outlast the longest unit
of work (one video in stage 1, one block of 16 videos in stages 2 and 3) plus any clock skew between
machines. Completion is the existence of the output file, so a rerun does only what is missing.
`--bench N` processes N pending videos without claiming, for throughput measurements.

```bash
MODEL=nvidia/Cosmos3-Nano; REV=fea6e03ac3d7884b4105ed8ee79fc480fca70965
python index.py --video-root "$VIDEO_ROOT" --out "$WORK_ROOT/index.jsonl"
./launch.sh describe.py --index "$WORK_ROOT/index.jsonl" --video-root "$VIDEO_ROOT" \
    --out "$WORK_ROOT/descriptions" --model "$MODEL" --revision "$REV"
./launch.sh instruct.py --index "$WORK_ROOT/index.jsonl" --video-root "$VIDEO_ROOT" \
    --descriptions "$WORK_ROOT/descriptions" --out "$WORK_ROOT/instructions" --model "$MODEL" --revision "$REV"
./launch.sh segment_tasks.py --index "$WORK_ROOT/index.jsonl" --instructions "$WORK_ROOT/instructions" \
    --out "$WORK_ROOT/captions" --model "$MODEL" --revision "$REV" --covers 5
```

`launch.sh` reads `CUDA_VISIBLE_DEVICES`, `WORKER_OFFSET` (set it to `machine_index * gpus_per_machine`
on a multi-machine run), `LOG_DIR`, `CACHE_ROOT` and `CAPTION_GEN_PYTHON`. The training loader reads
`$WORK_ROOT/captions/annotations`.

## The corpus as the paper reports it

The VPT corpus captioned by the reference implementation of this pipeline (paper, appendix "Caption
Generation", Table "Caption corpus statistics"): 58,121 videos (2,943 h), about 28 M captions and
489.1 M tokens (Cosmos3-Nano tokenizer). Spans are median [10th, 90th percentile].

| | count | per video (median) | span (s) | tokens / caption |
|---|---|---|---|---|
| videos | 58,121 | - | 241.0 (duration) | - |
| descriptions | 13,352,359 | 244 | 3.5 [1.0, 8.0] | 19.8 |
| instructions | 13,155,310 | 237 | 3.5 [1.0, 8.0] | 15.2 |
| task segments | 1,506,066 | 26 (5 partitions) | 31.5 [12.0, 62.6] | 16.1 |

Descriptions and instructions total about 6x the video duration in span, so every moment is
described several times at several scales; each task partition tiles its video exactly; 94.6 % of
task intents and 84.9 % of instructions are unique strings; 1.5 % of descriptions yield no
instruction. The description stage took 4.6 hours on 32 H200 GPUs, plus 1.2 hours for the coarsest
scale, which the reference ran as a second pass. This implementation is a clean rewrite and does
not reproduce that corpus byte for byte.
