# Diamond: the subgoal-conditioned planner

The planner of the paper's Diamond agent. An inference controller reads the live inventory, decides
which of sixteen subgoals comes next (log, planks, ..., iron pickaxe, diamond), and asks the planner
for a plan with exactly one fixed caption per window, `Current subgoal: <item>. <instruction>.`
(`subgoals.CAPTIONS`), and nothing else: no global caption, no clock. This directory trains that
planner from the pretrained one (`../vpt_pretrain`) in two stages, on curated crops of the same VPT
recordings:

1. **GUI adaptation** (`train_gui_adapt.py`): the pretrained planner learns the Diamond task's
   pixels: the hotbar magnified 3x and an enlarged coral cursor with a black and white outline (the
   inventory and the GUI screens are a few pixels at 192x320 otherwise). Ordinary VPT clips,
   pretraining captions, 30,000 steps.
2. **Subgoal finetune** (`train.py`): clips drawn around curated subgoal events, the sixteen
   captions on the frames where the recorded player does each subgoal, 40,000 steps.

| file | owns |
|---|---|
| `rendering.py` | the hotbar x3, the coral outlined cursor on GUI frames, the one antialiased resize |
| `data.py` | the video index, the annotation snapshot, the eligible list, the two crop samplers (version arms; event crops), the clip loader and its exact resume |
| `subgoals.py` | the sixteen captions, the rules that find subgoal events in a recording, the rule that assigns a subgoal to a window |
| `curation/timelines.py` | step 1: recorder files -> compact timelines |
| `curation/build_manifest.py` | step 2: timelines -> subgoal events -> legal crop starts -> the event manifest |
| `curation/manifest.py` | the event manifest's format and its checked reader |
| `windows.py` | the two window samplers (1-20 latent-frame pieces; 2-10 latent-frame windows) |
| `captions.py` | the two caption regimes (`GUI_ADAPT`, `SUBGOAL`) |
| `panel_bands.py` | subgoal-coloured bands around the subgoal finetune's generated-plan panels |
| `validation.py` | the validation panel of both scripts: five arms (`vpt_control`, four BASALT tasks) of fixed clips under fixed draws |
| `train_gui_adapt.py`, `train.py` | the two scripts: recipe, validation ticks, panels, wandb |
| `train.sh` | the launcher of both (one torchrun agent per node) |
| `build_video_index.py` | builds the two corpus files once per corpus |

## Stage chain

Each stage initializes from the live weights (`--init-weights`) of its parent and exports EMA
weights for deployment:
1. **VPT pretraining** ([220,000 steps in the paper run](../vpt_pretrain/README.md#paper-run)) -> live weights.
2. **GUI adaptation** (`train_gui_adapt.py`, 30,000 steps, batch 16, lr 2e-5, shift 3, EMA 0.9995, FP8) -> live weights.
3. **Subgoal finetuning** (`train.py`, `--preset batch16` to step 12,000 at lr 2e-5, then resumed on the same `--job-dir` with `--preset batch32` to step 40,000 at lr 3e-5) -> deployed EMA checkpoint (`diamond_step40000.pt`).

## Data

Videos: `<data-root>/<version>/<stem>.mp4` with the recorder file `<stem>.jsonl` beside it.
Annotations: `<caption-root>/<version>/<stem>.json`, one record per video (`video`, `facts`,
`controls`, `task_covers`, `provenance`), produced by the caption pipeline
(`../vpt_caption_gen`). Both stages read versions 6.10 to 10.x (the versions 6.0 to 6.9 are excluded;
6.9 writes mouse coordinates outside the recorder's 1280x720 space). Videos shorter than one clip
(641 frames) and videos without an annotation are not eligible. No quality filter is applied.

Every frame is rendered at the native 360x640 (`rendering.py`): the 184x24 hotbar box is magnified
3x (nearest-neighbour) bottom-centre with the status row moved above it; on GUI frames the VPT
cursor sprite, magnified 2x, tinted coral (239, 143, 134) and outlined black inside white, is
composited with the black outline's tip on the recorded pointer; then ONE bilinear antialiased
resize to 192x320. The inference controller renders its observations the same way.

## The curation (offline, CPU)

Pre-built curation outputs (`v1/data/vpt_captions.tar.gz`, `v1/data/diamond_timelines.jsonl.gz`, and
`v1/data/diamond_event_manifest.json`) are available on
[`hwryu/Mirror_Minecraft_VP`](https://huggingface.co/datasets/hwryu/Mirror_Minecraft_VP/tree/main/v1/data)
so you only need `build_video_index` locally unless modifying subgoal rules. To run the full curation
from scratch (or rebuild the manifest from `diamond_timelines.jsonl.gz` in ~15 s):

```bash
export VPT_DATA_ROOT=... VPT_CAPTION_ROOT=... VPT_INDEX_DIR=...
python -m scripts.finetune_diamond.build_video_index                     # once per corpus
python -m scripts.finetune_diamond.curation.timelines --out <dir>/timelines.jsonl.gz
python -m scripts.finetune_diamond.curation.build_manifest --timelines <dir>/timelines.jsonl.gz \
    --out <dir>/event_manifest.json --stats <dir>/build_stats.json
```

1. **Timelines.** Every eligible recording's recorder file is read once into change points: the
   inventory on a 15-item ladder, the whole inventory's item count, the GUI state, the attack button
   and the activity bit after the stuck-attack correction (a recording whose first row holds button
   0 with `newButtons == [0]` has no real attack until a later press), and every increase of the
   tracked statistics (`mine_block`, `craft_item`, `use_item`, `pickup`, furnace and crafting-table
   interactions, deaths). This is the slow step: about 10 s of one process per recording (a
   recorder file of a 5-minute recording is about 15 MB of JSON), so a whole-corpus pass is hours
   even on many processes (`--workers`).
2. **Subgoal events** (`subgoals.extract_events`): the inventory change times each event and a
   statistic proves its mechanism (a mined log needs `mine_block`, a craft `craft_item`, a placement
   `use_item`, ...); each event has a task interval (the core) and, for log, cobblestone, iron ore
   and diamond, an approach support before it. The rules are in `subgoals.py`'s docstring.
3. **Legal crops.** A 641-frame crop is legal for a subgoal when one of its 640 target frames lies in
   that subgoal's core, at least half of its targets lie in some subgoal's core, and at most half of
   the actions producing them are idle. Starts are stored as exact ranges: the loader never rejects
   a crop except for an undecodable video or recorder file.
4. **The manifest.** One JSON file with every recording that has a legal crop, its events, its
   legal starts per subgoal, and the subgoal probabilities, proportional to the fourth root of each
   subgoal's distinct clip hours. It pins the subgoal rules and its own digest; the loader refuses a
   manifest built under other rules. The same inputs give a byte-identical manifest.

Built from the paper's corpus, the manifest holds 18,133 recordings (34,560 admitted, 2,211.9 h;
664.6 h reachable by a legal crop; 403.3 h inside some subgoal's task interval), with subgoal
probabilities from 4.5 % (diamond) to 9.3 % (cobblestone).

## The two recipes

Both: 32 s clips (160 latent frames, 641 pixel frames), one clip per slot; two covers of targets
with 40 latent frames of context, one cover metadata-only and the likelihood target; a 60-latent-
frame clean stream; budget 160 clean + 320 target latent frames of 60 tokens and 6,144 text tokens
per slot; AdamW (betas 0.9, 0.95, eps 1e-8, weight decay 0.01), constant learning rate after the
warm-up, generator gradient clipped at 3.0; logit-normal diffusion time at shift 3 with probability
0.9; the VAE posterior sampled; EMA 0.9995, the final export is the EMA; the likelihood head held at
zero by default (always evaluated and backpropagated; its learning rate and its gradient into the
trunk are 0, so it keeps the weights it was loaded with and its readout stops matching the trunk);
`--likelihood-start-step N --likelihood-warmup-steps M` starts it, and the paper's runs trained it
at weight 1.0 from their first step (`--likelihood-start-step 0 --likelihood-warmup-steps 0`); FP8
linears (torchao tensorwise: NVIDIA sm89 and later, AMD MI300-class; `--no-fp8` elsewhere).

| | GUI adaptation (`--preset gui_adapt`) | subgoal finetune (`--preset batch16`, then `batch32`) |
|---|---|---|
| start | the pretrained planner (`--init-weights`) | the GUI-adapted planner (`--init-weights`) |
| steps | 30,000 | 12,000 at batch 16, then to 40,000 at batch 32 |
| global batch, lr | 16, 2e-5 (1,000 warm-up steps) | 16, 2e-5 (1,000 warm-up steps); 32, 3e-5 |
| clips | a version arm (`data.VERSION_ARMS`), a video uniformly in it, a start uniformly over the video | a subgoal by the manifest's probabilities, a recording with a legal start for it, a legal start |
| windows | 1-20 latent frames, shuffled and rotated (`windows.sample_windows`) | 2-10 latent frames (0.4-2 s), shuffled (`windows.sample_subgoal_windows`) |
| captions | the pretraining regime: history, task and resume gates 0.5; window time 0.5; three semantic slots (empty 0.7; fact / control / task 0.5 / 0.4 / 0.1); a 10 % clip-level arm | no global block, no clock, no clip arm; a conditional window touching a task interval (core) ignores approach supports, keeps the highest gathering tier among touched cores, and draws one subgoal by its frames in the window; touching only approach supports, it applies the same tier rule and keeps the caption with probability 0.9 exp(-d / tau); otherwise the ordinary three-slot caption |
| cadences | panels every 1,000 steps and at 1, 10, 50, 100, 200, ..., 900; checkpoints every 1,000, kept every 10,000 | panels every 2,000 and at 10, 100, 500, 1,000; checkpoints every 500, kept every 10,000 |

Both train on every crop their sampler can draw and run the validation
panel at every launch and every 2,000 steps (section "Validation and panels").

## Launch

```bash
export VPT_DATA_ROOT=... VPT_CAPTION_ROOT=... VPT_INDEX_DIR=...
export MIRROR_VP_COSMOS3_NANO_DIR=...   # the released Cosmos3-Nano directory (reasoner, tokenizer)
export MIRROR_VP_WAN22_DIR=...          # holds Wan2.2_VAE.pth
export DIAMOND_EVENT_MANIFEST=<dir>/event_manifest.json
export BASALT_ROOT=...                  # the BASALT demonstrations, <root>/<task>/*.mp4 (the validation panel)

# The pretrained planner's live weights: `--final-export live` on its last launch.
# Add `--likelihood-start-step 0 --likelihood-warmup-steps 0` to train the likelihood head from step 0
# (as the paper's runs did; without it the head stays at learning rate 0 and zero trunk gradient).
scripts/finetune_diamond/train.sh train_gui_adapt --job-dir <gui job> --init-weights <pretrained>/live.pt \
    --likelihood-start-step 0 --likelihood-warmup-steps 0 --final-export live
scripts/finetune_diamond/train.sh train --job-dir <subgoal job> --init-weights <gui job>/live.pt \
    --preset batch16 --max-steps 12000 --likelihood-start-step 0 --likelihood-warmup-steps 0
scripts/finetune_diamond/train.sh train --job-dir <subgoal job> --init-weights <gui job>/live.pt \
    --preset batch32 --max-steps 40000 --likelihood-start-step 0 --likelihood-warmup-steps 0
```

The first argument of `train.sh` names the script. It is one torchrun agent per node, one process
per GPU. Run directly, it trains on the GPUs of this machine. Under Slurm, start it once per node
(`srun --ntasks-per-node=1 .../train.sh ...`): the allocation supplies the rendezvous, so the nodes
form one process group. It also sets what a real run needs and a shell does not have by default:
compiler caches on node-local storage (ranks compile the same kernels at the same time), expandable
allocator segments, thread counts. The NCCL variables of the network between nodes are the
cluster's and stay with the caller.

A relaunch on the same `--job-dir` resumes exactly: weights, optimizer, EMA, step, every random
stream and the data order (the loader's per-worker generator states). The world size and the
`--num-workers` of a resumed run must be those it was saved with; the batch-32 phase therefore runs
two slots per GPU on the world that ran the batch-16 phase with one. A resumed run still names its
`--init-weights` (the trainer loads the job directory's checkpoint over them). A new job directory
draws a new data order (the job directory's name is part of every seed), and so does a data stream
that begins at another step (the step a stream began at is part of the loader's seed).

A relaunch continues the SAME run, and the trainer holds it to that: the recipe, the build (FP8,
activation checkpointing, compilation), the seed, the worker count and the corpus receipt printed
at start must be those of the launch being resumed, and a launch that differs is refused with the
values that differ before any state is read. What a relaunch changes on purpose is named:
`--resume-change trainer.optimizer.lr application.preset ...` (the names the refusal prints;
a name covers everything below it). The job directory's `manifest.json` keeps one entry per launch
with its configuration, its command line, the source revision, and the changes it declared.
The batch-32 phase is such a change: `--preset batch32` on the batch-16 job directory declares the
preset, the batch size and the learning rate itself (`PRESET_RESUME_CHANGES` in `train.py`), and
going back to `batch16` afterwards is refused.

`train.sh` does not requeue itself. Past a wall-time limit, resubmit the same command (a scheduler's
requeue does exactly that): the relaunch resumes from the last checkpoint.

A smoke run on one GPU, without FP8, from a small flat checkpoint (for example two steps of
`../vpt_pretrain` with `--smoke-layers 4 --no-fp8 --final-export live`):

```bash
torchrun --standalone --nproc_per_node=1 -m scripts.finetune_diamond.train --job-dir <dir> \
    --init-weights <small>/live.pt --preset batch16 --no-fp8 --global-batch 1 --max-steps 3 \
    --log-every 1 --checkpoint-every 3 --val-every 2 --val-clips-per-arm 1 --xpred-every 1000 \
    --gen-every 1000 --extra-xpred-steps 2 --extra-gen-steps 2 --gen-steps 4 --wandb-mode disabled
```

A throughput benchmark turns the validation panel and the video panels off (`--val-clips-per-arm 0
--xpred-every 0 --gen-every 0 --extra-xpred-steps --extra-gen-steps`: a zero cadence leaves the
extra panel steps in place, an empty list removes them) and may add
`--profile-segments` (per-section device times on the log line: VAE encode, text encode, generator
forward, backward, optimizer) and `--no-activation-checkpointing` (every block's activations are
stored: faster, more memory; the paper's runs stored them, on nodes of 8 GPUs: about 123 GiB per
GPU with FP8 linears (169 GiB with bf16) at one clip per GPU).
Memory per GPU depends on the GPUs of a node, not on the number of nodes: the fp32 weights, their
gradients, the optimizer's moments, the moving average and the frozen text model, about 137 GiB
together, are sharded inside a node. With checkpointing and FP8 at one clip per GPU the peak was
41 GiB on a node of 8, 48 GiB on a node of 4 and 83 GiB on a node of 2; with stored activations
a node of 4 no longer fits a 141 GB GPU. `time/iter_s` is one update (the loader's
wait, the window and caption draws, `trainer.step`), the number to compare between runs; `time/wall_per_update_s` is the
wall time per update over a logging window, validation, panels, checkpoints and logging included. `time/<phase>_pct` is the share of wall time spent in validation, panels, checkpoints and logging since launch (`time/auxiliary_pct` their sum); `time/regular_auxiliary_pct` is that share without the extra events (panels on the extra early steps, checkpoints off the cadence), which have their own `time/extra_events_pct`. Rank 0 prints
the resolved attention runtime, the FP8 / activation-checkpointing / compile state, the world size
and the slots per rank at start.

## Validation and panels

The validation panel (`validation.py`) scores fixed clips with `trainer.evaluate` (the training
loss without an update): `--val-clips-per-arm` clips (default 16) of each of five arms,
`vpt_control` (eligible VPT videos of the whole annotated corpus, also for the subgoal finetune,
captioned under the stage's regime and cut by the stage's window sampler) and the four BASALT tasks
FindCave, MakeWaterfall, CreateVillageAnimalPen and BuildVillageHouse (`--basalt-root`, default
`$BASALT_ROOT`: `<root>/<task>/*.mp4` with a recorder `.jsonl` beside each, the VPT recorder's
format; their captions are metadata-only). Each clip goes through this task's render path (the
hotbar x3, the coral cursor). Every draw (the clip, its start, its windows, its caption, the
diffusion draws) is a function of the panel's own seed and the item's arm and index alone, not of
`--seed` or of the world size, so successive ticks are paired. A tick runs at every launch and then
every `--val-every` steps (`--val-every 0` keeps the launch's tick only) and logs
`val/<arm>/loss_video`, the mean over the arm's clips of the per-clip loss. The clips per arm must
be a multiple of the world size: every rank scores the same number of clips, one per call.
`--val-clips-per-arm 0` disables the panel.

The fractions are cumulative since the launch, over the training clips of the launch: the skip
rates (`data/skip_frac_*`), the source shares (`data/source_*_frac`: the version arms of the GUI
adaptation, the one event source of the subgoal finetune) and the caption ratios (`caption/*`) are
each rank's ratio of its own counts, averaged over ranks. The subgoal finetune adds its hierarchy as
ratios of counts pooled over ranks: `data/mode_{uniform,targeted}_frac` (every crop is targeted),
`data/targeted_goal_<subgoal>_frac` (the drawn subgoals), and `caption/subgoal_<subgoal>_frac`,
`caption/subgoal_label_{core,support}_frac`, `caption/subgoal_multi_goal_window_frac` and
`caption/subgoal_caption_frac`, each a fraction of the conditional windows that touch a subgoal
label. The first logging window of a run also carries the corpus counts (`data/n_eligible`, the
sources' recordings and probabilities, ...).

Rank 0 logs the run to Weights & Biases as it trains (scalars and the panels' videos; the run's
name and id are the job directory's name, so a relaunch continues the same run; `wandb login`
once on the machine). `--wandb-mode disabled` turns it off for a debugging run, and
`--wandb-mode offline` keeps the run on disk.

Wandb videos, rank 0's clip on top and a round-robin rank's below. Every panel shows clips of the
ranks' training streams, and the lower row moves to the next rank at every emission: over a run the
panels show what each rank is fed, and two ranks fed the same data would show up as two equal rows.
`video/x_pred` (targets | one-step prediction | noised input of the step's first clip),
`video/generated_plan` (the next clips of the rank's training stream, which no update has seen and
which the panel consumes; their windows generated with metadata-only captions, ACTUAL | PLAN of the
first clip) and `video/generated_plan_control` (the same clips, windows and noise with every window
captioned; the captions ride the wandb caption). In the subgoal finetune both generated panels carry bands
(`panel_bands.py`): above, the targeted subgoal and the playing window's caption in its subgoal's
colour; below, the clip's subgoal intervals and approaches, the caption each frame carries, the
window boundaries and the playing frame.

## The cursor sprite

`assets/mouse_cursor_white_16x16.png` is a copy of `cursors/mouse_cursor_white_16x16.png` of the
OpenAI Video-Pre-Training release (github.com/openai/Video-Pre-Training, MIT License, Copyright (c)
2022 OpenAI), the sprite its data loader composites onto GUI frames because the recorder captured
the screen without the pointer. The file is a 256x256 canvas whose top-left 16x16 holds the sprite;
both the VPT loader and `rendering.py` crop that corner. `rendering.py` magnifies, tints and
outlines it.
