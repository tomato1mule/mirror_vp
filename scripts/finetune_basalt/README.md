# BASALT finetuning (FindCave, MakeWaterfall)

Finetuning of the pretrained planner (`../vpt_pretrain`) on the human demonstrations of two MineRL
BASALT tasks. One script, three presets: the task is a directory of demonstrations, and everything
else that differs between the paper's runs is a number in the preset. The planners are semantically
unconditional: their text holds two optional clocks and nothing else.

| file | owns |
|---|---|
| `rendering.py` | the cursor sprite on GUI frames, the one antialiased resize, the gray tail |
| `data.py` | episode listing, Escape-ending detection, clip geometry, step loader, and exact resume |
| `windows.py` | the window sampler (two exact covers of LF 1..n of each clip, pieces of 1-20 latent frames) |
| `captions.py` | the caption regime (the resume clock and each window's span, each kept with probability 0.5) |
| `validation.py` | the validation panel: fixed clips of five arms, scored without an update |
| `train.py` | the script: the presets, the validation ticks, the panels, wandb |
| `train.sh` | one torchrun agent per node |

## Data

The BASALT demonstrations as released for MineRL: `<data-root>/<task>/<stem>.mp4` (360x640, 20 fps)
with the recorder file `<stem>.jsonl` beside it, one directory per task
(`MineRLBasaltFindCave-v0`, `MineRLBasaltMakeWaterfall-v0`, ...). Every pair in the task's directory
is an episode; nothing is indexed before a launch. No quality filter is applied.

Clip sampling rules (`data.py`):

- **The ending is a declaration.** An episode whose recorder file holds Escape on its final line was
  declared done by the demonstrator. Such an episode is extended by 60 frames (3.0 s) of flat gray
  (128, 128, 128), appended at the model's frame size after the cursor and the resize, and the
  extended video is sampled like any other footage: the planner learns to show the ending. Deaths
  and timeouts carry no Escape and get no tail. The Escape bit selects the clip and the tail; it
  never reaches the model.
- **One clip per draw.** An episode is drawn uniformly; one with fewer than 25 latent frames (5 s)
  of footage is an aborted take and is skipped (counted). The clip is the longest one the extended
  video holds, at most 160 latent frames (641 frames, 32 s), and its start is uniform, in pixel
  frames, over every position where it fits. On a declared episode, with probability 0.1, the start
  may also go further, so that the clip runs off the end of the extended video: the only draw that
  puts an ending in a clip's first seconds.
- **Clips fill the step.** Short episodes share a step: the loader draws clips until the next clip
  would exceed the rank's budget (160 per slot), holds that clip intact for the following step so
  terminal gray tails are preserved, and leaves any remaining budget below a clip as padding (cutting
  only if a single clip alone exceeds the step budget).
- **Rendering**, at the native resolution: the cursor sprite on GUI-open frames (the recorder
  captured the screen without it), then one bilinear antialiased resize to 192x320, then the gray
  tail.

## The presets

Each preset is one launch. Each starts weights-only from a flat planner checkpoint (`--init-weights`):
a fresh optimizer, EMA, step and data order. As in `vpt_pretrain` and `diamond`, the likelihood head
is held at zero by default (`--likelihood-start-step 0 --likelihood-warmup-steps 0` trains it at full
weight from the first step, as the paper's runs did).

| preset | task | starts from | steps | lr |
|---|---|---|---|---|
| `findcave` | `MineRLBasaltFindCave-v0` | the pretrained planner | 10,000 | 1e-5 |
| `waterfall` | `MineRLBasaltMakeWaterfall-v0` | the pretrained planner | 20,000 | 1e-5 |
| `waterfall_fork` | `MineRLBasaltMakeWaterfall-v0` | the `waterfall` run | 29,000 | 1.5e-5 |

Common to all three (the `TrainerConfig` in `train.py`'s `recipe`):

| | |
|---|---|
| clip | up to 160 latent frames = 641 pixel frames = 32.05 s; several shorter clips share a slot |
| windows | 2 covers of LF 1..n of every clip, pieces of 1-20 latent frames, shuffled and rotated; 40 latent frames of context; clean stream window 60 latent frames |
| budget per slot | 160 clean + 320 target latent frames of 60 tokens, 4,096 text tokens (a slot may hold several clips, each with its own global block and windows) |
| global batch | 8 slots (one per GPU on 8 GPUs) |
| optimizer | AdamW, betas (0.9, 0.95), eps 1e-8, weight decay 0.01; 1,000 warm-up steps, then a cosine to 0 at the preset's last step; generator gradient clipped at 3.0 |
| diffusion time | logit-normal at shift 2 with probability 0.9, else uniform |
| VAE latents | one sample of the posterior per clip (`--sample-posterior`, default on). The paper's BASALT runs encoded the posterior mean: pass `--no-sample-posterior` to reproduce them |
| EMA | 0.9995; the final export is the live weights (`--final-export ema` exports the EMA) |
| likelihood head | held at zero by default (always evaluated and backpropagated; its learning rate and its gradient into the trunk are 0, so it keeps the weights it was loaded with); `--likelihood-start-step N --likelihood-warmup-steps M` starts it; loss weight 1.0, every window a target |
| FP8 | the preset's: on for `waterfall_fork` (recorded for that run), off for `findcave` and `waterfall` (their runs left no record); `--fp8` / `--no-fp8` overrides. The torchao tensorwise FP8 linears need NVIDIA sm89 and later or AMD MI300-class |
| captions | the resume clock (the clip's first frame on the episode's clock) and each window's span, each kept with probability 0.5; no task text, facts or controls |

`--max-steps` stops a launch early on the same schedule (a smoke run, or a run split over several
launches); the schedule itself is the preset's.

## How the planners chain

```
pretrained planner (220,000 steps in the paper run)
  ├── findcave         10,000 steps                    -> the FindCave planner
  └── waterfall        20,000 steps
        └── waterfall_fork   29,000 more steps (49,000 in all) -> the MakeWaterfall planner
```

The paper's runs started each child from its parent's LIVE weights, not from its EMA: the final
export of a run (`<job dir>/live.pt`) is that file. A finished job directory relaunched with the
same `--max-steps` takes no step and only writes its export, so one run yields both files:

```bash
scripts/finetune_basalt/train.sh --job-dir <waterfall dir> --preset waterfall --init-weights <...> \
    --val-clips-per-arm 0 --final-export ema --wandb-mode disabled  # after the run: writes <waterfall dir>/ema.pt
```

The fork is a new job directory, so its data order is new (every seed of the script and of the
loader includes the job directory's name). The paper's fork kept the parent's seed and replayed
the parent's data for its first 9,000 steps before the seed was changed; this script cannot do that.

## Launch

```bash
export BASALT_DATA_ROOT=...            # holds MineRLBasaltFindCave-v0/, MineRLBasaltMakeWaterfall-v0/
export MIRROR_VP_COSMOS3_NANO_DIR=...  # the released Cosmos3-Nano directory (reasoner, tokenizer)
export MIRROR_VP_WAN22_DIR=...         # holds Wan2.2_VAE.pth
export VPT_DATA_ROOT=...               # the VPT videos (the validation panel's vpt_control arm)
export VPT_INDEX_DIR=...               # holds the pretraining's video_index.json of VPT_DATA_ROOT
scripts/finetune_basalt/train.sh --job-dir <findcave dir> --preset findcave \
    --init-weights <pretrained live.pt>
scripts/finetune_basalt/train.sh --job-dir <waterfall dir> --preset waterfall \
    --init-weights <pretrained live.pt>
scripts/finetune_basalt/train.sh --job-dir <waterfall fork dir> --preset waterfall_fork \
    --init-weights <waterfall dir>/live.pt
```

`train.sh` is one torchrun agent per node, one process per GPU. Run directly, it trains on the GPUs
of this machine. Under Slurm, start it once per node (`srun --ntasks-per-node=1 .../train.sh ...`):
the allocation supplies the rendezvous, so the nodes form one process group. It also sets what a
real run needs and a shell does not have by default: compiler caches on node-local storage (ranks
compile the same kernels at the same time), expandable allocator segments, thread counts. The NCCL
variables of the network between nodes are the cluster's and stay with the caller.

A relaunch on the same `--job-dir` resumes exactly: weights, optimizer, EMA, step, every random
stream and the data order (the loader's per-worker generator states). The world size and the
`--num-workers` of a resumed run must be those it was saved with.

A relaunch continues the SAME run, and the trainer holds it to that: the recipe, the build (FP8,
activation checkpointing, compilation), the seed, the worker count and the corpus receipt printed
at start must be those of the launch being resumed, and a launch that differs is refused with the
values that differ before any state is read. What a relaunch changes on purpose is named:
`--resume-change trainer.optimizer.lr application.preset ...` (the names the refusal prints;
a name covers everything below it). The job directory's `manifest.json` keeps one entry per launch
with its configuration, its command line, the source revision, and the changes it declared.

`train.sh` does not requeue itself. Past a wall-time limit, resubmit the same command (a scheduler's
requeue does exactly that): the relaunch resumes from the last checkpoint.

A smoke run takes a small flat checkpoint (for example a 4-layer pretraining smoke run's export)
and runs a few steps on one GPU:

```bash
torchrun --standalone --nproc_per_node=1 -m scripts.finetune_basalt.train --job-dir <dir> \
    --preset findcave --init-weights <4-layer flat checkpoint> --global-batch 1 --max-steps 5 \
    --log-every 1 --val-clips-per-arm 1 --xpred-every 1000 --gen-every 1000 \
    --extra-xpred-steps 2 --extra-gen-steps 2 --gen-steps 4 --extra-checkpoint-steps 3 \
    --wandb-mode disabled
```

A throughput benchmark turns the validation panel and the video panels off (`--val-clips-per-arm 0
--xpred-every 0 --gen-every 0 --extra-xpred-steps --extra-gen-steps`; a zero cadence leaves the
extra steps, an empty list removes them) and may add `--profile-segments` (per-section device
times on the log line: VAE encode, text encode, generator forward, backward, optimizer; and
`time/val_panel_s`) and `--no-activation-checkpointing` (every block's activations are
stored: faster, more memory: about 123 GiB per GPU with FP8 linears (169 GiB with bf16) at one clip
per GPU on a node of 8 GPUs).
Memory per GPU depends on the GPUs of a node, not on the number of nodes: the fp32 weights, their
gradients, the optimizer's moments, the moving average and the frozen text model, about 137 GiB
together, are sharded inside a node. With checkpointing and FP8 at one clip per GPU the peak was
41 GiB on a node of 8, 48 GiB on a node of 4 and 83 GiB on a node of 2; with stored activations
a node of 4 no longer fits a 141 GB GPU. `time/iter_s` is one update (the loader's wait, the window and caption
draws, `trainer.step`), the number to compare between runs; `time/wall_per_update_s` is the wall time per update over a
logging window, validation, panels, checkpoints and logging included. `time/<phase>_pct` is the share of wall time spent in validation, panels, checkpoints and logging since launch (`time/auxiliary_pct` their sum); `time/regular_auxiliary_pct` is that share without the extra events (panels on the extra early steps, checkpoints off the cadence), which have their own `time/extra_events_pct`. Rank 0 prints the resolved attention runtime,
the FP8 / activation-checkpointing / compile state, the world size and the slots per rank at start.

## The paper's runs

Source: the weight folders of the three runs (their `manifest.json` and notes).

| run | starts from | steps | lr | notes |
|---|---|---|---|---|
| FindCave | the pretrained planner's live weights at step 220,000 | 10,000 | 1e-5 | FP8 not recorded |
| MakeWaterfall, first | the same | 20,000 | 1e-5 | interrupted once and resumed in full at step 13,500 |
| MakeWaterfall, fork | the first run's live weights at step 20,000 | 29,000 | 1.5e-5 | FP8 on; the first 9,000 steps replayed the first run's data order |

All three: global batch 8 on 8 GPUs, warm-up 1,000 then cosine to 0 at the run's last step, EMA
0.9995, weight decay 0.01, clip 3.0, train shift 2.0, the 64-basis likelihood head trained at
weight 1.0 on every window from the first step (`--likelihood-start-step 0
--likelihood-warmup-steps 0`; the presets leave the head off), the posterior mean of the VAE, and the
gray-tail extension above. The deployed planners are the EMA exports. A preset states FP8 only where its
run recorded it (the fork). A planner finetuned with the head off still carries the parent's head,
which no longer matches the trunk: its likelihood readout is not meaningful.

## Validation and panels

The validation panel (`validation.py`) is a load gate, not a metric: `--val-clips-per-arm` fixed
clips (default 16) of each of five arms, `vpt_control` (VPT videos of the pretraining corpus) and
the four BASALT tasks (`<data-root>/<task>`), scored by `trainer.evaluate` (the training loss
without an update) once at every launch before the first update and, when `--val-every` is
positive, every `--val-every` steps. Every clip is 160 latent frames of real footage, read through
the BASALT clip path once at launch and kept; all five arms are captioned by the clock-only regime.
The clips, windows, captions and diffusion draws are functions of the panel's own seed and the item
alone, never of `--seed` or the world size, so every tick of every run scores the same clips under
the same draws. Recurring validation is off by default: the trained task's arm draws from the
demonstrations the run trains on, so its curve is a loss on frozen training clips; the other arms
show drift. Logged as `val/<arm>/loss_video` (the mean over the arm's clips of the per-clip loss);
the number must be a multiple of the world size, so every rank scores the same number of clips.

Rank 0 logs the run to Weights & Biases as it trains (scalars and the panels' videos; the run's
name and id are the job directory's name, so a relaunch continues the same run; `wandb login`
once on the machine). `--wandb-mode disabled` turns it off for a debugging run, and
`--wandb-mode offline` keeps the run on disk.

Panels go to wandb as videos, rank 0's clip on top and a round-robin rank's below (a shorter row
padded). Every panel shows clips of the ranks' training streams, and the lower row moves to the
next rank at every emission: over a run the panels show what each rank is fed, and two ranks fed
the same data would show up as two equal rows. `video/x_pred` (targets | one-step prediction |
noised input of the step's first clip) and `video/generated_plan` (the next clips of the rank's
training stream, which no update has seen and which the panel consumes; their windows generated
under the clock-only captions, ACTUAL | PLAN of the first clip).

Cadences (flags, defaults from the paper's runs): logs every 5 steps, checkpoint every 500 and keep
every 2,500, the panels every 1,000 steps and at steps 1, 10, 50, 100, 200 and 500, the validation
panel at launch over 16 clips per arm.

## The cursor sprite

`assets/mouse_cursor_white_16x16.png` is a copy of `cursors/mouse_cursor_white_16x16.png` of the
OpenAI Video-Pre-Training release (github.com/openai/Video-Pre-Training, MIT License, Copyright (c)
2022 OpenAI), the sprite its data loader composites onto GUI frames because the recorder captured
the screen without the pointer. The file is a 256x256 canvas whose top-left 16x16 holds the sprite;
both the VPT loader and `rendering.py` crop that corner.
