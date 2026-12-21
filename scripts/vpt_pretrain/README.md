# VPT pretraining

Pretraining of the Cosmos3 Nano planner on the OpenAI VPT contractor recordings: 32 s clips at
20 fps and 192x320, a double cover of 1-20 latent-frame prediction windows, captions drawn from
the frozen annotation corpus, and a likelihood head trained on one metadata-only cover.
The default run uses global batch 32 for 150,000 steps. You can then [relaunch in BF16](#optional-bf16-annealing)
for 20,000 more steps. The [released 220k checkpoint](#paper-run) followed a different schedule.

| file | owns |
|---|---|
| `rendering.py` | hotbar magnification, the cursor sprite on GUI frames, the one antialiased resize |
| `data.py` | the video index, the annotation snapshot, the eligible list, the clip loader and its exact resume |
| `windows.py` | the window sampler (two exact covers of LF 1..160, pieces of 1-20 latent frames) |
| `captions.py` | the caption regime (history / task / resume gates, the metadata-only cover, semantic slots) |
| `validation.py` | the validation panel: five arms (`vpt_control`, four BASALT tasks) of fixed clips under fixed draws |
| `train.py` | the script: the recipe, the validation ticks, the panels, wandb |
| [`train_paper.sh`](train_paper.sh) | optional launcher for the original 220k batch and learning-rate schedule |
| `build_video_index.py` | builds the two corpus files once per corpus |

## Data

Videos: `<data-root>/<version>/<stem>.mp4` with the recorder file `<stem>.jsonl` beside it.
Annotations: `<caption-root>/<version>/<stem>.json`, one record per video (`video`, `facts`,
`controls`, `task_covers`, `provenance`), produced by the caption pipeline
(`scripts/vpt_caption_gen`) or unpacked directly from `v1/data/vpt_captions.tar.gz` on
[`hwryu/Mirror_Minecraft_VP`](https://huggingface.co/datasets/hwryu/Mirror_Minecraft_VP/tree/main/v1/data)
(`mkdir -p "$VPT_CAPTION_ROOT" && tar -xzf vpt_captions.tar.gz -C "$VPT_CAPTION_ROOT"`). Version 6.9
is excluded (its recorder writes mouse coordinates
outside the 1280x720 space); videos shorter than one clip (641 frames) and videos without an
annotation are not eligible. No quality filter is applied.

Build the corpus files once, then launch:

```bash
export VPT_DATA_ROOT=... VPT_CAPTION_ROOT=... VPT_INDEX_DIR=...
export MIRROR_VP_COSMOS3_NANO_DIR=...   # the released Cosmos3-Nano directory
export MIRROR_VP_WAN22_DIR=...          # holds Wan2.2_VAE.pth
export BASALT_ROOT=...                  # the BASALT demonstrations, <root>/<task>/*.mp4 (the validation panel)
python -m scripts.vpt_pretrain.build_video_index
export JOB_DIR=...  # one directory for both launches
scripts/vpt_pretrain/train.sh --job-dir "$JOB_DIR"
```

`train.sh` is one torchrun agent per node, one process per GPU. Run directly, it trains on the GPUs
of this machine. Under Slurm, start it once per node (`srun --ntasks-per-node=1 .../train.sh ...`):
the allocation supplies the rendezvous, so the nodes form one process group. It also sets what a
real run needs and a shell does not have by default: compiler caches on node-local storage (ranks
compile the same kernels at the same time), expandable allocator segments, thread counts. The NCCL
variables of the network between nodes are the cluster's and stay with the caller.

### Resuming a run

After an interruption, repeat the same command. The latest checkpoint in `--job-dir` restores
the weights, optimizer, EMA and step. Keep the same GPU count and `--num-workers` to restore the
random streams and data order. Changing the GPU count with `--allow-world-size-change` starts
new per-rank streams at the resumed step. The data loader seeds a new stream using the job name
and its starting step. To start a fresh run from weights alone, use a new job directory and pass
the flat export as `--init-weights`.

The trainer checks the recipe, build settings, seed, worker count and corpus against the previous
launch in `manifest.json`. Declare intentional changes with `--resume-change`, for example
`--resume-change trainer.optimizer.lr trainer.global_batch`. The trainer reports any other
differences before loading checkpoint state. Each launch records its settings, command line,
source revision and changes in the manifest.

### Optional BF16 annealing

Check that the last checkpoint in `$JOB_DIR` is at step 150,000. Keep the GPU count,
data paths, and any custom training arguments from the first launch.

```bash
# Optional. Keep the first export before the next launch replaces ema.pt.
cp -n "$JOB_DIR/ema.pt" "$JOB_DIR/ema_step150000.pt"
scripts/vpt_pretrain/train.sh --job-dir "$JOB_DIR" --no-fp8 --cosine-decay 150000 170000 \
    --resume-change trainer.fp8 trainer.optimizer.schedule \
        trainer.optimizer.cosine_start_step trainer.optimizer.total_steps
```

The trainer resumes the sharded checkpoint, including the Adam moments and EMA. The generator
uses BF16 linears and both optimizers follow a cosine from the base LR to zero. The first update
after 150,000 uses the full rate. At 160,000 the scheduler reaches half the base rate.
`--cosine-decay START END` uses absolute step numbers. The launch stops at END unless you
specify an earlier `--max-steps`. Repeat the same annealing command after an interruption.

### Short runs

A smoke run builds the first layers only and runs a few steps on one GPU, without FP8:

```bash
torchrun --standalone --nproc_per_node=1 -m scripts.vpt_pretrain.train --job-dir <dir> \
    --smoke-layers 4 --no-fp8 --global-batch 1 --max-steps 6 --log-every 1 --checkpoint-every 4 \
    --val-every 3 --val-clips-per-arm 1 --xpred-every 1000 --gen-every 1000 --extra-xpred-steps 2 \
    --extra-gen-steps 2 --gen-steps 4 --wandb-mode disabled
```

A throughput benchmark turns the validation panel and the video panels off (`--val-clips-per-arm 0
--xpred-every 0 --gen-every 0 --extra-xpred-steps --extra-gen-steps`: a zero cadence leaves the
extra panel steps in place, an empty list removes them) and may add
`--profile-segments` (per-section device times on the log line: VAE encode, text encode, generator
forward, backward, optimizer) and `--no-activation-checkpointing` (every block's activations are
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

## The recipe

| | |
|---|---|
| clip | 160 latent frames = 641 pixel frames = 32.05 s, start uniform over the whole video |
| windows | 2 covers of LF 1..160, pieces of 1-20 latent frames, shuffled and rotated; 40 latent frames of context; clean stream window 60 latent frames |
| budget per sample | 160 clean + 320 target latent frames of 60 tokens, 6,144 text tokens |
| global batch | 32 clips across all ranks (`--global-batch`), one per GPU on 32 GPUs |
| learning rate | linear warm-up for 3,000 steps (`--warmup-steps`), then constant 2.7e-5 (`--lr`) through step 150,000 |
| optimizer | AdamW, betas (0.9, 0.95), eps 1e-8, weight decay 0.01, generator gradient clipped at 3.0 (`--grad-clip`) |
| diffusion time | logit-normal at shift 2 with probability 0.9, else uniform |
| VAE latents | one sample of the posterior per clip (`--no-sample-posterior` uses the mean) |
| EMA | 0.9999; the final export is the EMA |
| likelihood head | starts after 100,000 steps, loss weight 1.0 |
| FP8 | on (torchao tensorwise FP8 linears: NVIDIA sm89 and later, AMD MI300-class); `--no-fp8` elsewhere |
| captions | history, task and resume each kept with probability 0.5; window time 0.5; three slots per window, empty 0.7, fact / control / task 0.5 / 0.4 / 0.1; one cover metadata-only and the likelihood target; a 10 % clip-level semantic-unconditional arm |

`--likelihood-start-step N` holds the head's LR and its gradient into the trunk at zero through
step N. Adam still tracks moments. At update N + 1 (100,001 by default) the head takes the
current LR immediately. Its gradient into the trunk rises linearly to full strength over
`--likelihood-warmup-steps` (default 1,000). The head stays active through annealing.
`--no-likelihood-training` keeps it frozen. A head frozen from initialization gives identical
scores to all candidates of equal length.

The script logs every 5 steps, saves every 500, and keeps every 5,000 plus the latest checkpoint.
It generates panels every 2,000 steps and at selected early steps. Validation runs at launch and
every 2,000 steps.

## Paper run

The released planner trained for 220,000 updates. [`train_paper.sh`](train_paper.sh) approximates
that run with the current code. Use the [data setup above](#data) and set `PAPER_DIR` to a fresh
job directory. Launch each row separately in order, keeping the same directory. After an
interruption repeat the current row. The first argument names the interval by its starting step.

| Command | Stop step | Global batch | Learning rate | Gradient clip |
| --- | ---: | ---: | ---: | ---: |
| `scripts/vpt_pretrain/train_paper.sh 0 "$PAPER_DIR"` | 30,000 | 8 | 1.5e-5 | 1.0 |
| `scripts/vpt_pretrain/train_paper.sh 30000 "$PAPER_DIR"` | 80,000 | 16 | 2e-5 | 3.0 |
| `scripts/vpt_pretrain/train_paper.sh 80000 "$PAPER_DIR"` | 215,000 | 32 | 2.7e-5 | 3.0 |
| `scripts/vpt_pretrain/train_paper.sh 215000 "$PAPER_DIR"` | 220,000 | 32 | 5e-6 | 3.0 |

The LR warms up linearly over the first 1,000 updates and stays constant within each interval
after that. The launcher uses posterior means, FP8 linears and BF16 trunk checkpoint storage.
It allows [changing GPU count](#resuming-a-run) at 30k and 80k to keep one clip per GPU.

The main differences from the original run concern the data pipeline, EMA and likelihood head.

- The paper run introduced rotated windows and EMA at 65k. This launcher uses both from step 0.
- The paper run changed the clip sampler and caption corpus at 120k and updated the caption
  policy several times through 190k. The launcher uses the released data pipeline throughout.
- At 195k the paper run kept the generator and replaced a temporary 16-basis head with a fresh
  64-basis head. The launcher skips the temporary head. It accumulates Adam moments for the
  64-basis head from the start, trains it after 195k and ramps its trunk gradient over 1,000
  updates. No historical intermediate checkpoint is required.

## Validation and panels

The validation panel (`validation.py`) scores fixed clips with `trainer.evaluate` (the training
loss without an update): `--val-clips-per-arm` clips (default 32) of each of five arms,
`vpt_control` (training videos, captioned under the run's regime: the run trains on every eligible
video, so no same-corpus hold-out exists) and the four BASALT tasks FindCave, MakeWaterfall,
CreateVillageAnimalPen and BuildVillageHouse (`--basalt-root`, default `$BASALT_ROOT`:
`<root>/<task>/*.mp4` with a recorder `.jsonl` beside each, the VPT recorder's format; their
captions are metadata-only). Each clip goes through the training read path. Every draw (the clip,
its start, its windows, its caption, the diffusion draws) is a function of the panel's own seed and
the item's arm and index alone, not of `--seed` or of the world size, so successive ticks are
paired. A tick runs at every launch and then every `--val-every` steps (`--val-every 0` keeps the
launch's tick only) and logs `val/<arm>/loss_video`, the mean over the arm's clips of the per-clip
loss. The clips per arm must be a multiple of the world size: every rank scores the same number of
clips, one per call. `--val-clips-per-arm 0` disables the panel.

The caption ratios (`caption/*`) and the loader's skip rates (`data/skip_frac_*`) are cumulative
since the launch, over the training clips of the launch; the first logging window of a run also
carries the corpus counts (`data/n_eligible`, ...).

Rank 0 logs the run to Weights & Biases as it trains (scalars and the panels' videos; the run's
name and id are the job directory's name, so a relaunch continues the same run; `wandb login`
once on the machine). `--wandb-mode disabled` turns it off for a debugging run, and
`--wandb-mode offline` keeps the run on disk.

Panels go to wandb as videos, rank 0's clip on top and a round-robin rank's below. Every panel
shows clips of the ranks' training streams, and the lower row moves to the next rank at every
emission: over a run the panels show what each rank is fed, and two ranks fed the same data would
show up as two equal rows. `video/x_pred` (targets | one-step prediction | noised input of the
step's first clip), `video/generated_plan` (the next clips of the rank's training stream, which no
update has seen and which the panel consumes; their windows generated with metadata-only captions,
ACTUAL | PLAN of the first clip) and `video/generated_plan_control` (the same clips, windows and
noise with a control instruction on every window; the instructions ride the caption).

## The cursor sprite

`assets/mouse_cursor_white_16x16.png` is a copy of `cursors/mouse_cursor_white_16x16.png` of the
OpenAI Video-Pre-Training release (github.com/openai/Video-Pre-Training, MIT License, Copyright (c)
2022 OpenAI), the sprite its data loader composites onto GUI frames because the recorder captured
the screen without the pointer. The file is a 256x256 canvas whose top-left 16x16 holds the sprite;
both the VPT loader and `rendering.py` crop that corner.
