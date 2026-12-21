# Training: from a list of videos to one static-shape step

This guide follows one call of `PlannerTrainer.step(samples)` and says who owns each stage and
why. The code is in `src/planner/trainer/` (`windows.py`, `config.py`, `geometry.py`,
`admission.py`, `text.py`, `packing.py`, `masks.py`, `loss.py`, `trainer.py`).

## 1. What the caller gives
```python
VideoSample(
    frames=...,     # uint8 [1 + stride * n, H, W, 3] pixels, or floating [n + 1, h, w, C] latents
    windows=(PredictionWindow(start_lf=12, num_lf=8, context_lf=40, caption=WindowCaption(...)), ...),
    caption=GlobalCaption(...),
)
```
A video is one causal stream in its own latent-frame clock: latent frame 0 is the first pixel
frame alone, every later one covers `stride` pixel frames. A window is a run of latent frames to
denoise, with how much clean history it may see and its own caption. Windows may overlap, leave
gaps, start at latent frame 0, have no context and arrive in any order; each is denoised
independently with its own diffusion time. How windows and captions are drawn is the script's
business. The trainer has no notion of a cover, an episode or a task.

A step is any list of such samples: different lengths, different resolutions, any number.

## 2. The budget
`BudgetConfig` is the only thing that fixes shapes: how many clean tokens, target tokens and text
tokens ONE sample of the global batch may hold (the paper's Minecraft setting: 9,600 clean, 19,200
target, 6,144 text). `TrainerConfig.global_batch` is the hyperparameter; a rank compiles
`global_batch / world_size` slots (`RankGeometry.resolve(config, dist)`), and a world size that
does not divide the batch raises. Tokens, not frames, are the unit, because one step may mix
resolutions.

## 3. One step
| stage | where | what happens |
|---|---|---|
| validate | `trainer/loss.py::prepare_step` | dtype, frame count, resolution, window fields; invalid inputs raise with the field's name |
| admit | `admission.py::admit` | on integers only, BEFORE anything is encoded: every video has a window, no window reaches past its video, no clean stream exceeds `max_video_lf`, and the step's clean streams and target frames fit their budgets. A step that does not fit is REFUSED with the sample and the amounts in the message; nothing is cut. Frames after a video's last window are never encoded. The result includes a `PackReceipt`: how full the budgets are |
| encode | the video tokenizer and the trainer's `TextConditioner` (`text.py`) on the reasoner | pixels -> latents (a posterior draw in training); captions -> per-layer keys and values of the frozen text model; over-budget text is demoted block by block with its own receipt |
| pack | `packing.py::pack` | one flat axis `[clean | noisy | tail]`, fresh int32 id tensors, positions, the three masks |
| draw | `trainer/loss.py::draw_diffusion` | one diffusion time per window; noise at the FULL target budget, so the noise stream advances the same amount every step |
| evaluate | `trainer/loss.py::evaluate_loss` | ONE generator forward: clean tokens are the context encoder, noisy tokens the denoiser. Velocity loss with equal weight per target latent frame, in fp64. The likelihood objective |
| update | `trainer/trainer.py::step` | cross-rank loss scale, backward, gradient norms, clip, optimizer, schedule, moving average |

Three properties of a step:
- **Nothing a step contains changes a shape.** The masks carry the content as id values
  (`guides/flex_attention.md`); one short video costs the same forward as a full budget.
- **Nothing is cut silently.** Videos and windows that do not fit their budgets are the caller's to
  correct: the step raises before anything is encoded, and a step without a video, or a video
  without a window, raises as well. Text is the exception, because its length is not known before
  it is tokenized and its budget is agreed for exactly that: over-budget text is demoted block by
  block. A `StepReceipt` says how full each budget was and what text was demoted, and the same
  numbers are reduced over ranks at each log point.
- **A sample does not depend on its neighbours.** Under one compiled shape, a sample's result is
  bit-identical whatever is packed beside it (`tests/planner/trainer/test_loss.py`).

## 4. The clean stream of a video
The clean stream is every latent frame before the last kept target frame. A clean frame is read
either as context of a window or as the clean copy of a target frame (the likelihood head reads
it); the last target frame needs neither. In the paper's layout (161 latent frames, targets
1..160) this is latent frames 0..159.

A clean token of latent frame `l` sees clean frames `[l + 1 - stream_window_lf, l]`. A noisy token
of a window sees the clean frames `[start_lf - context_lf, start_lf)` and its own window. It never
sees the clean copy of a frame it is asked to predict: the interval ends exclusively at its first
target frame.

## 5. Parallelism is part of the algorithm
- The mesh is two-dimensional, sharded within a node and replicated across nodes; parameters are
  bf16 on the wire and reduced in fp32. A rank holds 1 / (GPUs per node) of the fp32 weights,
  their gradients, the optimizer's moments and the moving average, so memory per GPU falls with
  the size of a node, not with the number of nodes.
- Each rank's loss is the mean over ITS target frames, and ranks hold different numbers of them.
  Before the backward each loss is scaled by `world_size * local_target_frames /
  global_target_frames` (one small reduce), so the reduced gradient is the mean over all target
  frames whatever the split.
- Every rank runs the same computation at every step: the same forwards, the same collectives,
  the same shapes. Every rank therefore passes at least one video with a window; a step without
  one is refused.
- Scalars are logged as sufficient statistics (sums and counts) and divided after the cross-rank
  reduce, so a pooled ratio is exact.

## 6. Build order, precision, checkpointing
`PlannerTrainer` builds in a fixed order: [FP8 linears] -> compile (fullgraph, static shapes) ->
shard -> optimizer -> moving average. FP8 conversion replaces modules, so it precedes compilation;
the optimizer must hold the sharded parameters. The trunk computes in bf16 from fp32 master
weights; the input and output projections, the timestep embedder, norm reductions and the
likelihood head are fp32 islands; the loss and the diffusion arithmetic are fp64. The codec follows
the same rule: bf16 convolution towers between fp32 input and output convolutions, posterior draws
in fp64. Activation
checkpointing is inside each block's forward, around the compiled graph;
`TrainerConfig.activation_checkpointing` decides at construction whether a block is recomputed in
the backward (a third of the memory) or its activations are stored (about 15 % faster per update;
the paper's later runs). None of this is a wrapper a caller could put around a step, and an
autocast context around a forward raises.

What stays with the process entrypoint, because it is process state: every compiled graph static
(`torch._dynamo.config.automatic_dynamic_shapes = False`), a `recompile_limit` above the number of
mask rules and shapes the process visits, and `torch.set_float32_matmul_precision("high")`, which
the trainer requires (the fp32 islands include a token-wide projection). FP8 linears
(`TrainerConfig.fp8`) are refused on a device without FP8 matrix products.

`TrainerConfig.profile_segments` times the sections of an update on the device (VAE encode, text
encode, packing, generator forward, loss terms, backward, optimizer) with one wait per update and
reports them as `time/<section>_s`; it is off by default.

## 7. State and resume
The trainer owns the step counter, four named random streams (posterior, text demotion, diffusion
time, noise; each a function of seed, stream and rank), the optimizer and its schedule, the moving
average and the checkpoints. `save()` writes a sharded checkpoint and restores the random state
afterwards, so saving does not move the run. A relaunch on the same job directory resumes exactly:
on a toy net under two ranks, a run saved at step 5 and resumed equals the uninterrupted run at
step 10 bit for bit. A relaunch is held to being the same run. The trainer compares this launch's `TrainerConfig`
and the `application` receipt the script handed it (whatever the script says defines the run above
the trainer: its recipe's name, its data snapshot, its held-out split) with those of the launch it
resumes, value by value, and refuses a difference with its name before any state is read. A
difference the caller names in `resume_changes` (`"trainer.optimizer.lr"`,
`"application.preset"`; a name covers what is below it) is taken instead: the launch's learning
rate and weight decay then replace the checkpoint's. The manifest keeps one entry per launch: the
configuration, the receipt, where the launch came from (`provenance`: the command line, the source
revision, the scheduler job), and the changes it declared with the step they took effect at.

## 8. The likelihood head
The head has its own AdamW optimizer. It tracks moments on every update, including the steps when
`LikelihoodSchedule` holds the head's learning rate and its gradient into the trunk at zero.
After `start_step` updates, the head immediately uses the current scheduled learning rate.
Only the gradient into the trunk ramps up over `warmup_steps`.

The trainer's default `start_step=None` keeps the head frozen. [VPT pretraining](../scripts/vpt_pretrain/README.md)
sets `start_step=100000` and ramps the trunk gradient over 1,000 updates. Changing the start
step on a relaunch requires `--resume-change trainer.likelihood` (section 7). The checkpoint
layout stays the same.

## 9. What the script still owns
Which clips, the window sampler, the caption regime, the cadence of logging, panels and
checkpoints, the logging backend and every hyperparameter value. `scripts/` holds the
paper's four pipelines; each is self-contained so that it can be copied and changed.
