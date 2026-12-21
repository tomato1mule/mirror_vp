# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import argparse
import contextlib
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path

import av
import torch
import torch.distributed as dist

from mirror_vp.adapters.cosmos3.generator import released_generator_shapes
from mirror_vp.adapters.cosmos3.reasoner import load_reasoner, released_reasoner_shapes
from mirror_vp.adapters.cosmos3.tokenizer import Cosmos3Tokenizer
from mirror_vp.adapters.cosmos3.weights import read_released_weights
from mirror_vp.adapters.wan.tokenizer import BOUNDARY_PIXEL_FRAMES, WanVideoTokenizer
from mirror_vp.adapters.wan.vae import Wan22VAE
from mirror_vp.planner.captions import GlobalCaption
from mirror_vp.planner.likelihood import LikelihoodSchedule
from mirror_vp.planner.net import build_planner_net, load_planner_net
from mirror_vp.planner.trainer import visualization as viz
from mirror_vp.planner.trainer.config import BudgetConfig, TrainerConfig
from mirror_vp.planner.trainer.distributed import DistContext
from mirror_vp.planner.trainer.geometry import RankGeometry
from mirror_vp.planner.trainer.optim import OptimizerConfig
from mirror_vp.planner.trainer.trainer import PlannerTrainer
from mirror_vp.planner.trainer.windows import VideoSample
from scripts.vpt_pretrain import captions, data, validation
from scripts.vpt_pretrain.build_video_index import ANNOTATION_SNAPSHOT, VIDEO_INDEX
from scripts.vpt_pretrain.windows import sample_windows

MODEL_HW = (192, 320)  # the planner's frame size: 12 x 20 latent cells, 6 x 10 patches, 60 tokens per LF
CLIP_LF = 160  # 641 pixel frames, 32.05 s
TEXT_TOKENS_PER_SLOT = 6144
WANDB_PROJECT = "vpt_pretrain"

# One constant per random stream of the script.
STREAM_WINDOWS, STREAM_CAPTIONS, STREAM_PANEL = 1, 2, 3

# libx264 quality per panel (lower is better and bigger). The generated plans are the panels whose
# picture is judged, so they get the bits; x_pred is a debug readout whose x_t column is noise.
GENERATED_PLAN_CRF, X_PRED_CRF = 16, 23
# The sections of an update the periodic log line prints with `--profile-segments`.
PROFILED_SEGMENTS = ("vae_encode", "text_encode", "generator_forward", "backward", "optimizer")


def recipe(args: argparse.Namespace) -> TrainerConfig:
    start, end = args.cosine_decay or (None, None)
    return TrainerConfig(
        budget=BudgetConfig.from_lf_budgets(
            max_clean_lf=CLIP_LF, max_target_lf=2 * CLIP_LF, tokens_per_lf=60, max_text_tokens=TEXT_TOKENS_PER_SLOT
        ),
        global_batch=args.global_batch,
        fps=data.FPS,
        stream_window_lf=60,  # 12 s of clean stream per latent frame
        position_units_per_second=6.0,
        train_shift=2.0,
        logit_normal_prob=0.9,
        sample_posterior=args.sample_posterior,
        likelihood=LikelihoodSchedule(start_step=args.likelihood_start_step, warmup_steps=args.likelihood_warmup_steps),
        likelihood_loss_weight=1.0,
        optimizer=OptimizerConfig(
            lr=args.lr,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=0.01,
            warmup_steps=args.warmup_steps,
            schedule="constant" if start is None else "cosine",
            cosine_start_step=start,
            total_steps=end,
            grad_clip=args.grad_clip,
        ),
        ema_decay=0.9999,
        fp8=not args.no_fp8,
        activation_checkpointing=args.activation_checkpointing,
        profile_segments=args.profile_segments,
        seed=args.seed,
    )


# ===============================================================================================
# Random streams.
# ===============================================================================================
def stream_seed(*parts) -> int:
    digest = hashlib.sha256(("vpt_pretrain.train/" + "/".join(str(part) for part in parts)).encode()).digest()
    return int.from_bytes(digest[:8], "little") & (2**63 - 1)


def host_generator(*parts) -> torch.Generator:
    return torch.Generator(device=torch.device("cpu")).manual_seed(stream_seed(*parts))


# ===============================================================================================
# One sample.
# ===============================================================================================
def training_sample(clip: data.Clip, rng_windows, rng_captions, *, temporal_stride: int):
    """-> (VideoSample, caption statistics) for one clip: the double cover, then the regime."""
    n_lf = (clip.frames.shape[0] - 1) // temporal_stride
    drawn = sample_windows(n_lf=n_lf, rng=rng_windows)
    caption, windows, stats = captions.draw_caption(clip.info, drawn, rng=rng_captions, temporal_stride=temporal_stride)
    return VideoSample(frames=clip.frames, windows=windows, caption=caption), stats


# ===============================================================================================
# Panels.
# ===============================================================================================
def encode_mp4(video, path: Path, *, fps: int, crf: int) -> Path:
    """uint8 `[T, H, W, 3]` -> an h264 mp4 at `crf` (yuv420p, which browsers play)."""
    frames = video.cpu().numpy()
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width, stream.height = frames.shape[2], frames.shape[1]
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": str(crf), "preset": "veryfast", "threads": "4"}
        for frame in frames:
            container.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
        container.mux(stream.encode())
    return path


def emit_video(wb, video, *, key: str, caption: str, step: int, crf: int) -> None:
    """Rank 0 only (`wb` is None elsewhere)."""
    if wb is None or video is None:
        return
    path = encode_mp4(
        video,
        Path(tempfile.gettempdir()) / f"vpt_pretrain_{os.getpid()}_{key.replace('/', '_')}.mp4",
        fps=int(data.FPS),
        crf=crf,
    )
    # wandb binds media to the writer's CURRENT row when it ingests them, whatever `step=` says:
    # open row `step` first, or the first media of a step land on a row without a global_step.
    wb.log({"global_step": step}, step=step, commit=False)
    wb.log({key: wb.Video(str(path), format="mp4", caption=caption)}, step=step, commit=False)


def control_caption(cover, *, src: int) -> str:
    """The instructions of the control panel, in the order the panel plays its windows; they ride
    the wandb caption because at 320x192 any legible glyph would cover what it annotates."""
    lines = [f"controls | top rank 0 | bottom rank {src}"]
    for index, window in enumerate(cover):
        start_s, end_s = window.caption.start_s, window.caption.end_s
        when = "" if start_s is None else f" ({captions.format_time(start_s)}-{captions.format_time(end_s)})"
        lines.append(f"w{index}{when}: {window.caption.caption or '(empty pool)'}")
    return "\n".join(lines)


def x_pred_panel(trainer, receipt, samples, *, src: int, viz_height: int):
    """Rank 0 and `src` decode their step's first clip; rank 0 gets both rows. COLLECTIVE."""
    rank, tokenizer = trainer.dist.rank, trainer.tokenizer
    video = None
    if rank in (0, src):
        video = viz.x_pred_panel(
            receipt.visualization[0],  # one per sample, in order: a step holds at least one
            samples[0].frames.to(trainer.dist.device),
            decode=tokenizer.decode,
            decode_window=tokenizer.decode_window,
            temporal_stride=tokenizer.temporal_stride,
            boundary_frames=BOUNDARY_PIXEL_FRAMES,
            viz_h=viz_height,
        )
    return viz.gather_two_rows(video, src_rank=src, rank=rank)


def plan_panels(
    trainer, clips: list[data.Clip], *, step: int, seed: int, job_name: str, src: int, gen_steps: int, viz_height: int
):
    """The two generated panels of `clips`, one step's clips of this rank, at the training shape.
    COLLECTIVE: every rank generates its own clips twice. The panels show the first clip.
    -> (plan, control plan, control caption) on rank 0, Nones elsewhere."""
    rank, device, tokenizer = trainer.dist.rank, trainer.dist.device, trainer.tokenizer
    stride = tokenizer.temporal_stride
    plain, controlled = [], []  # per clip: the windows without text, the same windows with a control each
    for index, clip in enumerate(clips):
        n_lf = (clip.frames.shape[0] - 1) // stride
        drawn = sample_windows(
            n_lf=n_lf, rng=host_generator(seed, job_name, rank, step, STREAM_PANEL, "windows", index)
        )
        _caption, control_windows, _stats = captions.draw_caption(
            clip.info,
            drawn,
            rng=host_generator(seed, job_name, rank, step, STREAM_PANEL, "captions", index),
            temporal_stride=stride,
            p_drop_history=1.0,  # the global block stays empty: the panel isolates the window control
            p_drop_task=1.0,
            p_drop_resume=1.0,
            p_drop_time=0.0,
            select_local_unconditional_cover=False,
            p_clip_semantic_unconditional=0.0,
            p_semantic_slot_empty=0.0,
            semantic_source_priors={"fact": 0.0, "control": 1.0, "task": 0.0},
        )
        plain.append(tuple(drawn.windows))
        controlled.append(tuple(control_windows))
    if rank == src:  # the window lengths of the shown clip: the redraw is visible in the log
        print(
            f"[viz] generated_plan split @ step {step} (rank {src}): K_preds={[w.num_lf for w in plain[0]]}",
            flush=True,
        )
    out = []
    # The same noise for both: the two panels differ in the window text and in nothing else.
    noise_seed = stream_seed(seed, job_name, rank, step, STREAM_PANEL, "noise")
    encoded_latents: list[torch.Tensor] | None = None
    for windows_by_clip in (plain, controlled):
        # Pass 1 encodes the clips' pixels; pass 2 reuses the exact encoded latents directly.
        frames_by_clip = [clip.frames for clip in clips] if encoded_latents is None else encoded_latents
        generated = trainer.generate(
            [
                VideoSample(frames=frames, windows=windows, caption=GlobalCaption())
                for frames, windows in zip(frames_by_clip, windows_by_clip, strict=True)
            ],
            generator=torch.Generator(device=device).manual_seed(noise_seed),
            num_steps=gen_steps,
        )
        if encoded_latents is None:
            encoded_latents = [item.latents for item in generated]
        video, cover = None, ()
        if rank in (0, src):
            shown = generated[0]  # one per clip, in order
            frames = clips[0].frames
            n_lf = (frames.shape[0] - 1) // stride
            cover, _latents = viz.one_dense_cover(shown.windows, shown.generated, start_lf=1, end_lf=n_lf + 1)
            video = viz.generated_plan_panel(
                shown,
                frames.to(device),
                decode=tokenizer.decode,
                decode_stream=tokenizer.decode_stream,
                temporal_stride=stride,
                start_lf=1,
                end_lf=n_lf + 1,
                viz_h=viz_height,
            )
        out.append((viz.gather_two_rows(video, src_rank=src, rank=rank), cover))
    (plan, _), (control, control_cover) = out
    return plan, control, control_caption(control_cover, src=src)


# ===============================================================================================
# Logging.
# ===============================================================================================
def launch_provenance(args: argparse.Namespace) -> dict:
    """Where this launch came from, for the job directory's manifest: recorded, never compared."""
    repository = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(
            ["git", "-C", str(repository), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except OSError, subprocess.CalledProcessError:
        commit = None  # not a git checkout
    scheduler = ("SLURM_JOB_ID", "SLURM_RESTART_COUNT", "SLURM_JOB_NODELIST")
    return {
        "argv": sys.argv,
        "arguments": {name: str(value) for name, value in vars(args).items()},
        "source_commit": commit,
        "scheduler": {name: os.environ[name] for name in scheduler if name in os.environ},
    }


@contextlib.contextmanager
def maybe_wandb(*, rank: int, mode: str, project: str, job_dir: Path, config: dict):
    """ONE writer, on rank 0. Every number it receives has already been reduced over ranks. The run
    id is the job directory's name, so a relaunch on the same directory continues the same run."""
    if rank != 0 or mode == "disabled":
        yield None
        return
    import wandb

    wandb.init(
        project=project,
        dir=str(job_dir),
        name=job_dir.name,
        id=job_dir.name,
        resume="allow",
        mode=mode,
        config=config,
    )
    wandb.config.update(config, allow_val_change=True)  # on a resumed run this launch's values replace the earlier ones
    wandb.define_metric("global_step")
    wandb.define_metric("*", step_metric="global_step")
    try:
        yield wandb
    finally:
        wandb.finish()


class WallTime:
    """Host seconds per auxiliary phase since this launch's loop began (no device sync).

    An EXTRA event is auxiliary work the regular cadences would not have done: a panel on one of the
    extra early steps, a checkpoint off the checkpoint cadence. The share a run is held to, auxiliary
    work as a few percent of wall time, is stated without them (`time/regular_auxiliary_pct`), and
    their own share beside it (`time/extra_events_pct`)."""

    phases = ("validation", "checkpoint", "visualization", "logging")

    def __init__(self):
        self.started = time.monotonic()
        self.seconds = dict.fromkeys(self.phases, 0.0)
        self.extra_seconds = 0.0

    @contextlib.contextmanager
    def section(self, name: str, *, extra: bool = False):
        started = time.monotonic()
        try:
            yield
        finally:
            seconds = time.monotonic() - started
            self.seconds[name] += seconds
            if extra:
                self.extra_seconds += seconds

    def maxima(self) -> dict[str, float]:
        """Cumulative totals, reduced with MAX over ranks: the slowest rank sets the pace. Each
        total is reduced on its own, so the reduced phases need not sum to the reduced auxiliary."""
        total, auxiliary = time.monotonic() - self.started, sum(self.seconds.values())
        return {f"_wall/{name}_s": s for name, s in self.seconds.items()} | {
            "_wall/total_s": total,
            "_wall/auxiliary_s": auxiliary,
            "_wall/extra_s": self.extra_seconds,
            "_wall/regular_auxiliary_s": auxiliary - self.extra_seconds,
            "_wall/regular_total_s": total - self.extra_seconds,
        }


class Interval:
    """What the script itself measures between two log points, as plain host floats per rank."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.started = time.monotonic()  # the window's wall clock: everything between two log points
        self.steps, self.step_s, self.data_s, self.val_panel_s = 0, 0.0, 0.0, 0.0
        # The gradient's SECOND moment, not the square of its mean: E|g_B|^2 = |G|^2 + tr(Sigma) / B,
        # so two batch sizes measured at the same weights separate the true gradient from the noise.
        self.grad_norm_sq = 0.0

    def instantaneous(self, *, profile_segments: bool) -> dict[str, float]:
        """Per-update means over the window, averaged over ranks."""
        steps = max(self.steps, 1)
        return {
            # One update: the loader's wait, the window and caption draws, `trainer.step`.
            "time/iter_s": self.step_s / steps,
            # Wall time per update over the window: validation, panels, checkpoints and logging included.
            "time/wall_per_update_s": (time.monotonic() - self.started) / steps,
            "time/data_s": self.data_s / steps,
            "grad/generator_norm_sq": self.grad_norm_sq / steps,
            # The validation ticks of the window per update, beside the trainer's sections. Timed on
            # the host: the trainer has settled its device work by the end of the step, and the
            # panel ends in a reduce whose result the host reads.
            **({"time/val_panel_s": self.val_panel_s / steps} if profile_segments else {}),
        }


class LaunchFractions:
    """The caption statistics and the loader's skips of every TRAINING clip since this launch
    began (the panels' and the validation's clips are not counted). Never reset: the logged
    fractions are cumulative. Each rank reports the ratios of its own counts; the log point
    averages them over ranks."""

    def __init__(self):
        self.clips = 0
        self.skips = dict.fromkeys(data.SKIP_REASONS, 0)
        self.caption = dict.fromkeys(captions.CAPTION_STAT_KEYS, 0.0)

    def add(self, clip: data.Clip, caption_stats: dict[str, float]) -> None:
        self.clips += 1
        # Crops the loader threw away before this clip, by reason: "skipped per delivered clip".
        for reason, count in clip.info["skips"].items():
            self.skips[reason] += count
        for key, value in caption_stats.items():
            self.caption[key] += value

    def fractions(self) -> dict[str, float]:
        per_clip = max(self.clips, 1)
        return {
            "data/skip_frac_total": sum(self.skips.values()) / per_clip,
            **{f"data/skip_frac_{reason}": count / per_clip for reason, count in self.skips.items()},
            **captions.caption_ratios(self.caption),
        }


class Heartbeat:
    """The step rate, printed at most every `interval_s` from the log points of a `verbose` rank,
    and a moving average of the seconds per update for wandb (`time/ema_step_s`). Every rank keeps
    its own average; the log point averages it over ranks. The first tick only starts the clock."""

    def __init__(self, *, verbose: bool, interval_s: float = 30.0, ema_alpha: float = 0.05):
        self.verbose, self.interval_s, self.ema_alpha = verbose, interval_s, ema_alpha
        self._last_time, self._last_step, self._ema, self._last_print = time.monotonic(), None, None, 0.0

    def tick(self, step: int) -> dict[str, float]:
        now = time.monotonic()
        if self._last_step is None:
            self._last_time, self._last_step = now, step
            return {}
        if step > self._last_step:
            per_step = (now - self._last_time) / (step - self._last_step)
            self._ema = per_step if self._ema is None else (1 - self.ema_alpha) * self._ema + self.ema_alpha * per_step
            self._last_time, self._last_step = now, step
        if self.verbose and self._ema is not None and now - self._last_print > self.interval_s:
            self._last_print = now
            print(f"[heartbeat] step={step}  ema_step={self._ema:.3f}s  rate={1.0 / self._ema:.2f} it/s", flush=True)
        return {"time/ema_step_s": float(self._ema or 0.0)}


def index_scalars(index_stats: dict[str, int], snapshot: dict) -> dict[str, float]:
    """The eligible list's counts and the snapshot's task-cover counts, as `data/*` scalars."""
    task_covers = snapshot["task_covers"]
    return {
        "data/n_annotations": float(snapshot["n_annotations"]),
        **{f"data/{key}": float(value) for key, value in index_stats.items()},
        **{f"data/task_covers_{key}": float(value) for key, value in task_covers.items() if key != "cover_count"},
        **{f"data/task_covers_cover_count_{n}": float(count) for n, count in task_covers["cover_count"].items()},
    }


def resolve_logged(scalars: dict[str, float]) -> dict[str, float]:
    """The auxiliary phases as fractions of wall time; the raw totals are dropped."""
    wall = {key.removeprefix("_wall/"): scalars.pop(key) for key in list(scalars) if key.startswith("_wall/")}
    total, regular_total = max(wall.pop("total_s"), 1e-9), max(wall.pop("regular_total_s"), 1e-9)
    scalars["time/extra_events_pct"] = 100.0 * wall.pop("extra_s") / total
    scalars["time/regular_auxiliary_pct"] = 100.0 * wall.pop("regular_auxiliary_s") / regular_total
    # The four phases and their sum (`time/auxiliary_pct`), extra events included.
    scalars |= {f"time/{name.removesuffix('_s')}_pct": 100.0 * seconds / total for name, seconds in wall.items()}
    return scalars


# ===============================================================================================
# Main.
# ===============================================================================================
def build_net(args, device: torch.device):
    """-> (net on `device`, its depth)."""
    if args.init_weights is not None:
        net = load_planner_net(args.init_weights, dtype=None)
        n_layers = net.generator.config.stack.n_layers  # the depth the file states
    else:
        n_layers = args.smoke_layers
        weights = read_released_weights(args.nano_dir, released_generator_shapes(n_layers=n_layers))
        net = build_planner_net(weights, n_layers=n_layers)
    return net.to(device), n_layers


def main() -> None:
    args = parse_args()
    config = recipe(args)
    torch._dynamo.config.automatic_dynamic_shapes = False  # every compiled graph is static
    torch._dynamo.config.recompile_limit = 32
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))  # the one device this rank owns
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    torch.set_float32_matmul_precision("high")  # TF32 for the fp32 islands (patch embed, time embed, head)
    ctx = DistContext.from_torchrun_environment(device)
    is_main = ctx.is_main
    job_dir = args.job_dir.resolve()
    job_name = args.data_stream or job_dir.name

    try:
        # ---- the corpus: checked against what the index and the snapshot hold ----
        index = data.load_video_index(args.index_dir / VIDEO_INDEX, data_root=args.data_root)
        snapshot = data.load_annotation_snapshot(args.index_dir / ANNOTATION_SNAPSHOT, caption_root=args.caption_root)
        tokenizer = WanVideoTokenizer(Wan22VAE(args.vae, device=device, fast_convs=args.vae_fast_convs))
        stride = tokenizer.temporal_stride
        clip_frames = 1 + stride * CLIP_LF
        train_items, index_stats = data.eligible_videos(index, snapshot, min_frames=clip_frames)
        corpus = data.Corpus(
            data_root=str(args.data_root),
            caption_root=str(args.caption_root),
            pipeline_version=snapshot["pipeline_version"],
            snapshot_sha256=snapshot["snapshot_sha256"],
            model_hw=MODEL_HW,
        )
        # ---- the validation panel: this rank's clips, read once, before the model is built ----
        val_panel = None
        if args.val_clips_per_arm > 0:
            val_panel = validation.build_panel(
                clips_per_arm=args.val_clips_per_arm,
                rank=ctx.rank,
                world_size=ctx.world_size,
                corpus=corpus,
                training_items=train_items,
                basalt_root=args.basalt_root,
                clip_lf=CLIP_LF,
                temporal_stride=stride,
                device=device,
            )

        # ---- the trainer ----
        geometry = RankGeometry.resolve(config, ctx)
        net, n_layers = build_net(args, device)
        reasoner_weights = read_released_weights(args.nano_dir, released_reasoner_shapes(n_layers=n_layers))
        reasoner = load_reasoner(reasoner_weights, n_layers=n_layers).to(device)
        del reasoner_weights
        corpus_receipt = {
            "index": index_stats,
            "training_videos": len(train_items),
            "snapshot_sha256": snapshot["snapshot_sha256"],
            "pipeline_version": snapshot["pipeline_version"],
            "task_covers": snapshot["task_covers"],
        }
        # What defines this run above the trainer. A relaunch on the job directory presents it again.
        application = {
            "num_workers": args.num_workers,
            "corpus": corpus_receipt,
            **({"data_stream": args.data_stream} if args.data_stream is not None else {}),
        }
        trainer = PlannerTrainer(
            config,
            net=net,
            video_tokenizer=tokenizer,
            reasoner=reasoner,
            text_tokenizer=Cosmos3Tokenizer(args.nano_dir / "text_tokenizer"),
            dist=ctx,
            geometry=geometry,
            job_dir=job_dir,
            keep_every=args.keep_checkpoint_every,
            full_precision_checkpoints=args.full_precision_checkpoints,
            allow_world_size_change=args.allow_world_size_change,
            application=application,
            provenance=launch_provenance(args) if is_main else None,
            resume_changes=args.resume_change,
        )
        # A scheduler's requeue continues a run. One that finds no checkpoint would start the run over
        # under the same name with nobody watching: refuse, and leave the fresh start to a person.
        if trainer.resumed_from is None and int(os.environ.get("SLURM_RESTART_COUNT") or "0") > 0:
            raise RuntimeError(
                f"this job was requeued by its scheduler and {job_dir} holds no complete checkpoint to continue "
                "from; launch it by hand to start the run again"
            )
        loader = data.build_loader(
            corpus,
            train_items,
            clip_lf=CLIP_LF,
            frames_per_step=geometry.slots * config.budget.max_video_lf,
            temporal_stride=stride,
            num_workers=args.num_workers,
            seed=args.seed,
            job_name=job_name,
            rank=ctx.rank,
            start_step=trainer.step_index,
            resume_state=trainer.loader_state,
        )
        if is_main:
            print(f"[launch] {json.dumps({k: str(v) for k, v in vars(args).items()})}", flush=True)
            print(f"[corpus] {json.dumps(corpus_receipt)}", flush=True)
            print(
                f"[trainer] resumed_from={trainer.resumed_from} layers={n_layers or 'full'} layout={geometry.layout.receipt()}",
                flush=True,
            )
            # What a benchmark log measured.
            print(
                f"[runtime] world_size={ctx.world_size} slots_per_rank={geometry.slots} fp8={config.fp8} "
                f"activation_checkpointing={config.activation_checkpointing} vae_fast_convs={args.vae_fast_convs} "
                f"profile_segments={config.profile_segments} attention={json.dumps(trainer.geometry.policy.receipt(), default=str)}",
                flush=True,
            )
            step0 = trainer.step_index
            if trainer.resumed_from is not None:
                print(f"[resume] {trainer.store.latest()} -> step {step0}", flush=True)
                print(
                    "[resume] rank-local RNG and loader continuation state restored"
                    if trainer.loader_state is not None
                    else f"[resume] no rank-local loader state restored. Starting a new data stream at step {step0}",
                    flush=True,
                )
            elif args.init_weights is not None:
                print(f"[init_weights] weights <- {args.init_weights} (optimizer/step fresh)", flush=True)
            schedule = config.likelihood
            print(
                f"[likelihood] weight={config.likelihood_loss_weight:g} start_step={schedule.start_step} "
                f"warmup_steps={schedule.warmup_steps} scale@{step0}={schedule.scale(step0):g} "
                f"warmup_complete={schedule.scale(step0) >= 1.0}",
                flush=True,
            )
            if trainer.resumed_from is None:
                print(f"[ema] initialized from live weights at step {step0} (decay {config.ema_decay})", flush=True)
            stream = loader.state
            print(
                f"[data] stream seed = {stream['seed']} (job {stream['job_name']}, begun at step "
                f"{stream['start_step']})  fixed clips {CLIP_LF} LF / {clip_frames} frames",
                flush=True,
            )
            if val_panel is not None:
                cadence = f"every {args.val_every} steps" if args.val_every > 0 else "baseline tick only"
                print(f"[val] panel: {args.val_clips_per_arm}/arm x {len(validation.ARMS)} arms, {cadence}", flush=True)

        extra_xpred, extra_gen = frozenset(args.extra_xpred_steps), frozenset(args.extra_gen_steps)
        extra_checkpoint = frozenset(args.extra_checkpoint_steps)
        clipped = deque(maxlen=100)  # whether each of the last 100 updates was clipped
        interval, fractions = Interval(), LaunchFractions()
        heartbeat = Heartbeat(verbose=is_main)
        data_scalars = index_scalars(index_stats, snapshot)
        wandb_config = {
            "args": {k: str(v) for k, v in vars(args).items()},
            "trainer": asdict(config),
            "corpus": corpus_receipt,
            "world_size": ctx.world_size,
            "slots_per_rank": geometry.slots,
            "attention_runtime": trainer.geometry.policy.receipt(),
        }
        with maybe_wandb(
            rank=ctx.rank, mode=args.wandb_mode, project=args.wandb_project, job_dir=job_dir, config=wandb_config
        ) as wb:
            if val_panel is not None:  # the launch's baseline: the curve starts where training picks up
                scalars = validation.run_panel(trainer, val_panel, device=device)
                if is_main:
                    print(f"[val] {validation.summary(scalars)}", flush=True)
                if wb is not None:
                    wb.log({"global_step": trainer.step_index, **scalars}, step=trainer.step_index, commit=True)

            wall = WallTime()  # the loop's wall clock: the launch's validation tick is not part of it
            interval.reset()  # the first window starts with the first update, not with the launch
            logged_corpus = False
            while trainer.step_index < args.max_steps:
                step = trainer.step_index + 1
                started = time.monotonic()
                clips = loader.next_step()  # the clips that fill this rank's latent-frame budget
                samples = []
                for index, clip in enumerate(clips):
                    sample, stats = training_sample(
                        clip,
                        host_generator(args.seed, job_name, ctx.rank, step, STREAM_WINDOWS, index),
                        host_generator(args.seed, job_name, ctx.rank, step, STREAM_CAPTIONS, index),
                        temporal_stride=stride,
                    )
                    samples.append(sample)
                    fractions.add(clip, stats)
                interval.data_s += time.monotonic() - started

                # A panel runs on its cadence (0: never) and on its extra steps.
                xpred_cadence = args.xpred_every > 0 and step % args.xpred_every == 0
                gen_cadence = args.gen_every > 0 and step % args.gen_every == 0
                xpred_step, gen_step = xpred_cadence or step in extra_xpred, gen_cadence or step in extra_gen
                receipt = trainer.step(samples)
                clipped.append(receipt.gradient.generator_clip_coefficient < 1.0)
                interval.steps += 1
                interval.step_s += time.monotonic() - started
                interval.grad_norm_sq = interval.grad_norm_sq + receipt.gradient.generator_grad_norm.double().square()
                dirty = False

                if val_panel is not None and args.val_every > 0 and step % args.val_every == 0:
                    with wall.section("validation"):
                        val_started = time.monotonic()
                        scalars = validation.run_panel(trainer, val_panel, device=device)
                        interval.val_panel_s += time.monotonic() - val_started
                    if is_main:
                        print(f"[val @ {step}] {validation.summary(scalars)}", flush=True)
                    if wb is not None:
                        wb.log({"global_step": step, **scalars}, step=step, commit=False)
                        dirty = True

                if xpred_step:
                    with wall.section("visualization", extra=not xpred_cadence):
                        src = viz.viz_source_rank(step, args.xpred_every, extra_xpred, ctx.world_size)
                        panel = x_pred_panel(trainer, receipt, samples, src=src, viz_height=args.viz_height)
                        emit_video(
                            wb,
                            panel,
                            key="video/x_pred",
                            caption=f"top rank 0 | bottom rank {src}",
                            step=step,
                            crf=X_PRED_CRF,
                        )
                        dirty = True
                if gen_step:
                    with wall.section("visualization", extra=not gen_cadence):
                        src = viz.viz_source_rank(step, args.gen_every, extra_gen, ctx.world_size)
                        # The next clips of this rank's TRAINING stream: clips that are not the batch
                        # of this update (the stream draws with replacement, so an earlier step may
                        # have held one). What the panels show, rank after rank, is what the ranks
                        # are fed. They do not enter the launch's fractions.
                        panel_clips = loader.next_step()
                        plan, control, control_text = plan_panels(
                            trainer,
                            panel_clips,
                            step=step,
                            seed=args.seed,
                            job_name=job_name,
                            src=src,
                            gen_steps=args.gen_steps,
                            viz_height=args.viz_height,
                        )
                        emit_video(
                            wb,
                            plan,
                            key="video/generated_plan",
                            caption=f"uncond | top rank 0 | bottom rank {src}",
                            step=step,
                            crf=GENERATED_PLAN_CRF,
                        )
                        emit_video(
                            wb,
                            control,
                            key="video/generated_plan_control",
                            caption=control_text,
                            step=step,
                            crf=GENERATED_PLAN_CRF,
                        )
                        dirty = True
                if xpred_step or gen_step:
                    # The panels' pixels died with the calls above. Return the pages their decodes
                    # left cached, so the next update starts from the training allocator state.
                    with wall.section("visualization", extra=not (xpred_cadence or gen_cadence)):
                        torch.cuda.empty_cache()
                    if is_main:
                        print(
                            f"[panels @ {step}] {wall.seconds['visualization']:.0f} s of panels this launch", flush=True
                        )

                ckpt_cadence = args.checkpoint_every > 0 and step % args.checkpoint_every == 0
                if ckpt_cadence or step in extra_checkpoint or step == args.max_steps:
                    with wall.section("checkpoint", extra=not ckpt_cadence):
                        trainer.loader_state = loader.state_dict()
                        path = trainer.save()
                    if is_main:
                        print(f"[checkpoint] {path}", flush=True)

                log_cadence = args.log_every > 0 and step % args.log_every == 0
                if log_cadence or step == args.max_steps:
                    with wall.section("logging"):
                        scalars = trainer.flush_scalars(
                            {
                                **interval.instantaneous(profile_segments=config.profile_segments),
                                **heartbeat.tick(step),
                                **fractions.fractions(),
                                # The corpus counts, in the first window of a run.
                                **(data_scalars if not logged_corpus and trainer.resumed_from is None else {}),
                                "grad/generator_clip_fraction_100": torch.stack(tuple(clipped))
                                .to(torch.float64)
                                .mean(),
                            },
                            {
                                **wall.maxima(),
                                "memory/max_allocated_gb": torch.cuda.max_memory_allocated(device) / 2**30,
                                "memory/max_reserved_gb": torch.cuda.max_memory_reserved(device) / 2**30,
                            },
                        )
                        logged_corpus = True
                        scalars = resolve_logged(scalars)
                        interval.reset()
                        if wb is not None:
                            wb.log({"global_step": step, **scalars}, step=step, commit=False)
                            dirty = True
                    if is_main:
                        print(
                            f"[step {step}] loss={scalars['loss_total']:.4f} video={scalars['loss_video']:.4f} "
                            f"grad={scalars['grad/generator_norm']:.3f} nll@0.5={scalars['nll_per_dim@0.5']:.4f} "
                            f"iter={scalars['time/iter_s']:.2f}s wall={scalars['time/wall_per_update_s']:.2f}s "
                            f"peak={scalars['memory/max_allocated_gb']:.1f}GiB"
                            + (
                                " | "
                                + " ".join(f"{name}={scalars[f'time/{name}_s']:.2f}s" for name in PROFILED_SEGMENTS)
                                if config.profile_segments
                                else ""
                            ),
                            flush=True,
                        )
                if dirty and wb is not None:
                    wb.log({"global_step": step}, step=step, commit=True)

            export = trainer.export(job_dir / f"{args.final_export}.pt", ema=args.final_export == "ema")
            if is_main:
                print(f"[done] step {trainer.step_index}; {args.final_export} weights -> {export}", flush=True)
    finally:
        dist.destroy_process_group()


def parse_args() -> argparse.Namespace:
    def env_path(name: str) -> Path | None:
        return Path(os.environ[name]) if os.environ.get(name) else None

    wan22_dir = env_path("MIRROR_VP_WAN22_DIR")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    paths = p.add_argument_group("paths")
    paths.add_argument(
        "--job-dir", type=Path, required=True, help="checkpoints, manifest, wandb; resumed when it holds a checkpoint"
    )
    paths.add_argument("--data-root", type=Path, default=env_path("VPT_DATA_ROOT"))
    paths.add_argument("--caption-root", type=Path, default=env_path("VPT_CAPTION_ROOT"))
    paths.add_argument("--index-dir", type=Path, default=env_path("VPT_INDEX_DIR"))
    paths.add_argument("--nano-dir", type=Path, default=env_path("MIRROR_VP_COSMOS3_NANO_DIR"))
    paths.add_argument("--vae", type=Path, default=None if wan22_dir is None else wan22_dir / "Wan2.2_VAE.pth")
    paths.add_argument(
        "--basalt-root",
        type=Path,
        default=env_path("BASALT_ROOT"),
        help="the BASALT demonstrations, <root>/<task>/*.mp4 with a .jsonl beside each (the validation panel)",
    )
    paths.add_argument(
        "--init-weights", type=Path, default=None, help="a flat planner checkpoint to start from (weights only)"
    )
    run = p.add_argument_group("run")
    run.add_argument("--global-batch", type=int, default=32, help="clips per step over all ranks (default: 32)")
    run.add_argument("--lr", type=float, default=2.7e-5, help="learning rate after warm-up (default: 2.7e-5)")
    run.add_argument("--grad-clip", type=float, default=3.0, help="generator gradient norm limit (default: 3.0)")
    run.add_argument("--warmup-steps", type=int, default=3_000, help="linear warm-up from step 0 (default: 3,000)")
    run.add_argument(
        "--cosine-decay",
        type=int,
        nargs=2,
        metavar=("START", "END"),
        help="hold the base LR through START, then decay to zero at END (absolute steps, default: no decay)",
    )
    run.add_argument(
        "--max-steps", type=int, help="stop at this global step (default: 150,000 or the end of --cosine-decay)"
    )
    run.add_argument("--seed", type=int, default=0)
    run.add_argument(
        "--data-stream",
        default=None,
        metavar="NAME",
        help="the name that seeds the data stream and the panels in the job name's place (default: the job "
        "directory's name). Runs launched with the same name, seed and rank count draw the same clips, windows, "
        "captions and panel draws: the arms of a controlled comparison",
    )
    run.add_argument(
        "--resume-change",
        nargs="*",
        default=[],
        metavar="NAME",
        help="what this launch changes on purpose against the launch it resumes, as the refusal names it "
        "(trainer.optimizer.lr, trainer.fp8, ...); any other difference is refused",
    )
    likelihood = run.add_mutually_exclusive_group()
    likelihood.add_argument(
        "--likelihood-start-step",
        type=int,
        default=100_000,
        help="completed steps before the head starts training (default: 100,000). Its LR turns on immediately "
        "and its gradient into the trunk ramps up over --likelihood-warmup-steps",
    )
    likelihood.add_argument(
        "--no-likelihood-training",
        dest="likelihood_start_step",
        action="store_const",
        const=None,
        help="keep the head's learning rate and its gradient into the trunk at zero throughout training",
    )
    run.add_argument("--likelihood-warmup-steps", type=int, default=1000)
    run.add_argument("--no-fp8", action="store_true", help="bf16 linears (FP8 needs sm89+ or MI300-class)")
    run.add_argument(
        "--sample-posterior",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="train on a sample of the VAE posterior. Off trains on its mean, as the paper's pretraining run did "
        "(sampling was introduced after it): use it to continue or to reproduce that run",
    )
    run.add_argument(
        "--vae-fast-convs",
        action="store_true",
        help="the VAE's Winograd and Triton convolutions instead of the native ones: written for ROCm, where "
        "the native 3D convolutions are slow; agrees with the native path to rounding, not bit for bit",
    )
    run.add_argument(
        "--activation-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="recompute each block in the backward. Off stores every block's activations: "
        "faster and more memory (one 32 s clip per GPU fits a 140 GB card)",
    )
    run.add_argument(
        "--full-precision-checkpoints",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="write fp32 checkpoint weights (off writes bf16 trunk shards)",
    )
    run.add_argument(
        "--allow-world-size-change",
        action="store_true",
        help="permit resuming a checkpoint written on another world size (drops rank-local RNG and loader state)",
    )
    run.add_argument(
        "--profile-segments",
        action="store_true",
        help="per-section device times (time/<section>_s; one device wait per step), printed on the log line",
    )
    run.add_argument(
        "--smoke-layers", type=int, default=None, help="a truncated net of the first N layers (smoke runs)"
    )
    run.add_argument("--num-workers", type=int, default=8)
    cadence = p.add_argument_group("cadence")
    cadence.add_argument("--log-every", type=int, default=5)
    cadence.add_argument(
        "--val-every", type=int, default=2000, help="validation panel cadence; 0 keeps the launch's tick only"
    )
    cadence.add_argument(
        "--val-clips-per-arm",
        type=int,
        default=32,
        help="validation clips per arm, a multiple of the world size; 0 disables the panel",
    )
    cadence.add_argument("--xpred-every", type=int, default=2000, help="0 disables the cadence, not the extra steps")
    cadence.add_argument("--gen-every", type=int, default=2000, help="0 disables the cadence, not the extra steps")
    cadence.add_argument(
        "--extra-xpred-steps",
        type=int,
        nargs="*",
        default=[1, 10, 50, 100, 200, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000],
    )
    cadence.add_argument(
        "--extra-gen-steps",
        type=int,
        nargs="*",
        default=[1, 10, 50, 100, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000],
    )
    cadence.add_argument("--gen-steps", type=int, default=20, help="solver steps of the generated panels")
    cadence.add_argument("--viz-height", type=int, default=0, help="panel tile height; 0 keeps the model's 192")
    cadence.add_argument("--checkpoint-every", type=int, default=500)
    cadence.add_argument("--extra-checkpoint-steps", type=int, nargs="*", default=[])
    cadence.add_argument("--keep-checkpoint-every", type=int, default=5000)
    cadence.add_argument("--final-export", choices=("ema", "live"), default="ema")
    logging = p.add_argument_group("logging")
    logging.add_argument("--wandb-project", default=WANDB_PROJECT)
    logging.add_argument(
        "--wandb-mode",
        choices=("online", "offline", "disabled"),
        default="online",
        help="Weights & Biases logging from rank 0: on unless a launch says otherwise (disabled for a debugging run)",
    )
    args = p.parse_args()
    if args.max_steps is None:
        args.max_steps = args.cosine_decay[1] if args.cosine_decay else 150_000
    if args.cosine_decay and args.max_steps > args.cosine_decay[1]:
        p.error("--max-steps would continue past the end of --cosine-decay at zero learning rate")
    required = ["data_root", "caption_root", "index_dir", "nano_dir", "vae"]
    if args.val_clips_per_arm > 0:
        required.append("basalt_root")
    missing = [name for name in required if getattr(args, name) is None]
    if missing:
        p.error(
            f"missing paths (argument or environment variable): {', '.join('--' + m.replace('_', '-') for m in missing)}"
        )
    nonneg = (
        "log_every",
        "val_every",
        "val_clips_per_arm",
        "xpred_every",
        "gen_every",
        "checkpoint_every",
        "keep_checkpoint_every",
    )
    bad_nonneg = [name for name in nonneg if getattr(args, name) < 0]
    if bad_nonneg:
        p.error(f"cadence arguments must be non-negative: {', '.join('--' + n.replace('_', '-') for n in bad_nonneg)}")
    if args.init_weights is not None and args.smoke_layers is not None:
        p.error("--smoke-layers builds from the released weights; a flat checkpoint states its own depth")
    return args


if __name__ == "__main__":
    main()
