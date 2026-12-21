# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

# Required build order: [use_fp8_train] -> compile_modules(fullgraph=True, dynamic=False) -> FSDP2 shard -> optimizer -> EMA.
# Every rank must invoke collective methods (`step`, `evaluate`, `generate`, `flush_scalars`, `save`, `export`) in lockstep.

import dataclasses
import json
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed
from torch import Tensor
from torch.distributed.checkpoint.state_dict import get_model_state_dict, set_model_state_dict, StateDictOptions

from ...adapters.cosmos3.reasoner import Reasoner
from ...adapters.cosmos3.tokenizer import Cosmos3Tokenizer
from ...adapters.wan.tokenizer import WanVideoTokenizer
from ...core.diffusion.unipc import UniPCFlowSolver
from ...core.profiling import SegmentTimers
from ...core.runtime import require_fp8_device
from ..net import PlannerNet
from .checkpoint import MANIFEST, CheckpointStore
from .config import TrainerConfig
from .distributed import DistContext, ScalarAccumulator
from .ema import Ema
from .geometry import RankGeometry, per_rank_budget
from .loss import (
    HOST_STREAMS,
    STREAMS,
    DiffusionDraw,
    PreparedStep,
    StepGenerators,
    draw_diffusion,
    evaluate_loss,
    physical_generator_inputs,
    prepare_step,
    slice_video_targets,
)
from .optim import NonFiniteGradientError, OptimizerPlan
from .receipt import SEGMENTS, StepReceipt, accumulator_entries, finalize_scalars
from .run_state import RunState
from .text import TextConditioner
from .windows import PredictionWindow, VideoSample

_SHARDED = StateDictOptions(full_state_dict=False, cpu_offload=False)
_FULL_ON_HOST = StateDictOptions(full_state_dict=True, cpu_offload=True)
_COMPILE = {"fullgraph": True, "dynamic": False}
_ABSENT = "<absent>"  # a name one of two launches does not have


def _leaves(value: Any, prefix: str) -> dict[str, Any]:
    """Nested plain values as dotted names: `{"optimizer": {"lr": 1e-5}}` under "trainer" is
    `{"trainer.optimizer.lr": 1e-5}`. A list is one value."""
    if not isinstance(value, dict):
        return {prefix: value}
    leaves: dict[str, Any] = {}
    for key, item in value.items():
        leaves |= _leaves(item, f"{prefix}.{key}")
    return leaves


def _is_declared(name: str, declared: Collection[str]) -> bool:
    """`declared` names a value or a whole branch: "application.corpus" covers every name below it."""
    return any(name == entry or name.startswith(entry + ".") for entry in declared)


@dataclass(frozen=True)
class GeneratedVideo:
    """One video of a `generate` call; the call returns one per sample, in order."""

    latents: Tensor  # [n_latent_frames, h, w, C] fp32: the encoded prefix the windows were cut from
    windows: tuple[PredictionWindow, ...]  # the sample's windows, in order
    generated: tuple[Tensor, ...]  # per window: [num_lf, h, w, C] fp32


class PlannerTrainer:
    @property
    def step_index(self) -> int:
        """1-based index of the last update taken (0 before the first)."""
        return self.run.step

    @property
    def loader_state(self):
        """An opaque, picklable slot for whatever resumes the script's data stream on this rank.
        Set it before `save`; read it after construction on a resumed run."""
        return self.run.loader_state

    @loader_state.setter
    def loader_state(self, value) -> None:
        self.run.loader_state = value

    def __init__(
        self,
        config: TrainerConfig,
        *,
        net: PlannerNet,
        video_tokenizer: WanVideoTokenizer,
        reasoner: Reasoner,
        text_tokenizer: Cosmos3Tokenizer,
        dist: DistContext,
        geometry: RankGeometry,
        job_dir,
        keep_every: int = 0,
        full_precision_checkpoints: bool = True,
        allow_world_size_change: bool = False,
        application: Mapping[str, Any] | None = None,
        provenance: Mapping[str, Any] | None = None,
        resume_changes: Collection[str] = (),
    ):
        """
        Args:
            net: fp32 master weights on `dist.device`, not yet compiled or sharded.
            video_tokenizer: the video codec, on `dist.device`.
            reasoner, text_tokenizer: the frozen reasoner, on `dist.device` and not yet compiled or
                sharded, and its tokenizer. The trainer builds the step's text from them.
            geometry: `RankGeometry.resolve(config, dist)`.
            job_dir: holds the manifest and the checkpoints; a checkpoint found there is resumed.
            keep_every: besides the latest checkpoint, keep the steps that are multiples of it.
            application: what defines the run ABOVE the trainer, as plain JSON values the script
                chooses (its recipe's name, the data snapshot, the held-out split, the loader's
                worker count). Stored with every launch and part of the resume contract.
            provenance: where this launch came from (command line, source revision, scheduler
                job). Stored with the launch; never compared.
            resume_changes: the names this launch changes ON PURPOSE against the launch it resumes,
                as dotted paths under "trainer" (this configuration) or "application"
                (`"trainer.optimizer.lr"`, `"application.preset"`); a name covers everything
                below it. Any other difference is refused.
        """
        if not torch.distributed.is_initialized():
            raise RuntimeError(
                "PlannerTrainer needs an initialized process group, with one rank too: the entrypoint "
                "selects the device and calls torch.distributed.init_process_group before building it"
            )
        if not isinstance(net, PlannerNet):
            raise TypeError(f"net must be a PlannerNet, got {type(net).__name__}")
        if net.device != dist.device:
            raise ValueError(f"net is on {net.device}, the rank's device is {dist.device}")
        if geometry.slots * dist.world_size != config.global_batch:
            raise ValueError(
                f"geometry holds {geometry.slots} slots per rank, but global_batch={config.global_batch} "
                f"over {dist.world_size} ranks needs {config.global_batch / dist.world_size:g}"
            )
        expected_budget = per_rank_budget(config.budget, geometry.slots)
        if geometry.budget != expected_budget:
            raise ValueError(f"geometry.budget {geometry.budget} does not match per_rank_budget {expected_budget}")
        self.config, self.dist, self.geometry = config, dist, geometry
        self.net, self.tokenizer = net, video_tokenizer
        self.architecture = net.flat_config()  # stored in the manifest and in every flat export
        temporal_stride = video_tokenizer.temporal_stride
        self.text = TextConditioner(
            reasoner,
            text_tokenizer,
            layout=geometry.layout,
            fps=config.fps,
            temporal_stride=temporal_stride,
            position_units_per_lf=config.position_units_per_lf(temporal_stride),
        )
        _require_one_geometry(geometry, dist)
        try:  # plain values only: the manifest is JSON, and a launch is compared with the one before
            self._contract = json.loads(
                json.dumps({"trainer": dataclasses.asdict(config), "application": dict(application or {})})
            )
            self._provenance = json.loads(json.dumps(dict(provenance or {})))
        except TypeError as error:
            raise TypeError(f"application and provenance must hold plain JSON values: {error}") from error

        # ---- build order: [FP8] -> compile -> shard -> optimizer -> EMA ----
        if config.fp8:
            require_fp8_device(dist.device, owner="TrainerConfig.fp8")
            net.use_fp8_train()
        net.compile_modules(**_COMPILE)
        reasoner.compile_modules(**_COMPILE)
        video_tokenizer.compile_modules(**_COMPILE)
        mesh = dist.mesh()
        net.shard(mesh)
        reasoner.shard(mesh)  # frozen: forward only, for memory
        self.plan = OptimizerPlan(net, config.optimizer, config.likelihood)
        self.ema = Ema(net.named_parameters(), decay=config.ema_decay)
        self.run = RunState(
            seed=config.seed,
            rank=dist.rank,
            world_size=dist.world_size,
            device=dist.device,
            streams=STREAMS,
            host_streams=HOST_STREAMS,
        )
        self._timers = SegmentTimers(enabled=config.profile_segments, device=dist.device)
        self._generators = StepGenerators.from_streams(self.run.generator)
        self.store = CheckpointStore(
            job_dir,
            rank=dist.rank,
            world_size=dist.world_size,
            keep_every=keep_every,
            full_precision=full_precision_checkpoints,
        )
        self._accumulator = ScalarAccumulator(dist.device)

        # ---- resume: a property of the job directory ----
        self.resumed_from: int | None = None
        checkpoint = self.store.latest()
        changed: dict[str, list] = {}
        if checkpoint is not None:
            changed = self._require_resume_contract(checkpoint, resume_changes)  # before any state is read
            destination = self._state()  # the live, correctly sharded tensors; DCP fills them in place
            rank_payload = self.store.load(checkpoint, destination, allow_world_size_change=allow_world_size_change)
            set_model_state_dict(net, destination["net"], options=_SHARDED)
            self.ema.load_state_dict(destination["ema"])
            self.plan.load_state_dict(destination)  # moments and clock; the launch's lr and decay win
            if rank_payload is not None:
                self.run.restore(rank_payload, step=destination["run"]["step"])
            else:
                self.run.reseed_for_step(destination["run"]["step"])
            assert self.plan.last_step == self.run.step, (
                f"resumed scheduler clock {self.plan.last_step} != run step {self.run.step}"
            )
            self.resumed_from = self.run.step
        self._write_manifest(changed)

    # ===========================================================================================
    # One update.
    # ===========================================================================================
    def step(self, samples: Sequence[VideoSample]) -> StepReceipt:
        """One optimizer update on this rank's samples of the global batch. COLLECTIVE.

        Every rank passes at least one video, every video has at least one window, and together
        they fit the rank's budget: anything else is a bug of the caller and is refused, never cut
        (`planner/admission.py`); the receipt says how full the budget is. A non-finite gradient
        writes this rank's batch into the job directory and raises before any weight changes.

        The receipt carries, per sample, the latents of this very evaluation (the noised
        targets, the one-step prediction, the targets): a by-product of every step, which a script
        decodes on the steps it shows."""
        step = self.run.step + 1
        timers = self._timers
        with timers.section("train_step"):
            prepared = self._prepare(samples, self.config, self._generators, timers)
            # Each rank's video loss is a mean over ITS target frames and its likelihood loss over
            # ITS eligible frames. Weighting each term by its rank share makes both reduced
            # gradients equal to their global means, whatever the split across ranks. The counts are
            # known once the step is packed, so the single 2-element reduce runs here: no collective
            # of this trainer sits between the generator's forward and its backward.
            loss_scale, likelihood_loss_scale = self.dist.loss_scales(
                prepared.packed.n_real_target_lf, prepared.packed.n_eligible_lf
            )
            with timers.section("packing"):
                draw = draw_diffusion(prepared, config=self.config, generators=self._generators)
            output = evaluate_loss(
                self.net,
                prepared,
                draw,
                config=self.config,
                trunk_gradient_scale=self.config.likelihood.scale(step),
                activation_checkpointing=self.config.activation_checkpointing,
                timers=timers,
            )
            with timers.section("backward"):
                (output.loss_video * loss_scale + output.loss_likelihood * likelihood_loss_scale).backward()
            try:
                gradient = self.plan.update(step, timers=timers)  # the sections `grad_clip` and `optimizer`
            except NonFiniteGradientError:
                self._dump_failed_step(step, samples, draw)
                raise
            with timers.section("optimizer"):
                self.ema.update()
        # Settled EVERY step, not once per log point: a flush sums the spans of one name, so a
        # window of several steps would report their sum as a per-step cost.
        segment_ms = timers.flush()
        self.run.step = step
        receipt = StepReceipt(
            step=step,
            pack=prepared.pack_receipt,
            text=prepared.text_receipt,
            gradient=gradient,
            loss_scale=loss_scale,
            likelihood_loss_scale=likelihood_loss_scale,
            scalars=output.scalars,
            visualization=output.visualization,
            segment_seconds=({name: segment_ms.get(name, 0.0) / 1e3 for name in SEGMENTS} if timers.enabled else None),
        )
        self._accumulator.add(*accumulator_entries(receipt))
        return receipt

    def flush_scalars(
        self,
        instantaneous: dict[str, float | Tensor] | None = None,
        instantaneous_maximum: dict[str, float | Tensor] | None = None,
    ) -> dict[str, float]:
        """The scalars of every step since the last flush, reduced over steps and ranks, with the
        ratios resolved. COLLECTIVE: one pair of reduces per log point, the same keys on every rank.
        `instantaneous` values are not time-averaged and are averaged over ranks;
        `instantaneous_maximum` values take the maximum over ranks."""
        return finalize_scalars(self._accumulator.flush(instantaneous, instantaneous_maximum))

    # ===========================================================================================
    # State.
    # ===========================================================================================
    def save(self) -> Path:
        """Write a resumable checkpoint of the current step. COLLECTIVE.

        The random state is restored after the write, so a run that saves and a run that does not
        draw the same numbers afterwards."""
        if self.run.step == 0:
            raise RuntimeError("nothing to save before the first update")
        rank_payload = self.run.capture()
        path = self.store.save(self.run.step, self._state(), rank_payload)
        self.run.restore(rank_payload, step=self.run.step)
        return path

    def export(self, path, *, ema: bool = True) -> Path | None:
        """Write the flat single-file checkpoint of the net (the averaged weights when `ema`).
        COLLECTIVE: every rank gathers, rank 0 writes and returns the path."""
        net_state = get_model_state_dict(self.net, options=_FULL_ON_HOST)  # full on rank 0, empty elsewhere
        state = self.ema.overlay(net_state) if ema else net_state
        meta = {"step": self.run.step, "ema": ema, "source": {"job": self.store.job_dir.name}}
        return self.store.export(path, config=self.architecture, state=state, meta=meta)

    def _state(self) -> dict:
        """The checkpoint's shared state: live tensors, sharded as each rank holds them. Never call
        on a fresh run before its first update, except as a load destination: reading the
        optimizer's state materializes it."""
        return {
            "net": get_model_state_dict(self.net, options=_SHARDED),
            "ema": self.ema.state_dict(),
            **self.plan.state_dict(),
            "run": {"step": self.run.step},
        }

    def _require_resume_contract(self, checkpoint: Path, resume_changes: Collection[str]) -> dict[str, list]:
        """Refuse a relaunch that is not the run it resumes.

        The launch being resumed is the last one the manifest holds. Every value of this launch's
        configuration and application receipt must equal that launch's, except the names in
        `resume_changes`. Returns the declared changes that took effect, `{name: [before, now]}`.
        Every rank reads the same manifest and reaches the same verdict."""
        manifest_path = self.store.job_dir / MANIFEST
        if not manifest_path.is_file():
            raise RuntimeError(
                f"{checkpoint} would be resumed, but {manifest_path} is missing: the launch that wrote the "
                "checkpoint is unknown, so this launch cannot be compared with it"
            )
        previous = json.loads(manifest_path.read_text())["launches"][-1]
        previous["config"]["optimizer"].setdefault("cosine_start_step", None)
        before = _leaves(previous["config"], "trainer") | _leaves(previous.get("application", {}), "application")
        now = _leaves(self._contract["trainer"], "trainer") | _leaves(self._contract["application"], "application")
        differing = {
            name: [before.get(name, _ABSENT), now.get(name, _ABSENT)]
            for name in sorted(before.keys() | now.keys())
            if before.get(name, _ABSENT) != now.get(name, _ABSENT)
        }
        undeclared = [name for name in differing if not _is_declared(name, resume_changes)]
        if undeclared:
            lines = "\n".join(f"    {name}: {differing[name][0]!r} -> {differing[name][1]!r}" for name in undeclared)
            raise ValueError(
                f"this launch is not the run that {checkpoint.name} of {self.store.job_dir} belongs to. It differs "
                f"from the launch it would resume in:\n{lines}\nA relaunch on a job directory continues the same "
                "run. To change these on purpose, name them in `resume_changes`; to start another run, use "
                "another job directory."
            )
        return differing

    def _write_manifest(self, changed: dict[str, list]) -> None:
        """One entry per launch: what a relaunch changed on purpose (a learning rate, a batch size)
        stays on record beside the step it took effect at."""
        if not self.dist.is_main:
            return
        manifest_path = self.store.job_dir / MANIFEST
        launches = json.loads(manifest_path.read_text())["launches"] if manifest_path.is_file() else []
        launches.append(
            {
                "resumed_from_step": self.resumed_from,
                "resume_changes": changed,
                "world_size": self.dist.world_size,
                "local_world_size": self.dist.local_world_size,
                "slots_per_rank": self.geometry.slots,
                "attention_layout": self.geometry.layout.receipt(),
                "attention_runtime": self.geometry.policy.receipt(),  # backend, block size, architecture, tiles
                "config": self._contract["trainer"],
                "application": self._contract["application"],
                "provenance": self._provenance,
            }
        )
        self.store.write_manifest({"architecture": self.architecture, "launches": launches})

    def _dump_failed_step(self, step: int, samples: Sequence[VideoSample], draw: DiffusionDraw) -> None:
        """This rank's inputs of a step whose gradient was not finite, as plain tensors and dicts."""
        path = self.store.job_dir / f"failed_step_{step:08d}_rank_{self.dist.rank:05d}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "step": step,
                "samples": [
                    {
                        "frames": sample.frames.cpu(),
                        "windows": [dataclasses.asdict(window) for window in sample.windows],
                        "caption": dataclasses.asdict(sample.caption),
                    }
                    for sample in samples
                ],
                "t_window": draw.t_window.cpu(),
                "noise": draw.noise.cpu(),
            },
            path,
        )

    # ===========================================================================================
    # Held-out evaluation and generation, at the training shape.
    # ===========================================================================================
    @torch.no_grad()
    def evaluate(self, samples: Sequence[VideoSample], *, generator: torch.Generator) -> dict[str, Tensor]:
        """The loss of `samples` without an update: the scalars of `step` (rank-local sufficient
        statistics, `loss.finalize_loss_scalars` resolves their ratios), computed with the live
        weights, the masks, budgets and compiled graphs of a training step. COLLECTIVE: one
        generator forward on every rank.

        Every draw (posterior, text demotion, diffusion times, noise) comes from `generator` (on
        the rank's device): a fixed generator state on fixed samples is a fixed measurement, and
        the training streams do not move."""
        if generator.device != self.dist.device:
            raise ValueError(f"generator is on {generator.device}, the rank's device is {self.dist.device}")
        streams = _streams_from(generator)
        prepared = self._prepare(samples, self.config, streams)
        draw = draw_diffusion(prepared, config=self.config, generators=streams)
        output = evaluate_loss(
            self.net,
            prepared,
            draw,
            config=self.config,
            trunk_gradient_scale=0.0,  # no backward follows
            activation_checkpointing=False,
        )
        return output.scalars

    @torch.no_grad()
    def generate(
        self,
        samples: Sequence[VideoSample],
        *,
        generator: torch.Generator,
        num_steps: int = 20,
        flow_shift: float = 3.0,
        sample_posterior: bool = False,
    ) -> tuple[GeneratedVideo, ...]:
        """Denoise every window of `samples` from pure noise, all in parallel, with the live
        weights and the masks, budgets and compiled graphs of a training step. COLLECTIVE: one
        generator forward per solver step on every rank.

        One diffusion time per solver step for every noisy token. `sample_posterior=False` (default)
        encodes clean context via the posterior mean; every draw comes from `generator` (on the
        rank's device), so the training streams do not move and a run's trajectory does not depend
        on how often it is visualized."""
        if generator.device != self.dist.device:
            raise ValueError(f"generator is on {generator.device}, the rank's device is {self.dist.device}")
        streams = _streams_from(generator)
        prepared = self._prepare(samples, dataclasses.replace(self.config, sample_posterior=sample_posterior), streams)
        packed, budget, layout = prepared.packed, self.geometry.budget, self.geometry.layout
        device = self.dist.device

        solver = UniPCFlowSolver.from_num_steps(num_steps, order=2, shift=flow_shift, device=device)
        x_init = torch.randn(
            prepared.target_patches.shape, dtype=torch.float64, device=device, generator=streams.noise
        )  # the full target budget, as a training step draws it
        solver_generator = solver.get_generator(x_init)
        x_t, t = next(solver_generator)
        while True:
            t_scalar = t.to(torch.float64).flatten()[0]
            x_noisy = x_t.float()
            x_noisy[packed.n_real_target_tokens :] = 0.0  # pad rows stay exactly zero (fp8 amax)
            t_target = torch.zeros(budget.max_target_tokens, dtype=torch.float32, device=device)
            t_target[: packed.n_real_target_tokens] = t_scalar.float()
            x_input, t_input, noisy_mask = physical_generator_inputs(
                prepared.clean_patches,
                x_noisy,
                t_target,
                layout=layout,
                n_real_target_tokens=packed.n_real_target_tokens,
            )
            hidden = self.net(
                x_t=x_input,
                pos=packed.gen_pos,
                t=t_input,
                noisy_mask=noisy_mask,
                attn_mask=packed.self_mask,
                cross_kvs=[(prepared.text.layer_kv, packed.cross_mask)],
                activation_checkpointing=False,  # no backward to trade memory against
            )
            velocity = self.net.velocity(hidden[budget.max_clean_tokens : budget.max_total_tokens])  # fp64
            x0 = x_t - velocity * t_scalar  # v-prediction -> x0
            try:
                x_t, t = solver_generator.send(x0)
            except StopIteration as stop:
                generated = stop.value  # [max_target_tokens, patch_dim] fp64
                break

        videos = []
        for index, (latents, windows) in enumerate(zip(prepared.latents, packed.windows_by_video, strict=True)):
            rows = slice_video_targets(generated, packed, index)  # [n_target_lf, h, w, C] fp32
            per_window = rows.split([window.num_lf for window in windows])
            videos.append(GeneratedVideo(latents=latents, windows=windows, generated=per_window))
        return tuple(videos)

    # ===========================================================================================
    # Internals.
    # ===========================================================================================
    def _prepare(
        self,
        samples: Sequence[VideoSample],
        config: TrainerConfig,
        generators: StepGenerators,
        timers: SegmentTimers | None = None,
    ) -> PreparedStep:
        return prepare_step(
            samples,
            tokenizer=self.tokenizer,
            text=self.text,
            config=config,
            layout=self.geometry.layout,
            device=self.dist.device,
            generators=generators,
            timers=timers,
        )


def _streams_from(generator: torch.Generator) -> StepGenerators:
    """The four streams of a step, seeded by four draws from the caller's generator, so that a
    call outside training consumes nothing of the training streams."""
    seeds = torch.randint(2**62, (len(STREAMS),), device=generator.device, generator=generator).tolist()
    host = torch.device("cpu")
    return StepGenerators(
        **{
            name: torch.Generator(device=host if name in HOST_STREAMS else generator.device).manual_seed(seed)
            for name, seed in zip(STREAMS, seeds, strict=True)
        }
    )


def _require_one_geometry(geometry: RankGeometry, dist: DistContext) -> None:
    """Every rank must compile the same static tensor shapes and block sizes: FSDP2 all-gathers one
    parameter set, and a rank whose device resolved another block size would pack into different
    axes. Hardware telemetry strings on `policy.receipt()` are diagnostic only. COLLECTIVE."""
    layout = geometry.layout
    local = torch.tensor(
        [
            geometry.slots,
            *layout.block_size,
            layout.logical_video_tokens,
            layout.physical_video_tokens,
            layout.logical_text_tokens,
            layout.physical_text_tokens,
        ],
        dtype=torch.int64,
        device=dist.device,
    )
    lowest, highest = local.clone(), local.clone()
    torch.distributed.all_reduce(lowest, op=torch.distributed.ReduceOp.MIN)
    torch.distributed.all_reduce(highest, op=torch.distributed.ReduceOp.MAX)
    if not torch.equal(lowest, highest):
        raise RuntimeError(
            "ranks resolved different static shapes (slots, block size, video and text axes): "
            f"this rank {local.tolist()}, minimum {lowest.tolist()}, maximum {highest.tolist()}; "
            f"this rank's runtime: {geometry.policy.receipt()}"
        )
