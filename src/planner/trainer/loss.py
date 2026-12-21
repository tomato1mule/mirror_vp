# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from ...adapters.cosmos3.config import SPATIAL_PATCH
from ...adapters.cosmos3.generator import patchify, unpatchify
from ...adapters.wan.tokenizer import WanVideoTokenizer
from ...core.diffusion.rectified_flow import RectifiedFlow
from ...core.profiling import SegmentTimers
from ..net import PlannerNet
from .admission import PackReceipt, VideoGeometry, admit
from .config import BudgetConfig, TrainerConfig
from .geometry import ResolvedAttentionLayout
from .packing import PackedStep, pack
from .text import TextConditioner, TextConditioning, TextReceipt, VideoText
from .windows import PredictionWindow, VideoSample

NLL_T_THRESHOLDS = (0.05, 0.1, 0.25, 0.5)
NLL_T_BUCKETS = (0.0, 0.1, 0.25, 0.5, 1.0)

# RNG stream invariants:
#   - `noise` is always drawn at the full `max_target_tokens` budget so its RNG state advances identically
#     every step regardless of video mix; `diffusion_time` advances by 3 draws per window.
#   - `text` lives on CPU (`HOST_STREAMS`): drawing demotion permutations on GPU would force a GPU->CPU sync
#     waiting on the just-enqueued VAE video encode instead of overlapping tokenization with it.
#   - Every metric in `LossOutput.scalars` is an additive sufficient statistic (numerator/denominator sums),
#     divided only after cross-rank/step reduction in `finalize_loss_scalars`.
STREAMS = {"posterior": 1, "text": 2, "diffusion_time": 3, "noise": 4}
HOST_STREAMS = ("text",)

_SCHEDULE = RectifiedFlow(nn_pred_type="v-pred")


@dataclass(frozen=True)
class StepGenerators:
    """The named streams of one rank: on the rank's device, except `text` on the host."""

    posterior: torch.Generator
    text: torch.Generator  # host
    diffusion_time: torch.Generator
    noise: torch.Generator

    @classmethod
    def from_streams(cls, generator_of) -> "StepGenerators":
        """`generator_of(name)` -> the stream; `RunState.generator` is one."""
        return cls(**{name: generator_of(name) for name in STREAMS})


@dataclass(frozen=True)
class PreparedStep:
    """Everything of one step that does not depend on the diffusion draw."""

    packed: PackedStep
    latents: tuple[Tensor, ...]  # per video: [n_latent_frames, h, w, latent_channels] fp32, the encoded prefix
    clean_patches: Tensor  # [max_clean_tokens, patch_dim] fp32; zeros on the pad tail
    target_patches: Tensor  # [max_target_tokens, patch_dim] fp32, the clean x0 of every target row; zeros on pads
    text: TextConditioning
    pack_receipt: PackReceipt
    layout: ResolvedAttentionLayout  # the rank's budget and the physical axes it compiles to

    @property
    def text_receipt(self) -> TextReceipt:
        return self.text.receipt


@dataclass(frozen=True)
class DiffusionDraw:
    t_window: Tensor  # [total_windows] fp64 in (0, 1), canonical window order
    noise: Tensor  # [max_target_tokens, patch_dim] fp64


@dataclass(frozen=True)
class VideoVisualization:
    """One video of a step, as latents a script can decode: what the model was shown and what it
    predicted in ONE evaluation at each window's own diffusion time. The step's visualization tuple
    holds one per sample, in order. Target rows are in packing order (the windows one after the
    other, each ascending in latent frame)."""

    windows: tuple[PredictionWindow, ...]  # the sample's windows, in order
    latents: Tensor  # [n_latent_frames, h, w, C] fp32: the encoded prefix
    n_clean_lf: int  # latent frames [0, n_clean_lf) are the clean stream
    x_t: Tensor  # [n_target_lf, h, w, C] fp32: the noised targets
    x_pred: Tensor  # [n_target_lf, h, w, C] fp32: x_t - t * velocity
    x_target: Tensor  # [n_target_lf, h, w, C] fp32: the targets


@dataclass(frozen=True)
class LossOutput:
    loss: Tensor  # 0-dim fp64, graph-bearing: loss_video + loss_likelihood
    loss_video: Tensor  # 0-dim fp64, graph-bearing: per-target-LF velocity loss
    loss_likelihood: Tensor  # 0-dim fp64, graph-bearing: weighted likelihood loss
    velocity: Tensor  # [max_target_tokens, patch_dim] fp64, detached; the prediction on every noisy row
    per_token_error: Tensor  # [max_target_tokens] fp64, detached; per-dim mean squared velocity error
    scalars: dict[str, Tensor]  # 0-dim, detached, rank-local sufficient statistics
    visualization: tuple[VideoVisualization, ...]  # per sample, in order: views of this evaluation, for panels


# ===============================================================================================
# The train-t mixture.
# ===============================================================================================
def mixture_t_log_prob(t: Tensor, *, mu: float, logit_normal_prob: float) -> Tensor:
    """log density of the train-t mixture AT the chosen `t` (fp64), std = 1:
        `log( (1 - p) + p * N(logit(t); mu, 1) / (t * (1 - t)) )`.

    Fully analytic, no warp to invert. The mixture density is what the NLL readout importance-weights
    by; a per-branch density would be wrong by up to 3.5x on the uniform draws. Built with
    `logaddexp` rather than `log(a + b)` because the logit-normal term underflows to exactly 0 in
    fp64 for `t` within ~1e-8 of either endpoint."""
    t = t.double()
    if logit_normal_prob == 0.0:
        return torch.zeros_like(t)
    logit = torch.log(t) - torch.log1p(-t)
    normal_log_prob = -0.5 * (logit - mu).square() - 0.5 * math.log(2.0 * math.pi)  # std = 1
    log_jacobian = torch.log(t) + torch.log1p(-t)  # d logit / dt = 1 / (t (1 - t))
    if logit_normal_prob == 1.0:
        return normal_log_prob - log_jacobian
    return torch.logaddexp(
        math.log(logit_normal_prob) + (normal_log_prob - log_jacobian),
        torch.full_like(t, math.log(1.0 - logit_normal_prob)),  # the uniform density is 1
    )


# ===============================================================================================
# Stage 1: prepare.
# ===============================================================================================
def prepare_step(
    samples: Sequence[VideoSample],
    *,
    tokenizer: WanVideoTokenizer,
    text: TextConditioner,
    config: TrainerConfig,
    layout: ResolvedAttentionLayout,  # this rank's budget, resolved (`geometry.RankGeometry`)
    device: torch.device,
    generators: StepGenerators,
    timers: SegmentTimers | None = None,
) -> PreparedStep:
    """Validate and admit (both raise, naming the sample), encode the frame prefixes the windows
    need, condition, pack.

    A step holds at least one video, every video at least one window, and all of them fit the
    budget: anything else is a bug of the caller and is refused, never cut (`admission.py`).
    `timers` receives the sections `admission`, `vae_encode`, `text_encode` and `packing`."""
    if isinstance(samples, VideoSample) or not isinstance(samples, Sequence):
        raise TypeError(f"samples must be a sequence of VideoSample, got {type(samples).__name__}")
    patch_dim = SPATIAL_PATCH * SPATIAL_PATCH * tokenizer.latent_channels
    budget = layout.budget

    timers = SegmentTimers(enabled=False, device=device) if timers is None else timers
    with timers.cpu_section("admission"):
        geometries = [
            _validate_sample(index, sample, tokenizer=tokenizer, config=config, device=device)
            for index, sample in enumerate(samples)
        ]
        admission = admit([geometry for geometry, _grid in geometries], budget)
    videos = admission.videos  # one per sample, in order
    latent_grids = [grid for _geometry, grid in geometries]

    with timers.section("vae_encode"):
        # ---- encode: only the frames up to each video's last window; pixels in one tokenizer call ----
        latents: list[Tensor | None] = [None] * len(videos)
        pixel_slots, pixel_prefixes = [], []
        for slot, video in enumerate(videos):
            frames = samples[slot].frames
            if frames.dtype == torch.uint8:
                pixel_slots.append(slot)
                pixel_prefixes.append(frames[: 1 + tokenizer.temporal_stride * (video.n_latent_frames - 1)])
            else:
                prefix = frames[: video.n_latent_frames]
                if prefix.device.type == "cpu":
                    if not torch.isfinite(prefix).all():
                        raise ValueError(f"samples[{slot}].frames: latents are nonfinite")
                    latent = prefix.to(device, non_blocking=True).float()
                else:
                    latent = prefix.to(device, non_blocking=True).float()
                    torch._assert_async(torch.isfinite(latent).all(), f"samples[{slot}].frames: latents are nonfinite")
                # Floating samples are realized latents, not posterior moments: used as they are,
                # whether or not pixels would be drawn from the posterior.
                latents[slot] = latent.contiguous()
        if pixel_prefixes:  # none when every sample of the step holds latents
            encoded = tokenizer.encode(
                pixel_prefixes, sample_posterior=config.sample_posterior, generator=generators.posterior
            )
            assert len(encoded) == len(pixel_prefixes), f"{len(encoded)} latents for {len(pixel_prefixes)} videos"
            for slot, latent in zip(pixel_slots, encoded, strict=True):
                latents[slot] = latent
        for slot, (video, latent) in enumerate(zip(videos, latents, strict=True)):
            grid_h, grid_w = latent_grids[slot]
            expected = (video.n_latent_frames, grid_h * SPATIAL_PATCH, grid_w * SPATIAL_PATCH, tokenizer.latent_channels)
            assert tuple(latent.shape) == expected, f"video {slot}: latents {[*latent.shape]}, expected {[*expected]}"
            assert latent.dtype == torch.float32, f"video {slot}: latents are {latent.dtype}, expected float32"
            assert latent.device == device, f"video {slot}: latents on {latent.device}, the step on {device}"

    with timers.section("text_encode"):
        # ---- text: the windows of every video, bound to its full supplied clip duration ----
        video_texts = [
            VideoText(
                caption=sample.caption,
                windows=tuple(sample.windows),
                frame_hw=(
                    grid_h * SPATIAL_PATCH * tokenizer.spatial_stride,
                    grid_w * SPATIAL_PATCH * tokenizer.spatial_stride,
                ),
                n_clean_lf=raw_geom.n_latent_frames - 1,
            )
            for sample, (raw_geom, (grid_h, grid_w)) in zip(samples, geometries, strict=True)
        ]
        conditioning = text.encode(video_texts, generator=generators.text)

    with timers.section("packing"):
        packed = pack(
            admission,
            [sample.windows for sample in samples],
            latent_grids=latent_grids,
            layout=layout,
            device=device,
            stream_window_lf=config.stream_window_lf,
            position_units_per_lf=config.position_units_per_lf(tokenizer.temporal_stride),
            text_uid=conditioning.text_uid,
        )
        clean_patches = _clean_patches(latents, packed, budget=budget, patch_dim=patch_dim, device=device)
        target_patches = _target_patches(latents, packed, budget=budget, patch_dim=patch_dim, device=device)
    return PreparedStep(
        packed=packed,
        latents=tuple(latents),
        clean_patches=clean_patches,
        target_patches=target_patches,
        text=conditioning,
        pack_receipt=admission.receipt,
        layout=layout,
    )


def _validate_sample(
    index: int, sample: VideoSample, *, tokenizer: WanVideoTokenizer, config: TrainerConfig, device: torch.device
) -> tuple[VideoGeometry, tuple[int, int]]:
    """One sample's contract -> its admission geometry and its 2x2-patch latent grid. Typed raises
    at this public boundary, each naming the field."""
    name = f"samples[{index}]"
    if not isinstance(sample, VideoSample):
        raise TypeError(f"{name} must be a VideoSample, got {type(sample).__name__}")
    frames = sample.frames
    if not isinstance(frames, Tensor):
        raise TypeError(f"{name}.frames must be a torch.Tensor, got {type(frames).__name__}")
    if frames.device.type != "cpu" and frames.device != device:
        raise ValueError(f"{name}.frames is on {frames.device}; expected the CPU or the step's {device}")
    temporal_stride, spatial_stride = tokenizer.temporal_stride, tokenizer.spatial_stride
    if frames.dtype == torch.uint8:
        if frames.ndim != 4 or frames.shape[-1] != 3:
            raise ValueError(
                f"{name}.frames: uint8 pixels must be [1 + {temporal_stride}n, H, W, 3], got {[*frames.shape]}"
            )
        n_pixel_frames, height, width, _ = frames.shape
        if n_pixel_frames < 1 or (n_pixel_frames - 1) % temporal_stride:
            raise ValueError(f"{name}.frames: T={n_pixel_frames} pixel frames must be 1 + {temporal_stride}n")
        multiple = spatial_stride * SPATIAL_PATCH
        if height % multiple or width % multiple:
            raise ValueError(f"{name}.frames: H={height}, W={width} must be multiples of {multiple}")
        n_latent_frames = 1 + (n_pixel_frames - 1) // temporal_stride
        grid = (height // multiple, width // multiple)
    elif frames.is_floating_point():
        channels = tokenizer.latent_channels
        if frames.ndim != 4 or frames.shape[-1] != channels:
            raise ValueError(
                f"{name}.frames: floating latents must be [n + 1, h, w, {channels}], got {[*frames.shape]}"
            )
        if frames.shape[0] < 1:
            raise ValueError(f"{name}.frames: no latent frame")
        if frames.shape[1] % SPATIAL_PATCH or frames.shape[2] % SPATIAL_PATCH:
            raise ValueError(f"{name}.frames: latent grid {[*frames.shape[1:3]]} must be a multiple of {SPATIAL_PATCH}")
        n_latent_frames = int(frames.shape[0])
        grid = (frames.shape[1] // SPATIAL_PATCH, frames.shape[2] // SPATIAL_PATCH)
    else:
        raise TypeError(f"{name}.frames must be uint8 pixels or floating latents, got {frames.dtype}")

    for window_index, window in enumerate(sample.windows):
        window_name = f"{name}.windows[{window_index}]"
        if not isinstance(window, PredictionWindow):
            raise TypeError(f"{window_name} must be a PredictionWindow, got {type(window).__name__}")
        if window.end_lf > n_latent_frames:
            raise ValueError(
                f"{window_name}: latent frames [{window.start_lf}, {window.end_lf}) reach past the "
                f"sample's {n_latent_frames} latent frames"
            )
    geometry = VideoGeometry(n_latent_frames=n_latent_frames, tokens_per_lf=grid[0] * grid[1], windows=sample.windows)
    return geometry, grid


def _clean_patches(
    latents: list[Tensor], packed: PackedStep, *, budget: BudgetConfig, patch_dim: int, device: torch.device
) -> Tensor:
    """Head-packed clean segment [max_clean_tokens, patch_dim] fp32; zeros on the pad tail."""
    clean = torch.zeros(budget.max_clean_tokens, patch_dim, dtype=torch.float32, device=device)
    if packed.n_real_clean_tokens:
        clean[: packed.n_real_clean_tokens] = torch.cat(
            [
                patchify(latent[: video.n_clean_lf]).reshape(-1, patch_dim)
                for latent, video in zip(latents, packed.videos, strict=True)
            ]
        )
    return clean


def _target_patches(
    latents: list[Tensor], packed: PackedStep, *, budget: BudgetConfig, patch_dim: int, device: torch.device
) -> Tensor:
    """Head-packed noisy-segment TARGETS [max_target_tokens, patch_dim] fp32; zeros on the pad
    tail. Row order is the canonical one (video-major, windows in the caller's order, LF-ascending)."""
    target = torch.zeros(budget.max_target_tokens, patch_dim, dtype=torch.float32, device=device)
    parts = []
    offset = 0
    for latent, windows in zip(latents, packed.windows_by_video, strict=True):
        n_lf = sum(window.num_lf for window in windows)
        if n_lf:
            lf_rows = packed.target_lf[offset : offset + n_lf]
            parts.append(patchify(latent[lf_rows]).reshape(-1, patch_dim))
            offset += n_lf
    if parts:
        target[: packed.n_real_target_tokens] = torch.cat(parts)
    return target


# ===============================================================================================
# Stage 2: draw.
# ===============================================================================================
def draw_diffusion(prepared: PreparedStep, *, config: TrainerConfig, generators: StepGenerators) -> DiffusionDraw:
    """One t per window, drawn flat over all windows, and the full-budget noise.

    Per window: `u = rand(3)` in fp64; a logit-normal draw from `u[0]` (location
    `log(train_shift)`, scale 1) where `u[2] < logit_normal_prob`, else the uniform `u[1]`."""
    total_windows = prepared.packed.total_windows
    time_stream, noise_stream = generators.diffusion_time, generators.noise
    u = torch.rand(3, total_windows, dtype=torch.float64, device=time_stream.device, generator=time_stream)
    t_logit_normal, _ = _SCHEDULE.sample_t_logit_normal(u[0], mu=math.log(config.train_shift), std=1.0)
    t_window = torch.where(u[2] < config.logit_normal_prob, t_logit_normal, u[1])  # [total_windows]
    # ALWAYS the full budget: the stream is a function of the config alone, never of the mix.
    noise = torch.randn(
        prepared.layout.budget.max_target_tokens,
        prepared.target_patches.shape[-1],
        dtype=torch.float64,
        device=noise_stream.device,
        generator=noise_stream,
    )
    return DiffusionDraw(t_window=t_window, noise=noise)


# ===============================================================================================
# Stage 3: evaluate.
# ===============================================================================================
def evaluate_loss(
    net: PlannerNet,
    prepared: PreparedStep,
    draw: DiffusionDraw,
    *,
    config: TrainerConfig,
    trunk_gradient_scale: float,
    activation_checkpointing: bool,
    timers: SegmentTimers | None = None,
) -> LossOutput:
    """The loss of one prepared step under one draw. Deterministic given its inputs.

    `trunk_gradient_scale` multiplies the likelihood head's gradient into the trunk
    (`LikelihoodSchedule.scale(step)`); `activation_checkpointing` trades compute for the memory of
    a backward, and a call no backward follows passes False. `timers` receives the sections
    `packing` (noising and the physical inputs), `generator_forward` and `loss_terms`."""
    packed, budget = prepared.packed, prepared.layout.budget
    device = prepared.clean_patches.device
    timers = SegmentTimers(enabled=False, device=device) if timers is None else timers
    total_windows = packed.total_windows
    assert total_windows >= 1, "a step without a prediction window (prepare_step refuses one)"
    t_window, noise = draw.t_window, draw.noise
    assert t_window.shape == (total_windows,) and t_window.dtype == torch.float64, (
        f"t_window {[*t_window.shape]} {t_window.dtype}, expected [{total_windows}] float64"
    )
    assert noise.shape == prepared.target_patches.shape and noise.dtype == torch.float64, (
        f"noise {[*noise.shape]} {noise.dtype}, expected {[*prepared.target_patches.shape]} float64"
    )
    for name, tensor in (("t_window", t_window), ("noise", noise)):
        assert tensor.device == device, f"{name} on {tensor.device}, the prepared step on {device}"

    with timers.section("packing"):
        # ---- diffusion (eager, count-varying; only resolved physical shapes reach the compiled forward) ----
        train_mu = math.log(config.train_shift)  # one location for the draw AND its density
        t_log_prob = mixture_t_log_prob(t_window, mu=train_mu, logit_normal_prob=config.logit_normal_prob)
        t_window_padded = torch.cat([t_window, torch.zeros(1, dtype=torch.float64, device=device)])
        t_token = t_window_padded[packed.target_token_flat_window]  # [max_target] fp64; 0 on pads
        target_patches = prepared.target_patches
        x_t = _SCHEDULE.diffuse(target_patches, t_token[:, None], noise=noise)  # [max_target, patch_dim] fp64
        # fp8 amax hygiene: pad rows are exactly zero already (t = 0, x0 = 0 -> x_t = 0), and this
        # keeps them zero STRUCTURALLY — fp8 scaling computes amax over the whole activation, so a
        # garbage pad row would perturb the quantization scale of every REAL row.
        x_t[packed.n_real_target_tokens :] = 0.0
        x_input, t_input, noisy_mask = physical_generator_inputs(
            prepared.clean_patches,
            x_t.float(),
            t_token.float(),
            layout=prepared.layout,
            n_real_target_tokens=packed.n_real_target_tokens,
        )

    with timers.section("generator_forward"):
        # ---- ONE forward: clean tokens are the context encoder, noisy tokens the denoiser ----
        hidden = net(
            x_t=x_input,
            pos=packed.gen_pos,
            t=t_input,
            noisy_mask=noisy_mask,
            attn_mask=packed.self_mask,
            cross_kvs=[(prepared.text.layer_kv, packed.cross_mask)],
            activation_checkpointing=activation_checkpointing,
        )  # [physical_video_tokens, dim] bf16
        velocity = net.velocity(
            hidden[budget.max_clean_tokens : budget.max_total_tokens]
        )  # [max_target, patch_dim] fp64

    with timers.section("loss_terms"):
        # ---- velocity loss, equal per target latent frame at any resolution mix ----
        v_target = noise - target_patches.double()  # rectified-flow velocity; pads: pure noise
        per_token_error = (velocity - v_target).square().mean(dim=-1)  # [max_target] fp64
        # `target_token_weight` is 1 / (n_real_target_lf * tokens_per_lf) on real rows and 0 on pads,
        # so this sum IS the mean of per-LF means, and pad rows contribute exactly nothing.
        loss_video = (per_token_error * packed.target_token_weight).sum()

        # ---- likelihood objective: always computed; `distill_likelihood` selects the windows ----
        eligible_windows = torch.tensor(
            [window.distill_likelihood for windows in packed.windows_by_video for window in windows],
            dtype=torch.bool,
            device=device,
        )
        window_tokens_per_lf = torch.tensor(
            [video.tokens_per_lf for video, windows in zip(packed.videos, packed.windows_by_video) for _ in windows],
            dtype=torch.int64,
            device=device,
        )
        eligible_lf_count = packed.n_eligible_lf
        likelihood = net.likelihood_head.training_loss(
            hidden[: budget.max_clean_tokens],
            target_to_clean=packed.target_token_clean_index,
            error_per_token=per_token_error,
            t_per_window=t_window,
            token_to_window=packed.target_token_flat_window,
            window_tokens_per_lf=window_tokens_per_lf,
            eligible_lf_count=eligible_lf_count,
            eligible_windows=eligible_windows,
            diagnostic_cutoffs=NLL_T_THRESHOLDS,
            trunk_gradient_scale=trunk_gradient_scale,
        )
        loss_likelihood = config.likelihood_loss_weight * likelihood.total
        loss = loss_video + loss_likelihood
        likelihood_log = {}
        for name, value in likelihood.diagnostics.items():
            if value.ndim != 0:
                raise RuntimeError(f"non-scalar likelihood diagnostic {name!r} has shape {[*value.shape]}")
            likelihood_log[f"likelihood/{name}"] = value.detach()

        # ---- NLL readout: LOGGING ONLY. Nats per dim, importance-weighted by the true mixture density,
        # on the REAL per-target-LF axis (pads sliced away by the dummy-row trick). ----
        error_per_lf = _per_lf_mean(per_token_error.detach(), packed)  # [n_real_target_lf]
        t_per_lf = t_window[packed.target_flat_window]  # [n_real_target_lf] fp64
        weight = torch.exp(torch.log1p(-t_per_lf) - torch.log(t_per_lf) - t_log_prob[packed.target_flat_window])
        thresholds = torch.tensor(NLL_T_THRESHOLDS, dtype=torch.float64, device=device)
        nats_per_dim = _SCHEDULE.truncated_nll(
            (weight * error_per_lf)[:, None], t=t_per_lf[:, None], t_thr=thresholds
        )  # [n_real_target_lf, n_thresholds] fp64, per FRAME
        # The same quantity pooled per WINDOW (equal window weighting; the per-frame series weights a
        # window by its length and reads systematically higher on the long windows).
        window_target_count = torch.bincount(packed.target_flat_window, minlength=total_windows).clamp(min=1)
        nats_per_window = (
            torch.zeros(total_windows, len(NLL_T_THRESHOLDS), dtype=nats_per_dim.dtype, device=device).index_add_(
                0, packed.target_flat_window, nats_per_dim
            )
            / window_target_count[:, None]
        )
        # The teacher's truncated NLL on exactly the frames the head reads out (eligible windows,
        # target frames that have a clean copy).
        n_clean_lf_by_video = torch.tensor(
            [video.n_clean_lf for video in packed.videos], dtype=torch.int64, device=device
        )
        mapped_lf = packed.target_lf < n_clean_lf_by_video[packed.target_video]
        eligible_real = eligible_windows[:total_windows]
        readout_lf_weight = (eligible_real[packed.target_flat_window] & mapped_lf).to(torch.float64)
        target_lf_count = readout_lf_weight.sum()
        torch._assert_async(
            torch.isclose(target_lf_count, likelihood_log["likelihood/readout_lf_count"]),
            "head and teacher likelihood readouts selected different latent frames",
        )
        likelihood_log["likelihood/target_lf_count"] = target_lf_count
        target_nll_sum = (nats_per_dim * readout_lf_weight[:, None]).sum(dim=0)
        likelihood_log.update(
            {
                f"likelihood/target_nll_sum@{cutoff:g}": value
                for cutoff, value in zip(NLL_T_THRESHOLDS, target_nll_sum.unbind(), strict=True)
            }
        )

        # ---- variance diagnostics, from `E[eps^2] = 1` alone (nothing is estimated) ----
        z1 = _per_lf_mean(noise.square().mean(dim=-1), packed) - 1.0  # [n_real_target_lf], E[z1] == 0

        def count(value: int) -> Tensor:
            return torch.tensor(float(value), dtype=torch.float64, device=device)

        scalars = {
            "loss_video": loss_video.detach(),
            "loss_likelihood": loss_likelihood.detach(),
            "loss_total": loss.detach(),
            **likelihood_log,
            "video_count": count(len(packed.videos)),
            "window_count": count(total_windows),
            "target_lf_count": count(packed.n_real_target_lf),
            "t_sum": t_window.detach().sum(),
            "t_log_prob_sum": t_log_prob.detach().sum(),
            "cv_z1_sum": z1.sum(),  # a tripwire: its mean must sit at 0
            **{f"nll_per_dim_sum@{thr}": nats_per_dim[:, i].sum() for i, thr in enumerate(NLL_T_THRESHOLDS)},
            **{f"nll_per_win_sum@{thr}": nats_per_window[:, i].sum() for i, thr in enumerate(NLL_T_THRESHOLDS)},
            "nll_sum": nats_per_dim.sum(),
            **_variance_diagnostics(error_per_lf, z1, t_per_lf),
            "mask/visited_block_frac": _visited_block_frac(packed),
        }

        # ---- per-video views of this very evaluation, for whoever shows them: slices of tensors the
        # step holds anyway, built at every step so that no caller tells the loss what to compute ----
        x_pred = (x_t - velocity * t_token[:, None]).detach()  # v-pred -> x0, fp64
        visualization = tuple(
            VideoVisualization(
                windows=windows,
                latents=latent.detach(),
                n_clean_lf=video.n_clean_lf,
                x_t=slice_video_targets(x_t.detach(), packed, v),
                x_pred=slice_video_targets(x_pred, packed, v),
                x_target=slice_video_targets(target_patches, packed, v),
            )
            for v, (video, latent, windows) in enumerate(
                zip(packed.videos, prepared.latents, packed.windows_by_video, strict=True)
            )
        )
    return LossOutput(
        loss=loss,
        loss_video=loss_video,
        loss_likelihood=loss_likelihood,
        velocity=velocity.detach(),
        per_token_error=per_token_error.detach(),
        scalars=scalars,
        visualization=visualization,
    )


def physical_generator_inputs(
    clean: Tensor,
    target: Tensor,
    target_t: Tensor,
    *,
    layout: ResolvedAttentionLayout,
    n_real_target_tokens: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Embed the two logical segments in the resolved physical generator axis.

    The target begins at the logical clean capacity exactly. Only `[logical_total, physical)` is
    added for shape; it stays zero and its mask ids match nothing. Pad target rows keep
    `noisy_mask = 0` so `time_embedder(0)` is never added to padding rows.
    Returns `x [physical, patch_dim]`, `t [physical, 1]`, `noisy_mask [physical]`."""
    budget = layout.budget
    patch_dim = clean.shape[-1]
    assert clean.shape == (budget.max_clean_tokens, patch_dim), f"clean {[*clean.shape]}"
    assert target.shape == (budget.max_target_tokens, patch_dim), f"target {[*target.shape]}"
    assert target_t.shape == (budget.max_target_tokens,), f"target_t {[*target_t.shape]}"
    assert clean.device == target.device == target_t.device, (
        f"clean on {clean.device}, target on {target.device}, target_t on {target_t.device}"
    )
    target_begin, target_end = budget.max_clean_tokens, budget.max_total_tokens
    noisy_end = target_begin + n_real_target_tokens
    assert target_begin <= noisy_end <= target_end, (
        f"n_real_target_tokens={n_real_target_tokens} outside [0, {budget.max_target_tokens}]"
    )
    device = clean.device

    x_input = torch.zeros(layout.physical_video_tokens, patch_dim, dtype=clean.dtype, device=device)
    x_input[:target_begin] = clean
    x_input[target_begin:target_end] = target
    t_input = torch.zeros(layout.physical_video_tokens, 1, dtype=target_t.dtype, device=device)
    t_input[target_begin:target_end, 0] = target_t
    noisy_mask = torch.zeros(layout.physical_video_tokens, dtype=target_t.dtype, device=device)
    noisy_mask[target_begin:noisy_end] = 1
    return x_input, t_input, noisy_mask


def _per_lf_mean(per_token: Tensor, packed: PackedStep) -> Tensor:
    """[max_target_tokens] -> [n_real_target_lf] means over each REAL target LF's tokens (the +1
    dummy row swallows the pads and is sliced off)."""
    sums = torch.zeros(packed.n_real_target_lf + 1, dtype=per_token.dtype, device=per_token.device)
    sums.index_add_(0, packed.target_token_lf_index, per_token)
    return sums[: packed.n_real_target_lf] / packed.target_lf_tokens.to(per_token.dtype)


def _visited_block_frac(packed: PackedStep) -> Tensor:
    """Fraction of physical attention blocks the self mask visits, on the device (no sync): steps
    of short videos show higher sparsity, i.e. the pads cost block skips, not work."""
    block_mask = packed.self_mask.block_mask
    q_len, kv_len = block_mask.seq_lengths
    q_block_size, kv_block_size = block_mask.BLOCK_SIZE
    n_total_blocks = math.ceil(q_len / q_block_size) * math.ceil(kv_len / kv_block_size)
    visited = block_mask.kv_num_blocks.sum()
    if block_mask.full_kv_num_blocks is not None:
        visited = visited + block_mask.full_kv_num_blocks.sum()
    return visited.double() / n_total_blocks


def slice_video_targets(flat: Tensor, packed: PackedStep, v: int) -> Tensor:
    """One video's rows out of a [max_target_tokens, patch_dim] noisy-segment tensor ->
    [n_target_lf_v, h, w, C] fp32 at that video's grid, canonical window order. Pad rows are never
    sliced, so no validity mask travels with the visualization."""
    tokens_per_lf = packed.videos[v].tokens_per_lf
    n_target_lf = sum(window.num_lf for window in packed.windows_by_video[v])
    begin = packed.target_token_offset[v]
    rows = flat[begin : begin + n_target_lf * tokens_per_lf]
    return unpatchify(
        rows.view(n_target_lf, tokens_per_lf, flat.shape[-1]).float(), latent_grid_hw=packed.latent_grids[v]
    )


def _variance_diagnostics(error: Tensor, z1: Tensor, t: Tensor) -> dict[str, Tensor]:
    """Per-t-bucket sufficient statistics for `var(m)`, `var(z1)` and `cov(m, z1)`.

    SUFFICIENT STATISTICS, never a per-rank variance: a variance is a ratio, so averaging `count`,
    `sum` and `sumsq` across ranks and dividing afterwards gives the pooled value exactly, while
    averaging per-rank variances would not. Masked reductions avoid GPU-to-CPU synchronization."""
    out: dict[str, Tensor] = {}
    zero = torch.zeros((), dtype=error.dtype, device=error.device)
    for index in range(len(NLL_T_BUCKETS) - 1):
        low, high = NLL_T_BUCKETS[index], NLL_T_BUCKETS[index + 1]
        selected = (t >= low) & (t < high) if high < 1.0 else (t >= low)
        m_masked = torch.where(selected, error, zero)
        z_masked = torch.where(selected, z1, zero)
        prefix = f"cv/t{low}_{high}"
        out[f"{prefix}/count"] = selected.to(torch.float64).sum()
        out[f"{prefix}/m_sum"] = m_masked.sum()
        out[f"{prefix}/m_sumsq"] = m_masked.square().sum()
        out[f"{prefix}/z_sumsq"] = z_masked.square().sum()
        out[f"{prefix}/mz_sum"] = (m_masked * z_masked).sum()
    return out


# ===============================================================================================
# After the cross-rank reduction.
# ===============================================================================================
def finalize_loss_scalars(pooled: Mapping[str, float]) -> dict[str, float]:
    """Resolve the ratios from pooled sufficient statistics (sums or means reduced with one common
    weighting; the scale cancels) and drop the reduction-only numerators. An empty denominator
    reports 0, except a diffusion-time bucket that holds no target frame, which reports nothing."""

    def ratio(numerator: float, denominator: float) -> float:
        return numerator / denominator if denominator > 0 else 0.0

    windows, frames, videos = pooled["window_count"], pooled["target_lf_count"], pooled["video_count"]
    readout_count = pooled["likelihood/readout_lf_count"]
    target_count = pooled["likelihood/target_lf_count"]
    numerators = {"t_sum", "t_log_prob_sum", "cv_z1_sum", "nll_sum"}
    metrics = {
        key: value
        for key, value in pooled.items()
        if key not in numerators
        and not key.startswith(
            ("nll_per_dim_sum@", "nll_per_win_sum@", "likelihood/readout_integral_sum@", "likelihood/target_nll_sum@")
        )
    }
    metrics["t_mean"] = ratio(pooled["t_sum"], windows)
    metrics["t_log_prob_mean"] = ratio(pooled["t_log_prob_sum"], windows)
    metrics["n_windows"] = ratio(windows, videos)  # windows per video
    metrics["cv_z1_mean"] = ratio(pooled["cv_z1_sum"], frames)
    metrics["target_mean_nll"] = ratio(pooled["nll_sum"], frames * len(NLL_T_THRESHOLDS))
    # The loss per diffusion-time bucket: ONE division of the pooled sums, after the reduce. (The
    # mean of per-update ratios would weigh an update with two frames in a bucket like one with two
    # hundred.) This is the curve that shows which noise levels a run is still learning.
    for low, high in zip(NLL_T_BUCKETS[:-1], NLL_T_BUCKETS[1:], strict=True):
        count = pooled[f"cv/t{low}_{high}/count"]
        if count > 0:
            metrics[f"loss_t/t{low}_{high}"] = pooled[f"cv/t{low}_{high}/m_sum"] / count
    for thr in NLL_T_THRESHOLDS:
        metrics[f"nll_per_dim@{thr}"] = ratio(pooled[f"nll_per_dim_sum@{thr}"], frames)
        metrics[f"nll_per_win@{thr}"] = ratio(pooled[f"nll_per_win_sum@{thr}"], windows)
        label = f"{thr:g}"
        base_entropy = 0.5 * math.log(2.0 * math.pi * math.e) + math.log(thr)
        readout_integral = ratio(pooled[f"likelihood/readout_integral_sum@{label}"], readout_count)
        metrics[f"likelihood/readout_nll_per_dim@{label}"] = (
            readout_integral + base_entropy if readout_count > 0 else 0.0
        )
        metrics[f"likelihood/target_nll_per_dim@{label}"] = ratio(
            pooled[f"likelihood/target_nll_sum@{label}"], target_count
        )
    return metrics
