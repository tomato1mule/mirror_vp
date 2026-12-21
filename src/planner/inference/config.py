# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import math
import warnings
from dataclasses import dataclass

import torch

from ...adapters.cosmos3.config import GEN_TIME_UNITS_PER_SECOND, SPATIAL_PATCH
from ...adapters.wan.tokenizer import WanVideoTokenizer
from ...core.attention.flex.policy import FlexRuntimePolicy
from ..attention_runtime import resolve_planner_flex_policy


@dataclass(frozen=True)
class InferenceConfig:
    """Static-shape budgets and runtime flags for `PlannerModel`.

    Key invariants:
      - `max_sessions` (KV arena capacity) and `max_requests` (plan query-axis capacity, defaulting to
        `max_sessions`) are orthogonal: e.g., `(1, M)` compares `M` prompts on 1 session without allocating
        `M - 1` idle KV caches; `(K, 1)` holds `K` live sessions while planning 1 per call.
      - Plan query axis width is `request_capacity * branches * max_num_plans * max_prediction_lf * tokens_per_lf`;
        unused slots stay masked-out rows so request/candidate/LF counts never trigger recompilation.
      - A numeric `text_guidance_scale` (including `0.0` or `1.0`) always evaluates both conditional and
        negative branches so float values never switch compiled graphs; pass `None` to run unguided.
      - `parallel_guidance=True` packs both branches into one 2x-wider forward (lower launch latency, 2x
        activation memory, and shared per-tensor FP8 activation scale when `fp8=True`); `False` runs two
        forwards over the unguided axis.
    """

    fps: float = 20.0
    frame_hw: tuple[int, int] = (192, 320)
    stream_window_lf: int = 60  # the clean stream's sliding window, own latent frame included (as trained)
    cache_lf: int | None = None  # latent frames a session keeps, >= stream_window_lf; None: exactly the window
    max_context_lf: int = 40  # the most clean latent frames a plan may see
    max_prediction_lf: int = 20  # sizes the plan axis: latent frames per candidate
    max_num_plans: int = 1  # sizes the plan axis: candidates per request
    max_sessions: int = 1  # live session caches allocated in the history arena
    max_requests: int | None = None  # requests laid out per plan call; None defaults to max_sessions
    parallel_guidance: bool = False  # True: both text-guidance branches in one forward; False: two forwards
    observe_chunk_lf: int = 20  # latent frames per clean forward
    text_block_tokens: int = 1024  # max caption tokens per block; sizes static cross-attention text buffers (4608 max)
    text_encode_tokens: int | None = None  # transient axis one caption is encoded on; None matches text_block_tokens
    advertised_clip_seconds: float = 32.0  # the duration a global caption states: a stream has no end to derive it from
    flow_shift: float = 3.0
    position_units_per_second: float = GEN_TIME_UNITS_PER_SECOND  # rope time units per second of the backbone
    fp8: bool = False  # quantize the generator trunk's linears (needs a device that supports it)
    # Compile the generator as ONE graph per forward instead of block by block. A forward then enters compiled
    # code once, not once per block, which is often faster, most of all for small plans whose forwards are
    # bound by launches. The gain can also be marginal or slightly negative, and the one graph takes minutes
    # longer to compile: an application chooses it for its own sizes.
    compile_whole_generator: bool = False

    def __post_init__(self):
        for name in (
            "stream_window_lf",
            "max_prediction_lf",
            "max_num_plans",
            "max_sessions",
            "observe_chunk_lf",
            "text_block_tokens",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if self.max_requests is not None and (
            not isinstance(self.max_requests, int) or isinstance(self.max_requests, bool) or self.max_requests < 1
        ):
            raise ValueError(f"max_requests must be None or a positive integer, got {self.max_requests!r}")
        if self.text_encode_tokens is not None and (
            not isinstance(self.text_encode_tokens, int)
            or isinstance(self.text_encode_tokens, bool)
            or self.text_encode_tokens < 1
        ):
            raise ValueError(f"text_encode_tokens must be None or a positive integer, got {self.text_encode_tokens!r}")
        if not isinstance(self.max_context_lf, int) or isinstance(self.max_context_lf, bool):
            raise ValueError(f"max_context_lf must be an integer, got {self.max_context_lf!r}")
        if self.cache_lf is not None and (
            not isinstance(self.cache_lf, int)
            or isinstance(self.cache_lf, bool)
            or self.cache_lf < self.stream_window_lf
        ):
            raise ValueError(
                f"cache_lf={self.cache_lf!r} must be None or an integer >= stream_window_lf={self.stream_window_lf}: "
                "a clean latent frame reads its whole stream window from the cache"
            )
        if not 0 <= self.max_context_lf <= self.cache_length_lf:
            raise ValueError(
                f"max_context_lf={self.max_context_lf} must lie in [0, {self.cache_length_lf}]: "
                "a plan cannot see more history than the cache keeps"
            )
        if self.observe_chunk_lf > self.stream_window_lf:
            raise ValueError(
                f"observe_chunk_lf={self.observe_chunk_lf} exceeds stream_window_lf={self.stream_window_lf}"
            )
        if self.max_sessions > 127:
            raise ValueError(f"max_sessions={self.max_sessions} exceeds the int32 segment code limit (127)")
        if self.text_encode_tokens is not None and self.text_encode_tokens < self.text_block_tokens:
            raise ValueError(
                f"text_encode_tokens={self.text_encode_tokens} must be at least "
                f"text_block_tokens ({self.text_block_tokens})"
            )
        for name in ("fps", "advertised_clip_seconds", "flow_shift", "position_units_per_second"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a finite positive number, got {value!r}")
        if (
            not isinstance(self.frame_hw, tuple)
            or len(self.frame_hw) != 2
            or any(not isinstance(v, int) or isinstance(v, bool) or v <= 0 for v in self.frame_hw)
        ):
            raise ValueError(f"frame_hw must be a pair of positive integers, got {self.frame_hw!r}")
        for name in ("parallel_guidance", "fp8", "compile_whole_generator"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool, got {getattr(self, name)!r}")

    @property
    def cache_length_lf(self) -> int:
        """Latent frames a session keeps: `cache_lf`, or the stream window when it is None."""
        return self.stream_window_lf if self.cache_lf is None else self.cache_lf

    @property
    def request_capacity(self) -> int:
        """Requests one `plan()` call lays out: `max_requests`, or `max_sessions` when it is None."""
        return self.max_sessions if self.max_requests is None else self.max_requests

    @property
    def encode_length_tokens(self) -> int:
        """Logical tokens of the axis one caption is encoded on."""
        return self.text_block_tokens if self.text_encode_tokens is None else self.text_encode_tokens


@dataclass(frozen=True)
class PlanAxis:
    """One static shape of the plan forward."""

    requests: int  # requests the axis holds: `config.request_capacity`, whatever number a call has
    branches: int  # groups of rows a text-guided request occupies: 2 with both guidance branches in one forward
    row_capacity: int  # logical rows: requests x branches x max_num_plans x max_prediction_lf x tokens_per_lf
    query_tokens: int  # the physical query axis


@dataclass(frozen=True)
class InferenceGeometry:
    """The static shapes of one model. Resolved once by the entrypoint and handed to everything
    that must agree on them: the text bank and the model."""

    policy: FlexRuntimePolicy
    temporal_stride: int  # pixel frames per latent frame after the first (the tokenizer's)
    latent_hw: tuple[int, int]  # one latent frame: [h, w]
    latent_channels: int
    grid_hw: tuple[int, int]  # tokens of one latent frame: [rows, columns]
    tokens_per_lf: int
    position_units_per_lf: float
    clean_query_tokens: int  # physical query axis of one clean chunk
    plan_axes: tuple[PlanAxis, ...]  # the static shapes of a plan forward: without and with text guidance
    history_segment_tokens: int  # physical key rows of one session's cache
    text_block_tokens: int  # physical key rows of one stored caption
    plan_text_blocks: int  # caption blocks one plan forward reads at most (the key axis of every plan axis)
    text_encode_tokens: int  # physical rows of the axis one caption is encoded on
    advertised_clean_lf: int  # the clean-stream length a global caption is rendered for

    @classmethod
    def resolve(
        cls,
        config: InferenceConfig,
        tokenizer: WanVideoTokenizer,
        *,
        device: torch.device,
        policy: FlexRuntimePolicy | None = None,
    ) -> "InferenceGeometry":
        """`policy`: a policy the application resolved itself; by default the planner's policy for
        `device` (`planner/attention_runtime.py`)."""
        policy = resolve_planner_flex_policy(device) if policy is None else policy
        cell = tokenizer.spatial_stride * SPATIAL_PATCH
        if any(side % cell for side in config.frame_hw):
            raise ValueError(f"frame_hw={config.frame_hw} must be multiples of {cell} (tokenizer stride x patch)")
        latent_hw = (config.frame_hw[0] // tokenizer.spatial_stride, config.frame_hw[1] // tokenizer.spatial_stride)
        grid_hw = (latent_hw[0] // SPATIAL_PATCH, latent_hw[1] // SPATIAL_PATCH)
        tokens_per_lf = grid_hw[0] * grid_hw[1]
        branches = 2 if config.parallel_guidance else 1
        requests = config.request_capacity
        clean_rows = config.observe_chunk_lf * tokens_per_lf
        request_rows = config.max_num_plans * config.max_prediction_lf * tokens_per_lf  # one request, one branch
        plan_axes = tuple(
            PlanAxis(
                requests=requests,
                branches=axis_branches,
                row_capacity=requests * axis_branches * request_rows,
                # A trunk quantized to FP8 needs a query axis that is a multiple of 16.
                query_tokens=policy.round_self(requests * axis_branches * request_rows, extra_multiple=16),
            )
            for axis_branches in sorted({1, branches})
        )
        seconds_per_lf = tokenizer.temporal_stride / config.fps
        raw_clean_lf = config.advertised_clip_seconds / seconds_per_lf
        advertised_clean_lf = max(1, round(raw_clean_lf))
        if raw_clean_lf < 1 or abs(raw_clean_lf - advertised_clean_lf) > 1e-6:
            warnings.warn(
                f"advertised_clip_seconds={config.advertised_clip_seconds} is not a positive integer multiple of "
                f"one latent frame ({seconds_per_lf:g} s); rounding advertised duration to {advertised_clean_lf} LF "
                f"({advertised_clean_lf * seconds_per_lf:g} s)",
                UserWarning,
                stacklevel=2,
            )
        return cls(
            policy=policy,
            temporal_stride=tokenizer.temporal_stride,
            latent_hw=latent_hw,
            latent_channels=tokenizer.latent_channels,
            grid_hw=grid_hw,
            tokens_per_lf=tokens_per_lf,
            position_units_per_lf=config.position_units_per_second * seconds_per_lf,
            clean_query_tokens=policy.round_self(clean_rows, extra_multiple=16),
            plan_axes=plan_axes,
            history_segment_tokens=policy.round_kv(config.cache_length_lf * tokens_per_lf),
            text_block_tokens=policy.round_kv(config.text_block_tokens),
            plan_text_blocks=requests * branches,
            text_encode_tokens=policy.round_self(config.encode_length_tokens),
            advertised_clean_lf=advertised_clean_lf,
        )

    def plan_axis(self, *, text_guided: bool) -> PlanAxis:
        """The axis of a call: `text_guided` when at least one of its requests has a numeric
        text-guidance scale (a number against `None` is a type, and selects the graph). The number
        of requests selects nothing."""
        branches = max(axis.branches for axis in self.plan_axes) if text_guided else 1
        return next(axis for axis in self.plan_axes if axis.branches == branches)
