# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from ...adapters.cosmos3.generator import patchify
from ...adapters.wan.tokenizer import WanDecodeStream, WanEncodeStream
from ..captions import GlobalCaption, WindowCaption
from .masks import CleanLayout, DEAD, build_clean_layout
from .model import MAX_POSITION_UNITS, VERSION_STRIDE, Plan, PlannerModel, PlanRequest
from .readout import LikelihoodReadout
from .text_bank import TextEntry, TextId, reanchored_keys

# Frame/latent convention across `PlannerSession`:
#   - latents: floating `[n, h, w, C]`
#   - pixels:  uint8 `[T, H, W, 3]`, where LF 0 is pixel frame 0 alone (`T = 1 + temporal_stride * n` on
#     `reset`, and `T = temporal_stride * n` on subsequent pixel `observe` calls).
# Committing latents after a pixel `reset` lazily invalidates the pixel encode stream (so a subsequent
# pixel `observe` raises until the next `reset`). `observe(..., commit=False)` runs the same clean forward
# transactionally and rolls back all KV/stream state, scoring or staging candidate frames without mutating history.
OBSERVED_DECODE_PREFIX_LF = 8  # latent frames retained for on-demand decode when `decoding=False`


@dataclass(frozen=True, eq=False)
class HistoryKv:
    """Borrowed view of one session's committed clean-history K/V ring and row coordinates."""

    layer_kv: tuple[tuple[Tensor, Tensor], ...]  # per layer: [history_segment_tokens, kv_heads, head_dim]
    slot_frame: Tensor  # [cache_length_lf] int32: logical latent frame per cache slot (-1: empty)
    token_lf: Tensor  # [history_segment_tokens] int32: logical latent frame per row (-1: empty/tail)
    positions: Tensor  # [history_segment_tokens, 3] fp32: (time, row, col) on live rows, 0 on dead
    frames_seen: int
    tokens_per_lf: int
    position_units_per_lf: float
    session_version: int


@dataclass(frozen=True, eq=False)
class Observation:
    latents: Tensor  # [n, h, w, C] fp32: the observed latent frames
    start_lf: int  # the latent frame of row 0, on the session's clock
    committed: bool
    likelihood: LikelihoodReadout  # the main net's readout of these frames given the history before them
    frames: (
        Tensor | None
    )  # uint8 [T, H, W, 3]: these latent frames decoded on the session's stream (committed, `decoding`)
    frames_seen: int  # the session's clock after the call
    session_version: int  # the session's state after the call
    layer_kv: tuple[tuple[Tensor, Tensor], ...] | None = None  # [n_lf * tokens_per_lf, kv_heads, head_dim] when return_kv


class PlannerSession:
    def __init__(self, model: PlannerModel, segment: int, *, decoding: bool, initial_version: int | None = None):
        """Built by `PlannerModel.new_session`."""
        self.model, self.segment, self.decoding = model, segment, decoding
        self.closed = False
        self._caches = tuple(model.session_cache(segment, index) for index in range(len(model.nets)))
        self.version = segment * VERSION_STRIDE if initial_version is None else initial_version
        self._global: TextEntry | None = None
        self._clear()

    def _clear(self) -> None:
        self.frames_seen = 0  # committed latent frames; also the next latent frame's index
        for cache in self._caches:
            cache.clear()
        self._global_route: Tensor | None = None
        self._encode_stream: WanEncodeStream | None = self.model.tokenizer.encode_stream()
        self._decode_stream: WanDecodeStream | None = self.model.tokenizer.decode_stream() if self.decoding else None
        self._latent_tail: Tensor | None = None

    # ===========================================================================================
    # Stream lifecycle & planning.
    # ===========================================================================================
    @torch.no_grad()
    def reset(
        self,
        frames: Tensor,
        *,
        global_text: TextId | GlobalCaption | None = None,
        return_kv: bool = False,
    ) -> Observation:
        """Start a stream with uint8 pixels `[1 + n * stride, H, W, 3]` or floating latents `[L, h, w, C]`.

        `global_text=None` uses metadata only. Raw captions require the resident encoder.
        Invalid inputs preserve the stream. A forward failure after the cache is cleared
        requires another `reset()`."""
        with self.model.exclusive():
            self._require_open()
            if frames is None:
                raise TypeError("reset() requires initial frames; non-contextual empty sessions are not supported")
            if not isinstance(return_kv, bool):
                raise TypeError(f"return_kv must be a bool, got {type(return_kv).__name__}")
            entry = self._global_entry(global_text)
            fresh_encode = self.model.tokenizer.encode_stream()
            latents, encode_stream = self._latents_of_stream(
                frames, start=0, commit=True, encode_stream=fresh_encode, stream_at_zero=True
            )
            n_lf = int(latents.shape[0])
            self.require_position(n_lf)
            if self.version + 1 + n_lf >= (self.segment + 1) * VERSION_STRIDE:
                raise RuntimeError(f"session {self.segment} exhausted its version range")

            route = torch.full(
                (self.model.geometry.text_block_tokens,), DEAD, dtype=torch.int32, device=self.model.device
            )
            route[: entry.n_tokens] = 0
            try:
                self._clear()
                self._global = entry
                self._global_route = route
                self.version += 1
                self.model._segment_versions[self.segment] = self.version
                return self._run_observe(
                    frames_dtype=frames.dtype,
                    latents=latents,
                    encode_stream=encode_stream,
                    start=0,
                    commit=True,
                    return_kv=return_kv,
                )
            except BaseException:
                self._global = None
                self.frames_seen = 0
                raise

    @torch.no_grad()
    def observe(
        self,
        frames: Tensor,
        *,
        commit: bool = True,
        start_lf: int | None = None,
        return_kv: bool = False,
    ) -> Observation:
        """Run the clean forward over `frames`, in chunks of `observe_chunk_lf` latent frames.

        `commit=True` appends the frames to the stream. `commit=False` scores them (and returns
        their staged clean `layer_kv` when `return_kv=True`) and restores every part of the session.
        `start_lf` (trial only, latents only when `start_lf != frames_seen` and `start_lf != 0`)
        scores the frames as a continuation from an earlier latent frame; its history is whatever is
        still cached before it. The likelihood readout excludes latent frame 0 of a stream, which
        the estimator was never trained on."""
        with self.model.exclusive():
            return self._observe_locked(frames, commit=commit, start_lf=start_lf, return_kv=return_kv)

    def _observe_locked(
        self, frames: Tensor, *, commit: bool, start_lf: int | None, return_kv: bool
    ) -> Observation:
        self._require_reset()
        if not isinstance(commit, bool):
            raise TypeError(f"commit must be a bool, got {type(commit).__name__}")
        if not isinstance(return_kv, bool):
            raise TypeError(f"return_kv must be a bool, got {type(return_kv).__name__}")
        start = self.frames_seen if start_lf is None else start_lf
        if not isinstance(start, int) or isinstance(start, bool) or not 0 <= start <= self.frames_seen:
            raise ValueError(f"start_lf={start!r} must lie in [0, {self.frames_seen}]")
        if start != self.frames_seen and commit:
            raise ValueError(
                f"start_lf={start} is before the session's present ({self.frames_seen}): only a trial "
                "(commit=False) may score an earlier time; history is never rewritten"
            )
        config = self.model.config
        oldest_needed = max(start + 1 - config.stream_window_lf, 0)
        oldest_cached = max(self.frames_seen - config.cache_length_lf, 0)
        if start > 0 and oldest_needed < oldest_cached:
            raise ValueError(
                f"a trial at latent frame {start} reads clean latent frames from {oldest_needed}, but the "
                f"session's cache starts at {oldest_cached}: it would be scored on less history than the "
                "stream had (InferenceConfig.cache_lf keeps more)"
            )
        encode_source = self.model.tokenizer.encode_stream() if start == 0 else self._encode_stream
        latents, encode_stream = self._latents_of_stream(
            frames,
            start=start,
            commit=commit,
            encode_stream=encode_source,
            stream_at_zero=(start == 0),
        )
        n_lf = int(latents.shape[0])
        self.require_position(start + n_lf)
        if commit and self.version + n_lf >= (self.segment + 1) * VERSION_STRIDE:
            raise RuntimeError(f"session {self.segment} exhausted its version range")
        return self._run_observe(
            frames_dtype=frames.dtype,
            latents=latents,
            encode_stream=encode_stream,
            start=start,
            commit=commit,
            return_kv=return_kv,
        )

    def _run_observe(
        self,
        *,
        frames_dtype: torch.dtype,
        latents: Tensor,
        encode_stream: WanEncodeStream | None,
        start: int,
        commit: bool,
        return_kv: bool,
    ) -> Observation:
        n_lf = int(latents.shape[0])
        tokens_per_lf = self.model.geometry.tokens_per_lf
        chunk_lf = self.model.config.observe_chunk_lf
        snapshots, sums, kv_chunks = [], [], []
        reconstruction, decode_stream, latent_tail = None, None, None
        try:
            for begin in range(0, n_lf, chunk_lf):
                piece, first_lf = latents[begin : begin + chunk_lf], start + begin
                piece_lf = int(piece.shape[0])
                is_last_chunk = begin + chunk_lf >= n_lf
                layout = self._build_clean_chunk_layout(first_lf=first_lf, n_lf=piece_lf)
                # Both nets read the cache BEFORE this chunk; neither writes until both have finished.
                staged = [
                    self._clean_forward(index, piece, layout, compute_nll=(index == 0))
                    for index in range(len(self._caches))
                ]
                if return_kv:
                    real_rows = piece_lf * tokens_per_lf
                    kv_chunks.append([(k[:real_rows].clone(), v[:real_rows].clone()) for k, v in staged[0][0]])
                sums.append(staged[0][1])
                needs_cache_write = commit or not is_last_chunk
                if needs_cache_write:
                    for cache, (layer_kv, _) in zip(self._caches, staged, strict=True):
                        snapshots.append((cache, cache.snapshot(first_frame=first_lf, n_frames=piece_lf)))
                        cache.write(layer_kv, first_frame=first_lf, n_frames=piece_lf)
            if commit and self._decode_stream is not None:
                decode_stream = self._decode_stream.fork()
                reconstruction = decode_stream.update(latents)
            elif commit:
                keep = OBSERVED_DECODE_PREFIX_LF - n_lf
                if self._latent_tail is None or keep <= 0:
                    # Even a contiguous slice can alias the input or Observation.latents.
                    latent_tail = latents[-OBSERVED_DECODE_PREFIX_LF:].clone()
                else:
                    latent_tail = torch.cat([self._latent_tail[-keep:], latents], dim=0)
        except BaseException:
            self._restore(snapshots)
            raise
        if commit:
            self.frames_seen += n_lf
            self.version += n_lf
            self.model._segment_versions[self.segment] = self.version
            if frames_dtype == torch.uint8:
                assert encode_stream is not None
                self._encode_stream = encode_stream
            else:
                # Committing latents leaves any earlier pixel encoder behind; invalidate lazily.
                self._encode_stream = None
            if decode_stream is not None:
                self._decode_stream = decode_stream
            self._latent_tail = latent_tail
        else:
            self._restore(snapshots)
        assembled_kv = None
        if return_kv:
            n_layers = len(kv_chunks[0])
            assembled_kv = tuple(
                (
                    torch.cat([chunk[layer][0] for chunk in kv_chunks], dim=0),
                    torch.cat([chunk[layer][1] for chunk in kv_chunks], dim=0),
                )
                for layer in range(n_layers)
            )
        return Observation(
            latents=latents,
            start_lf=start,
            committed=commit,
            likelihood=self._readout(sums, start),
            frames=reconstruction,
            frames_seen=self.frames_seen,
            session_version=self.version,
            layer_kv=assembled_kv,
        )

    def plan(
        self,
        *,
        num_lf: int,
        num_plans: int = 1,
        start_lf: int | None = None,
        context_lf: int | None = None,
        text: TextId | WindowCaption | None = None,
        negative_text: TextId | WindowCaption | None = None,
        text_guidance_scale: float | None = None,
        auto_guidance_scale: float | None = None,
        auto_guidance_drops_window_caption: bool = False,
        generator: torch.Generator | None = None,
        num_steps: int = 20,
    ) -> Plan:
        """`PlannerModel.plan` for this session alone; see `PlanRequest` for the arguments."""
        request = PlanRequest(
            session=self,
            num_lf=num_lf,
            num_plans=num_plans,
            start_lf=start_lf,
            context_lf=context_lf,
            text=text,
            negative_text=negative_text,
            text_guidance_scale=text_guidance_scale,
            auto_guidance_scale=auto_guidance_scale,
            auto_guidance_drops_window_caption=auto_guidance_drops_window_caption,
            generator=generator,
        )
        return self.model.plan([request], num_steps=num_steps)[0]

    @torch.no_grad()
    def decode(
        self,
        plan: Plan,
        *,
        num_lf: int | None = None,
        candidate: int | Sequence[int] | None = None,
    ) -> Tensor:
        """Decode the first `num_lf` latent frames (default: all) of `plan` as continuation pixels.

        Works on both `decoding=True` sessions (forking the live causal decode stream) and
        `decoding=False` sessions (warming a temporary decode stream on the last 8 committed latent
        frames).

        `candidate`:
            `None`          decode all candidates -> uint8 `[num_plans, T, H, W, 3]`
            `int`           decode one candidate -> uint8 `[T, H, W, 3]`
            `Sequence[int]` decode selected candidates -> uint8 `[len(candidate), T, H, W, 3]`
        """
        with self.model.exclusive():
            self._require_reset()
            if not isinstance(plan, Plan) or plan.request.session is not self:
                raise ValueError("the plan was not made for this session")
            if plan.session_version != self.version or plan.start_lf != self.frames_seen:
                raise RuntimeError(
                    f"the plan starts at latent frame {plan.start_lf} of session state {plan.session_version}; the "
                    f"session stands at latent frame {self.frames_seen} of state {self.version}"
                )
            num_plans, total = int(plan.latents.shape[0]), int(plan.latents.shape[1])
            num_lf = total if num_lf is None else num_lf
            if not isinstance(num_lf, int) or isinstance(num_lf, bool) or not 1 <= num_lf <= total:
                raise ValueError(f"num_lf must lie in [1, {total}], got {num_lf!r}")
            single = False
            if candidate is None:
                indices = list(range(num_plans))
            elif isinstance(candidate, int) and not isinstance(candidate, bool):
                if not 0 <= candidate < num_plans:
                    raise ValueError(f"candidate={candidate} must lie in [0, {num_plans - 1}]")
                indices, single = [candidate], True
            elif isinstance(candidate, Sequence) and not isinstance(candidate, (str, bytes)):
                indices = list(candidate)
                if not indices:
                    raise ValueError("candidate sequence must be non-empty")
                for idx in indices:
                    if not isinstance(idx, int) or isinstance(idx, bool) or not 0 <= idx < num_plans:
                        raise ValueError(f"candidate index {idx!r} must be an int in [0, {num_plans - 1}]")
            else:
                raise TypeError(f"candidate must be None, int, or Sequence[int], got {type(candidate).__name__}")

            if self._decode_stream is not None:
                base_stream = self._decode_stream
            else:
                assert self._latent_tail is not None and self._latent_tail.shape[0] >= 1
                base_stream = self.model.tokenizer.decode_stream()
                base_stream.update(self._latent_tail)

            decoded = [base_stream.fork().update(plan.latents[idx, :num_lf]) for idx in indices]
            return decoded[0] if single else torch.stack(decoded)

    # ===========================================================================================
    # Clean-history & text KV views (for downstream side / action networks).
    # ===========================================================================================
    @torch.no_grad()
    def history_kv(self) -> HistoryKv:
        """Borrow the main net's committed clean-history K/V ring with row LF ids and RoPE positions."""
        with self.model.exclusive():
            self._require_reset()
            geometry = self.model.geometry
            cache = self._caches[0]
            tokens_per_lf = geometry.tokens_per_lf
            segment_tokens = geometry.history_segment_tokens
            grid_h, grid_w = geometry.grid_hw
            units = geometry.position_units_per_lf
            slot_frame = cache.slot_frame.clone()
            token_lf = torch.full((segment_tokens,), DEAD, dtype=torch.int32, device=slot_frame.device)
            token_lf[: slot_frame.numel() * tokens_per_lf] = slot_frame.repeat_interleave(tokens_per_lf)
            live = token_lf >= 0
            patch = torch.arange(segment_tokens, dtype=torch.int64, device=slot_frame.device).remainder(tokens_per_lf)
            positions = torch.stack(
                (
                    token_lf.to(torch.float32) * units,
                    patch.div(grid_w, rounding_mode="floor").to(torch.float32),
                    patch.remainder(grid_w).to(torch.float32),
                ),
                dim=-1,
            ) * live.unsqueeze(-1)
            return HistoryKv(
                layer_kv=tuple((key, value) for key, value in cache.layer_kv),
                slot_frame=slot_frame,
                token_lf=token_lf,
                positions=positions,
                frames_seen=self.frames_seen,
                tokens_per_lf=tokens_per_lf,
                position_units_per_lf=units,
                session_version=self.version,
            )

    def global_text_kv(self) -> TextEntry:
        """The global caption entry bound to this session at `reset()`."""
        with self.model.exclusive():
            self._require_reset()
            assert self._global is not None
            return self._global

    @torch.no_grad()
    def resolve_window_text(
        self,
        text: TextId | WindowCaption | None = None,
        *,
        num_lf: int,
        start_lf: int | None = None,
    ) -> TextEntry:
        """Resolve `text` for a `num_lf`-frame window and return a `TextEntry` whose keys are
        re-anchored to `start_lf` (default: `self.frames_seen`)."""
        with self.model.exclusive():
            self._require_reset()
            if (
                not isinstance(num_lf, int)
                or isinstance(num_lf, bool)
                or not 1 <= num_lf <= self.model.config.max_prediction_lf
            ):
                raise ValueError(
                    f"num_lf must be an int in [1, {self.model.config.max_prediction_lf}], got {num_lf!r}"
                )
            anchor = self.frames_seen if start_lf is None else start_lf
            if not isinstance(anchor, int) or isinstance(anchor, bool) or anchor < 0:
                raise ValueError(f"start_lf must be a nonnegative int, got {anchor!r}")
            self.require_position(anchor + num_lf)
            entry = self.model._window_entry(text, num_lf=num_lf, name="text")
            keys = reanchored_keys(
                entry,
                start_lf=anchor,
                rope=self.model.net.generator.trunk.rope,
                position_units_per_lf=self.model.geometry.position_units_per_lf,
            )
            return TextEntry(
                kind="window",
                layer_kv=[(key, value) for key, (_stored_k, value) in zip(keys, entry.layer_kv, strict=True)],
                n_tokens=entry.n_tokens,
                anchor_lf=anchor,
                num_lf=num_lf,
                caption=entry.caption,
            )

    def close(self) -> None:
        """Give the session's segment back to the model. The session cannot be used afterwards."""
        if not self.closed:
            for cache in self._caches:
                with torch.inference_mode(cache.slot_frame.is_inference()):
                    cache.clear()
            self.model._segment_versions[self.segment] = self.version
            self.model._sessions.pop(self.segment, None)
            self.closed = True

    # ===========================================================================================
    # Internals.
    # ===========================================================================================
    def require_position(self, end_lf: int) -> None:
        """Every latent frame in `[0, end_lf)` must stay inside the fp32 position range."""
        units = self.model.geometry.position_units_per_lf
        if end_lf > 0 and (end_lf - 1) * units > MAX_POSITION_UNITS:
            limit = int(MAX_POSITION_UNITS // units) + 1
            raise RuntimeError(
                f"latent frame {end_lf - 1} lies beyond the position range of one stream ({limit} latent frames); "
                "call reset() to start a new stream"
            )

    def _require_open(self) -> None:
        if self.closed:
            raise RuntimeError("the session was closed")

    def _require_reset(self) -> None:
        self._require_open()
        if self._global is None:
            raise RuntimeError("reset() the session before observing, planning or decoding")

    def _global_entry(self, text: TextId | GlobalCaption | None) -> TextEntry:
        bank = self.model.text_bank
        if text is None:
            text = GlobalCaption()
        if isinstance(text, GlobalCaption):
            stored = bank.stored_id("global", text)
            return bank.entry(stored) if stored is not None else bank.encode_global(text)
        if not isinstance(text, TextId):
            raise TypeError(f"global_text must be a TextId, GlobalCaption, or None, got {type(text).__name__}")
        entry = bank.entry(text)
        if entry.kind != "global":
            raise ValueError(f"global_text is a {entry.kind} caption; a session's stream reads a global caption")
        return entry

    def _latents_of_stream(
        self,
        frames: Tensor,
        *,
        start: int,
        commit: bool,
        encode_stream: WanEncodeStream | None,
        stream_at_zero: bool,
    ) -> tuple[Tensor, WanEncodeStream | None]:
        """Validate `frames` and return `(fp32 [n, h, w, C] latents, next_encode_stream)`."""
        if not isinstance(frames, Tensor):
            raise TypeError(f"frames must be a torch.Tensor, got {type(frames).__name__}")
        config, geometry = self.model.config, self.model.geometry
        device = self.model.device
        if frames.dtype == torch.uint8:
            stride = geometry.temporal_stride
            height, width = config.frame_hw
            if frames.ndim != 4 or frames.shape[1:] != (height, width, 3) or frames.shape[0] < 1:
                raise ValueError(
                    f"pixel frames must be uint8 [T, {height}, {width}, 3], got {[*frames.shape]} {frames.dtype}"
                )
            if frames.device.type != "cpu" and frames.device != device:
                raise ValueError(f"pixel frames on {frames.device}, expected CPU or {device}")
            lead = 1 if stream_at_zero else 0
            if (frames.shape[0] - lead) % stride != 0:
                expected = f"1 + {stride}n" if lead else f"{stride}n"
                where = "at its start" if lead else "after its first frame"
                raise ValueError(f"{frames.shape[0]} pixel frames: a stream takes {expected} frames {where}")
            if start != self.frames_seen and start != 0:
                raise ValueError("pixels are encoded as the continuation of the stream: start_lf must be the present")
            if encode_stream is None:
                raise RuntimeError("this stream was fed latents: its pixel encoder did not follow it")
            stream = encode_stream.fork()
            latents = stream.update(frames)
            next_stream = stream if commit else None
        elif frames.is_floating_point():
            latent_shape = (*geometry.latent_hw, geometry.latent_channels)
            if frames.ndim != 4 or frames.shape[1:] != latent_shape or frames.shape[0] < 1:
                raise ValueError(
                    f"latent frames must be floating [n, {latent_shape}], got {[*frames.shape]} {frames.dtype}"
                )
            if frames.device != device:
                raise ValueError(f"latent frames on {frames.device}, model on {device}")
            latents = frames.to(dtype=torch.float32).contiguous()
            next_stream = None
        else:
            raise TypeError(f"frames must be uint8 pixels or floating latents, got {frames.dtype}")
        if not torch.isfinite(latents).all():
            raise ValueError("the observed latents are not finite")
        return latents, next_stream

    def _build_clean_chunk_layout(self, *, first_lf: int, n_lf: int) -> CleanLayout:
        model, geometry = self.model, self.model.geometry
        if len(self._caches) > 1:
            assert torch.equal(self._caches[0].slot_frame, self._caches[1].slot_frame), "main and guide caches diverged"
        return build_clean_layout(
            first_lf=first_lf,
            n_lf=n_lf,
            stream_window_lf=model.config.stream_window_lf,
            history_key_lf=self._caches[0].key_frame(),
            text_key_route=self._global_route,
            grid_hw=geometry.grid_hw,
            position_units_per_lf=geometry.position_units_per_lf,
            policy=geometry.policy,
            query_tokens=geometry.clean_query_tokens,
        )

    def _clean_forward(
        self, net_index: int, latents: Tensor, layout: CleanLayout, *, compute_nll: bool
    ) -> tuple[list[tuple[Tensor, Tensor]], Tensor | None]:
        """One chunk through one net. -> `(layer_kv, per_lf_sum | None)`."""
        model, geometry = self.model, self.model.geometry
        net, cache = model.nets[net_index], self._caches[net_index]
        n_lf = int(latents.shape[0])
        x = torch.zeros(geometry.clean_query_tokens, model.patch_dim, dtype=torch.float32, device=model.device)
        x[: layout.n_real_tokens] = patchify(latents).flatten(0, 1)  # [n_lf * tokens_per_lf, patch_dim]
        zeros = torch.zeros(geometry.clean_query_tokens, dtype=torch.float32, device=model.device)
        global_kv = model._load_clean_text(self._global)
        hidden, layer_kv = net(
            x_t=x,
            pos=layout.positions,
            t=zeros[:, None],  # clean: diffusion time 0 and no time embedding
            noisy_mask=zeros,
            attn_mask=layout.self_mask,
            cross_kvs=((cache.layer_kv, layout.history_mask), (global_kv, layout.text_mask)),
            return_kv=True,
            activation_checkpointing=False,
        )
        if not compute_nll:
            return layer_kv, None
        # The head runs over the whole fixed axis (one static shape); only the chunk's rows are read.
        coefficients = net.likelihood_head(hidden)[: layout.n_real_tokens]  # [n_real, num_basis] fp32
        if not torch.isfinite(coefficients).all():
            raise RuntimeError("the likelihood head returned non-finite coefficients")
        per_lf_sum = coefficients.double().view(n_lf, geometry.tokens_per_lf, -1).sum(dim=1)  # [n_lf, num_basis]
        return layer_kv, per_lf_sum

    def _readout(self, per_chunk: list[Tensor], start: int) -> LikelihoodReadout:
        per_lf = torch.cat(per_chunk)  # [n_lf, num_basis] fp64
        skip = 1 if start == 0 else 0  # latent frame 0 of a stream is context only
        return LikelihoodReadout(
            first_lf=start + skip,
            coefficient_sum=per_lf[skip:],
            tokens_per_lf=self.model.geometry.tokens_per_lf,
            patch_dim=self.model.patch_dim,
            curve=self.model.nets[0].likelihood_head.curve,
        )

    @staticmethod
    def _restore(snapshots: list) -> None:
        for cache, snapshot in reversed(snapshots):
            cache.restore(snapshot)
