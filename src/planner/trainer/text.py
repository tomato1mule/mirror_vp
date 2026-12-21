# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from ...adapters.cosmos3.config import MROPE_TEXT_VIDEO_MARGIN
from ...adapters.cosmos3.reasoner import Reasoner
from ...adapters.cosmos3.tokenizer import FILLER_TOKEN_ID, Cosmos3Tokenizer
from ...core.attention.flex import FlexMask
from ..captions import GlobalCaption
from ..prompts import global_prompt_text, window_prompt_text
from .geometry import ResolvedAttentionLayout
from .masks import CompositeIdStrides, make_prompt_causal_mask_fn
from .windows import PredictionWindow


# Flat shared-budget text axis across all videos in a step (filler only at the single tail):
#   [ GLOBAL_0 | WINDOW_0,0 | ... | GLOBAL_1 | WINDOW_1,0 | ... | filler ... ]
# When total prompt tokens exceed `max_text_tokens`, whole blocks are demoted in two seeded uniform tiers
# (Tier 1 removes semantic strings while keeping window clocks; Tier 2 removes window clocks; metadata-only
# renders are never dropped). Temporal mRoPE is end-anchored `MROPE_TEXT_VIDEO_MARGIN + 1` units before LF 0
# (global) or `window.start_lf` (window), with 0-based spatial diagonal coordinates.


@dataclass(frozen=True)
class VideoText:
    """What the step's text reads of one video."""

    caption: GlobalCaption
    windows: tuple[PredictionWindow, ...]
    frame_hw: tuple[int, int]  # pixels: the rendered resolution and aspect ratio
    n_clean_lf: int  # the clean stream's latent frames: the duration the global block states


@dataclass(frozen=True)
class TextReceipt:
    """What the text budget did to one step, as raw counts for unbiased corpus aggregation."""

    logical_budget: int
    initial_tokens: int
    final_tokens: int
    global_tokens: int
    window_tokens: int
    n_global_blocks: int
    n_window_blocks: int
    global_semantic_requested: int
    window_semantic_requested: int
    window_time_requested: int
    global_semantic_demoted: int
    window_semantic_demoted: int
    window_time_demoted: int
    global_semantic_discarded_tokens: int
    window_semantic_discarded_tokens: int
    window_time_discarded_tokens: int
    global_semantic_growth_tokens: int
    window_semantic_growth_tokens: int
    window_time_growth_tokens: int

    def counters(self) -> dict[str, float]:
        """Additive telemetry plus denominator-independent per-step utilization metrics.

        Requested/demoted counts deliberately remain raw here. Distributed training first sums
        them over its logging interval and ranks, then calls :func:`pooled_caption_budget_ratios`.
        Averaging ratios produced inside this method would undercount a caption type whenever a
        rank-step requested zero blocks of that type.
        """
        per_video = 1.0 / self.n_global_blocks if self.n_global_blocks else 0.0
        return {
            "global_block_count": float(self.n_global_blocks),
            "window_block_count": float(self.n_window_blocks),
            "global_semantic_requested_count": float(self.global_semantic_requested),
            "window_semantic_requested_count": float(self.window_semantic_requested),
            "window_time_requested_count": float(self.window_time_requested),
            "global_semantic_demoted_count": float(self.global_semantic_demoted),
            "window_semantic_demoted_count": float(self.window_semantic_demoted),
            "window_time_demoted_count": float(self.window_time_demoted),
            "global_tokens_per_video": self.global_tokens * per_video,
            "window_tokens_per_video": self.window_tokens * per_video,
            "discarded_tokens_per_video": (self.initial_tokens - self.final_tokens) * per_video,
            "global_discarded_tokens_per_video": self.global_semantic_discarded_tokens * per_video,
            "window_caption_discarded_tokens_per_video": self.window_semantic_discarded_tokens * per_video,
            "window_time_discarded_tokens_per_video": self.window_time_discarded_tokens * per_video,
            "demotion_growth_tokens_per_video": (
                self.global_semantic_growth_tokens + self.window_semantic_growth_tokens + self.window_time_growth_tokens
            )
            * per_video,
            "overflow_tokens_per_video": max(self.initial_tokens - self.logical_budget, 0) * per_video,
            "overflow_samples": float(self.initial_tokens > self.logical_budget),
            "fill_frac": self.final_tokens / self.logical_budget,
        }


def pooled_caption_budget_ratios(counters: Mapping[str, float]) -> dict[str, float]:
    """Derive authoritative caption-budget ratios from already pooled raw counters.

    ``counters`` may contain sums or means: every ratio uses counters reduced with the same
    weighting, so the common scale cancels. A never-requested type reports zero instead of
    manufacturing a discard event.
    """

    def fraction(numerator_key: str, denominator_key: str) -> float:
        try:
            numerator = float(counters[numerator_key])
            denominator = float(counters[denominator_key])
        except KeyError as error:
            raise KeyError(f"missing pooled caption-budget counter {error.args[0]!r}") from error
        return numerator / denominator if denominator else 0.0

    return {
        "global_semantic_requested_frac": fraction("global_semantic_requested_count", "global_block_count"),
        "window_semantic_requested_frac": fraction("window_semantic_requested_count", "window_block_count"),
        "window_time_requested_frac": fraction("window_time_requested_count", "window_block_count"),
        "global_semantic_demoted_frac": fraction("global_semantic_demoted_count", "global_semantic_requested_count"),
        "window_semantic_demoted_frac": fraction("window_semantic_demoted_count", "window_semantic_requested_count"),
        "window_time_demoted_frac": fraction("window_time_demoted_count", "window_time_requested_count"),
    }


@dataclass(frozen=True)
class TextAxis:
    """The flat text axis of one step, on the host. Every buffer is `[physical_text_tokens, ...]`."""

    token_ids: Tensor  # int64; `FILLER_TOKEN_ID` on the tail
    pos: Tensor  # [physical_text_tokens, 3: (t, h, w)] float32; zeros on the tail
    text_uid: Tensor  # int32: `video * window_uid_stride + block`; -1 on the tail
    block_begin: Tensor  # int32: flat index of the first slot of this slot's block; physical_text_tokens on the tail
    n_tokens: int  # real tokens; the tail starts here


@dataclass(frozen=True)
class TextConditioning:
    """The text of one step as the generator reads it."""

    layer_kv: list[tuple[Tensor, Tensor]]  # per layer: [physical_text_tokens, kv_num_heads, head_dim] bf16
    text_uid: Tensor  # [physical_text_tokens] int32: the key-side routing ids of the cross mask
    receipt: TextReceipt


@dataclass
class _Block:
    video: int  # index of its video in the step
    window: int | None  # None: the video's global block; else the index of its window
    wants_semantics: bool
    wants_clock: bool  # a window's clock; a global resume time belongs to the global semantics
    ids: Tensor  # [length] int64, host: the render in force (as requested, until a demotion replaces it)


class TextConditioner:
    def __init__(
        self,
        reasoner: Reasoner,
        tokenizer: Cosmos3Tokenizer,
        *,
        layout: ResolvedAttentionLayout,
        fps: float,
        temporal_stride: int,
        position_units_per_lf: float,
    ):
        """
        Args:
            reasoner: the frozen reasoner, already on its device; every encode runs there.
            layout: the rank's resolved layout. Its budget's `max_text_tokens` is the step's
                logical text capacity, `physical_text_tokens` the axis the reasoner runs over.
            fps: frames per second of the videos: the rendered `fps` and every duration.
            temporal_stride: pixel frames per latent frame after LF 0 (the video tokenizer's).
            position_units_per_lf: rotary time units between two consecutive latent frames, the
                same value the packer places the video tokens with.
        """
        self.reasoner = reasoner.requires_grad_(False).eval()
        self.tokenizer = tokenizer
        self.layout = layout
        self.strides = CompositeIdStrides.from_budget(layout.budget)
        self.fps = fps
        self.temporal_stride = temporal_stride
        self.position_units_per_lf = position_units_per_lf

    def _render(self, video: VideoText, window: int | None, *, semantics: bool, clock: bool) -> Tensor:
        """The token ids of one block: the global block of `video` (`window=None`) or the block of
        its `window`-th window, with or without the caller's semantic text and clock."""
        if window is None:
            text = global_prompt_text(
                video.caption,
                duration_s=self.temporal_stride * video.n_clean_lf / self.fps,
                frame_hw=video.frame_hw,
                fps=self.fps,
                with_content=semantics,
            )
        else:
            text = window_prompt_text(
                video.windows[window].caption,
                duration_s=self.temporal_stride * video.windows[window].num_lf / self.fps,
                frame_hw=video.frame_hw,
                fps=self.fps,
                with_caption=semantics,
                with_time=clock,
            )
        return self.tokenizer.tokenize(text)

    def lay_out(self, videos: Sequence[VideoText], *, generator: torch.Generator) -> tuple[TextAxis, TextReceipt]:
        """Render every block as requested, demote whole blocks while the step exceeds the text
        budget, pack the blocks on the flat axis and place them. Host only: no network runs.

        `generator` is a host (CPU) generator: the demotion draw is host-side work on integers."""
        assert generator.device.type == "cpu", f"the demotion draw takes a host generator, got one on {generator.device}"
        budget = self.layout.budget.max_text_tokens
        stride = self.strides.window_uid_stride
        self.strides.assert_fit_int32(len(videos))

        blocks: list[_Block] = []
        for index, video in enumerate(videos):
            assert len(video.windows) < stride, f"video {index}: {len(video.windows)} windows do not fit the uid stride"
            caption = video.caption
            wants = any(part is not None for part in (caption.prefix, caption.resume_s, caption.postfix))
            blocks.append(_Block(index, None, wants, False, self._render(video, None, semantics=wants, clock=False)))
            for window_index, window in enumerate(video.windows):
                wants = window.caption.caption is not None
                clock = window.caption.start_s is not None or window.caption.end_s is not None
                ids = self._render(video, window_index, semantics=wants, clock=clock)
                blocks.append(_Block(index, window_index, wants, clock, ids))

        total = initial_tokens = sum(int(block.ids.shape[0]) for block in blocks)
        demoted = {"global": 0, "window": 0, "clock": 0}
        discarded = {"global": 0, "window": 0, "clock": 0}
        growth = {"global": 0, "window": 0, "clock": 0}

        def demote(block: _Block, kind: str, *, clock: bool) -> int:
            """Replace the block's ids by a render without semantics (and without its clock unless
            `clock`); returns the tokens the step lost (negative when the demoted render is longer)."""
            ids = self._render(videos[block.video], block.window, semantics=False, clock=clock)
            token_delta = int(block.ids.shape[0]) - int(ids.shape[0])
            block.ids = ids
            demoted[kind] += 1
            discarded[kind] += max(token_delta, 0)
            growth[kind] += max(-token_delta, 0)
            return token_delta

        # Tier 1: the blocks that requested semantics, in one seeded uniform order.
        semantic = [block for block in blocks if block.wants_semantics]
        if semantic:
            for draw in torch.randperm(len(semantic), generator=generator).tolist():
                if total <= budget:
                    break
                block = semantic[draw]
                total -= demote(block, "global" if block.window is None else "window", clock=block.wants_clock)
        # Tier 2, only if every semantic block is gone and the step still overflows: the window clocks.
        if total > budget:
            clocked = [block for block in blocks if block.wants_clock]
            for draw in torch.randperm(len(clocked), generator=generator).tolist():
                if total <= budget:
                    break
                total -= demote(clocked[draw], "clock", clock=False)

        n_global = len(videos)
        n_window = len(blocks) - n_global
        if total > budget:
            raise ValueError(
                f"metadata-only text floor is {total} tokens, above logical_budget={budget} "
                f"for {n_global} videos / {n_window} windows; increase the configured logical text budget"
            )

        physical = self.layout.physical_text_tokens
        host = torch.device("cpu")
        token_ids = torch.full((physical,), FILLER_TOKEN_ID, dtype=torch.int64, device=host)
        pos = torch.zeros(physical, 3, dtype=torch.float32, device=host)
        text_uid = torch.full((physical,), -1, dtype=torch.int32, device=host)
        block_begin = torch.full((physical,), physical, dtype=torch.int32, device=host)
        cursor = 0
        for block in blocks:  # video-major, a video's global block first and its windows in order
            length = int(block.ids.shape[0])
            rows = slice(cursor, cursor + length)
            token_ids[rows] = block.ids
            text_uid[rows] = block.video * stride + (0 if block.window is None else block.window + 1)
            block_begin[rows] = cursor
            # The global block describes LF 0, a window block its window's first latent frame.
            described_lf = 0 if block.window is None else videos[block.video].windows[block.window].start_lf
            slot = torch.arange(length, dtype=torch.float32, device=host)
            # temporal END-anchor: the block's last token lands exactly MROPE_TEXT_VIDEO_MARGIN + 1
            # units before the latent frame the block describes.
            anchor = described_lf * self.position_units_per_lf
            pos[rows, 0] = anchor - MROPE_TEXT_VIDEO_MARGIN + (slot - length)
            # spatial START-anchor: the 0-based token index (the released diagonal).
            pos[rows, 1] = slot
            pos[rows, 2] = slot
            cursor += length
        assert cursor == total, f"{cursor} tokens laid out, {total} admitted"

        def tokens(*, of_global: bool) -> int:
            return sum(int(block.ids.shape[0]) for block in blocks if (block.window is None) == of_global)

        receipt = TextReceipt(
            logical_budget=budget,
            initial_tokens=initial_tokens,
            final_tokens=total,
            global_tokens=tokens(of_global=True),
            window_tokens=tokens(of_global=False),
            n_global_blocks=n_global,
            n_window_blocks=n_window,
            global_semantic_requested=sum(block.window is None and block.wants_semantics for block in blocks),
            window_semantic_requested=sum(block.window is not None and block.wants_semantics for block in blocks),
            window_time_requested=sum(block.wants_clock for block in blocks),
            global_semantic_demoted=demoted["global"],
            window_semantic_demoted=demoted["window"],
            window_time_demoted=demoted["clock"],
            global_semantic_discarded_tokens=discarded["global"],
            window_semantic_discarded_tokens=discarded["window"],
            window_time_discarded_tokens=discarded["clock"],
            global_semantic_growth_tokens=growth["global"],
            window_semantic_growth_tokens=growth["window"],
            window_time_growth_tokens=growth["clock"],
        )
        axis = TextAxis(token_ids=token_ids, pos=pos, text_uid=text_uid, block_begin=block_begin, n_tokens=cursor)
        return axis, receipt

    @torch.no_grad()
    def encode(self, videos: Sequence[VideoText], *, generator: torch.Generator) -> TextConditioning:
        """This step's whole text axis as the per-layer keys and values the generator reads; what
        the captions leave of the axis is filler, masked out of all attention."""
        axis, receipt = self.lay_out(videos, generator=generator)
        device = self.reasoner.device
        physical = self.layout.physical_text_tokens
        mask = FlexMask.from_mask_fn(
            make_prompt_causal_mask_fn(block_begin=axis.block_begin.to(device)),
            q_arr_shape=(physical,),
            kv_arr_shape=(physical,),
            device=device,
            policy=self.layout.policy,
        )
        layer_kv = self.reasoner.encode_kv(
            token_ids=axis.token_ids.to(device), pos=axis.pos.to(device), attn_mask=mask, activation_checkpointing=False
        )
        return TextConditioning(layer_kv=layer_kv, text_uid=axis.text_uid.to(device), receipt=receipt)
