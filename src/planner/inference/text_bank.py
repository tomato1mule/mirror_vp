# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import gc
import warnings
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

from ...adapters.cosmos3.config import MROPE_TEXT_VIDEO_MARGIN
from ...adapters.cosmos3.reasoner import Reasoner
from ...adapters.cosmos3.tokenizer import FILLER_TOKEN_ID, Cosmos3Tokenizer
from ...core.attention.flex import FlexMask
from ...core.rope import RoPE
from ..captions import GlobalCaption, WindowCaption
from ..prompts import global_prompt_text, window_prompt_text
from .config import InferenceConfig, InferenceGeometry
from .masks import make_caption_causal_mask_fn

# Window captions depend on `num_lf` (duration metadata) and are encoded once at `WINDOW_ANCHOR_LF = 1`
# with end-anchored temporal mRoPE (`last_token_t = anchor_t - MROPE_TEXT_VIDEO_MARGIN - 1`, spatial
# coords `0 .. n_tokens - 1`); `reanchored_keys` shifts cached keys to any plan's `start_lf` via a single
# relative RoPE rotation. Call `release_encoder()` after populating the bank to free the frozen Reasoner.
WINDOW_ANCHOR_LF = 1  # where a window caption is encoded; a plan re-anchors it to its own start
_COMPILE = {"fullgraph": True, "dynamic": False}

TextKind = Literal["global", "window"]


@dataclass(frozen=True)
class TextId:
    """The handle of a stored caption. Only meaningful to the bank that issued it."""

    kind: TextKind
    index: int
    bank_id: int | None = None


@dataclass(frozen=True)
class TextEntry:
    """One encoded caption."""

    kind: TextKind
    layer_kv: list[tuple[Tensor, Tensor]]  # per layer: [n_tokens, kv_heads, head_dim]
    n_tokens: int
    anchor_lf: int  # the latent frame the caption describes, as encoded
    num_lf: int | None  # a window caption: the window length it states
    caption: GlobalCaption | WindowCaption  # the caption as the caller wrote it


class TextBank:
    @property
    def encoder_resident(self) -> bool:
        return self._reasoner is not None

    def __init__(
        self,
        reasoner: Reasoner,
        tokenizer: Cosmos3Tokenizer,
        *,
        config: InferenceConfig,
        geometry: InferenceGeometry,
    ):
        """`reasoner`: the frozen reasoner, on the device the entries will live on; it is compiled
        here (fullgraph, static). `tokenizer`: its tokenizer."""
        self.config, self.geometry = config, geometry
        self._reasoner: Reasoner | None = reasoner.requires_grad_(False).eval().compile_modules(**_COMPILE)
        self._tokenizer: Cosmos3Tokenizer | None = tokenizer
        self._entries: list[TextEntry] = []
        self._ids: dict[tuple, TextId] = {}

    # ===========================================================================================
    # Stored captions.
    # ===========================================================================================
    def add_global(self, caption: GlobalCaption = GlobalCaption()) -> TextId:
        """Encode and keep a global caption. Adding the same caption again returns the same id."""
        return self._add(("global", caption), lambda: self.encode_global(caption))

    def add_window(self, caption: WindowCaption = WindowCaption(), *, num_lf: int) -> TextId:
        """Encode and keep the caption of a `num_lf`-frame window."""
        return self._add(("window", caption, num_lf), lambda: self.encode_window(caption, num_lf=num_lf))

    def entry(self, text_id: TextId) -> TextEntry:
        if (
            not isinstance(text_id, TextId)
            or (text_id.bank_id is not None and text_id.bank_id != id(self))
            or not 0 <= text_id.index < len(self._entries)
        ):
            raise ValueError(f"{text_id!r} was not issued by this text bank")
        entry = self._entries[text_id.index]
        if entry.kind != text_id.kind:
            raise ValueError(f"{text_id!r} names a {entry.kind} caption")
        return entry

    def stored_id(self, *key) -> TextId | None:
        """The id a caption was stored under, if it was: `("global", caption)` or
        `("window", caption, num_lf)`."""
        return self._ids.get(key)

    def release_encoder(self, *, window_num_lfs: Sequence[int] = ()) -> None:
        """Drop the reasoner. Stored entries stay usable; captions that were never added do not.

        Pre-caches the default metadata-only `GlobalCaption()` (and `WindowCaption()` for each
        length in `window_num_lfs`) before dropping the reasoner so bare `session.reset()` and
        metadata-only plans at those window lengths keep working afterwards.

        The memory returns to the allocator HERE, before whatever is loaded next, only when the bank
        holds the last reference: an application drops its own reference to the reasoner first
        (`del reasoner` right after building the bank). A reasoner that is still alive afterwards is
        reported, because it then stays allocated under the generator until the last reference
        happens to go."""
        if self._reasoner is not None:
            self.add_global(GlobalCaption())
            for num_lf in window_num_lfs:
                self.add_window(WindowCaption(), num_lf=num_lf)
        witness = weakref.ref(self._reasoner) if self._reasoner is not None else None
        self._reasoner = None
        self._tokenizer = None
        gc.collect()  # a compiled module refers to itself: without a collection it outlives its last reference
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        if witness is not None and witness() is not None:
            warnings.warn(
                "TextBank.release_encoder(): the reasoner is still referenced outside the bank, so its memory is "
                "not returned yet. Drop the application's reference to it (`del reasoner`) before releasing.",
                RuntimeWarning,
                stacklevel=2,
            )

    # ===========================================================================================
    # Encoding (needs the resident reasoner).
    # ===========================================================================================
    @torch.no_grad()
    def encode_global(self, caption: GlobalCaption) -> TextEntry:
        """A global caption, stating the advertised clip duration and describing latent frame 0."""
        if not isinstance(caption, GlobalCaption):
            raise TypeError(f"caption must be a GlobalCaption, got {type(caption).__name__}")
        text = global_prompt_text(
            caption,
            duration_s=self.geometry.temporal_stride * self.geometry.advertised_clean_lf / self.config.fps,
            frame_hw=self.config.frame_hw,
            fps=self.config.fps,
        )
        return self._encode(text, kind="global", anchor_lf=0, num_lf=None, caption=caption)

    @torch.no_grad()
    def encode_window(self, caption: WindowCaption, *, num_lf: int) -> TextEntry:
        """The caption of a `num_lf`-frame window, describing latent frame `WINDOW_ANCHOR_LF`."""
        if not isinstance(caption, WindowCaption):
            raise TypeError(f"caption must be a WindowCaption, got {type(caption).__name__}")
        if not isinstance(num_lf, int) or isinstance(num_lf, bool) or num_lf < 1:
            raise ValueError(f"num_lf must be a positive integer, got {num_lf!r}")
        text = window_prompt_text(
            caption,
            duration_s=self.geometry.temporal_stride * num_lf / self.config.fps,
            frame_hw=self.config.frame_hw,
            fps=self.config.fps,
        )
        return self._encode(text, kind="window", anchor_lf=WINDOW_ANCHOR_LF, num_lf=num_lf, caption=caption)

    def _encode(
        self,
        text: str,
        *,
        kind: TextKind,
        anchor_lf: int,
        num_lf: int | None,
        caption: GlobalCaption | WindowCaption,
    ) -> TextEntry:
        """One prompt alone on the encode axis: rows `[0, n_tokens)`, the rest filler."""
        if self._reasoner is None:
            raise RuntimeError(
                "the bank holds no reasoner (it was released): only captions stored with add_global / add_window "
                "before release_encoder() can be used"
            )
        ids = self._tokenizer.tokenize(text)
        n_tokens = int(ids.numel())
        if n_tokens > self.config.text_block_tokens:
            raise ValueError(
                f"the caption renders to {n_tokens} tokens, a text buffer block holds "
                f"text_block_tokens={self.config.text_block_tokens}; inference does not shorten captions"
            )
        physical = self.geometry.text_encode_tokens
        host = torch.device("cpu")
        token_ids = torch.full((physical,), FILLER_TOKEN_ID, dtype=torch.int64, device=host)
        block_begin = torch.full((physical,), physical, dtype=torch.int32, device=host)
        pos = torch.zeros(physical, 3, dtype=torch.float32, device=host)
        token_ids[:n_tokens] = ids
        block_begin[:n_tokens] = 0
        slot = torch.arange(n_tokens, dtype=torch.float32, device=host)
        # temporal END-anchor: the caption's last token lands exactly MROPE_TEXT_VIDEO_MARGIN + 1
        # units before the latent frame the caption describes.
        anchor = anchor_lf * self.geometry.position_units_per_lf
        pos[:n_tokens, 0] = anchor - MROPE_TEXT_VIDEO_MARGIN + (slot - n_tokens)
        # spatial START-anchor: the 0-based token index (the released diagonal).
        pos[:n_tokens, 1] = slot
        pos[:n_tokens, 2] = slot

        device = self._reasoner.device
        mask = FlexMask.from_mask_fn(
            make_caption_causal_mask_fn(block_begin=block_begin.to(device)),
            q_arr_shape=(physical,),
            kv_arr_shape=(physical,),
            device=device,
            policy=self.geometry.policy,
        )
        layer_kv = self._reasoner.encode_kv(
            token_ids=token_ids.to(device), pos=pos.to(device), attn_mask=mask, activation_checkpointing=False
        )
        # Clone only the caption's own rows so the large transient encode tensor can be freed.
        return TextEntry(
            kind=kind,
            layer_kv=[(key[:n_tokens].clone(), value[:n_tokens].clone()) for key, value in layer_kv],
            n_tokens=n_tokens,
            anchor_lf=anchor_lf,
            num_lf=num_lf,
            caption=caption,
        )

    def _add(self, key: tuple, encode) -> TextId:
        if key not in self._ids:
            entry = encode()
            self._ids[key] = TextId(kind=entry.kind, index=len(self._entries), bank_id=id(self))
            self._entries.append(entry)
        return self._ids[key]


def reanchored_keys(entry: TextEntry, *, start_lf: int, rope: RoPE, position_units_per_lf: float) -> list[Tensor]:
    """The keys of a window entry as if its caption had been encoded for a window starting at
    `start_lf`: every layer's keys rotated by the time offset. Values do not carry positions.

    Stored keys are already rotated by their own positions, and rotations add, so the shift is one
    more rotation by `(start_lf - anchor_lf)` latent frames along the time axis (axis 0)."""
    delta_lf = start_lf - entry.anchor_lf
    keys = [key for key, _value in entry.layer_kv]
    if delta_lf == 0:
        return keys
    device = keys[0].device
    delta = torch.zeros(1, rope.n_axes, dtype=torch.float32, device=device)
    delta[0, 0] = delta_lf * position_units_per_lf
    # `forward` directly: a compiled factory would otherwise specialize a graph for this one-row call.
    rotation = rope.forward(delta)  # cos / sin: [1, n_pairs], one rotation for every row
    return [rotation.forward(key) for key in keys]  # [n_tokens, kv_heads, head_dim], the keys' dtype
