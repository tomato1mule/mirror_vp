# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

from dataclasses import dataclass

import torch
from torch import Tensor

EMPTY = -1  # `slot_frame` sentinel for empty slots and block-alignment tail rows


@dataclass(frozen=True)
class KvSnapshot:
    rows: Tensor  # (n_frames * tokens_per_frame,) int64: row indices overwritten by the write
    layer_kv: list[tuple[Tensor, Tensor]]  # per layer: replaced (k, v) of (len(rows), kv_heads, head_dim)
    slots: Tensor  # (n_frames,) int64: slot indices overwritten by the write
    slot_frame: Tensor  # (n_frames,) int32: previous logical frame IDs in those slots


@dataclass
class RollingKvCache:
    """Modulo-addressed frame ring buffer (`frame f -> slot f % n_slots`) with optional block-alignment
    tail padding (`capacity_tokens >= n_slots * tokens_per_frame`). Tail rows stay `EMPTY` (-1) in
    `key_frame()` and are never written. Keys are stored post-norm and post-RoPE."""

    layer_kv: list[tuple[Tensor, Tensor]]  # per layer: (k, v) each of (capacity_tokens, kv_heads, head_dim)
    slot_frame: Tensor  # (n_slots,) int32: logical frame stored in each slot, or EMPTY (-1)
    tokens_per_frame: int

    @property
    def n_layers(self) -> int:
        return len(self.layer_kv)

    @property
    def n_slots(self) -> int:
        return int(self.slot_frame.shape[0])

    @property
    def capacity_tokens(self) -> int:
        return int(self.layer_kv[0][0].shape[0])

    @property
    def device(self) -> torch.device:
        return self.slot_frame.device

    @property
    def dtype(self) -> torch.dtype:
        return self.layer_kv[0][0].dtype

    @classmethod
    def allocate(
        cls,
        *,
        n_layers: int,
        n_slots: int,
        tokens_per_frame: int,
        capacity_tokens: int,
        kv_heads: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> "RollingKvCache":
        shape = (capacity_tokens, kv_heads, head_dim)
        return cls(
            layer_kv=[
                (torch.zeros(shape, dtype=dtype, device=device), torch.zeros(shape, dtype=dtype, device=device))
                for _ in range(n_layers)
            ],
            slot_frame=torch.full((n_slots,), EMPTY, dtype=torch.int32, device=device),
            tokens_per_frame=tokens_per_frame,
        )

    @classmethod
    def over(
        cls, layer_kv: list[tuple[Tensor, Tensor]], slot_frame: Tensor, *, tokens_per_frame: int
    ) -> "RollingKvCache":
        """Wrap views into caller-allocated storage (e.g., one session's slice of a shared KV arena)."""
        return cls(layer_kv=layer_kv, slot_frame=slot_frame, tokens_per_frame=tokens_per_frame)

    def __post_init__(self):
        assert self.layer_kv, "a cache needs at least one layer"
        assert self.tokens_per_frame >= 1, f"tokens_per_frame={self.tokens_per_frame}"
        assert self.slot_frame.ndim == 1 and self.slot_frame.dtype == torch.int32, (
            f"slot_frame must be [n_slots] int32, got {[*self.slot_frame.shape]} {self.slot_frame.dtype}"
        )
        shape = self.layer_kv[0][0].shape
        assert len(shape) == 3 and shape[0] >= self.n_slots * self.tokens_per_frame, (
            f"keys {[*shape]} cannot hold {self.n_slots} slots of {self.tokens_per_frame} tokens"
        )
        dtype = self.layer_kv[0][0].dtype
        for layer, (key, value) in enumerate(self.layer_kv):
            assert key.shape == shape and value.shape == shape, (
                f"layer {layer}: k {[*key.shape]}, v {[*value.shape]}, expected {[*shape]}"
            )
            assert key.device == value.device == self.device, (
                f"layer {layer} on {key.device} / {value.device}, slot_frame on {self.device}"
            )
            assert key.dtype == value.dtype == dtype, (
                f"layer {layer}: k {key.dtype}, v {value.dtype}, expected {dtype}"
            )

    def key_frame(self) -> Tensor:
        """Return `(capacity_tokens,)` int32 logical frame ID per row (`EMPTY = -1` on empty slots and tail)."""
        out = torch.full((self.capacity_tokens,), EMPTY, dtype=torch.int32, device=self.device)
        out[: self.n_slots * self.tokens_per_frame] = self.slot_frame.repeat_interleave(self.tokens_per_frame)
        return out

    def write(self, staged: list[tuple[Tensor, Tensor]], *, first_frame: int, n_frames: int) -> None:
        """Write logical frames `first_frame .. first_frame + n_frames - 1` from the leading
        `n_frames * tokens_per_frame` rows of `staged` (per layer `(k, v)` of `(>= n_rows, kv_heads, head_dim)`)."""
        rows, slots = self._destination(first_frame, n_frames)
        n_rows = rows.shape[0]
        assert len(staged) == self.n_layers, f"{len(staged)} staged layers for a cache of {self.n_layers}"
        for layer, ((source_k, source_v), (key, value)) in enumerate(zip(staged, self.layer_kv, strict=True)):
            assert source_k.shape[0] >= n_rows and source_k.shape[1:] == key.shape[1:], (
                f"layer {layer}: staged k {[*source_k.shape]} cannot supply [{n_rows}, {[*key.shape[1:]]}]"
            )
            assert source_v.shape == source_k.shape, (
                f"layer {layer}: staged k {[*source_k.shape]}, v {[*source_v.shape]}"
            )
            assert source_k.device == key.device and source_k.dtype == key.dtype, (
                f"layer {layer}: staged k {source_k.device} {source_k.dtype}, cache {key.device} {key.dtype}"
            )
            assert source_v.device == value.device and source_v.dtype == value.dtype, (
                f"layer {layer}: staged v {source_v.device} {source_v.dtype}, cache {value.device} {value.dtype}"
            )
        for (source_k, source_v), (key, value) in zip(staged, self.layer_kv, strict=True):
            key.index_copy_(0, rows, source_k[:n_rows])
            value.index_copy_(0, rows, source_v[:n_rows])
        frames = torch.arange(first_frame, first_frame + n_frames, dtype=torch.int32, device=self.device)
        self.slot_frame.index_copy_(0, slots, frames)

    def snapshot(self, *, first_frame: int, n_frames: int) -> KvSnapshot:
        """Clone the rows and `slot_frame` entries that `write(..., first_frame, n_frames)` will overwrite."""
        rows, slots = self._destination(first_frame, n_frames)
        return KvSnapshot(
            rows=rows,
            layer_kv=[(key.index_select(0, rows), value.index_select(0, rows)) for key, value in self.layer_kv],
            slots=slots,
            slot_frame=self.slot_frame.index_select(0, slots),
        )

    def restore(self, snapshot: KvSnapshot) -> None:
        """Undo a write from `snapshot` (restore multiple snapshots in LIFO order)."""
        assert len(snapshot.layer_kv) == self.n_layers, f"{len(snapshot.layer_kv)} layers for {self.n_layers}"
        for (saved_k, saved_v), (key, value) in zip(snapshot.layer_kv, self.layer_kv, strict=True):
            key.index_copy_(0, snapshot.rows, saved_k)
            value.index_copy_(0, snapshot.rows, saved_v)
        self.slot_frame.index_copy_(0, snapshot.slots, snapshot.slot_frame)

    def clear(self) -> None:
        self.slot_frame.fill_(EMPTY)

    def _destination(self, first_frame: int, n_frames: int) -> tuple[Tensor, Tensor]:
        """-> `(rows (n_frames * tokens_per_frame,), slots (n_frames,))`, both int64."""
        assert first_frame >= 0 and 1 <= n_frames <= self.n_slots, (
            f"first_frame={first_frame}, n_frames={n_frames} for a cache of {self.n_slots} slots"
        )
        frames = torch.arange(first_frame, first_frame + n_frames, dtype=torch.int64, device=self.device)
        slots = frames.remainder(self.n_slots)  # (n_frames,) int64
        token = torch.arange(self.tokens_per_frame, dtype=torch.int64, device=self.device)
        rows = (slots[:, None] * self.tokens_per_frame + token[None]).flatten()  # (n_frames * tokens_per_frame,) int64
        return rows, slots
