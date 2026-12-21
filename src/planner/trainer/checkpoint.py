# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

# Sharded DCP checkpoint storage notes:
#   - When `full_precision=False`, trunk tensors (weights, EMA, Adam moments) with `ndim >= 1` outside the
#     fp32 I/O islands (`patch_proj_in`, `time_embedder`, `velocity_head`, `likelihood_head`) are saved as
#     fresh bf16 copies without mutating live fp32 masters. 0-dim fp32 tensors MUST stay fp32 because fused
#     AdamW `step` counters have spacing 64 in bf16 around 1e4 and would stall.
#   - DCP writes `.metadata` last, so a `step_*` directory without `.metadata` is an incomplete save;
#     `latest.txt` is updated via atomic rename only after all ranks finish.

import contextlib
import json
import os
import re
import shutil
import traceback
from pathlib import Path
from typing import Any

import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint._nested_dict import flatten_state_dict

from ..net import assert_no_tensor_subclasses, cast_fp32_to_bf16, save_flat

STATE_KEYS = ("net", "ema", "optimizer", "scheduler", "run")
POINTER = "latest.txt"
MANIFEST = "manifest.json"
_STEP_DIR = re.compile(r"step_(\d{8})")
_RANK_KEY = re.compile(r"rank_\d{5}")


def rank_key(rank: int) -> str:
    return f"rank_{rank:05d}"


def step_dir_name(step: int) -> str:
    return f"step_{step:08d}"


def is_complete(path: Path) -> bool:
    return (Path(path) / ".metadata").is_file()


def saved_keys(path) -> set[str]:
    """Flattened keys present in a step directory's `.metadata`."""
    return set(dcp.FileSystemReader(str(path)).read_metadata().state_dict_metadata)


class CheckpointStore:
    def __init__(
        self,
        job_dir,
        *,
        rank: int,
        world_size: int,
        keep_every: int = 0,
        full_precision: bool = True,
    ):
        """`keep_every`: besides the latest, keep the steps that are multiples of it (0 keeps
        only the latest)."""
        if not isinstance(keep_every, int) or isinstance(keep_every, bool) or keep_every < 0:
            raise ValueError(f"keep_every must be a nonnegative integer, got {keep_every!r}")
        self.job_dir = Path(job_dir)
        self.root = self.job_dir / "checkpoints"
        self.rank = rank
        self.world_size = world_size
        self.keep_every = keep_every
        self.full_precision = full_precision

    # ===========================================================================================
    # Training checkpoints.
    # ===========================================================================================
    def save(self, step: int, state: dict[str, Any], rank_payload: bytes) -> Path:
        """Write every rank's shards of `state` and this rank's blob; then, on rank 0, the latest
        pointer and the retention. COLLECTIVE."""
        _check_state_keys(state)
        if not isinstance(rank_payload, bytes):
            raise TypeError(f"rank_payload must be bytes, got {type(rank_payload).__name__}")
        target = self.root / step_dir_name(step)
        payload = {**state, rank_key(self.rank): rank_payload}
        assert_no_tensor_subclasses(payload)
        self.root.mkdir(parents=True, exist_ok=True)
        with _unmask_dcp_exceptions():
            stored = payload if self.full_precision else cast_fp32_to_bf16(payload)
            dcp.save(stored, storage_writer=dcp.FileSystemWriter(str(target), thread_count=2))
        if dist.is_initialized():
            dist.barrier()
        if self.rank == 0:
            _write_atomically(self.root / POINTER, target.name + "\n")
            _prune(self.root, keep_step=step, keep_every=self.keep_every)
        return target

    def latest(self) -> Path | None:
        """The step directory the pointer names when it is complete, else the newest complete one."""
        pointer = self.root / POINTER
        if pointer.is_file():
            name = pointer.read_text().strip()
            if _STEP_DIR.fullmatch(name) and is_complete(self.root / name):
                return self.root / name
        complete = [
            (int(match.group(1)), path)
            for path in self.root.glob("step_*")
            if (match := _STEP_DIR.fullmatch(path.name)) is not None and is_complete(path)
        ]
        return max(complete)[1] if complete else None

    def load(self, path, destination: dict[str, Any], *, allow_world_size_change: bool = False) -> bytes | None:
        """Fill `destination` in place from the checkpoint at `path` and return this rank's blob.

        `destination` carries the `STATE_KEYS` as correctly shaped and sharded fp32 tensors (the
        trainer's live state dicts, which DCP fills in place). Its flattened key set must equal the
        checkpoint's exactly. By default (`allow_world_size_change=False`), the checkpoint must hold
        one blob for every rank of the current world; when `allow_world_size_change=True` and the
        saved world size differs, DCP reshards `STATE_KEYS` across the new world and this method
        returns `None` so the caller can deterministically reseed per-rank RNGs for the resumed step.
        COLLECTIVE."""
        _check_state_keys(destination)
        path = Path(path)
        if not is_complete(path):
            raise ValueError(f"{path} is not a complete checkpoint (no .metadata)")
        on_disk = saved_keys(path)
        rank_keys = {key for key in on_disk if _RANK_KEY.fullmatch(key)}
        expected_rank_keys = {rank_key(rank) for rank in range(self.world_size)}
        same_world = rank_keys == expected_rank_keys
        if not same_world:
            contiguous_saved = bool(rank_keys) and rank_keys == {rank_key(rank) for rank in range(len(rank_keys))}
            if not allow_world_size_change or not contiguous_saved:
                raise ValueError(
                    f"{path} holds run states for {len(rank_keys)} ranks, the world has {self.world_size}: "
                    "the checkpoint is incomplete or the world size changed"
                )
        expected, _ = flatten_state_dict(destination)
        missing = sorted(set(expected) - on_disk)
        unexpected = sorted(on_disk - rank_keys - set(expected))
        if missing or unexpected:
            raise ValueError(
                f"{path} does not match the trainer's state: missing={missing[:8]}, unexpected={unexpected[:8]}"
            )
        request = {**destination, rank_key(self.rank): b""} if same_world else dict(destination)
        with _unmask_dcp_exceptions():
            dcp.load(request, storage_reader=dcp.FileSystemReader(str(path)))
        for key in STATE_KEYS:
            destination[key] = request[key]
        return request[rank_key(self.rank)] if same_world else None

    def write_manifest(self, manifest: dict[str, Any]) -> None:
        """Rank 0 writes `<job_dir>/manifest.json` (JSON-serializable plain values) atomically."""
        if self.rank == 0:
            self.job_dir.mkdir(parents=True, exist_ok=True)
            _write_atomically(self.job_dir / MANIFEST, json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    # ===========================================================================================
    # Flat export.
    # ===========================================================================================
    def export(self, path, *, config: dict, state: dict, meta: dict) -> Path | None:
        """Rank 0 writes the flat file from an ALREADY gathered `state`; every rank waits for it.
        COLLECTIVE. Stored in bf16 unless the store keeps full precision."""
        path = Path(path)
        if self.rank == 0:
            save_flat(path, config=config, state=state, meta=meta, full_precision=self.full_precision)
        if dist.is_initialized():
            dist.barrier()
        return path if self.rank == 0 else None


# ===============================================================================================
# Internals.
# ===============================================================================================
def _check_state_keys(state: dict) -> None:
    if sorted(state) != sorted(STATE_KEYS):
        raise ValueError(f"checkpoint state must have exactly the keys {STATE_KEYS}, got {sorted(state)}")


def _write_atomically(path: Path, text: str) -> None:
    """Write to a temporary sibling, flush it to disk, then rename over `path`: a reader sees the
    old content or the new, never a partial file."""
    temporary = path.with_name(f".{path.name}.tmp")
    with open(temporary, "w") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _prune(root: Path, *, keep_step: int, keep_every: int) -> None:
    """Delete every step directory except `keep_step` and the multiples of `keep_every`."""
    if keep_every < 0:
        raise ValueError(f"keep_every must be non-negative, got {keep_every}")
    for path in root.glob("step_*"):
        match = _STEP_DIR.fullmatch(path.name)
        if match is None:
            continue
        step = int(match.group(1))
        if step == keep_step or (keep_every > 0 and step % keep_every == 0):
            continue
        # Remove the completeness marker FIRST so an interrupted delete never leaves a partial
        # directory looking complete to `is_complete()`.
        with contextlib.suppress(FileNotFoundError):
            (path / ".metadata").unlink()
        shutil.rmtree(path, ignore_errors=True)


@contextlib.contextmanager
def _unmask_dcp_exceptions():
    """Print the TRUE rank-local exception before DCP wraps it.

    When any rank raises during save or load planning, DCP gathers the wrapped exception, and the
    gather fails pickling the traceback (`cannot pickle code objects`), masking the real error. The
    usual real cause is an incomplete checkpoint. This wraps DCP's private `_wrap_exception` for
    the duration of the call so the original prints first."""
    import torch.distributed.checkpoint.utils as dcp_utils

    original_wrap_exception = getattr(dcp_utils, "_wrap_exception", None)
    if original_wrap_exception is None:
        yield
        return

    def print_then_wrap(exc: BaseException):
        print(f"[mirror_vp.checkpoint] rank-local exception (unmasked): {exc!r}", flush=True)
        traceback.print_exception(exc)
        return original_wrap_exception(exc)

    dcp_utils._wrap_exception = print_then_wrap
    try:
        yield
    finally:
        dcp_utils._wrap_exception = original_wrap_exception
