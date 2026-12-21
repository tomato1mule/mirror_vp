# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import json
import os
import socket
import time
import uuid
from collections.abc import Callable, Iterator

BLOCK_VIDEOS = 16  # videos per claim: one block keeps a worker busy for minutes, not hours
VISIT_STRIDE = 13  # rotation between workers' visiting orders; coprime to most block counts


def read_index(path: str) -> list[tuple[str, str]]:
    """`(shard, stem)` per line of an `index.jsonl` written by `index.py`, in file order."""
    with open(path) as fh:
        return [(r["shard"], r["stem"]) for r in map(json.loads, fh) if r]


def write_json_atomic(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}.{uuid.uuid4().hex[:8]}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh)
    os.replace(tmp, path)


def visit_order(worker_id: int, n_blocks: int) -> list[int]:
    return [(worker_id * VISIT_STRIDE + i) % n_blocks for i in range(n_blocks)]


class Claim:
    """A held claim on one block. `heartbeat()` renews it and reports whether it is still held."""

    def __init__(self, claim_dir: str, block_id: int, generation: int):
        self.claim_dir, self.block_id, self.generation = claim_dir, block_id, generation
        self.path = _claim_path(claim_dir, block_id, generation)

    def heartbeat(self) -> bool:
        if os.path.exists(_claim_path(self.claim_dir, self.block_id, self.generation + 1)):
            return False  # declared dead while it was slow; the newer holder owns the block
        os.utime(self.path)
        return True


def _claim_path(claim_dir: str, block_id: int, generation: int) -> str:
    return os.path.join(claim_dir, f"block_{block_id:06d}.g{generation}")


def _create(claim_dir: str, block_id: int, generation: int) -> Claim | None:
    try:
        fd = os.open(_claim_path(claim_dir, block_id, generation), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return None
    os.write(fd, f"{socket.gethostname()}:{os.getpid()}\n".encode())
    os.close(fd)
    return Claim(claim_dir, block_id, generation)


def try_claim(claim_dir: str, block_id: int, ttl_s: float) -> Claim | None:
    """Claim `block_id`, taking it over if its newest claim is older than `ttl_s`; None if held."""
    os.makedirs(claim_dir, exist_ok=True)
    generation = 0
    while os.path.exists(_claim_path(claim_dir, block_id, generation + 1)):
        generation += 1
    try:
        age_s = time.time() - os.stat(_claim_path(claim_dir, block_id, generation)).st_mtime
    except FileNotFoundError:
        return _create(claim_dir, block_id, generation)
    if age_s < ttl_s:
        return None
    return _create(claim_dir, block_id, generation + 1)


def claimed_blocks(
    entries: list[tuple[str, str]],
    claim_dir: str,
    worker_id: int,
    ttl_s: float,
    is_pending: Callable[[str, str], bool],
) -> Iterator[tuple[Claim, list[tuple[str, str]]]]:
    """Yield `(claim, pending videos)` for every block this worker wins, in its visiting order.

    The caller calls `claim.heartbeat()` after each unit of work and abandons the block when it
    returns False.
    """
    n_blocks = -(-len(entries) // BLOCK_VIDEOS)
    order = visit_order(worker_id, n_blocks)
    tried: set[int] = set()  # claim each block at most once per run so a corrupt video never livelocks
    # Repeat sweeps while this worker still wins blocks so peers' expired leases are reclaimed
    # within the same run instead of waiting for a relaunch.
    while True:
        won = 0
        for block_id in order:
            if block_id in tried:
                continue
            block = entries[block_id * BLOCK_VIDEOS : (block_id + 1) * BLOCK_VIDEOS]
            todo = [(shard, stem) for shard, stem in block if is_pending(shard, stem)]
            if not todo:
                continue
            claim = try_claim(claim_dir, block_id, ttl_s)
            if claim is not None:
                tried.add(block_id)
                won += 1
                yield claim, todo
        if won == 0:
            return


def worker_id_from_env() -> int:
    """`WORKER_ID` as set by the launcher; a process id otherwise, so two bare workers differ."""
    return int(os.environ.get("WORKER_ID") or os.getpid() % 997)
