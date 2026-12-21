# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import hashlib
import io
import random
from collections.abc import Collection, Mapping
from typing import Any

import numpy as np
import torch

VERSION = 1


def stream_seed(seed: int, constant: int, rank: int, *, step: int | None = None) -> int:
    """A 63-bit seed from (seed, constant, rank) (and `step` when reseeding after a world-size change)."""
    tag = f"mirror_vp.run_state/{seed}/{constant}/{rank}"
    if step is not None:
        tag = f"{tag}/step/{step}"
    digest = hashlib.sha256(tag.encode()).digest()
    return int.from_bytes(digest[:8], "little") & (2**63 - 1)


class RunState:
    def __init__(
        self,
        *,
        seed: int,
        rank: int,
        world_size: int,
        device: torch.device,
        streams: Mapping[str, int],
        host_streams: Collection[str] = (),
    ):
        """`streams` maps each stream's name to its constant; constants must be distinct.
        `host_streams` names the streams that live on the host instead of the rank's device (draws
        consumed by host-side integer work, which a device stream would serve through a
        device-to-host copy)."""
        if len(set(streams.values())) != len(streams):
            raise ValueError(f"stream constants must be distinct, got {dict(streams)}")
        if not set(host_streams) <= set(streams):
            raise ValueError(f"host_streams {sorted(host_streams)} are not all streams {sorted(streams)}")
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self.step = 0
        self.loader_state: Any = None
        self._stream_constants = dict(streams)
        host = torch.device("cpu")
        self._streams = {
            name: torch.Generator(device=host if name in host_streams else device).manual_seed(
                stream_seed(seed, constant, rank)
            )
            for name, constant in streams.items()
        }

    def reseed_for_step(self, step: int) -> None:
        """Deterministically reseed all streams and process RNGs when resuming at a different world size."""
        if not isinstance(step, int) or isinstance(step, bool) or step < 0:
            raise ValueError(f"step must be a nonnegative integer, got {step!r}")
        for name, constant in self._stream_constants.items():
            self._streams[name].manual_seed(stream_seed(self.seed, constant, self.rank, step=step))
        random.seed(stream_seed(self.seed, -1, self.rank, step=step))
        np.random.seed(stream_seed(self.seed, -2, self.rank, step=step) & 0xFFFF_FFFF)
        torch.manual_seed(stream_seed(self.seed, -3, self.rank, step=step))
        if self.device.type == "cuda":
            index = torch.cuda.current_device() if self.device.index is None else self.device.index
            torch.cuda.default_generators[index].manual_seed(stream_seed(self.seed, -4, self.rank, step=step))
        self.step = step
        self.loader_state = None

    def generator(self, name: str) -> torch.Generator:
        return self._streams[name]

    def capture(self) -> bytes:
        state = {
            "version": VERSION,
            "step": self.step,
            "rank": self.rank,
            "world_size": self.world_size,
            "loader": self.loader_state,
            "streams": {name: generator.get_state() for name, generator in self._streams.items()},
            "rng": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "cpu": torch.get_rng_state(),
                "accelerator": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
            },
        }
        stream = io.BytesIO()
        torch.save(state, stream)
        return stream.getvalue()

    def restore(self, payload: bytes, *, step: int) -> None:
        """Restore from this rank's blob of the checkpoint at `step`."""
        state = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)
        expected = {"version": VERSION, "rank": self.rank, "world_size": self.world_size, "step": step}
        for key, value in expected.items():
            if state.get(key) != value:
                raise ValueError(f"run state {key} differs: saved {state.get(key)!r}, resuming with {value!r}")
        if set(state["streams"]) != set(self._streams):
            raise ValueError(
                f"run state streams differ: saved {sorted(state['streams'])}, built {sorted(self._streams)}"
            )
        rng = state["rng"]
        if (rng["accelerator"] is not None) != (self.device.type == "cuda"):
            raise ValueError(f"run state was captured on another device type than {self.device}")
        for name, generator in self._streams.items():
            generator.set_state(state["streams"][name])
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["cpu"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(rng["accelerator"], self.device)
        self.step = state["step"]
        self.loader_state = state["loader"]
