# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh

# Each rank scales its local loss by `world_size * local_target_lf / global_target_lf` before backward so
# FSDP2's rank-averaged gradient equals the exact global per-target-LF mean even under uneven mixes.
MESH_DIM_NAMES = ("replicate", "shard")


@dataclass(frozen=True)
class DistContext:
    rank: int
    world_size: int
    local_world_size: int  # ranks on this node: the shard dimension of the mesh
    device: torch.device

    def __post_init__(self):
        for name in ("rank", "world_size", "local_world_size"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an int, got {value!r}")
        if self.world_size < 1 or not 0 <= self.rank < self.world_size:
            raise ValueError(f"rank {self.rank} is not in a world of {self.world_size}")
        if self.local_world_size < 1 or self.world_size % self.local_world_size:
            raise ValueError(
                f"world_size={self.world_size} is not a whole number of nodes of {self.local_world_size} ranks"
            )
        if not isinstance(self.device, torch.device):
            raise TypeError(f"device must be a torch.device, got {self.device!r}")

    @classmethod
    def from_torchrun_environment(cls, device: torch.device) -> "DistContext":
        """For a process entrypoint launched by `torchrun`: the topology from `RANK`, `WORLD_SIZE`
        and `LOCAL_WORLD_SIZE`, and the device the entrypoint selected for this rank."""
        return cls(
            rank=int(os.environ["RANK"]),
            world_size=int(os.environ["WORLD_SIZE"]),
            local_world_size=int(os.environ["LOCAL_WORLD_SIZE"]),
            device=device,
        )

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    def mesh(self) -> DeviceMesh:
        """The 2-D HSDP mesh: sharded within a node, replicated across nodes. A single node has a
        replicate dimension of 1. Requires the initialized process group."""
        return init_device_mesh(
            self.device.type,
            (self.world_size // self.local_world_size, self.local_world_size),
            mesh_dim_names=MESH_DIM_NAMES,
        )

    def local_share(self, global_count: int, *, name: str) -> int:
        """This rank's share of a global count (a batch, a budget). Raises unless it divides."""
        if not isinstance(global_count, int) or isinstance(global_count, bool) or global_count < 0:
            raise ValueError(f"{name} must be a nonnegative integer, got {global_count!r}")
        if global_count % self.world_size:
            raise ValueError(
                f"{name}={global_count} is not divisible by world_size={self.world_size}; "
                "global hyperparameters are not rounded, padded or accumulated to fit"
            )
        return global_count // self.world_size

    def loss_scale(self, local_target_lf: int) -> Tensor:
        """`world_size * local_target_lf / global_target_lf`, 0-dim fp64 on the device, from ONE
        `all_reduce`. COLLECTIVE. Every rank trains on at least one target frame at every step (the
        trainer refuses a step without one). The scales of all ranks sum to `world_size`; their
        maximum is the imbalance worth logging."""
        if not isinstance(local_target_lf, int) or isinstance(local_target_lf, bool) or local_target_lf < 1:
            raise ValueError(f"local_target_lf must be a positive integer, got {local_target_lf!r}")
        local = torch.tensor(float(local_target_lf), dtype=torch.float64, device=self.device)
        global_target_lf = local.clone()
        dist.all_reduce(global_target_lf)
        return self.world_size * local / global_target_lf

    def loss_scales(self, local_target_lf: int, local_eligible_lf: int) -> tuple[Tensor, Tensor]:
        """`(video_scale, likelihood_scale)`, both 0-dim fp64 on the device, from ONE 2-element
        `all_reduce`. COLLECTIVE.

        `video_scale = world_size * local_target_lf / global_target_lf` makes the reduced video
        gradient the exact global per-target-LF mean. `likelihood_scale = world_size *
        local_eligible_lf / global_eligible_lf` (0 when `global_eligible_lf == 0`) makes the reduced
        likelihood gradient the exact global per-eligible-LF mean even when ranks hold unequal
        shares of `distill_likelihood=True` windows."""
        if not isinstance(local_target_lf, int) or isinstance(local_target_lf, bool) or local_target_lf < 1:
            raise ValueError(f"local_target_lf must be a positive integer, got {local_target_lf!r}")
        if not isinstance(local_eligible_lf, int) or isinstance(local_eligible_lf, bool) or local_eligible_lf < 0:
            raise ValueError(f"local_eligible_lf must be a nonnegative integer, got {local_eligible_lf!r}")
        local = torch.tensor([float(local_target_lf), float(local_eligible_lf)], dtype=torch.float64, device=self.device)
        totals = local.clone()
        dist.all_reduce(totals)
        video_scale = self.world_size * local[0] / totals[0]
        likelihood_scale = torch.where(
            totals[1] > 0,
            self.world_size * local[1] / totals[1].clamp(min=1.0),
            torch.zeros_like(local[1]),
        )
        return video_scale, likelihood_scale


class ScalarAccumulator:
    """Per-rank accumulation between log points, ONE pair of cross-rank reduces at the log point.

    Mean and max both decompose, and every rank contributes exactly one value per key per step, so
    reducing within a rank first and across ranks afterwards gives the same number as reducing every
    step would. Nothing calls `.item()` until the log point, so accumulating adds no device sync.

    A metric that wants two reductions is added as TWO keys carrying the same value (`grad_norm` and
    `grad_norm_max`), rather than one key reduced two ways. A loss that the gradient weights by the
    cross-rank loss scale is added scaled, so that its rank mean is the global per-frame mean.
    """

    def __init__(self, device: torch.device):
        self.device = device
        self._mean_dev: dict[str, Tensor] = {}  # already on the device: no host round trip
        self._mean_host: dict[str, float] = {}  # python floats: kept on the host until the flush
        self._max_dev: dict[str, Tensor] = {}
        self._max_host: dict[str, float] = {}
        self._steps = 0

    def add(self, mean: dict[str, Tensor | float], maximum: dict[str, Tensor | float]) -> None:
        """One step's values. Every step must add the same keys."""
        overlap = mean.keys() & maximum.keys()
        if overlap:
            raise ValueError(f"keys cannot be both mean- and max-reduced: {sorted(overlap)[:8]}")
        for source, dev, host, combine_dev, combine_host in (
            (mean, self._mean_dev, self._mean_host, torch.add, lambda old, new: old + new),
            (maximum, self._max_dev, self._max_host, torch.maximum, max),
        ):
            for key, value in source.items():
                if isinstance(value, Tensor):
                    if key in host:
                        raise TypeError(f"key {key!r} switched from host float to device Tensor")
                    value = value.detach().to(torch.float64)
                    dev[key] = value if key not in dev else combine_dev(dev[key], value)
                else:
                    if key in dev:
                        raise TypeError(f"key {key!r} switched from device Tensor to host float")
                    value = float(value)
                    host[key] = value if key not in host else combine_host(host[key], value)
        self._steps += 1

    def flush(
        self,
        instantaneous: dict[str, float | Tensor] | None = None,
        instantaneous_maximum: dict[str, float | Tensor] | None = None,
    ) -> dict[str, float]:
        """-> one dict of globally reduced scalars, and reset. `instantaneous` values are not
        time-averaged (a learning rate is already what it is) and ride the AVG reduce;
        `instantaneous_maximum` values (cumulative wall times) ride the MAX reduce. COLLECTIVE:
        every rank must call this with the same keys."""
        assert self._steps > 0, "flush() with nothing accumulated"
        means = {key: value / self._steps for key, value in self._mean_dev.items()}
        means |= {key: value / self._steps for key, value in self._mean_host.items()}
        means |= instantaneous or {}
        maxima = {**self._max_dev, **self._max_host, **(instantaneous_maximum or {})}
        overlap = means.keys() & maxima.keys()
        if overlap:
            raise ValueError(f"keys cannot be both mean- and max-reduced: {sorted(overlap)[:8]}")
        out = {}
        for values, op in ((means, dist.ReduceOp.AVG), (maxima, dist.ReduceOp.MAX)):
            keys = sorted(values)
            if not keys:
                continue
            packed = torch.tensor(
                [0.0 if isinstance(values[key], Tensor) else float(values[key]) for key in keys],
                dtype=torch.float64,
                device=self.device,
            )
            for index, key in enumerate(keys):  # device-resident entries stay on the device
                if isinstance(values[key], Tensor):
                    packed[index] = values[key]
            dist.all_reduce(packed, op=op)
            out |= dict(zip(keys, packed.tolist()))
        self._mean_dev, self._mean_host, self._max_dev, self._max_host, self._steps = {}, {}, {}, {}, 0
        return out
