# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import dataclasses
import os
from collections.abc import Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing_extensions import Self

import torch
import torch.nn as nn
from torch import Tensor
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor

from ..adapters.cosmos3.config import DIM, N_LAYERS
from ..adapters.cosmos3.generator import VideoGenerator, load_generator, nano_generator_config
from ..core.attention.flex import FlexMask
from ..core.stack import TowerKvSource
from .likelihood import NUM_BASIS, LikelihoodHead

ARCHITECTURE = "cosmos3-nano"
IO_ISLANDS = ("patch_proj_in", "time_embedder", "velocity_head")
FLAT_FORMAT = "mirror_vp.planner/1"
FLAT_KEYS = ("format", "config", "state", "meta")
FLAT_META_KEYS = ("step", "ema", "source")


class PlannerNet(nn.Module):
    @property
    def device(self) -> torch.device:
        return self.generator.device

    def __init__(self, generator: VideoGenerator, likelihood_head: LikelihoodHead):
        super().__init__()
        if not isinstance(generator, VideoGenerator):
            raise TypeError(f"generator must be a VideoGenerator, got {type(generator).__name__}")
        if not isinstance(likelihood_head, LikelihoodHead):
            raise TypeError(f"likelihood_head must be a LikelihoodHead, got {type(likelihood_head).__name__}")
        generator_dim = generator.config.stack.block.dim
        if likelihood_head.dim != generator_dim:
            raise ValueError(
                f"likelihood head reads dim={likelihood_head.dim}, the generator emits dim={generator_dim}"
            )
        self.generator = generator
        self.likelihood_head = likelihood_head

    def forward(
        self,
        *,
        x_t: Tensor,
        pos: Tensor,
        t: Tensor,
        noisy_mask: Tensor,
        attn_mask: FlexMask,
        cross_kvs: Sequence[TowerKvSource] = (),
        return_kv: bool = False,
        activation_checkpointing: bool = True,
    ) -> Tensor | tuple[Tensor, list[tuple[Tensor, Tensor]]]:
        """Flat-axis generator forward; see `VideoGenerator.forward` for the argument contract."""
        return self.generator(
            x_t=x_t,
            pos=pos,
            t=t,
            noisy_mask=noisy_mask,
            attn_mask=attn_mask,
            cross_kvs=cross_kvs,
            return_kv=return_kv,
            activation_checkpointing=activation_checkpointing,
        )

    def velocity(self, hidden: Tensor) -> Tensor:
        """[*arr_shape, dim] -> [*arr_shape, patch_latent_dim] fp64 v-prediction."""
        return self.generator.velocity(hidden)

    def flat_config(self) -> dict:
        """The `config` entry of a flat checkpoint of this net: what it is built from, as plain
        values. For a Nano net of depth `n` it equals `planner_config(n_layers=n)`."""
        return {
            "architecture": ARCHITECTURE,
            "generator": dataclasses.asdict(self.generator.config),
            "likelihood_head": {"dim": self.likelihood_head.dim, "num_basis": self.likelihood_head.num_basis},
        }

    # ===========================================================================================
    # Runtime surface — straight pass-throughs; the generator and the head own their policies.
    # ===========================================================================================
    def use_fp8_train(self) -> Self:
        self.generator.use_fp8_train()  # trunk blocks only; islands stay fp32
        return self

    def quantize(self) -> Self:
        """Quantize generator-trunk Linears for inference; the islands and the head stay fp32."""
        self.generator.quantize()
        return self

    def compile_modules(self, **compile_kwargs) -> Self:
        self.generator.compile_modules(**compile_kwargs)
        self.likelihood_head.compile_modules(**compile_kwargs)
        return self

    def shard(self, mesh: DeviceMesh, *, reshard_after_forward: bool = True) -> Self:
        self.generator.shard(mesh, reshard_after_forward=reshard_after_forward)
        self.likelihood_head.shard(mesh, reshard_after_forward=reshard_after_forward)
        return self


# ===============================================================================================
# Where a net comes from.
# ===============================================================================================
def planner_config(*, n_layers: int | None = None) -> dict:
    """The `config` entry of a flat checkpoint of a Nano planner of depth `n_layers` (`None`: full)."""
    generator_config = nano_generator_config(n_layers=n_layers)
    return {
        "architecture": ARCHITECTURE,
        "generator": dataclasses.asdict(generator_config),
        "likelihood_head": {"dim": DIM, "num_basis": NUM_BASIS},
    }


def build_planner_net(
    weights: dict[str, Tensor], *, dtype: torch.dtype | None = None, n_layers: int | None = None
) -> PlannerNet:
    """The generator from released tensors (`generator.load_generator`) and a fresh likelihood head.

    Args:
        weights: released tensor name -> CPU bf16 tensor (`weights.read_released_weights`).
        dtype: storage dtype of the generator trunk; `None` keeps fp32 masters (training).
        n_layers: `None` for the full Nano depth, an int for a shallow build of the first layers.
    """
    generator = load_generator(weights, dtype=dtype, n_layers=n_layers)
    return PlannerNet(generator, LikelihoodHead(DIM))


def load_planner_net(flat_checkpoint: str | PathLike, *, dtype: torch.dtype | None) -> PlannerNet:
    """Strictly load a flat `mirror_vp.planner/1` checkpoint of a Nano planner.

    The file stores floating tensors in fp32 (or bf16 for a bf16 export). Each tensor is cast to
    the dtype its destination is built with: the generator trunk's parameters to `dtype` (`None`:
    fp32 masters), the trunk's buffers, the generator's IO pieces and the likelihood head to fp32.
    """
    checkpoint = load_flat(flat_checkpoint)
    n_layers = planner_depth(checkpoint.config, source=str(flat_checkpoint))
    with torch.device("meta"):
        net = PlannerNet(VideoGenerator(nano_generator_config(n_layers=n_layers), dtype=dtype), LikelihoodHead(DIM))
    expected = net.state_dict()
    state = checkpoint.state
    missing, unexpected = sorted(set(expected) - set(state)), sorted(set(state) - set(expected))
    if missing or unexpected:
        raise ValueError(f"{flat_checkpoint}: state keys differ; missing={missing[:8]}, unexpected={unexpected[:8]}")
    for key, destination in expected.items():
        tensor = state[key]
        if tensor.device.type != "cpu":
            raise ValueError(f"{flat_checkpoint}: {key} is on {tensor.device}, expected CPU source storage")
        if tensor.shape != destination.shape:
            raise ValueError(f"{flat_checkpoint}: {key} {[*tensor.shape]} vs the Nano shape {[*destination.shape]}")
        if not destination.is_floating_point():
            allowed = (destination.dtype,)
        elif tensor.ndim == 0:
            allowed = (torch.float32,)
        else:
            allowed = (torch.bfloat16, torch.float32)
        if tensor.dtype not in allowed:
            raise TypeError(f"{flat_checkpoint}: {key} is stored as {tensor.dtype}, expected one of {allowed}")

    # Floating buffers are exact fp32 constants whatever the trunk's storage dtype; every parameter
    # takes the dtype it is built with.
    buffer_names = {name for name, _ in net.named_buffers()}

    def build_dtype(key: str, destination: Tensor) -> torch.dtype:
        return torch.float32 if key in buffer_names and destination.is_floating_point() else destination.dtype

    cast_state = {key: state.pop(key).to(build_dtype(key, destination)) for key, destination in expected.items()}
    net.load_state_dict(cast_state, strict=True, assign=True)
    del checkpoint, state, cast_state

    unmaterialized = [name for name, tensor in (*net.named_parameters(), *net.named_buffers()) if tensor.is_meta]
    assert not unmaterialized, f"unmaterialized tensors remain: {unmaterialized[:8]}"
    trunk_dtype = torch.float32 if dtype is None else dtype
    for name, parameter in net.generator.trunk.named_parameters():
        assert parameter.dtype == trunk_dtype, f"trunk parameter {name} is {parameter.dtype}, expected {trunk_dtype}"
    for name, buffer in net.generator.trunk.named_buffers():
        expected_dtype = torch.float32 if buffer.is_floating_point() else buffer.dtype
        assert buffer.dtype == expected_dtype, f"trunk buffer {name} is {buffer.dtype}, expected {expected_dtype}"
    fp32_pieces = {f"generator.{name}": net.generator.get_submodule(name) for name in IO_ISLANDS}
    fp32_pieces["likelihood_head"] = net.likelihood_head
    for piece_name, piece in fp32_pieces.items():
        for name, tensor in (*piece.named_parameters(), *piece.named_buffers()):
            assert tensor.dtype == torch.float32, f"{piece_name}.{name} is {tensor.dtype}, expected torch.float32"
    return net


def planner_depth(config: dict, *, source: str) -> int:
    """The depth a Nano planner config states, after checking that the config is exactly the Nano
    config of that depth."""
    try:
        n_layers = config["generator"]["stack"]["n_layers"]
    except KeyError, TypeError:
        raise ValueError(f"{source}: config does not state a generator depth: {config!r}") from None
    if isinstance(n_layers, bool) or not isinstance(n_layers, int) or not 1 <= n_layers <= N_LAYERS:
        raise ValueError(f"{source}: generator depth {n_layers!r} is not in [1, {N_LAYERS}]")
    if config != planner_config(n_layers=n_layers):
        raise ValueError(
            f"{source}: config is not the {ARCHITECTURE} planner of depth {n_layers}: "
            f"{config!r} vs {planner_config(n_layers=n_layers)!r}"
        )
    return n_layers


# ===============================================================================================
# The flat file, and the precision a checkpoint stores.
# ===============================================================================================
@dataclass(frozen=True)
class FlatCheckpoint:
    config: dict
    state: dict[str, torch.Tensor]
    meta: dict


def save_flat(path, *, config: dict, state: dict, meta: dict, full_precision: bool = True) -> None:
    if sorted(meta) != sorted(FLAT_META_KEYS):
        raise ValueError(f"meta must have exactly the keys {FLAT_META_KEYS}, got {sorted(meta)}")
    for name, value in state.items():
        if not isinstance(value, torch.Tensor) or isinstance(value, DTensor):
            raise TypeError(f"state[{name!r}] must be a full plain tensor, got {type(value).__name__}")
    assert_no_tensor_subclasses(state)
    state = {name: value.detach().cpu() for name, value in state.items()}
    payload = {
        "format": FLAT_FORMAT,
        "config": config,
        "state": state if full_precision else cast_fp32_to_bf16(state),
        "meta": meta,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with open(temporary, "wb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def load_flat(path) -> FlatCheckpoint:
    payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if not isinstance(payload, dict) or sorted(payload) != sorted(FLAT_KEYS):
        raise ValueError(
            f"{path} is not a flat checkpoint: keys {sorted(payload) if isinstance(payload, dict) else type(payload)}"
        )
    if payload["format"] != FLAT_FORMAT:
        raise ValueError(f"{path} has format {payload['format']!r}, expected {FLAT_FORMAT!r}")
    return FlatCheckpoint(config=payload["config"], state=payload["state"], meta=payload["meta"])


def assert_no_tensor_subclasses(state_dict: dict | list | tuple, _prefix: str = "") -> None:
    """Fail naming the first tensor-subclass leaf that would reach DCP serialization. A DTensor of
    a plain tensor is fine; a float8 training subclass inside one is not."""
    items = state_dict.items() if isinstance(state_dict, dict) else enumerate(state_dict)
    for key, value in items:
        name = f"{_prefix}{key}"
        if isinstance(value, (dict, list, tuple)):
            assert_no_tensor_subclasses(value, _prefix=f"{name}.")
        elif isinstance(value, DTensor):
            local = value.to_local()
            assert type(local) is torch.Tensor, f"{name}: DTensor wraps a {type(local).__name__} subclass"
        elif isinstance(value, torch.Tensor):
            assert type(value) is torch.Tensor, f"{name}: {type(value).__name__} tensor subclass"


_FP32_ISLAND_PARTS = frozenset((*IO_ISLANDS, "likelihood_head"))


def _is_fp32_island(path: str) -> bool:
    return any(part in _FP32_ISLAND_PARTS for part in path.split("."))


def cast_fp32_to_bf16(value, _path: str = ""):
    """Recursive NEW-object cast: fp32 tensors with ndim >= 1 outside the fp32 IO islands -> bf16
    (`.to` with a dtype change always allocates and keeps a DTensor's mesh and placements). 0-dim
    tensors, fp32 IO islands, other dtypes and non-tensors pass through by reference."""
    if isinstance(value, dict):
        return {
            key: cast_fp32_to_bf16(inner, f"{_path}.{key}" if _path else str(key)) for key, inner in value.items()
        }
    if isinstance(value, list):
        return [cast_fp32_to_bf16(inner, _path) for inner in value]
    if isinstance(value, torch.Tensor) and value.dtype == torch.float32 and value.ndim >= 1:
        if _is_fp32_island(_path):
            return value
        return value.to(torch.bfloat16)
    return value
