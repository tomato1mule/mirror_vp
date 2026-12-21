# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

# Architecture precision split:
#   - trunk blocks: bf16 compute (`TRUNK_PRECISION` casts fp32 FSDP2 masters to bf16 on all-gather and
#     reduces gradients in fp32).
#   - fp32 islands: I/O projections, time embedders, and readout heads (`FP32_ISLAND_PRECISION`).
# Every module casts explicitly at its boundary, so wrapping a forward in an outer `torch.autocast` is
# rejected (`deny_outer_autocast`). Required wrapper order (inside -> out):
#   explicit module casts -> activation checkpointing inside block.forward -> in-place Module.compile -> fully_shard.

import torch
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard

TRUNK_PRECISION = MixedPrecisionPolicy(
    param_dtype=torch.bfloat16,
    reduce_dtype=torch.float32,
    cast_forward_inputs=False,
)
FP32_ISLAND_PRECISION = MixedPrecisionPolicy(
    param_dtype=torch.float32,
    reduce_dtype=torch.float32,
    cast_forward_inputs=False,
)


# ROCm capability tuples do not order FP8 support (e.g., gfx90a reports (9, 0) without FP8 GEMMs),
# so AMD devices are matched by explicit gcnArchName instead.
FP8_NVIDIA_MIN_CAPABILITY = (8, 9)
FP8_AMD_ARCHITECTURES = ("gfx942", "gfx950")


def require_fp8_device(device: torch.device, *, owner: str) -> None:
    device = torch.device(device)
    needs = "FP8 linears need a GPU with FP8 matrix products (NVIDIA compute capability 8.9 or newer; AMD " + (
        ", ".join(FP8_AMD_ARCHITECTURES) + ")"
    )
    if device.type != "cuda":
        raise RuntimeError(f"{owner}: {needs}; got {device}. Build with bf16 linears on this device.")
    properties = torch.cuda.get_device_properties(device)
    if torch.version.hip is not None:
        arch = properties.gcnArchName.split(":")[0]
        if arch not in FP8_AMD_ARCHITECTURES:
            raise RuntimeError(f"{owner}: {needs}; {device} is {arch}. Build with bf16 linears on this device.")
        return
    capability = (properties.major, properties.minor)
    if capability < FP8_NVIDIA_MIN_CAPABILITY:
        raise RuntimeError(
            f"{owner}: {needs}; {device} is sm{capability[0]}{capability[1]}. Build with bf16 linears on this device."
        )


def deny_outer_autocast(owner: str, device_type: str | None = None) -> None:
    enabled = torch.is_autocast_enabled(device_type) if device_type is not None else torch.is_autocast_enabled()
    if enabled:
        raise RuntimeError(
            f"{owner} must not be wrapped in torch.autocast: precision is owned per module "
            "(bf16 Linear and attention, fp32 norms, rotary embedding and I/O pieces)."
        )


def compile_fp32_islands(*islands: nn.Module, **compile_kwargs) -> None:
    # In-place Module.compile so FSDP2 fully_shard wraps the module itself rather than an OptimizedModule wrapper.
    for island in islands:
        assert not isinstance(island, FSDPModule), "compile_fp32_islands() must run before FSDP sharding"
        island.compile(**compile_kwargs)


def shard_fp32_islands(*islands: nn.Module, mesh: DeviceMesh, reshard_after_forward: bool = True) -> None:
    assert isinstance(mesh, DeviceMesh), f"expected a DeviceMesh, got {type(mesh)}"
    for island in islands:
        fully_shard(island, mesh=mesh, reshard_after_forward=reshard_after_forward, mp_policy=FP32_ISLAND_PRECISION)
