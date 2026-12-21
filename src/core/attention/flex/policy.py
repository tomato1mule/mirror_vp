# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import dataclasses
import importlib.metadata
import inspect
import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import torch

type FlexBackend = Literal["FLASH", "TRITON"]

# A machine whose ARCHITECTURE is verified for FA4 but whose installed stack cannot run it is a
# deployment error, not a hardware fact: the run would silently continue on Triton at a fraction of
# the throughput and on a different numerical path than every recorded receipt. That is the failure
# that must be loud. Set to False only to survey a machine whose stack is knowingly wrong — the
# resolver then warns once and returns the Triton policy with the reason in its receipt. Hardware
# that simply has no FA4 policy (SM8x, SM120, AMD, CPU) is unaffected either way: those exits are
# facts about the device, not drift, and always resolve to Triton silently.
FLASH_STACK_MISMATCH_IS_FATAL = True

_PORTABLE_BLOCK_SIZE = (128, 128)
_PINNED_TORCH_VERSION = "2.14.0+cu130"
_PINNED_FLASH_ATTN_VERSION = "4.0.0b25"
_PINNED_CUTLASS_DSL_VERSION = "4.6.0.dev0"

# These are the FA4 block-sparse geometries expected by the pinned stack. An architecture belongs
# in `_VERIFIED_FLASH_COMPUTE_CAPABILITIES` only after this repository's forward/backward GPU gate
# passes on that architecture. SM100/110 have a known candidate geometry but no recorded gate yet.
_FLASH_BLOCK_SIZE_BY_COMPUTE_CAPABILITY = {
    (9, 0): (128, 128),
    (10, 0): (256, 128),
    (11, 0): (256, 128),
}
_VERIFIED_FLASH_COMPUTE_CAPABILITIES = frozenset({(9, 0)})


@dataclass(frozen=True)
class FlexStackVersions:
    torch: str | None
    flash_attn_4: str | None
    nvidia_cutlass_dsl: str | None

    def receipt(self) -> dict[str, str | None]:
        return {
            "torch": self.torch,
            "flash_attn_4": self.flash_attn_4,
            "nvidia_cutlass_dsl": self.nvidia_cutlass_dsl,
        }


@dataclass(frozen=True)
class FlexTritonTiles:
    """Triton launch geometry of the flex forward and backward templates.

    The forward kernel walks a `fwd_block_m x fwd_block_n` query x key tile. The backward computes
    dK/dV over `bwd_block_m1 x bwd_block_n1` tiles and dQ over `bwd_block_m2 x bwd_block_n2` tiles.
    Every tile subdivides the BlockMask's sparse block, so the mask contract is untouched.

    These fields are exactly the keys inductor honours for flex TEMPLATES in torch 2.14. The ROCm-only
    knobs (`waves_per_eu`, `kpack`, `matrix_instr_nonkdim`) are dropped for templates by that release,
    so they are deliberately absent.

    This module owns the TYPE only. The values are workload data: the best tiles depend on the mask's
    sparsity, so each application supplies its own measured table to `resolve_flex_runtime_policy`.
    """

    fwd_block_m: int
    fwd_block_n: int
    fwd_num_warps: int
    fwd_num_stages: int
    bwd_block_m1: int
    bwd_block_n1: int
    bwd_block_m2: int
    bwd_block_n2: int
    bwd_num_warps: int
    bwd_num_stages: int

    def kernel_options(self) -> dict[str, int]:
        """`FlexKernelOptions` keys. The `fwd_`/`bwd_` prefixes route each value to one kernel, and
        an explicit value overrides inductor's per-architecture preset."""
        return {
            "fwd_BLOCK_M": self.fwd_block_m,
            "fwd_BLOCK_N": self.fwd_block_n,
            "fwd_num_warps": self.fwd_num_warps,
            "fwd_num_stages": self.fwd_num_stages,
            "bwd_BLOCK_M1": self.bwd_block_m1,
            "bwd_BLOCK_N1": self.bwd_block_n1,
            "bwd_BLOCK_M2": self.bwd_block_m2,
            "bwd_BLOCK_N2": self.bwd_block_n2,
            "bwd_num_warps": self.bwd_num_warps,
            "bwd_num_stages": self.bwd_num_stages,
        }

    def check_divides(self, block_size: tuple[int, int]) -> None:
        """Fail at resolve time, not at compile time, when a tile cannot subdivide the sparse block
        (the same constraints inductor's flex lowering enforces)."""
        q_block_size, kv_block_size = block_size
        for name, tile, block in (
            ("fwd_block_m", self.fwd_block_m, q_block_size),
            ("fwd_block_n", self.fwd_block_n, kv_block_size),
            ("bwd_block_m1", self.bwd_block_m1, q_block_size),
            ("bwd_block_n1", self.bwd_block_n1, kv_block_size),
            ("bwd_block_m2", self.bwd_block_m2, q_block_size),
            ("bwd_block_n2", self.bwd_block_n2, kv_block_size),
        ):
            if tile <= 0 or block % tile:
                raise ValueError(f"{name}={tile} does not subdivide the sparse block {block_size}")
        if self.bwd_block_n1 % self.bwd_block_m1 or self.bwd_block_m2 % self.bwd_block_n2:
            raise ValueError(
                "flex backward needs bwd_block_n1 % bwd_block_m1 == 0 and bwd_block_m2 % bwd_block_n2 == 0, "
                f"got {self.receipt()}"
            )
        for name, count in (
            ("fwd_num_warps", self.fwd_num_warps),
            ("fwd_num_stages", self.fwd_num_stages),
            ("bwd_num_warps", self.bwd_num_warps),
            ("bwd_num_stages", self.bwd_num_stages),
        ):
            if count <= 0:
                raise ValueError(f"{name}={count} must be positive")

    def receipt(self) -> dict[str, int]:
        return dataclasses.asdict(self)


type FlexTritonTilesByArch = Mapping[str, FlexTritonTiles]  # exact target name ("gfx942", "sm86") -> tiles


@dataclass(frozen=True)
class FlexRuntimePolicy:
    """Everything one GPU runs flex attention with: backend, sparse block geometry and, on the Triton
    backend, optional application-measured tiles. `kernel_options` is exactly what `flex_attention`
    receives, so a mask built for this policy (`FlexMask.from_mask_fn(..., policy=)`) carries the
    whole runtime decision into the compiled kernel."""

    backend: FlexBackend
    block_size: tuple[int, int]
    reason: str
    compute_capability: tuple[int, int] | None
    versions: FlexStackVersions
    arch: str | None = None  # exact target: "sm90", "gfx942", "gfx950", ...; None off-GPU
    triton_tiles: FlexTritonTiles | None = None  # None -> inductor's per-architecture presets

    def __post_init__(self) -> None:
        if self.backend == "FLASH" and self.triton_tiles is not None:
            raise ValueError("FLASH takes no Triton knobs; triton_tiles must be None on the FLASH backend")

    @property
    def kernel_options(self) -> dict[str, object]:
        """The `kernel_options` flex_attention receives under this policy."""
        if self.backend == "FLASH":
            return {"BACKEND": "FLASH"}
        return self.triton_tiles.kernel_options() if self.triton_tiles is not None else {}

    @property
    def q_block_size(self) -> int:
        return self.block_size[0]

    @property
    def kv_block_size(self) -> int:
        return self.block_size[1]

    def round_q(self, n: int) -> int:
        return _round_up(n, self.q_block_size)

    def round_kv(self, n: int) -> int:
        return _round_up(n, self.kv_block_size)

    def round_self(self, n: int, *, extra_multiple: int = 1) -> int:
        if extra_multiple <= 0:
            raise ValueError(f"extra_multiple must be positive, got {extra_multiple}")
        return _round_up(n, math.lcm(self.q_block_size, self.kv_block_size, extra_multiple))

    def receipt(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "block_size": list(self.block_size),
            "reason": self.reason,
            "compute_capability": list(self.compute_capability) if self.compute_capability is not None else None,
            "versions": self.versions.receipt(),
            "arch": self.arch,
            "triton_tiles": self.triton_tiles.receipt() if self.triton_tiles is not None else None,
        }


@dataclass(frozen=True)
class _FlexStackProbe:
    versions: FlexStackVersions
    flash_importable: bool
    forward_sparse_signature: bool
    backward_sparse_signature: bool
    differentiable_lse: bool
    # ``None`` means deliberately not imported yet: importing ``flash_attn.cute`` initializes
    # CUDA, so this probe must wait until the caller has selected its LOCAL_RANK device.
    pdl_patchable: bool | None

    @property
    def versions_match(self) -> bool:
        return self.versions == FlexStackVersions(
            torch=_PINNED_TORCH_VERSION,
            flash_attn_4=_PINNED_FLASH_ATTN_VERSION,
            nvidia_cutlass_dsl=_PINNED_CUTLASS_DSL_VERSION,
        )


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _has_parameters(obj, required: set[str]) -> bool:
    try:
        return required <= set(inspect.signature(obj).parameters)
    except TypeError, ValueError:
        return False


def _probe_stack() -> _FlexStackProbe:
    versions = FlexStackVersions(
        torch=_package_version("torch"),
        flash_attn_4=_package_version("flash-attn-4"),
        nvidia_cutlass_dsl=_package_version("nvidia-cutlass-dsl"),
    )
    try:
        from torch._inductor.kernel.flex.flex_flash_attention import (
            create_flex_flash_attention_backward_kernel,
            create_flex_flash_attention_kernel,
            ensure_flash_available,
        )

        flash_importable = bool(ensure_flash_available())
        forward_sparse_signature = _has_parameters(
            create_flex_flash_attention_kernel,
            {
                "block_mask",
                "sparse_q_block_size",
                "sparse_kv_block_size",
                "mask_graph",
            },
        )
        backward_sparse_signature = _has_parameters(
            create_flex_flash_attention_backward_kernel,
            {
                "sparse_q_block_size",
                "sparse_kv_block_size",
                "q_num_blocks",
                "q_indices",
                "full_q_num_blocks",
                "full_q_indices",
                "dq_write_order",
                "dq_write_order_full",
                "dq_kv_order",
                "dq_kv_order_spt",
            },
        )
        differentiable_lse = _has_parameters(
            create_flex_flash_attention_backward_kernel,
            {"grad_logsumexp"},
        )
    except Exception:
        flash_importable = False
        forward_sparse_signature = False
        backward_sparse_signature = False
        differentiable_lse = False

    return _FlexStackProbe(
        versions=versions,
        flash_importable=flash_importable,
        forward_sparse_signature=forward_sparse_signature,
        backward_sparse_signature=backward_sparse_signature,
        differentiable_lse=differentiable_lse,
        pdl_patchable=None,
    )


_STACK_PROBE = _probe_stack()


def _disable_flash_backward_pdl() -> bool:
    """Disable unsafe FA4 block-sparse backward PDL only on the verified source shape.

    The pinned preprocess signals dependent launch before storing dPsum and zeroing dQaccum, while
    the pinned SM90 backward consumer waits only on the non-block-sparse path. With a BlockMask that
    race can silently corrupt dQ/dK. Setting the constructor's `use_pdl` flag false removes only the
    launch overlap. Exact versions, sparse signatures, and the attribute assignment are all probed
    before patching so an unknown package remains importable and is routed to Triton instead.
    """
    if not (
        _STACK_PROBE.versions_match
        and _STACK_PROBE.flash_importable
        and _STACK_PROBE.forward_sparse_signature
        and _STACK_PROBE.backward_sparse_signature
    ):
        return False
    try:
        from flash_attn.cute.flash_bwd_preprocess import FlashAttentionBackwardPreprocess

        original_init = FlashAttentionBackwardPreprocess.__init__
        if getattr(original_init, "_mirror_vp_pdl_disabled", False):
            return True
        if "self.use_pdl" not in inspect.getsource(original_init):
            return False

        def __init__(self, *args, **kwargs):  # noqa: N807 - patching a class constructor
            original_init(self, *args, **kwargs)
            if not hasattr(self, "use_pdl"):
                raise RuntimeError("verified FA4 backward preprocess did not create `use_pdl`")
            self.use_pdl = False

        __init__._mirror_vp_pdl_disabled = True
        FlashAttentionBackwardPreprocess.__init__ = __init__
        return True
    except Exception:
        # An unknown or locally modified package must remain importable and take the Triton path.
        return False


# Tri-state on purpose. The first verified-FLASH resolver call happens after LOCAL_RANK selects its
# CUDA device; only then may the CuTe module be imported and patched. Importing this policy module
# itself must never initialize CUDA or make every torchrun rank acquire a context on cuda:0.
_FLASH_BACKWARD_PDL_DISABLED: bool | None = None


def _ensure_flash_backward_pdl_disabled(device: torch.types.Device) -> bool:
    global _FLASH_BACKWARD_PDL_DISABLED
    if _FLASH_BACKWARD_PDL_DISABLED is None:
        cuda_device = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
        if cuda_device.type != "cuda":
            return False
        # Direct library callers may pass cuda:N without first making it current. CuTe initializes
        # CUDA while importing, so scope that one-time import to N instead of leaking a context onto
        # the process default (usually cuda:0).
        with torch.cuda.device(cuda_device):
            _FLASH_BACKWARD_PDL_DISABLED = _disable_flash_backward_pdl()
    return _FLASH_BACKWARD_PDL_DISABLED


def _round_up(n: int, multiple: int) -> int:
    if n < 0:
        raise ValueError(f"length must be non-negative, got {n}")
    return ((n + multiple - 1) // multiple) * multiple


def _normalize_block_size(block_size: tuple[int, int] | None, *, name: str) -> tuple[int, int] | None:
    if block_size is None:
        return None
    if len(block_size) != 2:
        raise ValueError(f"{name} must contain (Q_BLOCK_SIZE, KV_BLOCK_SIZE), got {block_size!r}")
    normalized = (int(block_size[0]), int(block_size[1]))
    if normalized[0] <= 0 or normalized[1] <= 0:
        raise ValueError(f"{name} entries must be positive, got {block_size!r}")
    return normalized


def _get_compute_capability(device: torch.types.Device) -> tuple[int, int] | None:
    if isinstance(device, int):
        return tuple(torch.cuda.get_device_capability(device))
    normalized = torch.device(device)
    if normalized.type != "cuda":
        return None
    return tuple(torch.cuda.get_device_capability(normalized))


def _gcn_arch_name(device: torch.types.Device) -> str:
    """The AMD architecture name ("gfx950"), for receipts that must not wear SM notation."""
    normalized = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
    return torch.cuda.get_device_properties(normalized).gcnArchName.split(":")[0]


def _stack_failure(*, device: torch.types.Device) -> str | None:
    if not _STACK_PROBE.versions_match:
        return "installed torch/FA4/CuTe DSL versions are outside the verified stack"
    if not _STACK_PROBE.flash_importable:
        return "FA4 CuteDSL kernels are not importable"
    if not _STACK_PROBE.forward_sparse_signature:
        return "FA4 forward block-sparse signature is incompatible"
    if not _STACK_PROBE.backward_sparse_signature:
        return "FA4 backward block-sparse signature is incompatible"
    if not _STACK_PROBE.differentiable_lse:
        return "FA4 backward cannot differentiate log-sum-exp"
    if _STACK_PROBE.pdl_patchable is False or not _ensure_flash_backward_pdl_disabled(device):
        return "FA4 block-sparse backward PDL workaround is unavailable"
    return None


def resolve_flex_runtime_policy(
    device: torch.types.Device,
    *,
    requested_block_size: tuple[int, int] | None = None,
    actual_block_size: tuple[int, int] | None = None,
    triton_tiles_by_arch: FlexTritonTilesByArch | None = None,
) -> FlexRuntimePolicy:
    """Resolve block geometry and backend without creating masks or changing tensor shapes.

    `triton_tiles_by_arch` is the APPLICATION's measured tile table. It is looked up by the EXACT
    target name (`sm86`, `gfx942`, ...), with no capability ordering and no inheritance: on ROCm the
    capability tuple is gfx-derived and not monotonic, and a table entry measured on one architecture
    says nothing about another. Tiles attach only to a TRITON policy; the backend and block geometry
    stay this module's verified decision, so a table can never route a stack onto FLASH.

    `requested_block_size=None` selects a portable 128x128 layout unless both the installed stack
    and the detected GPU architecture have passed this repository's FLASH gate. When a BlockMask
    already exists, `actual_block_size` is authoritative and any mismatch merely selects Triton;
    the policy never rebuilds or pads the mask. A ROCm build always resolves to the portable
    Triton policy — FA4/CuTe is NVIDIA-only, and the SM-shaped capability tables must not be
    consulted with gfx-derived tuples.
    """
    requested_block_size = _normalize_block_size(requested_block_size, name="requested_block_size")
    actual_block_size = _normalize_block_size(actual_block_size, name="actual_block_size")
    compute_capability = _get_compute_capability(device)
    if compute_capability is None:
        arch = None
    elif torch.version.hip is not None:
        arch = _gcn_arch_name(device)
    else:
        arch = f"sm{compute_capability[0]}{compute_capability[1]}"
    # ROCm reports gfx-derived tuples on this axis (gfx90a == (9, 0), colliding with SM90's slot
    # in the FA4 tables). FA4/CuTe is an NVIDIA-only stack, so a HIP build never consults the
    # tables and never probes the CuTe runtime; it takes the portable Triton exit below.
    nvidia_build = torch.version.hip is None
    expected_flash_block_size = (
        _FLASH_BLOCK_SIZE_BY_COMPUTE_CAPABILITY.get(compute_capability) if nvidia_build else None
    )
    architecture_verified = nvidia_build and compute_capability in _VERIFIED_FLASH_COMPUTE_CAPABILITIES

    # This is the only branch allowed to import CuTe and therefore the only branch that may perform
    # the lazy PDL patch. Callers resolve after selecting their rank-local CUDA device. Portable,
    # unsupported, not-yet-gated architectures, and explicit non-FLASH block geometries never need
    # to touch the FA4 runtime at all.
    flash_geometry_possible = (
        architecture_verified
        and expected_flash_block_size is not None
        and compute_capability != (12, 0)
        and (requested_block_size is None or requested_block_size == expected_flash_block_size)
        and (actual_block_size is None or actual_block_size == expected_flash_block_size)
    )
    stack_failure = _stack_failure(device=device) if flash_geometry_possible else None

    if requested_block_size is None:
        if stack_failure is None and architecture_verified and expected_flash_block_size is not None:
            selected_block_size = expected_flash_block_size
        else:
            selected_block_size = _PORTABLE_BLOCK_SIZE
    else:
        selected_block_size = requested_block_size
    assert selected_block_size is not None
    block_size = actual_block_size if actual_block_size is not None else selected_block_size

    def triton(reason: str) -> FlexRuntimePolicy:
        triton_tiles = (triton_tiles_by_arch or {}).get(arch) if arch is not None else None
        if triton_tiles is not None:
            triton_tiles.check_divides(block_size)
        return FlexRuntimePolicy(
            backend="TRITON",
            block_size=block_size,
            reason=reason,
            compute_capability=compute_capability,
            versions=_STACK_PROBE.versions,
            arch=arch,
            triton_tiles=triton_tiles,
        )

    if compute_capability is None:
        return triton("non-CUDA device")
    if not nvidia_build:
        return triton(f"{arch}: FA4/CuTe is an NVIDIA-only stack; portable Triton policy")
    if compute_capability == (12, 0):
        return triton("SM120 FA4 block sparsity is unsupported")
    if expected_flash_block_size is None:
        return triton(f"SM{compute_capability[0]}{compute_capability[1]} has no verified FA4 block-sparse policy")
    if stack_failure is not None:
        installed = _STACK_PROBE.versions.receipt()
        pinned = {
            "torch": _PINNED_TORCH_VERSION,
            "flash_attn_4": _PINNED_FLASH_ATTN_VERSION,
            "nvidia_cutlass_dsl": _PINNED_CUTLASS_DSL_VERSION,
        }
        message = (
            f"SM{compute_capability[0]}{compute_capability[1]} is a verified FA4 architecture but the installed "
            f"stack cannot run it: {stack_failure}. installed={installed} pinned={pinned}. Continuing on Triton "
            "would change the kernel, the throughput and the numerics against every recorded receipt"
        )
        if FLASH_STACK_MISMATCH_IS_FATAL:
            raise RuntimeError(
                f"{message}. Fix the environment (uv sync), or set "
                f"{__name__}.FLASH_STACK_MISMATCH_IS_FATAL = False to survey a knowingly-wrong stack."
            )
        warnings.warn(message, RuntimeWarning, stacklevel=2)
        return triton(stack_failure)
    if not architecture_verified:
        return triton(
            f"SM{compute_capability[0]}{compute_capability[1]} FA4 candidate has not passed the project GPU gate"
        )
    if requested_block_size is not None and actual_block_size is not None and actual_block_size != requested_block_size:
        return triton(f"actual BlockMask size {actual_block_size} differs from requested size {requested_block_size}")
    if block_size != expected_flash_block_size:
        return triton(
            f"actual block size {block_size} is incompatible with SM{compute_capability[0]}{compute_capability[1]} "
            f"FA4 requirement {expected_flash_block_size}"
        )
    return FlexRuntimePolicy(
        backend="FLASH",
        block_size=block_size,
        reason=(
            f"verified FA4 stack and SM{compute_capability[0]}{compute_capability[1]} "
            f"block size {expected_flash_block_size}"
        ),
        compute_capability=compute_capability,
        versions=_STACK_PROBE.versions,
        arch=arch,
    )
