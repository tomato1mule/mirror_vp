# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import torch

from ..core.attention.flex.policy import FlexRuntimePolicy, FlexTritonTiles, resolve_flex_runtime_policy

# AMD MI300X (gfx942): tuned on 28,800 video tokens / 128x128 blocks with the planner's 5-gather int32
# self-attention predicate. Default Inductor ROCm presets spill vector registers under that predicate
# (fwd preset (64, 64, 8 warps) spills 444 VGPRs; bwd preset (64, 128, 128, 64) spills 114-615 VGPRs),
# whereas these tiles do not: 1-layer fwd+bwd drops from 114.7 ms (presets + int64 IDs) to 29.6 ms.
# Note: tuned for sparse planner masks (~25% slower than presets on dense masks); re-measure if mask
# density or PyTorch version changes significantly.
_GFX942_TILES = FlexTritonTiles(
    fwd_block_m=128,
    fwd_block_n=32,
    fwd_num_warps=4,
    fwd_num_stages=1,
    bwd_block_m1=32,
    bwd_block_n1=128,
    bwd_block_m2=128,
    bwd_block_n2=32,
    bwd_num_warps=4,
    bwd_num_stages=1,
)

# AMD MI350X (gfx950): the same blocks with a two-stage backward. torch 2.14's own backward
# candidates on ROCm are all one-stage. One layer: backward 16.7 -> 12.5 ms, forward + backward
# 20.4 -> 16.1 ms; on the eight-GPU FP8 training step, 2.51 -> 2.35 s. Output, log-sum-exp and dQ
# are bitwise those of one stage; dK and dV differ in a few elements by one bf16 ulp (accumulation
# order). On MI300X the two-stage backward is 31% SLOWER (it spills 892 registers), so gfx942
# keeps one stage.
_GFX950_TILES = FlexTritonTiles(
    fwd_block_m=128,
    fwd_block_n=32,
    fwd_num_warps=4,
    fwd_num_stages=1,
    bwd_block_m1=32,
    bwd_block_n1=128,
    bwd_block_m2=128,
    bwd_block_n2=32,
    bwd_num_warps=4,
    bwd_num_stages=2,
)

PLANNER_TRITON_TILES_BY_ARCH: dict[str, FlexTritonTiles] = {
    "gfx942": _GFX942_TILES,
    "gfx950": _GFX950_TILES,
}


def resolve_planner_flex_policy(
    device: torch.types.Device, *, requested_block_size: tuple[int, int] | None = None
) -> FlexRuntimePolicy:
    """The shared resolver with the planner's training tile table.

    `requested_block_size`: `(q, kv)` to force a block size (tests on tiny geometries); by default
    the block size the device's backend wants."""
    return resolve_flex_runtime_policy(
        device, requested_block_size=requested_block_size, triton_tiles_by_arch=PLANNER_TRITON_TILES_BY_ARCH
    )
