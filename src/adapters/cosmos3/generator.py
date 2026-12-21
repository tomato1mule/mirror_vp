import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass
from typing_extensions import Self

import torch
import torch.nn as nn
from torch import Tensor
from torch.distributed.device_mesh import DeviceMesh

from ...core.attention.flex import FlexMask
from ...core.runtime import compile_fp32_islands, deny_outer_autocast, shard_fp32_islands
from ...core.stack import StackConfig, TowerKvSource, TransformerStack
from .config import (
    DIM,
    FFN_DIM,
    HEAD_DIM,
    KV_NUM_HEADS,
    N_LAYERS,
    NANO_STACK,
    NUM_HEADS,
    PATCH_LATENT_DIM,
    RMS_NORM_EPS,
    SPATIAL_PATCH,
    TIMESTEP_FREQUENCY_DIM,
)
from .io_modules import PatchProjIn, TimestepEmbedder, VelocityHead


@dataclass(frozen=True)
class GeneratorConfig:
    stack: StackConfig
    patch_latent_dim: int  # channels of one token's latent patch
    timestep_frequency_dim: int = 256
    timestep_max_period: float = 10_000.0
    head_norm_eps: float = 1e-6


NANO_GENERATOR = GeneratorConfig(
    stack=NANO_STACK,
    patch_latent_dim=PATCH_LATENT_DIM,
    timestep_frequency_dim=TIMESTEP_FREQUENCY_DIM,
    timestep_max_period=10_000.0,
    head_norm_eps=RMS_NORM_EPS,
)


def patchify(latents: Tensor) -> Tensor:
    """[..., h, w, c] latents -> [..., (h/2)*(w/2), 4c] patch tokens (2x2 latent pixels each)."""
    *lead, h, w, c = latents.shape
    grid_h, grid_w = h // SPATIAL_PATCH, w // SPATIAL_PATCH
    assert h == grid_h * SPATIAL_PATCH and w == grid_w * SPATIAL_PATCH, f"latent grid {h}x{w} must be even"
    x = latents.view(*lead, grid_h, SPATIAL_PATCH, grid_w, SPATIAL_PATCH, c)
    x = x.movedim(-4, -3)  # [..., grid_h, grid_w, PATCH, PATCH, c]
    return x.reshape(*lead, grid_h * grid_w, SPATIAL_PATCH * SPATIAL_PATCH * c)


def unpatchify(patches: Tensor, *, latent_grid_hw: tuple[int, int]) -> Tensor:
    """Inverse of `patchify`: [..., grid_h*grid_w, 4c] -> [..., h, w, c]."""
    grid_h, grid_w = latent_grid_hw
    *lead, n_patch, patch_dim = patches.shape
    assert n_patch == grid_h * grid_w and patch_dim % (SPATIAL_PATCH * SPATIAL_PATCH) == 0, (
        f"{[*patches.shape]} vs [..., {grid_h * grid_w}, {SPATIAL_PATCH * SPATIAL_PATCH} * c]"
    )
    x = patches.view(*lead, grid_h, grid_w, SPATIAL_PATCH, SPATIAL_PATCH, patch_dim // (SPATIAL_PATCH * SPATIAL_PATCH))
    x = x.movedim(-3, -4)  # [..., grid_h, PATCH, grid_w, PATCH, c]
    return x.reshape(*lead, grid_h * SPATIAL_PATCH, grid_w * SPATIAL_PATCH, -1)


class VideoGenerator(nn.Module):
    @property
    def n_layers(self) -> int:
        return self.trunk.n_layers

    @property
    def device(self) -> torch.device:
        return self.patch_proj_in.proj.weight.device

    def __init__(self, config: GeneratorConfig, *, dtype: torch.dtype | None = None):
        """`dtype` is the storage dtype of the trunk's parameters: `None` keeps fp32 master
        weights (training), bf16 halves a frozen inference build. The islands are always fp32."""
        super().__init__()
        self.config = config
        dim = config.stack.block.dim
        self.trunk = TransformerStack(config.stack, dtype=dtype)
        self.patch_proj_in = PatchProjIn(config.patch_latent_dim, dim)
        self.time_embedder = TimestepEmbedder(
            dim, frequency_dim=config.timestep_frequency_dim, max_period=config.timestep_max_period
        )
        self.velocity_head = VelocityHead(dim, config.patch_latent_dim, eps=config.head_norm_eps)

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
        """
        Args:
            x_t: [*arr_shape, patch_latent_dim] — latent patches, noisy or clean.
            pos: [..., n_axes], broadcastable to [*arr_shape, n_axes].
            t: [*arr_shape, 1] — per-token diffusion time.
            noisy_mask: [*arr_shape] — 1 where the token is noisy, 0 where it is clean. The time
                embedding is added only where this is 1.
            attn_mask: SELF attention over [*arr_shape].
            cross_kvs: `(kv_caches, mask)` per other key set this forward reads.
        Returns:
            hidden: [*arr_shape, dim], bf16; and — when `return_kv` — the `(k, v)` each layer attended.
        """
        deny_outer_autocast(type(self).__name__, x_t.device.type)
        x = self.patch_proj_in(x_t.float())  # shape: [*arr_shape, dim], fp32
        time_embedding = self.time_embedder(t) * noisy_mask.unsqueeze(-1)  # noisy tokens only
        return self.trunk(
            (x + time_embedding).to(torch.bfloat16),
            pos=pos,
            attn_mask=attn_mask,
            cross_kvs=cross_kvs,
            return_kv=return_kv,
            activation_checkpointing=activation_checkpointing,
        )

    def velocity(self, hidden: Tensor) -> Tensor:
        """[*arr_shape, dim] -> [*arr_shape, patch_latent_dim], fp64."""
        deny_outer_autocast(type(self).__name__, hidden.device.type)
        return self.velocity_head(hidden)

    def init_weights(self) -> None:
        self.trunk.init_weights()
        self.patch_proj_in.init_weights()
        self.time_embedder.init_weights()
        self.velocity_head.init_weights()

    # ===========================================================================================
    # Runtime. Order: [FP8 conversion] -> compile_modules -> shard.
    # ===========================================================================================
    def use_fp8_train(self) -> Self:
        self.trunk.use_fp8_train()  # trunk Linear layers only; islands stay fp32
        return self

    def quantize(self) -> Self:
        self.trunk.quantize()
        return self

    def compile_modules(self, **compile_kwargs) -> Self:
        self.trunk.compile_modules(**compile_kwargs)
        compile_fp32_islands(self.patch_proj_in, self.time_embedder, self.velocity_head, **compile_kwargs)
        return self

    def shard(self, mesh: DeviceMesh, *, reshard_after_forward: bool = True) -> Self:
        self.trunk.shard(mesh=mesh, reshard_after_forward=reshard_after_forward)
        shard_fp32_islands(
            self.patch_proj_in,
            self.time_embedder,
            self.velocity_head,
            mesh=mesh,
            reshard_after_forward=reshard_after_forward,
        )
        return self


# ===============================================================================================
# The released weights.
# ===============================================================================================
# The released name of each per-layer tensor -> its name inside one `TransformerBlock`.
# The three attention input projections are absent: they are fused into `qkv.qkv.weight`.
_LAYER_RENAME = {
    "self_attn.norm_added_q.weight": "qkv.norm_q.weight",
    "self_attn.norm_added_k.weight": "qkv.norm_k.weight",
    "self_attn.to_add_out.weight": "out_proj.o.weight",
    "input_layernorm_moe_gen.weight": "norm_attn.weight",
    "post_attention_layernorm_moe_gen.weight": "norm_ffn.weight",
    "mlp_moe_gen.gate_proj.weight": "ffn.gate_proj.weight",
    "mlp_moe_gen.up_proj.weight": "ffn.up_proj.weight",
    "mlp_moe_gen.down_proj.weight": "ffn.down_proj.weight",
}
_FUSED_QKV = ("self_attn.add_q_proj.weight", "self_attn.add_k_proj.weight", "self_attn.add_v_proj.weight")

# The released name of each input/output tensor -> its name inside `VideoGenerator`.
_IO_RENAME = {
    "proj_in.weight": "patch_proj_in.proj.weight",
    "proj_in.bias": "patch_proj_in.proj.bias",
    "time_embedder.linear_1.weight": "time_embedder.linear_1.weight",
    "time_embedder.linear_1.bias": "time_embedder.linear_1.bias",
    "time_embedder.linear_2.weight": "time_embedder.linear_2.weight",
    "time_embedder.linear_2.bias": "time_embedder.linear_2.bias",
    "norm_moe_gen.weight": "velocity_head.norm.weight",
    "proj_out.weight": "velocity_head.proj.weight",
    "proj_out.bias": "velocity_head.proj.bias",
}


def nano_generator_config(*, n_layers: int | None = None) -> GeneratorConfig:
    """The Nano generator architecture; `n_layers` truncates its depth (`None`: all `N_LAYERS`)."""
    n_layers = _resolve_n_layers(n_layers)
    if n_layers == N_LAYERS:
        return NANO_GENERATOR
    return dataclasses.replace(NANO_GENERATOR, stack=dataclasses.replace(NANO_GENERATOR.stack, n_layers=n_layers))


def released_generator_shapes(*, n_layers: int | None = None) -> dict[str, tuple[int, ...]]:
    """Every released tensor the generator reads, with the shape the Nano constants require; with
    `n_layers`, the tensors of a shallow build (the first `n_layers` layers)."""
    q_dim, kv_dim = NUM_HEADS * HEAD_DIM, KV_NUM_HEADS * HEAD_DIM
    shapes: dict[str, tuple[int, ...]] = {
        "proj_in.weight": (DIM, PATCH_LATENT_DIM),
        "proj_in.bias": (DIM,),
        "time_embedder.linear_1.weight": (DIM, TIMESTEP_FREQUENCY_DIM),
        "time_embedder.linear_1.bias": (DIM,),
        "time_embedder.linear_2.weight": (DIM, DIM),
        "time_embedder.linear_2.bias": (DIM,),
        "norm_moe_gen.weight": (DIM,),
        "proj_out.weight": (PATCH_LATENT_DIM, DIM),
        "proj_out.bias": (PATCH_LATENT_DIM,),
    }
    for layer in range(_resolve_n_layers(n_layers)):
        prefix = f"layers.{layer}"
        shapes.update(
            {
                f"{prefix}.self_attn.add_q_proj.weight": (q_dim, DIM),
                f"{prefix}.self_attn.add_k_proj.weight": (kv_dim, DIM),
                f"{prefix}.self_attn.add_v_proj.weight": (kv_dim, DIM),
                f"{prefix}.self_attn.norm_added_q.weight": (HEAD_DIM,),
                f"{prefix}.self_attn.norm_added_k.weight": (HEAD_DIM,),
                f"{prefix}.self_attn.to_add_out.weight": (DIM, q_dim),
                f"{prefix}.input_layernorm_moe_gen.weight": (DIM,),
                f"{prefix}.post_attention_layernorm_moe_gen.weight": (DIM,),
                f"{prefix}.mlp_moe_gen.gate_proj.weight": (FFN_DIM, DIM),
                f"{prefix}.mlp_moe_gen.up_proj.weight": (FFN_DIM, DIM),
                f"{prefix}.mlp_moe_gen.down_proj.weight": (DIM, FFN_DIM),
            }
        )
    return shapes


def load_generator(
    weights: dict[str, Tensor], *, dtype: torch.dtype | None, n_layers: int | None = None
) -> VideoGenerator:
    """Materialize `VideoGenerator` on CPU from released bf16 tensors (`weights.read_released_weights`).

    Args:
        weights: mapping containing all tensors in `released_generator_shapes(n_layers=n_layers)` (CPU bf16)
        dtype: trunk parameter dtype (`None` keeps fp32 master weights for training; `torch.bfloat16` for
            frozen inference). I/O islands (`patch_proj_in`, `time_embedder`, `velocity_head`) stay fp32.
        n_layers: `None` loads full depth (`N_LAYERS`); an int in `[1, N_LAYERS]` builds a truncated prefix.
    """
    n_layers = _resolve_n_layers(n_layers)
    shapes = released_generator_shapes(n_layers=n_layers)
    for key, shape in shapes.items():
        assert key in weights, f"released generator tensor {key} is missing"
        tensor = weights[key]
        assert tensor.device.type == "cpu", f"{key} is on {tensor.device}, expected CPU source storage"
        assert tensor.shape == shape, f"{key}: {[*tensor.shape]} vs the Nano shape {[*shape]}"
        assert tensor.dtype == torch.bfloat16, f"{key}: released tensors are bf16, got {tensor.dtype}"

    trunk_dtype = torch.float32 if dtype is None else dtype
    with torch.device("meta"):
        generator = VideoGenerator(nano_generator_config(n_layers=n_layers), dtype=dtype)
    generator.load_state_dict(_remap(weights, trunk_dtype=trunk_dtype, n_layers=n_layers), strict=True, assign=True)

    unmaterialized = [
        name for name, tensor in (*generator.named_parameters(), *generator.named_buffers()) if tensor.is_meta
    ]
    assert not unmaterialized, f"unmaterialized tensors remain: {unmaterialized[:8]}"
    for name, parameter in generator.trunk.named_parameters():
        assert parameter.dtype == trunk_dtype, f"trunk parameter {name} is {parameter.dtype}, expected {trunk_dtype}"
    for name, buffer in generator.trunk.named_buffers():
        expected = torch.float32 if buffer.is_floating_point() else buffer.dtype
        assert buffer.dtype == expected, f"trunk buffer {name} is {buffer.dtype}, expected {expected}"
    for island_name in ("patch_proj_in", "time_embedder", "velocity_head"):
        island = generator.get_submodule(island_name)
        for name, tensor in (*island.named_parameters(), *island.named_buffers()):
            assert tensor.dtype == torch.float32, f"{island_name}.{name} is {tensor.dtype}, expected torch.float32"
    return generator


def _resolve_n_layers(n_layers: int | None) -> int:
    if n_layers is None:
        return N_LAYERS
    if isinstance(n_layers, bool) or not isinstance(n_layers, int) or not 1 <= n_layers <= N_LAYERS:
        raise ValueError(f"n_layers must be None or an integer in [1, {N_LAYERS}], got {n_layers!r}")
    return n_layers


def _remap(weights: dict[str, Tensor], *, trunk_dtype: torch.dtype, n_layers: int) -> dict[str, Tensor]:
    """Released tensors -> the complete `VideoGenerator` state dict of `n_layers` layers (trunk in
    `trunk_dtype`, IO pieces in fp32)."""
    state: dict[str, Tensor] = {target: weights[released].to(torch.float32) for released, target in _IO_RENAME.items()}
    for layer in range(n_layers):
        released, target = f"layers.{layer}", f"trunk.blocks.{layer}"
        fused = torch.cat([weights[f"{released}.{name}"] for name in _FUSED_QKV], dim=0)
        state[f"{target}.qkv.qkv.weight"] = fused.to(trunk_dtype)
        for released_name, target_name in _LAYER_RENAME.items():
            state[f"{target}.{target_name}"] = weights[f"{released}.{released_name}"].to(trunk_dtype)
    return state
