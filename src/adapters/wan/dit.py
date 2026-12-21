# Precision contract: bf16 `TransformerStack` trunk with fp32 I/O & conditioning islands and fp64 diffusion I/O.
# Note: released Wan checkpoints attend all text tokens including padding; masking text padding alters upstream outputs.

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing_extensions import Self

import torch
import torch.nn as nn
from safetensors.torch import load_file as load_safetensors
from torch import Tensor
from torch.distributed.device_mesh import DeviceMesh

from ...core.attention.flex import FlexMask
from ...core.block import BlockConfig, BlockModulation
from ...core.builders import (
    AdaLNBuilder,
    AdaLSBuilder,
    ChunkedRoPEBuilder,
    CrossAttentionBuilder,
    LayerNormBuilder,
    MLPBuilder,
    SelfAttentionBuilder,
)
from ...core.norm import LayerNorm
from ...core.runtime import compile_fp32_islands, deny_outer_autocast, shard_fp32_islands
from ...core.stack import StackConfig, TransformerStack

HEAD_DIM = 128
ROPE_AXIS_DIMS = (44, 42, 42)  # (time, height, width) channels of one head
TEXT_DIM = 4096  # width of the text encoder's embeddings
TIME_FREQUENCY_DIM = 256
TIME_SCALE = 1000.0  # diffusion time in [0, 1] is embedded as t * TIME_SCALE
NORM_EPS = 1e-6


@dataclass(frozen=True)
class WanDiTConfig:
    patch_dim: int  # latent channels x prod(patch size), features ordered (pt ph pw c)
    dim: int
    num_heads: int
    ffn_dim: int
    n_layers: int

    def stack_config(self) -> StackConfig:
        block = BlockConfig(
            dim=self.dim,
            attention=SelfAttentionBuilder(
                num_heads=self.num_heads, kv_num_heads=self.num_heads, head_dim=HEAD_DIM, qk_norm_type="full", bias=True
            ),
            feed_forward=MLPBuilder(mid_dim=self.ffn_dim, act="GELU_approx", bias_1=True, bias_2=True),
            # The released model computes `norm(x) * (1 + scale) + shift` and gates by `gate`: the
            # effective scale is centred at 1, the effective gate at 0.
            norm=AdaLNBuilder(eps=NORM_EPS, use_rms_norm=False, learnable_shift=True, scale_offset=1.0),
            gate=AdaLSBuilder(learnable_gate=True, gate_offset=0.0),
            cross_attention=CrossAttentionBuilder(
                context_dim=self.dim,
                num_heads=self.num_heads,
                kv_num_heads=self.num_heads,
                head_dim=HEAD_DIM,
                qk_norm_type="full",
                bias=True,
                norm=LayerNormBuilder(eps=NORM_EPS),
            ),
        )
        return StackConfig(block=block, n_layers=self.n_layers, rope=ChunkedRoPEBuilder(axis_dims=ROPE_AXIS_DIMS))


WAN21_T2V_1_3B = WanDiTConfig(patch_dim=16 * 1 * 2 * 2, dim=1536, num_heads=12, ffn_dim=8960, n_layers=30)
WAN22_TI2V_5B = WanDiTConfig(patch_dim=48 * 1 * 2 * 2, dim=3072, num_heads=24, ffn_dim=14336, n_layers=30)


# ===============================================================================================
# fp32 islands.
# ===============================================================================================
class TimeEmbedding(nn.Module):
    def __init__(self, emb_dim: int, *, freq_dim: int = TIME_FREQUENCY_DIM, scale: float = TIME_SCALE):
        super().__init__()
        assert freq_dim % 2 == 0, f"freq_dim={freq_dim} must be even"
        self.freq_dim = freq_dim
        self.emb_dim = emb_dim
        self.scale = scale
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        # The frequency ladder is a constant table no checkpoint stores: computed once, on the CPU,
        # by the rule of `core/rope.py`, so that every device and vendor reads the same numbers. A
        # `meta` build has no values to hold, so the table then stays on the CPU until `.to(device)`.
        inv_freq = self._make_inv_freq()
        build_device = torch.get_default_device()
        if build_device.type == "meta":
            build_device = inv_freq.device
        self.register_buffer("inv_freq", inv_freq.to(build_device), persistent=False)  # [freq_dim // 2] fp64
        self.init_weights()

    def _make_inv_freq(self) -> Tensor:
        half = self.freq_dim // 2
        host = torch.device("cpu")
        return torch.pow(10000.0, -torch.arange(half, dtype=torch.float64, device=host) / half)

    def init_weights(self) -> None:
        device = self.mlp[0].weight.device
        if device.type == "meta":
            device = torch.get_default_device()
            if device.type == "meta":
                return
            self.to_empty(device=device)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
        with torch.no_grad():
            self.inv_freq.copy_(self._make_inv_freq().to(device=self.inv_freq.device, dtype=torch.float64))

    def _apply(self, fn, recurse: bool = True):
        # `.to(dtype=...)` must not downcast the fp64 ladder.
        saved = self.inv_freq
        super()._apply(fn, recurse=recurse)
        if not saved.is_meta and self.inv_freq.dtype != torch.float64:
            self.inv_freq = saved.to(device=self.inv_freq.device)
        return self

    def _sinusoidal_1d(self, position: Tensor) -> Tensor:
        """eq:  [cos(p * 10000^(-2i/D)) ; sin(p * 10000^(-2i/D))]
        position : 1-D tensor of any length.  Returns (len(position), freq_dim), fp64."""
        assert self.inv_freq.dtype == torch.float64, f"the ladder must stay fp64, got {self.inv_freq.dtype}"
        sinusoid = torch.outer(position.to(torch.float64), self.inv_freq)  # (N, half)
        return torch.cat([sinusoid.cos(), sinusoid.sin()], dim=1)  # (N, freq_dim)

    def forward(self, t: Tensor) -> Tensor:
        """[*arr_shape, 1] -> [*arr_shape, emb_dim], fp32."""
        assert t.shape[-1] == 1, f"Expected t with trailing 1-dim, got shape {[*t.shape]}"
        with torch.autocast(t.device.type, dtype=torch.float32):
            shape = t.shape[:-1]  # drop trailing 1
            sin = self._sinusoidal_1d(t.reshape(-1) * self.scale)
            sin = sin.reshape(*shape, self.freq_dim).float()
            out = self.mlp(sin)  # (..., emb_dim)
        return out


class PatchEmbedding(nn.Module):
    def __init__(self, patch_dim: int, emb_dim: int):
        super().__init__()
        self.proj = nn.Linear(patch_dim, emb_dim, bias=True)
        self.init_weights()

    def init_weights(self) -> None:
        if self.proj.weight.device.type == "meta":
            self.to_empty(device=torch.get_default_device())
        if self.proj.weight.device.type == "meta":
            return
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.1)
                nn.init.zeros_(m.bias)

    def forward(self, x_t: Tensor) -> Tensor:
        """[*arr_shape, patch_dim] -> [*arr_shape, emb_dim], fp32."""
        with torch.autocast(x_t.device.type, dtype=torch.float32):
            out = self.proj(x_t.float())
        return out


class TextEmbedding(nn.Module):
    def __init__(self, dim: int, *, input_dim: int = TEXT_DIM):
        super().__init__()
        self.dim = dim
        self.proj = nn.Sequential(
            nn.Linear(input_dim, dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(dim, dim),
        )
        self.init_weights()

    def init_weights(self) -> None:
        if self.proj[0].weight.device.type == "meta":
            self.to_empty(device=torch.get_default_device())
        if self.proj[0].weight.device.type == "meta":
            return
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)

    def forward(self, text_embedding: Tensor) -> Tensor:
        """[*text_arr_shape, input_dim] -> [*text_arr_shape, dim], fp32."""
        with torch.autocast(text_embedding.device.type, dtype=torch.float32):
            out = self.proj(text_embedding.float())
        return out


class CondProjector(nn.Module):
    """Time embedding -> the six per-token offsets of every block's norms and gates."""

    def __init__(self, cond_dim: int, emb_dim: int):
        super().__init__()
        self.proj = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, emb_dim * 6, bias=True))
        self.init_weights()

    def init_weights(self) -> None:
        if self.proj[1].weight.device.type == "meta":
            self.to_empty(device=torch.get_default_device())
        if self.proj[1].weight.device.type == "meta":
            return
        for m in self.proj.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, cond: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """
        Args:
            cond: [..., cond_dim]
        Returns:
            (shift_attn, scale_attn, gate_attn, shift_ffn, scale_ffn, gate_ffn), each [..., emb_dim], fp32.
        """
        with torch.autocast(cond.device.type, dtype=torch.float32):
            (shift_a, scale_a, gate_a, shift_f, scale_f, gate_f) = self.proj(cond.float()).chunk(6, dim=-1)
        return shift_a, scale_a, gate_a, shift_f, scale_f, gate_f


class Head(nn.Module):
    def __init__(self, emb_dim: int, output_dim: int):
        super().__init__()
        self.emb_dim = emb_dim
        self.output_dim = output_dim
        self.norm = LayerNorm(emb_dim, eps=NORM_EPS, elementwise_affine=False)
        self.proj = nn.Linear(emb_dim, output_dim, bias=True)
        self.modulation = nn.Parameter(torch.empty(2, emb_dim))  # [2, emb_dim]; init_weights() owns the draw
        self.init_weights()

    def init_weights(self) -> None:
        if self.proj.weight.device.type == "meta":
            self.to_empty(device=torch.get_default_device())
        if self.proj.weight.device.type == "meta":
            return
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.norm.init_weights()
        nn.init.normal_(self.modulation, mean=0.0, std=self.emb_dim**-0.5)

    def forward(self, x: Tensor, *, cond: Tensor | None = None) -> Tensor:
        """
        Args:
            x: [*arr_shape, emb_dim]
            cond: [..., emb_dim] broadcastable to [*arr_shape, emb_dim], fp32.
        Returns:
            [*arr_shape, output_dim], fp32.
        """
        modulation = self.modulation.float()
        if cond is not None:
            modulation = modulation + cond.float().unsqueeze(-2)  # [2, dim] + [..., 1, dim]
        shift, scale = modulation.unbind(dim=-2)  # 2 x [..., dim]
        # `self.norm(x)` returns x's dtype: the trunk's bf16 stream is normalized in fp32 and rounded
        # back to bf16 before the fp32 modulation. (The released implementation keeps an fp32
        # residual stream, so there the normalized stream is never rounded.)
        out: Tensor = (self.norm(x) * (1 + scale) + shift).to(torch.float32)
        with torch.autocast(out.device.type, dtype=torch.float32):
            out = self.proj(out)
        return out


# ===============================================================================================
# The model.
# ===============================================================================================
class WanDiT(nn.Module):
    @classmethod
    def wan21_t2v_1_3b(cls, *, dtype: torch.dtype | None = None) -> "WanDiT":
        return cls(WAN21_T2V_1_3B, dtype=dtype)

    @classmethod
    def wan22_ti2v_5b(cls, *, dtype: torch.dtype | None = None) -> "WanDiT":
        return cls(WAN22_TI2V_5B, dtype=dtype)

    @property
    def n_layers(self) -> int:
        return self.trunk.n_layers

    @property
    def device(self) -> torch.device:
        return self.patch_embedding.proj.weight.device

    def __init__(self, config: WanDiTConfig, *, dtype: torch.dtype | None = None):
        """`dtype` is the storage dtype of the trunk's parameters: `None` keeps fp32 master weights.
        The released checkpoints are fp32, so only an fp32 trunk holds them exactly; a bf16 trunk
        rounds the norm, gate and q/k-norm parameters as well as the Linear weights. The islands are
        always fp32."""
        super().__init__()
        self.config = config
        self.trunk = TransformerStack(config.stack_config(), dtype=dtype)
        self.time_embedding = TimeEmbedding(emb_dim=config.dim)
        self.patch_embedding = PatchEmbedding(patch_dim=config.patch_dim, emb_dim=config.dim)
        self.text_embedding = TextEmbedding(dim=config.dim)
        self.project_cond = CondProjector(cond_dim=config.dim, emb_dim=config.dim)
        self.head = Head(emb_dim=config.dim, output_dim=config.patch_dim)

    def forward(
        self,
        *,
        x_t: Tensor,
        pos: Tensor,
        t: Tensor,
        text_embedding: Tensor,
        attn_mask: FlexMask,
        cross_attn_mask: FlexMask,
        activation_checkpointing: bool = True,
    ) -> Tensor:
        """
        Args:
            x_t: [*arr_shape, patch_dim], fp64.
            pos: [..., 3] (time, height, width), broadcastable to [*arr_shape, 3].
            t: [..., 1], fp64, broadcastable to x_t.shape — per-token diffusion time in [0, 1].
            text_embedding: [*text_arr_shape, TEXT_DIM].
            attn_mask: self-attention, queries and keys over [*arr_shape].
            cross_attn_mask: queries over [*arr_shape], keys over [*text_arr_shape].
        Returns:
            v_pred: [*arr_shape, patch_dim], fp64.
        """
        # ----------------------------------------------------------------------------
        # Validate inputs
        # ----------------------------------------------------------------------------
        deny_outer_autocast(type(self).__name__, x_t.device.type)
        assert x_t.dtype == t.dtype == torch.float64, f"Inputs must be fp64, got {x_t.dtype} and {t.dtype}"
        assert t.shape[-1] == 1, f"t.shape must end with 1: {[*t.shape]}"
        assert len(x_t.shape) == len(t.shape), (
            f"x_t.shape and t.shape must have the same number of dimensions: {[*x_t.shape]} vs {[*t.shape]}"
        )
        try:
            assert x_t.shape == torch.broadcast_shapes(x_t.shape, t.shape), (
                f"t.shape cannot be broadcasted to x_t.shape : {[*x_t.shape]} vs {[*t.shape]}"
            )
        except RuntimeError:
            raise ValueError(f"t.shape cannot be broadcasted to x_t.shape : {[*x_t.shape]} vs {[*t.shape]}")

        # ----------------------------------------------------------------------------
        # Forward
        # ----------------------------------------------------------------------------
        x = self.patch_embedding(x_t).to(torch.bfloat16)
        cond = self.time_embedding(t).to(torch.float32)
        y = self.text_embedding(text_embedding).to(torch.bfloat16)

        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = self.project_cond(cond)
        modulation = BlockModulation(
            attn_scale=scale_a,
            attn_shift=shift_a,
            attn_gate=gate_a,
            ffn_scale=scale_f,
            ffn_shift=shift_f,
            ffn_gate=gate_f,
        )
        x = self.trunk(
            x,
            attn_mask=attn_mask,
            pos=pos,
            modulations=[modulation] * self.n_layers,  # one projection, shared by every layer
            context=y,
            context_mask=cross_attn_mask,
            activation_checkpointing=activation_checkpointing,
        )
        v_pred = self.head(x, cond=cond)
        return v_pred.double()

    # ===========================================================================================
    # Runtime. Order: [FP8 conversion of `trunk`] -> compile_modules -> shard.
    # ===========================================================================================
    def _fp32_islands(self) -> tuple[nn.Module, ...]:
        return self.patch_embedding, self.time_embedding, self.text_embedding, self.project_cond, self.head

    def init_weights(self) -> None:
        self.trunk.init_weights()
        for island in self._fp32_islands():
            island.init_weights()

    def use_fp8_train(self) -> Self:
        self.trunk.use_fp8_train()
        return self

    def quantize(self) -> Self:
        """INFERENCE: quantize trunk Linears with per-row FP8 scaling (islands stay fp32)."""
        from torchao.quantization import PerRow

        self.trunk.quantize(granularity=PerRow())
        return self

    def compile_modules(self, **compile_kwargs) -> Self:
        self.trunk.compile_modules(**compile_kwargs)
        compile_fp32_islands(*self._fp32_islands(), **compile_kwargs)
        return self

    def shard(self, mesh: DeviceMesh, *, reshard_after_forward: bool = True) -> Self:
        from torch.distributed.fsdp import fully_shard

        self.trunk.shard(mesh=mesh, reshard_after_forward=reshard_after_forward)
        shard_fp32_islands(*self._fp32_islands(), mesh=mesh, reshard_after_forward=reshard_after_forward)
        return fully_shard(self, mesh=mesh, reshard_after_forward=reshard_after_forward)

    # ===========================================================================================
    # Released checkpoints.
    # ===========================================================================================
    def load_wan_checkpoint(self, sd_raw: dict[str, Tensor]):
        """Load a released Wan diffusion state dict (`read_wan_checkpoint`) into this model, strictly."""
        sd = remap_wan_checkpoint(sd_raw, n_layers=self.n_layers, dim=self.config.dim)
        return self.load_state_dict(sd, strict=True)


def read_wan_checkpoint(checkpoint_dir: Path) -> dict[str, Tensor]:
    """The diffusion state dict of a released Wan directory: `diffusion_pytorch_model.safetensors`,
    or the shards named by `diffusion_pytorch_model.safetensors.index.json`. Tensors stay on the CPU."""
    checkpoint_dir = Path(checkpoint_dir)
    single = checkpoint_dir / "diffusion_pytorch_model.safetensors"
    if single.is_file():
        return load_safetensors(str(single))
    index = json.loads((checkpoint_dir / "diffusion_pytorch_model.safetensors.index.json").read_text())
    sd: dict[str, Tensor] = {}
    for shard in sorted(set(index["weight_map"].values())):
        sd.update(load_safetensors(str(checkpoint_dir / shard)))
    assert set(sd) == set(index["weight_map"]), "the shards do not hold exactly the keys the index names"
    return sd


def remap_wan_checkpoint(sd_raw: dict[str, Tensor], *, n_layers: int, dim: int) -> dict[str, Tensor]:
    """Released Wan keys -> `WanDiT` parameter paths. Three transforms are not one-to-one:
    the patch-embedding Conv3d becomes a Linear over (pt ph pw c) features, c fastest; the
    self-attention q, k, v are fused into one `qkv` Linear and the cross-attention k, v into one `kv`
    Linear; the per-block `modulation [1, 6, dim]` is split into the six learned norm and gate bases.
    Everything else is a rename."""
    out: dict[str, Tensor] = {}

    # --- patch embedding: Conv3d [dim, in_ch, kT, kH, kW] -> Linear [dim, kT*kH*kW*in_ch], c fastest ---
    conv_w = sd_raw["patch_embedding.weight"]
    patch_dim = math.prod(conv_w.shape[1:])
    out["patch_embedding.proj.weight"] = conv_w.permute(0, 2, 3, 4, 1).reshape(dim, patch_dim)
    out["patch_embedding.proj.bias"] = sd_raw["patch_embedding.bias"]

    # --- time / text / conditioning projector / head ---
    for j in (0, 2):
        out[f"time_embedding.mlp.{j}.weight"] = sd_raw[f"time_embedding.{j}.weight"]
        out[f"time_embedding.mlp.{j}.bias"] = sd_raw[f"time_embedding.{j}.bias"]
        out[f"text_embedding.proj.{j}.weight"] = sd_raw[f"text_embedding.{j}.weight"]
        out[f"text_embedding.proj.{j}.bias"] = sd_raw[f"text_embedding.{j}.bias"]
    out["project_cond.proj.1.weight"] = sd_raw["time_projection.1.weight"]
    out["project_cond.proj.1.bias"] = sd_raw["time_projection.1.bias"]
    out["head.proj.weight"] = sd_raw["head.head.weight"]
    out["head.proj.bias"] = sd_raw["head.head.bias"]
    out["head.modulation"] = sd_raw["head.modulation"].reshape(2, dim)  # [1, 2, dim] -> [2, dim]

    # --- per block ---
    for i in range(n_layers):
        P, Q = f"blocks.{i}", f"trunk.blocks.{i}"
        # modulation [1, 6, dim] -> six bases. Order: shift_a, scale_a, gate_a, shift_f, scale_f, gate_f.
        m = sd_raw[f"{P}.modulation"].reshape(6, dim)
        out[f"{Q}.norm_attn.shift"] = m[0]
        out[f"{Q}.norm_attn.scale"] = m[1]
        out[f"{Q}.adals_attn.gate"] = m[2]
        out[f"{Q}.norm_ffn.shift"] = m[3]
        out[f"{Q}.norm_ffn.scale"] = m[4]
        out[f"{Q}.adals_ffn.gate"] = m[5]
        # Weight-decay centres of the released semantics: `norm(x) * (1 + scale)` (the effective
        # scale `m + 1` decays toward 1) and a bare residual gate (the effective gate `m` decays to 0).
        out[f"{Q}.norm_attn.scale_offset"] = torch.ones((), device=m.device, dtype=m.dtype)
        out[f"{Q}.norm_ffn.scale_offset"] = torch.ones((), device=m.device, dtype=m.dtype)
        out[f"{Q}.adals_attn.gate_offset"] = torch.zeros((), device=m.device, dtype=m.dtype)
        out[f"{Q}.adals_ffn.gate_offset"] = torch.zeros((), device=m.device, dtype=m.dtype)
        # self-attention (fuse q, k, v)
        qw, kw, vw = (sd_raw[f"{P}.self_attn.{x}.weight"] for x in "qkv")
        qb, kb, vb = (sd_raw[f"{P}.self_attn.{x}.bias"] for x in "qkv")
        out[f"{Q}.qkv.qkv.weight"] = torch.cat([qw, kw, vw], dim=0)
        out[f"{Q}.qkv.qkv.bias"] = torch.cat([qb, kb, vb], dim=0)
        out[f"{Q}.qkv.norm_q.weight"] = sd_raw[f"{P}.self_attn.norm_q.weight"]
        out[f"{Q}.qkv.norm_k.weight"] = sd_raw[f"{P}.self_attn.norm_k.weight"]
        out[f"{Q}.out_proj.o.weight"] = sd_raw[f"{P}.self_attn.o.weight"]
        out[f"{Q}.out_proj.o.bias"] = sd_raw[f"{P}.self_attn.o.bias"]
        # cross-attention (q separate; fuse k, v) and its pre-norm (`norm3` of the release)
        out[f"{Q}.cross_attn.input_norm.weight"] = sd_raw[f"{P}.norm3.weight"]
        out[f"{Q}.cross_attn.input_norm.bias"] = sd_raw[f"{P}.norm3.bias"]
        out[f"{Q}.cross_attn.qkv.q.weight"] = sd_raw[f"{P}.cross_attn.q.weight"]
        out[f"{Q}.cross_attn.qkv.q.bias"] = sd_raw[f"{P}.cross_attn.q.bias"]
        ckw, cvw = (sd_raw[f"{P}.cross_attn.{x}.weight"] for x in "kv")
        ckb, cvb = (sd_raw[f"{P}.cross_attn.{x}.bias"] for x in "kv")
        out[f"{Q}.cross_attn.qkv.kv.weight"] = torch.cat([ckw, cvw], dim=0)
        out[f"{Q}.cross_attn.qkv.kv.bias"] = torch.cat([ckb, cvb], dim=0)
        out[f"{Q}.cross_attn.qkv.norm_q.weight"] = sd_raw[f"{P}.cross_attn.norm_q.weight"]
        out[f"{Q}.cross_attn.qkv.norm_k.weight"] = sd_raw[f"{P}.cross_attn.norm_k.weight"]
        out[f"{Q}.cross_attn.out_proj.o.weight"] = sd_raw[f"{P}.cross_attn.o.weight"]
        out[f"{Q}.cross_attn.out_proj.o.bias"] = sd_raw[f"{P}.cross_attn.o.bias"]
        # feed-forward
        out[f"{Q}.ffn.fc1.weight"] = sd_raw[f"{P}.ffn.0.weight"]
        out[f"{Q}.ffn.fc1.bias"] = sd_raw[f"{P}.ffn.0.bias"]
        out[f"{Q}.ffn.fc2.weight"] = sd_raw[f"{P}.ffn.2.weight"]
        out[f"{Q}.ffn.fc2.bias"] = sd_raw[f"{P}.ffn.2.bias"]
    return out
