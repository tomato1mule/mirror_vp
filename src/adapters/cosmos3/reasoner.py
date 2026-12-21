import dataclasses

from typing_extensions import Self

import torch
import torch.nn as nn
from torch import Tensor
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import fully_shard

from ...core.attention.flex import FlexMask
from ...core.runtime import TRUNK_PRECISION
from ...core.stack import StackConfig, TransformerStack
from .config import DIM, FFN_DIM, HEAD_DIM, KV_NUM_HEADS, N_LAYERS, NANO_STACK, NUM_HEADS, VOCAB_SIZE

# The released name of each per-layer tensor -> its name inside one `TransformerBlock`.
# The three attention input projections are absent: they are fused into `qkv.qkv.weight`.
_LAYER_RENAME = {
    "self_attn.norm_q.weight": "qkv.norm_q.weight",
    "self_attn.norm_k.weight": "qkv.norm_k.weight",
    "self_attn.to_out.weight": "out_proj.o.weight",
    "input_layernorm.weight": "norm_attn.weight",
    "post_attention_layernorm.weight": "norm_ffn.weight",
    "mlp.gate_proj.weight": "ffn.gate_proj.weight",
    "mlp.up_proj.weight": "ffn.up_proj.weight",
    "mlp.down_proj.weight": "ffn.down_proj.weight",
}
_FUSED_QKV = ("self_attn.to_q.weight", "self_attn.to_k.weight", "self_attn.to_v.weight")


class TokenEmbedder(nn.Module):
    """Token ids -> tokens of the stream (released `embed_tokens`).

    `dtype` is a construction argument: a table lookup is exact in any dtype, and bf16 halves the
    151936 x 4096 table."""

    def __init__(self, vocab_size: int, dim: int, *, dtype: torch.dtype | None = None):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, dim, dtype=dtype)
        nn.init.normal_(self.embedding.weight, std=0.02)

    def forward(self, token_ids: Tensor) -> Tensor:
        """[*arr_shape] int64 -> [*arr_shape, dim]."""
        return self.embedding(token_ids)


class Reasoner(nn.Module):
    """Token embedding + a transformer stack, bf16. Encodes text into per-layer `(k, v)`."""

    @property
    def device(self) -> torch.device:
        return self.token_embedder.embedding.weight.device

    @property
    def n_layers(self) -> int:
        return self.trunk.n_layers

    def __init__(self, stack: StackConfig, *, vocab_size: int):
        super().__init__()
        self.trunk = TransformerStack(stack, dtype=torch.bfloat16)
        self.token_embedder = TokenEmbedder(vocab_size, stack.block.dim, dtype=torch.bfloat16)

    def encode_kv(
        self,
        *,
        token_ids: Tensor,
        pos: Tensor,
        attn_mask: FlexMask,
        activation_checkpointing: bool = False,
    ) -> list[tuple[Tensor, Tensor]]:
        """
        Args:
            token_ids: [*arr_shape] int64.
            pos: [..., 3: (t, h, w)], broadcastable to [*arr_shape, 3].
            attn_mask: SELF attention over [*arr_shape].
        Returns:
            `n_layers` `(k, v)` pairs, each [*arr_shape, kv_num_heads, head_dim] bf16: rotated and
            query/key-normalized, exactly what each layer attended.
        """
        hidden = self.token_embedder(token_ids).to(torch.bfloat16)
        _hidden, layer_kv = self.trunk(
            hidden,
            pos=pos,
            attn_mask=attn_mask,
            return_kv=True,
            activation_checkpointing=activation_checkpointing,
        )
        # Under `no_grad`, `TransformerStack` already compacts each `v` view out of the fused q/k/v
        # projection. Compact only if a caller ran under grad so a persistent text source never
        # retains the wider fused storage without paying a second 36-layer clone under `no_grad`.
        if torch.is_grad_enabled():
            layer_kv = [(key, value.clone()) for key, value in layer_kv]
        return layer_kv

    def compile_modules(self, **compile_kwargs) -> Self:
        self.trunk.compile_modules(**compile_kwargs)
        self.token_embedder.compile(**compile_kwargs)
        return self

    def shard(self, mesh: DeviceMesh) -> Self:
        """Forward-only FSDP2 shard of the frozen reasoner, for memory: no gradients exist, so there is
        no reduce and no optimizer state. Sharding costs one forward all-gather per step; the bf16
        parameters ride the all-gather as they are."""
        self.trunk.shard(mesh=mesh, reshard_after_forward=True)
        fully_shard(self.token_embedder, mesh=mesh, reshard_after_forward=True, mp_policy=TRUNK_PRECISION)
        return self


def released_reasoner_shapes(*, n_layers: int | None = None) -> dict[str, tuple[int, ...]]:
    """Every released tensor the reasoner reads, with the shape the Nano constants require; with
    `n_layers`, the tensors of a shallow build (the first `n_layers` layers)."""
    q_dim, kv_dim = NUM_HEADS * HEAD_DIM, KV_NUM_HEADS * HEAD_DIM
    shapes: dict[str, tuple[int, ...]] = {"embed_tokens.weight": (VOCAB_SIZE, DIM)}
    for layer in range(_resolve_n_layers(n_layers)):
        prefix = f"layers.{layer}"
        shapes.update(
            {
                f"{prefix}.self_attn.to_q.weight": (q_dim, DIM),
                f"{prefix}.self_attn.to_k.weight": (kv_dim, DIM),
                f"{prefix}.self_attn.to_v.weight": (kv_dim, DIM),
                f"{prefix}.self_attn.norm_q.weight": (HEAD_DIM,),
                f"{prefix}.self_attn.norm_k.weight": (HEAD_DIM,),
                f"{prefix}.self_attn.to_out.weight": (DIM, q_dim),
                f"{prefix}.input_layernorm.weight": (DIM,),
                f"{prefix}.post_attention_layernorm.weight": (DIM,),
                f"{prefix}.mlp.gate_proj.weight": (FFN_DIM, DIM),
                f"{prefix}.mlp.up_proj.weight": (FFN_DIM, DIM),
                f"{prefix}.mlp.down_proj.weight": (DIM, FFN_DIM),
            }
        )
    return shapes


def load_reasoner(weights: dict[str, Tensor], *, n_layers: int | None = None) -> Reasoner:
    """Materialize frozen bf16 `Reasoner` on CPU (`eval()`, `requires_grad=False`, fp32 rotary buffers).
    `n_layers` (`None` or `[1, N_LAYERS]`) matches the paired generator's depth."""
    n_layers = _resolve_n_layers(n_layers)
    shapes = released_reasoner_shapes(n_layers=n_layers)
    for key, shape in shapes.items():
        assert key in weights, f"released reasoner tensor {key} is missing"
        tensor = weights[key]
        assert tensor.device.type == "cpu", f"{key} is on {tensor.device}, expected CPU source storage"
        assert tensor.shape == shape, f"{key}: {[*tensor.shape]} vs the Nano shape {[*shape]}"
        assert tensor.dtype == torch.bfloat16, f"{key}: released tensors are bf16, got {tensor.dtype}"

    stack = NANO_STACK if n_layers == N_LAYERS else dataclasses.replace(NANO_STACK, n_layers=n_layers)
    with torch.device("meta"):
        reasoner = Reasoner(stack, vocab_size=VOCAB_SIZE)
    reasoner.load_state_dict(_remap(weights, n_layers=n_layers), strict=True, assign=True)

    unmaterialized = [
        name for name, tensor in (*reasoner.named_parameters(), *reasoner.named_buffers()) if tensor.is_meta
    ]
    assert not unmaterialized, f"unmaterialized tensors remain: {unmaterialized[:8]}"
    for name, parameter in reasoner.named_parameters():
        assert parameter.dtype == torch.bfloat16, f"reasoner parameter {name} is {parameter.dtype}, expected bf16"
    for name, buffer in reasoner.named_buffers():
        expected = torch.float32 if buffer.is_floating_point() else buffer.dtype
        assert buffer.dtype == expected, f"reasoner buffer {name} is {buffer.dtype}, expected {expected}"
    return reasoner.eval().requires_grad_(False)


def _resolve_n_layers(n_layers: int | None) -> int:
    if n_layers is None:
        return N_LAYERS
    if isinstance(n_layers, bool) or not isinstance(n_layers, int) or not 1 <= n_layers <= N_LAYERS:
        raise ValueError(f"n_layers must be None or an integer in [1, {N_LAYERS}], got {n_layers!r}")
    return n_layers


def _remap(weights: dict[str, Tensor], *, n_layers: int) -> dict[str, Tensor]:
    """Released tensors -> the complete `Reasoner` state dict of `n_layers` layers (bf16 weights)."""
    state: dict[str, Tensor] = {"token_embedder.embedding.weight": weights["embed_tokens.weight"]}
    for layer in range(n_layers):
        released, target = f"layers.{layer}", f"trunk.blocks.{layer}"
        state[f"{target}.qkv.qkv.weight"] = torch.cat([weights[f"{released}.{name}"] for name in _FUSED_QKV], dim=0)
        for released_name, target_name in _LAYER_RENAME.items():
            state[f"{target}.{target_name}"] = weights[f"{released}.{released_name}"]
    return state
