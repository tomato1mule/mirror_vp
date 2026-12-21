import json
import os
from collections.abc import Iterable
from pathlib import Path

from torch import Tensor

TRANSFORMER_SUBDIR = "transformer"
INDEX_NAME = "diffusion_pytorch_model.safetensors.index.json"

UNREAD_TOP_LEVEL_KEYS = (
    "action_modality_embed",
    "action_proj_in.bias.weight",
    "action_proj_in.fc.weight",
    "action_proj_out.bias.weight",
    "action_proj_out.fc.weight",
    "audio_modality_embed",
    "audio_proj_in.bias",
    "audio_proj_in.weight",
    "audio_proj_out.bias",
    "audio_proj_out.weight",
    "norm.weight",
    "lm_head.weight",
)


def read_index(checkpoint_dir: str | os.PathLike) -> dict[str, str]:
    """Tensor name -> shard file name of the release at `checkpoint_dir`. Reads no tensor."""
    index_path = Path(checkpoint_dir) / TRANSFORMER_SUBDIR / INDEX_NAME
    return json.loads(index_path.read_text())["weight_map"]


def read_released_weights(checkpoint_dir: str | os.PathLike, keys: Iterable[str]) -> dict[str, Tensor]:
    """Read the tensors named by `keys`, as CPU tensors in their stored dtype, from the release at
    `checkpoint_dir`. Each shard is opened at most once. A key absent from the index fails loudly.
    """
    from safetensors import safe_open

    transformer_dir = Path(checkpoint_dir) / TRANSFORMER_SUBDIR
    weight_map = read_index(checkpoint_dir)
    keys_by_shard: dict[str, list[str]] = {}
    for key in keys:
        assert key in weight_map, f"missing key in checkpoint index: {key}"
        keys_by_shard.setdefault(weight_map[key], []).append(key)
    tensors: dict[str, Tensor] = {}
    for shard_name, shard_keys in keys_by_shard.items():
        with safe_open(str(transformer_dir / shard_name), framework="pt", device="cpu") as shard_file:
            for key in shard_keys:
                tensors[key] = shard_file.get_tensor(key)
    return tensors
