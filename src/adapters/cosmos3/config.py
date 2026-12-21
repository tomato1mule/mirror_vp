from dataclasses import dataclass

import torch

from ...core.block import BlockConfig
from ...core.builders import RMSNormBuilder, SelfAttentionBuilder, SwiGLUBuilder
from ...core.rope import PairLayout, RoPE
from ...core.stack import StackConfig

DIM = 4096
NUM_HEADS = 32
KV_NUM_HEADS = 8
HEAD_DIM = 128
FFN_DIM = 12288
N_LAYERS = 36
VOCAB_SIZE = 151936
RMS_NORM_EPS = 1e-6

ROPE_THETA = 5_000_000.0
MROPE_SECTION = (24, 20, 20)  # rotation pairs given to the (t, h, w) axes

LATENT_CHANNELS = 48  # channels of one latent voxel of the video autoencoder
PATCH_SIZE = (1, 2, 2)  # (t, h, w) latent voxels per generator token
SPATIAL_PATCH = PATCH_SIZE[1]  # one token is SPATIAL_PATCH x SPATIAL_PATCH latent pixels of one latent frame
assert PATCH_SIZE == (1, SPATIAL_PATCH, SPATIAL_PATCH), f"one frame and a square patch per token, got {PATCH_SIZE}"
PATCH_LATENT_DIM = LATENT_CHANNELS * PATCH_SIZE[0] * PATCH_SIZE[1] * PATCH_SIZE[2]  # 192
TIMESTEP_FREQUENCY_DIM = 256

GEN_TIME_UNITS_PER_SECOND = 6.0  # 24 fps base rate / 4x temporal VAE compression
MROPE_TEXT_VIDEO_MARGIN = 15000  # temporal gap placed between text tokens and the video frames they precede


@dataclass(frozen=True)
class Cosmos3RoPEBuilder:
    """Interleaved 3D mRoPE (`mrope_interleaved: true`, sections `(24, 20, 20)` over `HALF_SPLIT` pairs
    `(j, j + HEAD_DIM // 2)`): one progression `omega[j] = ROPE_THETA ** (-2j / HEAD_DIM)`, with pair `j`
    reading axis `j % 3` for `j < 60` and temporal axis `0` thereafter. Built on CPU so `meta` loads
    with `assign=True` keep concrete frequencies."""

    def build(self) -> RoPE:
        n_pairs = HEAD_DIM // 2
        assert sum(MROPE_SECTION) == n_pairs, f"sum{MROPE_SECTION} must equal HEAD_DIM // 2 = {n_pairs}"
        host = torch.device("cpu")
        omega = ROPE_THETA ** (-torch.arange(0, HEAD_DIM, 2, dtype=torch.float32, device=host) / HEAD_DIM)
        axis_of_pair = torch.zeros(n_pairs, dtype=torch.long, device=host)  # default: temporal axis
        for axis in (1, 2):  # h and w take every third pair, starting at pairs 1 and 2
            axis_of_pair[axis : MROPE_SECTION[axis] * 3 : 3] = axis
        return RoPE(omega=omega, axis_of_pair=axis_of_pair, n_axes=3, layout=PairLayout.HALF_SPLIT)


NANO_BLOCK = BlockConfig(
    dim=DIM,
    attention=SelfAttentionBuilder(
        num_heads=NUM_HEADS, kv_num_heads=KV_NUM_HEADS, head_dim=HEAD_DIM, qk_norm_type="per-head-shared", bias=False
    ),
    feed_forward=SwiGLUBuilder(mid_dim=FFN_DIM, bias=False),
    norm=RMSNormBuilder(eps=RMS_NORM_EPS),
    gate=None,
)
NANO_STACK = StackConfig(block=NANO_BLOCK, n_layers=N_LAYERS, rope=Cosmos3RoPEBuilder())
