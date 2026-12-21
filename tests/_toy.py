# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import torch

from mirror_vp.adapters.cosmos3.config import HEAD_DIM, NANO_STACK, PATCH_LATENT_DIM, VOCAB_SIZE
from mirror_vp.adapters.cosmos3.generator import GeneratorConfig, VideoGenerator
from mirror_vp.adapters.cosmos3.reasoner import Reasoner
from mirror_vp.adapters.cosmos3.tokenizer import BOG_TOKEN_ID, EOS_TOKEN_ID
from mirror_vp.adapters.wan.vae import (
    IO_CONVOLUTIONS,
    Z_DIM,
    Wan22VAE,
    Wan22VAENet,
    _convert_convolution_weights_to_channels_last,
)
from mirror_vp.core.block import BlockConfig
from mirror_vp.core.builders import SelfAttentionBuilder, SwiGLUBuilder
from mirror_vp.core.stack import StackConfig
from mirror_vp.planner.likelihood import LikelihoodHead
from mirror_vp.planner.net import PlannerNet

STACK = StackConfig(
    block=BlockConfig(
        dim=64,
        attention=SelfAttentionBuilder(num_heads=2, kv_num_heads=1, head_dim=HEAD_DIM),
        feed_forward=SwiGLUBuilder(mid_dim=128),
    ),
    n_layers=2,
    rope=NANO_STACK.rope,
)


def toy_net(device, *, dtype=None):
    generator = VideoGenerator(GeneratorConfig(stack=STACK, patch_latent_dim=PATCH_LATENT_DIM), dtype=dtype)
    return PlannerNet(generator, LikelihoodHead(STACK.block.dim)).to(device)


def toy_reasoner(device):
    return Reasoner(STACK, vocab_size=VOCAB_SIZE).to(device).eval().requires_grad_(False)


class ByteTokenizer:
    def tokenize(self, text):
        return torch.tensor([*text.encode(), EOS_TOKEN_ID, BOG_TOKEN_ID])


class TinyWan(Wan22VAE):
    def __init__(self, device):
        model = Wan22VAENet(dim=8, dec_dim=8, num_res_blocks=1)
        io_state = {name: model.get_submodule(name).state_dict() for name in IO_CONVOLUTIONS}
        self.model = model.eval().requires_grad_(False).to(device=device, dtype=self.dtype)
        for name, values in io_state.items():
            self.model.get_submodule(name).float().load_state_dict(values)
        _convert_convolution_weights_to_channels_last(self.model)
        self.scale = torch.zeros(Z_DIM, device=device), torch.ones(Z_DIM, device=device)
