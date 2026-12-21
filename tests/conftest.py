# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import pytest
import torch

torch._dynamo.config.automatic_dynamic_shapes = False
torch._dynamo.config.recompile_limit = 64
torch.set_float32_matmul_precision("high")


@pytest.fixture(scope="session")
def device() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required for FlexAttention kernels")
    return torch.device("cuda", torch.cuda.current_device())
