# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class LayerNorm(nn.LayerNorm):
    def init_weights(self) -> None:
        if self.weight is not None and self.weight.device.type == "meta":
            self.to_empty(device=torch.get_default_device())
        if self.weight is not None and self.weight.device.type == "meta":
            return
        self.reset_parameters()

    def forward(self, x: Tensor) -> Tensor:
        """x: (*arr_shape, *normalized_shape) -> same shape and dtype (computed in fp32)."""
        with torch.autocast(x.device.type, dtype=torch.float32):
            weight = self.weight.float() if self.weight is not None else None
            bias = self.bias.float() if self.bias is not None else None
            output = F.layer_norm(x.float(), self.normalized_shape, weight, bias, self.eps)
            return output.type_as(x)
