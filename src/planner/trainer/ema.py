# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

from collections.abc import Iterable

import torch
import torch.nn as nn
from torch import Tensor
from torch.distributed.tensor import DTensor


class Ema:
    """FP32 exponential moving average cloned AFTER FSDP2 sharding (each shadow is a shard-local `DTensor`
    updated via local `lerp_`). Non-parameter buffers are not mirrored and come from the live net on export."""

    def __init__(self, named_parameters: Iterable[tuple[str, nn.Parameter]], *, decay: float):
        if isinstance(decay, bool) or not isinstance(decay, float) or not 0.0 < decay < 1.0:
            raise ValueError(f"decay must be a float in (0, 1), got {decay!r}")
        self.decay = decay
        self._parameters = {name: parameter for name, parameter in named_parameters if parameter.requires_grad}
        if not self._parameters:
            raise ValueError("no trainable parameter to average")
        for name, parameter in self._parameters.items():
            if parameter.dtype != torch.float32:
                raise ValueError(f"{name} is {parameter.dtype}; the EMA mirrors fp32 master weights")
        self._shadow = {name: parameter.detach().clone() for name, parameter in self._parameters.items()}

    @torch.no_grad()
    def update(self) -> None:
        """One step of the average; call after every optimizer update."""
        weight = 1.0 - self.decay
        shadows = [shadow.to_local() if isinstance(shadow, DTensor) else shadow for shadow in self._shadow.values()]
        params = [
            parameter.detach().to_local() if isinstance(parameter, DTensor) else parameter.detach()
            for parameter in self._parameters.values()
        ]
        torch._foreach_lerp_(shadows, params, weight)

    def state_dict(self) -> dict[str, Tensor]:
        """The shadow tensors themselves (not copies), keyed by parameter name."""
        return dict(self._shadow)

    @torch.no_grad()
    def load_state_dict(self, state: dict[str, Tensor]) -> None:
        missing = sorted(set(self._shadow) - set(state))
        unexpected = sorted(set(state) - set(self._shadow))
        if missing or unexpected:
            raise ValueError(
                f"EMA names differ from the trainable set: missing={missing[:8]}, unexpected={unexpected[:8]}"
            )
        for name, shadow in self._shadow.items():
            value = state[name]
            if value is shadow:
                continue  # loaded in place
            if value.shape != shadow.shape:
                raise ValueError(f"EMA {name}: {[*value.shape]} does not match {[*shadow.shape]}")
            shadow.copy_(value)

    def overlay(self, net_state: dict[str, Tensor]) -> dict[str, Tensor]:
        """`net_state` with every averaged parameter replaced by its full EMA tensor on the CPU.

        COLLECTIVE: every rank calls it, because gathering a DTensor is. `net_state` is the full
        (unsharded) net state of a rank that holds one, or empty on a rank that does not, which
        gets `{}` back. A buffer of `net_state` is kept as it is."""
        keep = bool(net_state)
        gathered: dict[str, Tensor] = {}
        for name, shadow in self._shadow.items():
            full = shadow.full_tensor() if isinstance(shadow, DTensor) else shadow
            if keep:
                gathered[name] = full.detach().cpu()
        if not keep:
            return {}
        missing = sorted(set(gathered) - set(net_state))
        if missing:
            raise ValueError(f"net state has no entry for EMA parameters {missing[:8]}")
        for name, value in gathered.items():
            if value.shape != net_state[name].shape:
                raise ValueError(f"EMA {name}: {[*value.shape]} does not match the net's {[*net_state[name].shape]}")
        return {**net_state, **gathered}
