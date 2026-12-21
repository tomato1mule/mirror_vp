# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

# Dynamic tensorwise E4M3 Linear training with exact FP32 GEMM accumulation (`use_fast_accum=False`
# across output, grad_input, and grad_weight). Forward activations/weights use deterministic
# round-to-nearest E4M3 (matching inference), while backward upstream gradients default to unbiased
# int32 mantissa-tail stochastic rounding (`E[SR(g)] = g`). `Fp8Linear` keeps plain `nn.Linear`
# parameter storage (no tensor subclasses) for transparent DCP, EMA, `torch.compile`, and FSDP2 use.

import torch
from torch import Tensor, nn

# Per-format grid constants: (mant_shift, max_val, min_norm, sub_inv_step, sub_step).
# FP32 has 23 mantissa bits; E4M3 keeps 3 (dropping 20) and E5M2 keeps 2 (dropping 21).
_FP8_SR_SPECS: dict[torch.dtype, tuple[int, float, float, float, float]] = {
    torch.float8_e4m3fn: (20, 448.0, 2.0**-6, 2.0**9, 2.0**-9),
    torch.float8_e5m2: (21, 57344.0, 2.0**-14, 2.0**16, 2.0**-16),
    torch.float8_e4m3fnuz: (20, 240.0, 2.0**-7, 2.0**10, 2.0**-10),
    torch.float8_e5m2fnuz: (21, 57344.0, 2.0**-15, 2.0**17, 2.0**-17),
}


def fp8_dtypes(device: torch.device) -> tuple[torch.dtype, torch.dtype]:
    """Return `(e4m3_dtype, e5m2_dtype)` for `device` (`fnuz` on ROCm `gfx942`, OCP elsewhere)."""
    device = torch.device(device)
    if device.type == "cuda" and torch.version.hip is not None:
        arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
        if arch == "gfx942":
            return torch.float8_e4m3fnuz, torch.float8_e5m2fnuz
    return torch.float8_e4m3fn, torch.float8_e5m2


def stochastic_round_fp8(x: Tensor, scale: Tensor, dtype: torch.dtype) -> Tensor:
    """Scale `x` by `scale`, clamp to `dtype`'s finite range, and round stochastically onto
    `dtype`'s exact normal and subnormal grid using Inductor-fusable `int32` bit arithmetic."""
    mant_shift, max_val, min_norm, sub_inv, sub_step = _FP8_SR_SPECS[dtype]
    scaled = (x.float() * scale).clamp(-max_val, max_val)
    bits = scaled.view(torch.int32)
    sign_bits = bits & (-2147483648)  # 0x80000000 in two's-complement int32
    abs_bits = bits & 0x7FFFFFFF
    abs_x = abs_bits.view(torch.float32)

    u = torch.rand_like(abs_x)
    rand_tail = (u * float(1 << mant_shift)).to(torch.int32)
    trunc_mask = (-1) << mant_shift
    norm_abs = ((abs_bits + rand_tail) & trunc_mask).view(torch.float32)
    sub_abs = torch.floor(abs_x * sub_inv + u) * sub_step
    out_abs = torch.where(abs_x >= min_norm, norm_abs, sub_abs).clamp_max(max_val)
    # Clear the sign bit on exact zero so `fnuz` formats (where 0x80 encodes NaN) always get +0.0.
    sign_bits = torch.where(out_abs > 0.0, sign_bits, 0)
    out_fp32 = (out_abs.view(torch.int32) | sign_bits).view(torch.float32)
    return out_fp32.to(dtype)


def quantize_fp8_tensorwise(
    x: Tensor,
    dtype: torch.dtype,
    *,
    stochastic: bool = False,
) -> tuple[Tensor, Tensor]:
    """Quantize `x` with one dynamic per-tensor scale, returning `(x_fp8, inv_scale_fp32)`."""
    max_val = _FP8_SR_SPECS[dtype][1]
    scale = (max_val / x.abs().amax().double().clamp_min(1e-12)).float()
    if stochastic:
        xq = stochastic_round_fp8(x, scale, dtype)
    else:
        xq = (x.float() * scale).clamp(-max_val, max_val).to(dtype)
    return xq, scale.reciprocal()


@torch._dynamo.allow_in_graph
class _Fp8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_2d: Tensor,
        w: Tensor,
        e4m3_dtype: torch.dtype,
        stochastic_rounding: bool,
    ) -> Tensor:
        xq, inv_sx = quantize_fp8_tensorwise(x_2d, e4m3_dtype, stochastic=False)
        wq, inv_sw = quantize_fp8_tensorwise(w.contiguous(), e4m3_dtype, stochastic=False)
        # Save `xq` (1 byte/elem activation) and `w` (the FSDP2-managed weight view, whose
        # unsharded storage FSDP2 frees on `reshard_after_forward=True` and re-gathers before backward).
        ctx.save_for_backward(xq, inv_sx, w)
        ctx.e4m3_dtype = e4m3_dtype
        ctx.stochastic_rounding = stochastic_rounding
        return torch._scaled_mm(
            xq,
            wq.t(),
            scale_a=inv_sx,
            scale_b=inv_sw,
            out_dtype=x_2d.dtype,
            use_fast_accum=False,
        )

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        xq, inv_sx, w = ctx.saved_tensors
        g_c = grad_out.contiguous()
        gq, inv_sg = quantize_fp8_tensorwise(g_c, ctx.e4m3_dtype, stochastic=ctx.stochastic_rounding)
        # Quantizing `w.t().contiguous()` ([K, N] row-major) and transposing produces `[N, K]` with
        # column-major stride (1, N) directly in one pass for `_scaled_mm`'s right operand.
        wq_t, inv_sw = quantize_fp8_tensorwise(w.t().contiguous(), ctx.e4m3_dtype, stochastic=False)
        xq_col = xq.t().contiguous().t()
        grad_x = torch._scaled_mm(
            gq,
            wq_t.t(),
            scale_a=inv_sg,
            scale_b=inv_sw,
            out_dtype=grad_out.dtype,
            use_fast_accum=False,
        )
        grad_w = torch._scaled_mm(
            gq.t().contiguous(),
            xq_col,
            scale_a=inv_sg,
            scale_b=inv_sx,
            out_dtype=w.dtype,
            use_fast_accum=False,
        )
        return grad_x, grad_w, None, None


class Fp8Linear(nn.Linear):
    """`nn.Linear` computing its three training GEMMs in dynamic tensorwise FP8."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device=None,
        dtype=None,
        *,
        stochastic_rounding: bool = True,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        if not isinstance(stochastic_rounding, bool):
            raise TypeError(f"stochastic_rounding must be a bool, got {stochastic_rounding!r}")
        self.stochastic_rounding = stochastic_rounding
        self.e4m3_dtype = fp8_dtypes(self.weight.device)[0]

    def _apply(self, fn, recurse: bool = True):
        out = super()._apply(fn, recurse=recurse)
        self.e4m3_dtype = fp8_dtypes(self.weight.device)[0]
        return out

    @classmethod
    def from_linear(cls, linear: nn.Linear, *, stochastic_rounding: bool = True) -> "Fp8Linear":
        with torch.device("meta"):
            mod = cls(
                linear.in_features,
                linear.out_features,
                bias=linear.bias is not None,
                dtype=linear.weight.dtype,
                stochastic_rounding=stochastic_rounding,
            )
        mod.weight = linear.weight
        mod.bias = linear.bias
        mod.e4m3_dtype = fp8_dtypes(linear.weight.device)[0]
        return mod

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, stochastic_rounding={self.stochastic_rounding}"

    def forward(self, input: Tensor) -> Tensor:
        """input: (*arr_shape, in_features) -> (*arr_shape, out_features); flattened token count and
        feature dims must satisfy `_scaled_mm` 16-alignment."""
        if torch.is_autocast_enabled(input.device.type):
            target_out_dtype = torch.get_autocast_dtype(input.device.type)
            x = input.to(target_out_dtype)
        else:
            target_out_dtype = input.dtype
            x = input if input.dtype in (torch.bfloat16, torch.float16) else input.to(torch.bfloat16)
        w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)  # (out_features, in_features)
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()  # (M, in_features)
        out = _Fp8LinearFn.apply(x_2d, w, self.e4m3_dtype, self.stochastic_rounding)  # (M, out_features)
        out = out.reshape(*orig_shape[:-1], self.out_features)  # (*arr_shape, out_features)
        if out.dtype != target_out_dtype:
            out = out.to(target_out_dtype)
        if self.bias is not None:
            out = out + self.bias.to(out.dtype)
        return out


def convert_linears_to_fp8_train(module: nn.Module, *, stochastic_rounding: bool = True) -> nn.Module:
    """Replace every `nn.Linear` descendant of `module` in place with `Fp8Linear`."""
    if not isinstance(stochastic_rounding, bool):
        raise TypeError(f"stochastic_rounding must be a bool, got {stochastic_rounding!r}")
    for name, child in list(module.named_children()):
        if isinstance(child, Fp8Linear):
            child.stochastic_rounding = stochastic_rounding
        elif isinstance(child, nn.Linear):
            setattr(module, name, Fp8Linear.from_linear(child, stochastic_rounding=stochastic_rounding))
        else:
            convert_linears_to_fp8_train(child, stochastic_rounding=stochastic_rounding)
    return module
