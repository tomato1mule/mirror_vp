# Adapted from Wan2.2 (Copyright 2024-2025 The Alibaba Wan Team, Apache-2.0, https://github.com/Wan-Video/Wan2.2)
# and cosmos-framework (Copyright (c) 2026 NVIDIA, OpenMDW-1.1, https://github.com/NVIDIA/cosmos-framework).
#
# Shapes & precision contract (never wrap in an outer `torch.autocast`):
#   - Pixels: channel-first `[B, 3, T, H, W]` in `[-1, 1]` with `T = 1 + 4n` (frame 0 is a lone causal key frame)
#     and `H, W` multiples of 16 -> normalized latents `[B, 48, 1 + n, H / 16, W / 16]` fp32.
#   - Towers run in bf16 (~0.3% latent MAE for ~1.5x encode speedup over fp32) with channels-last weights/caches.
#   - I/O convolutions (<0.75% of MACs) and RMSNorm run as explicit fp32 islands; posterior sampling runs in fp64.
#   - Causal `feat_cache` carries each `CausalConv3d`'s last `CACHE_T = 2` frames, so streamed `reset + update * N`
#     matches 4-frame chunked `prefill` bit-for-bit.

import math
import os
from collections.abc import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor

# For sequential (chunked causal) decoding, CACHE_T is the number of frames to cache.
CACHE_T = 2


def _contiguous_clone(t: torch.Tensor) -> torch.Tensor:
    """Return a channels-last contiguous copy using exactly one allocation.

    Causal caches survive across compiled encoder calls. Preserving their physical layout prevents
    repeated layout conversion of freshly-created NCDHW caches by backend convolution kernels.
    """
    if t.ndim == 5:
        if t.is_contiguous(memory_format=torch.channels_last_3d):
            return t.clone(memory_format=torch.preserve_format)
        return t.contiguous(memory_format=torch.channels_last_3d)
    if t.ndim == 4:
        if t.is_contiguous(memory_format=torch.channels_last):
            return t.clone(memory_format=torch.preserve_format)
        return t.contiguous(memory_format=torch.channels_last)
    return t.clone() if t.is_contiguous() else t.contiguous()


def _convert_convolution_weights_to_channels_last(model: nn.Module) -> None:
    """Store frozen convolution weights in channels-last backend layouts."""
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, nn.Conv3d):
                module.weight.data = module.weight.data.contiguous(memory_format=torch.channels_last_3d)
            elif isinstance(module, nn.Conv2d):
                module.weight.data = module.weight.data.contiguous(memory_format=torch.channels_last)


def _update_cache_and_apply(
    x: torch.Tensor,
    layer: "CausalConv3d",
    feat_cache: list,
    feat_idx: list,
) -> torch.Tensor:
    """Apply a CausalConv3d with temporal cache management.

    Saves the last CACHE_T frames of ``x`` as the new cache entry and, when the current
    chunk has fewer than 2 frames, prepends the last cached frame so the cache always
    spans 2 frames. ``feat_idx`` is a single-element list so it can be mutated in place.
    """
    idx = feat_idx[0]
    cache_x = _contiguous_clone(x[:, :, -CACHE_T:, :, :])
    if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
        assert feat_cache[idx].device == cache_x.device, (
            f"feat_cache[{idx}] on {feat_cache[idx].device}, input on {cache_x.device}"
        )
        cache_x = torch.cat(
            [feat_cache[idx][:, :, -1, :, :].unsqueeze(2), cache_x],
            dim=2,
        )  # [B,C,2,H,W]
    x = layer(x, feat_cache[idx])
    feat_cache[idx] = cache_x
    feat_idx[0] += 1
    return x


class CausalConv3d(nn.Conv3d):
    """Causal Conv3d with explicit temporal-only and native symmetric spatial padding."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        temporal_padding, height_padding, width_padding = self.padding
        self._temporal_left_padding = 2 * temporal_padding
        # Spatial padding is symmetric and therefore does not need to be materialized with
        # F.pad. Only the asymmetric temporal prefix remains explicit in forward().
        self.padding = (0, height_padding, width_padding)

    def forward(self, x, cache_x=None):  # x: [B,C,T,H,W]
        temporal_left_padding = self._temporal_left_padding
        if cache_x is not None and temporal_left_padding > 0:
            assert cache_x.device == x.device, f"cache_x on {cache_x.device}, x on {x.device}"
            x = torch.cat([cache_x, x], dim=2)  # [B,C,T+cache_T,H,W]
            temporal_left_padding -= cache_x.shape[2]
        if temporal_left_padding > 0:
            x = F.pad(x, (0, 0, 0, 0, temporal_left_padding, 0))
        return super().forward(x)  # [B,out_C,T_out,H_out,W_out]


class RMS_norm(nn.Module):
    def __init__(self, dim, channel_first=True, images=True, bias=False):
        super().__init__()
        broadcastable_dims = (1, 1, 1) if not images else (1, 1)
        shape = (dim, *broadcastable_dims) if channel_first else (dim,)

        self.channel_first = channel_first
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape)) if bias else 0.0

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, dtype=torch.float32):
            return (
                F.normalize(x.float(), dim=(1 if self.channel_first else -1)) * self.scale * self.gamma + self.bias
            ).type(x.dtype)


class Upsample(nn.Upsample):
    def forward(self, x):
        """Fix bfloat16 support for nearest neighbor interpolation."""
        return super().forward(x.float()).type_as(x)


class Resample(nn.Module):
    def __init__(self, dim, mode):
        assert mode in ("none", "upsample2d", "upsample3d", "downsample2d", "downsample3d")
        super().__init__()
        self.dim = dim
        self.mode = mode

        # layers
        if mode == "upsample2d":
            self.resample = nn.Sequential(
                Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, dim, 3, padding=1),
            )
        elif mode == "upsample3d":
            self.resample = nn.Sequential(
                Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, dim, 3, padding=1),
            )
            self.time_conv = CausalConv3d(dim, dim * 2, (3, 1, 1), padding=(1, 0, 0))
        elif mode == "downsample2d":
            self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2)))
        elif mode == "downsample3d":
            self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2)))
            self.time_conv = CausalConv3d(dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0))
        else:
            self.resample = nn.Identity()

    def forward(self, x, feat_cache=None, feat_idx=None):  # x: [B,C,T,H,W]
        if feat_idx is None:
            feat_idx = [0]
        b, c, t, h, w = x.size()
        if self.mode == "upsample3d":
            if feat_cache is not None:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    # First frame: skip time_conv, seed cache with zeros in channels_last_3d so subsequent
                    # torch.cat calls stay channels_last_3d across the entire decode stream.
                    feat_cache[idx] = torch.empty(
                        b, c, CACHE_T, h, w, device=x.device, dtype=x.dtype, memory_format=torch.channels_last_3d
                    ).zero_()  # [B,C,2,H,W]
                    feat_idx[0] += 1
                else:
                    cache_x = _contiguous_clone(x[:, :, -CACHE_T:, :, :])  # [B,C,<=2,H,W]
                    if cache_x.shape[2] < 2:
                        cache_x = torch.cat(
                            [feat_cache[idx][:, :, -1, :, :].unsqueeze(2), cache_x],
                            dim=2,
                        )  # [B,C,2,H,W]
                    x = self.time_conv(x, feat_cache[idx])  # [B,C*2,T,H,W]
                    feat_cache[idx] = cache_x
                    feat_idx[0] += 1
                    if x.is_contiguous(memory_format=torch.channels_last_3d):
                        x = (
                            x.permute(0, 2, 3, 4, 1)
                            .view(b, t, h, w, 2, c)
                            .permute(0, 1, 4, 2, 3, 5)
                            .reshape(b, t * 2, h, w, c)
                            .permute(0, 4, 1, 2, 3)
                        )  # [B,C,T*2,H,W] channels_last_3d
                    else:
                        x = x.reshape(b, 2, c, t, h, w)  # [B,2,C,T,H,W]
                        x = torch.stack((x[:, 0, :, :, :, :], x[:, 1, :, :, :, :]), 3)  # [B,C,T,2,H,W]
                        x = x.reshape(b, c, t * 2, h, w)  # [B,C,T*2,H,W]
        t = x.shape[2]
        x = rearrange(x, "b c t h w -> (b t) c h w")  # [B*T,C,H,W]
        x = self.resample(x)  # [B*T,C_out,H_out,W_out]
        x = rearrange(x, "(b t) c h w -> b c t h w", t=t)  # [B,C_out,T,H_out,W_out]

        if self.mode == "downsample3d":
            # Important for torch.compile: when we're *not* doing streaming/cache-based inference
            # (feat_cache is None), we still need to apply the temporal downsample conv.
            if feat_cache is None:
                # `time_conv` has kernel (3,1,1), stride 2 in time, and no internal temporal padding.
                # In the streaming path, we effectively provide left temporal context via cached frames.
                # For the non-streaming path, pad 2 frames on the left so the conv is always valid (T>=3)
                # and the output temporal length matches the shortcut path's ceil(T/2) behavior.
                x = F.pad(x, (0, 0, 0, 0, 2, 0))  # [B,C,T+2,H_out,W_out]
                x = self.time_conv(x)  # [B,C,T//2+1,H_out,W_out]
            else:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    # First call for this layer in a streaming/windowed pass.
                    # The baseline streaming path primes caches with a single-frame chunk (T==1),
                    # where skipping time_conv preserves both correctness and shape alignment.
                    if x.shape[2] == 1:
                        feat_cache[idx] = _contiguous_clone(x)
                    else:
                        cache_x = _contiguous_clone(x[:, :, -1:, :, :])  # [B,C,1,H_out,W_out]
                        x_in = F.pad(x, (0, 0, 0, 0, 2, 0))  # [B,C,T+2,H_out,W_out]
                        x = self.time_conv(x_in)  # [B,C,T//2+1,H_out,W_out]
                        feat_cache[idx] = cache_x
                    feat_idx[0] += 1
                else:
                    cache_x = _contiguous_clone(x[:, :, -1:, :, :])  # [B,C,1,H_out,W_out]
                    x_cat = torch.cat([feat_cache[idx][:, :, -1:, :, :], x], 2)  # [B,C,T+1,H_out,W_out]
                    t_cat = x_cat.shape[2]
                    if t_cat < 3:
                        x_cat = F.pad(x_cat, (0, 0, 0, 0, 3 - t_cat, 0))  # [B,C,3,H_out,W_out]
                    x = self.time_conv(x_cat)  # [B,C,T//2+1,H_out,W_out]
                    feat_cache[idx] = cache_x
                    feat_idx[0] += 1
        return x


class ResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.0):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim

        # layers
        self.residual = nn.Sequential(
            RMS_norm(in_dim, images=False),
            nn.SiLU(),
            CausalConv3d(in_dim, out_dim, 3, padding=1),
            RMS_norm(out_dim, images=False),
            nn.SiLU(),
            nn.Dropout(dropout),
            CausalConv3d(out_dim, out_dim, 3, padding=1),
        )
        self.shortcut = CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

    def forward(self, x, feat_cache=None, feat_idx=None):
        if feat_idx is None:
            feat_idx = [0]
        h = self.shortcut(x)
        for layer in self.residual:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                x = _update_cache_and_apply(x, layer, feat_cache, feat_idx)
            else:
                x = layer(x)
        return x + h


class AttentionBlock(nn.Module):
    """Causal self-attention with a single head."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

        # layers
        self.norm = RMS_norm(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

        # zero out the last layer params
        nn.init.zeros_(self.proj.weight)

    def forward(self, x):  # x: [B,C,T,H,W]
        identity = x
        b, c, t, h, w = x.size()
        x = rearrange(x, "b c t h w -> (b t) c h w")  # [B*T,C,H,W]
        x = self.norm(x)  # [B*T,C,H,W]
        # compute query, key, value
        q, k, v = self.to_qkv(x).reshape(b * t, 1, c * 3, -1).permute(0, 1, 3, 2).contiguous().chunk(3, dim=-1)
        # q,k,v: [B*T,1,H*W,C]

        # apply attention
        x = F.scaled_dot_product_attention(q, k, v)  # [B*T,1,H*W,C]
        x = x.squeeze(1).permute(0, 2, 1).contiguous().reshape(b * t, c, h, w)  # [B*T,C,H,W]

        # output
        x = self.proj(x)  # [B*T,C,H,W]
        x = rearrange(x, "(b t) c h w-> b c t h w", t=t)  # [B,C,T,H,W]
        return x + identity  # [B,C,T,H,W]


def patchify(x, patch_size):  # x: [B,C,T,H,W] -> [B,C*p^2,T,H//p,W//p]
    if patch_size == 1:
        return x
    # Fast path: patch_size==2 is the only one used in this tokenizer.
    # Implement it with pure view/permute/reshape to be maximally torch.compile-friendly.
    if patch_size == 2:
        if x.dim() == 4:
            b, c, h, w = x.shape
            x = x.view(b, c, h // 2, 2, w // 2, 2)  # [B,C,H//2,2,W//2,2]
            x = x.permute(0, 1, 5, 3, 2, 4).contiguous()  # [B,C,2,2,H//2,W//2]
            return x.view(b, c * 4, h // 2, w // 2)  # [B,C*4,H//2,W//2]
        if x.dim() == 5:
            b, c, f, h, w = x.shape
            x = x.view(b, c, f, h // 2, 2, w // 2, 2)  # [B,C,T,H//2,2,W//2,2]
            x = x.permute(0, 1, 6, 4, 2, 3, 5).contiguous()  # [B,C,2,2,T,H//2,W//2]
            return x.view(b, c * 4, f, h // 2, w // 2)  # [B,C*4,T,H//2,W//2]
    if x.dim() == 4:
        x = rearrange(x, "b c (h q) (w r) -> b (c r q) h w", q=patch_size, r=patch_size)
    elif x.dim() == 5:
        x = rearrange(x, "b c f (h q) (w r) -> b (c r q) f h w", q=patch_size, r=patch_size)
    else:
        raise ValueError(f"Invalid input shape: {x.shape}")
    return x


def unpatchify(x, patch_size):  # x: [B,C*p^2,T,H,W] -> [B,C,T,H*p,W*p]
    if patch_size == 1:
        return x
    if x.dim() == 4:
        x = rearrange(x, "b (c r q) h w -> b c (h q) (w r)", q=patch_size, r=patch_size)
    elif x.dim() == 5:
        x = rearrange(x, "b (c r q) f h w -> b c f (h q) (w r)", q=patch_size, r=patch_size)
    return x


class AvgDown3D(nn.Module):
    def __init__(self, in_channels, out_channels, factor_t, factor_s=1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = self.factor_t * self.factor_s * self.factor_s

        assert in_channels * self.factor % out_channels == 0
        self.group_size = in_channels * self.factor // out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [B,C,T,H,W] -> [B,out,T//ft,H//fs,W//fs]
        pad_t = (self.factor_t - x.shape[2] % self.factor_t) % self.factor_t
        if pad_t > 0:
            x = F.pad(x, (0, 0, 0, 0, pad_t, 0))  # [B,C,T_padded,H,W]
        B, C, T, H, W = x.shape
        if x.is_contiguous(memory_format=torch.channels_last_3d):
            x = x.permute(0, 2, 3, 4, 1)  # [B,T,H,W,C] contiguous
            x = x.view(
                B,
                T // self.factor_t,
                self.factor_t,
                H // self.factor_s,
                self.factor_s,
                W // self.factor_s,
                self.factor_s,
                C,
            )  # [B,T//ft,ft,H//fs,fs,W//fs,fs,C]
            if self.out_channels == C:
                return x.mean(dim=(2, 4, 6)).permute(0, 4, 1, 2, 3)  # [B,C,T//ft,H//fs,W//fs] channels_last_3d
            if self.out_channels == C * self.factor_t:
                return (
                    x.mean(dim=(4, 6))
                    .permute(0, 1, 3, 4, 5, 2)
                    .reshape(B, T // self.factor_t, H // self.factor_s, W // self.factor_s, self.out_channels)
                    .permute(0, 4, 1, 2, 3)
                )  # [B,out,T//ft,H//fs,W//fs] channels_last_3d
            x = x.permute(0, 1, 3, 5, 7, 2, 4, 6).reshape(
                B,
                T // self.factor_t,
                H // self.factor_s,
                W // self.factor_s,
                self.out_channels,
                self.group_size,
            )  # [B,T//ft,H//fs,W//fs,out,group_size]
            return x.mean(dim=-1).permute(0, 4, 1, 2, 3)  # [B,out,T//ft,H//fs,W//fs] channels_last_3d
        x = x.view(
            B,
            C,
            T // self.factor_t,
            self.factor_t,
            H // self.factor_s,
            self.factor_s,
            W // self.factor_s,
            self.factor_s,
        )  # [B,C,T//ft,ft,H//fs,fs,W//fs,fs]
        x = x.permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()  # [B,C,ft,fs,fs,T//ft,H//fs,W//fs]
        x = x.view(
            B,
            C * self.factor,
            T // self.factor_t,
            H // self.factor_s,
            W // self.factor_s,
        )  # [B,C*factor,T//ft,H//fs,W//fs]
        x = x.view(
            B,
            self.out_channels,
            self.group_size,
            T // self.factor_t,
            H // self.factor_s,
            W // self.factor_s,
        )  # [B,out,group_size,T//ft,H//fs,W//fs]
        x = x.mean(dim=2)  # [B,out,T//ft,H//fs,W//fs]
        return x


class DupUp3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, factor_t, factor_s=1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = self.factor_t * self.factor_s * self.factor_s

        assert out_channels * self.factor % in_channels == 0
        self.repeats = out_channels * self.factor // in_channels

    def forward(self, x: torch.Tensor, first_chunk=False) -> torch.Tensor:
        # x: [B,in,T,H,W] -> [B,out,T*ft,H*fs,W*fs]
        if x.is_contiguous(memory_format=torch.channels_last_3d):
            B, _C, T, H, W = x.shape
            x = x.permute(0, 2, 3, 4, 1).repeat_interleave(self.repeats, dim=-1)  # [B,T,H,W,in*repeats]
            x = x.view(B, T, H, W, self.out_channels, self.factor_t, self.factor_s, self.factor_s)
            x = x.permute(0, 1, 5, 2, 6, 3, 7, 4).reshape(
                B, T * self.factor_t, H * self.factor_s, W * self.factor_s, self.out_channels
            )  # [B,T*ft,H*fs,W*fs,out]
            x = x.permute(0, 4, 1, 2, 3)  # [B,out,T*ft,H*fs,W*fs] channels_last_3d
            if first_chunk:
                x = x[:, :, self.factor_t - 1 :, :, :].contiguous(memory_format=torch.channels_last_3d)
            return x
        x = x.repeat_interleave(self.repeats, dim=1)  # [B,in*repeats,T,H,W]
        x = x.view(
            x.size(0),
            self.out_channels,
            self.factor_t,
            self.factor_s,
            self.factor_s,
            x.size(2),
            x.size(3),
            x.size(4),
        )  # [B,out,ft,fs,fs,T,H,W]
        x = x.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()  # [B,out,T,ft,H,fs,W,fs]
        x = x.view(
            x.size(0),
            self.out_channels,
            x.size(2) * self.factor_t,
            x.size(4) * self.factor_s,
            x.size(6) * self.factor_s,
        )  # [B,out,T*ft,H*fs,W*fs]
        if first_chunk:
            x = x[:, :, self.factor_t - 1 :, :, :]  # [B,out,T*ft-ft+1,H*fs,W*fs]
        return x


class Down_ResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim, dropout, mult, temperal_downsample=False, down_flag=False):
        super().__init__()

        # Shortcut path with downsample
        self.avg_shortcut = AvgDown3D(
            in_dim,
            out_dim,
            factor_t=2 if temperal_downsample else 1,
            factor_s=2 if down_flag else 1,
        )

        # Main path with residual blocks and downsample
        downsamples = []
        for _ in range(mult):
            downsamples.append(ResidualBlock(in_dim, out_dim, dropout))
            in_dim = out_dim

        # Add the final downsample block
        if down_flag:
            mode = "downsample3d" if temperal_downsample else "downsample2d"
            downsamples.append(Resample(out_dim, mode=mode))

        self.downsamples = nn.Sequential(*downsamples)

    def forward(self, x, feat_cache=None, feat_idx=None):
        if feat_idx is None:
            feat_idx = [0]
        x_shortcut = self.avg_shortcut(x)
        for module in self.downsamples:
            x = module(x, feat_cache, feat_idx)
        return x + x_shortcut


class Up_ResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim, dropout, mult, temperal_upsample=False, up_flag=False):
        super().__init__()
        # Shortcut path with upsample
        if up_flag:
            self.avg_shortcut = DupUp3D(
                in_dim,
                out_dim,
                factor_t=2 if temperal_upsample else 1,
                factor_s=2 if up_flag else 1,
            )
        else:
            self.avg_shortcut = None

        # Main path with residual blocks and upsample
        upsamples = []
        for _ in range(mult):
            upsamples.append(ResidualBlock(in_dim, out_dim, dropout))
            in_dim = out_dim

        # Add the final upsample block
        if up_flag:
            mode = "upsample3d" if temperal_upsample else "upsample2d"
            upsamples.append(Resample(out_dim, mode=mode))

        self.upsamples = nn.Sequential(*upsamples)

    def forward(self, x, feat_cache=None, feat_idx=None, first_chunk=False):
        if feat_idx is None:
            feat_idx = [0]
        x_shortcut = self.avg_shortcut(x, first_chunk) if self.avg_shortcut is not None else None
        for module in self.upsamples:
            x = module(x, feat_cache, feat_idx)
        if x_shortcut is not None:
            return x + x_shortcut
        return x


class Encoder3d(nn.Module):
    def __init__(
        self,
        dim=128,
        z_dim=4,
        dim_mult=(1, 2, 4, 4),
        num_res_blocks=2,
        attn_scales=(),
        temperal_downsample=(False, True, True),
        dropout=0.0,
    ):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = list(dim_mult)
        self.num_res_blocks = num_res_blocks
        self.attn_scales = list(attn_scales)
        self.temperal_downsample = list(temperal_downsample)

        # dimensions
        dims = [dim * u for u in [1] + self.dim_mult]

        # init block (12 = 3 * 2 * 2 patchify channels)
        self.conv1 = CausalConv3d(12, dims[0], 3, padding=1)

        # downsample blocks
        downsamples = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            t_down_flag = self.temperal_downsample[i] if i < len(self.temperal_downsample) else False
            downsamples.append(
                Down_ResidualBlock(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    dropout=dropout,
                    mult=num_res_blocks,
                    temperal_downsample=t_down_flag,
                    down_flag=i != len(self.dim_mult) - 1,
                )
            )
        self.downsamples = nn.Sequential(*downsamples)

        # middle blocks
        self.middle = nn.Sequential(
            ResidualBlock(out_dim, out_dim, dropout),
            AttentionBlock(out_dim),
            ResidualBlock(out_dim, out_dim, dropout),
        )

        # output blocks
        self.head = nn.Sequential(
            RMS_norm(out_dim, images=False),
            nn.SiLU(),
            CausalConv3d(out_dim, z_dim, 3, padding=1),
        )

    def forward(self, x, feat_cache=None):  # x: [B,12,T,H//2,W//2] -> [B,z_dim,T//4,H//16,W//16]
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16):
            feat_idx = [0]

            # fp32 island: the pixel-side input convolution.
            with torch.autocast(device_type=x.device.type, dtype=torch.float32):
                x = x.float()
                if feat_cache is not None:
                    x = _update_cache_and_apply(x, self.conv1, feat_cache, feat_idx)
                else:
                    x = self.conv1(x)
            # The tower's dtype: its norms and residual sums keep the dtype they are given.
            x = x.to(torch.bfloat16)

            # downsamples
            for layer in self.downsamples:
                if feat_cache is not None:
                    x = layer(x, feat_cache, feat_idx)
                else:
                    x = layer(x)

            # middle
            for layer in self.middle:
                if isinstance(layer, ResidualBlock) and feat_cache is not None:
                    x = layer(x, feat_cache, feat_idx)
                else:
                    x = layer(x)

            # head
            for layer in self.head:
                if isinstance(layer, CausalConv3d) and feat_cache is not None:
                    x = _update_cache_and_apply(x, layer, feat_cache, feat_idx)
                else:
                    x = layer(x)

            return x  # [B,z_dim,T//4,H//16,W//16]


class Decoder3d(nn.Module):
    def __init__(
        self,
        dim=128,
        z_dim=4,
        dim_mult=(1, 2, 4, 4),
        num_res_blocks=2,
        attn_scales=(),
        temperal_upsample=(True, True, False),
        dropout=0.0,
    ):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = list(dim_mult)
        self.num_res_blocks = num_res_blocks
        self.attn_scales = list(attn_scales)
        self.temperal_upsample = list(temperal_upsample)

        # dimensions
        dims = [dim * u for u in [self.dim_mult[-1]] + self.dim_mult[::-1]]

        # init block
        self.conv1 = CausalConv3d(z_dim, dims[0], 3, padding=1)

        # middle blocks
        self.middle = nn.Sequential(
            ResidualBlock(dims[0], dims[0], dropout),
            AttentionBlock(dims[0]),
            ResidualBlock(dims[0], dims[0], dropout),
        )

        # upsample blocks
        upsamples = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            t_up_flag = self.temperal_upsample[i] if i < len(self.temperal_upsample) else False
            upsamples.append(
                Up_ResidualBlock(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    dropout=dropout,
                    mult=num_res_blocks + 1,
                    temperal_upsample=t_up_flag,
                    up_flag=i != len(self.dim_mult) - 1,
                )
            )
        self.upsamples = nn.Sequential(*upsamples)

        # output blocks (12 = 3 * 2 * 2 unpatchify channels)
        self.head = nn.Sequential(
            RMS_norm(out_dim, images=False),
            nn.SiLU(),
            CausalConv3d(out_dim, 12, 3, padding=1),
        )

    def forward(self, x, feat_cache=None, first_chunk=False):  # x: [B,z_dim,T,H,W] -> [B,12,T*4,H*8,W*8]
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16):
            feat_idx = [0]

            if feat_cache is not None:
                x = _update_cache_and_apply(x, self.conv1, feat_cache, feat_idx)
            else:
                x = self.conv1(x)

            for layer in self.middle:
                if isinstance(layer, ResidualBlock) and feat_cache is not None:
                    x = layer(x, feat_cache, feat_idx)
                else:
                    x = layer(x)

            # upsamples
            for layer in self.upsamples:
                if feat_cache is not None:
                    x = layer(x, feat_cache, feat_idx, first_chunk)
                else:
                    x = layer(x)

            # head
            for layer in self.head:
                if isinstance(layer, CausalConv3d):
                    # fp32 island: the pixel-side output convolution.
                    with torch.autocast(device_type=x.device.type, dtype=torch.float32):
                        x = x.float()
                        if feat_cache is not None:
                            x = _update_cache_and_apply(x, layer, feat_cache, feat_idx)
                        else:
                            x = layer(x)
                else:
                    x = layer(x)
            return x  # [B,12,T*4,H*8,W*8], fp32 from the output convolution


def count_conv3d(model: nn.Module) -> int:
    return sum(1 for m in model.modules() if isinstance(m, CausalConv3d))


# The convolutions that touch a tensor of the outside world, as submodule names of `Wan22VAENet`.
# The codec keeps their fp32 checkpoint weights; each computes in an fp32 autocast region inside its
# tower ("Precision" in the file header).
IO_CONVOLUTIONS = ("encoder.conv1", "conv1", "conv2", "decoder.head.2")

# Codec geometry, fixed by the released checkpoint.
Z_DIM = 48  # latent channels
TEMPORAL_COMPRESSION = 4  # pixel frames per latent frame after the lone key frame
SPATIAL_COMPRESSION = 16  # 2x2 patchify, then three 2x spatial downsamples
# Pixel frames per encoder pass after the key frame, in the codec's batch encode. A fixed chunk keeps
# the compiled encoder to three cache-state graphs per resolution and batch (key frame, first chunk,
# steady state) and bounds forward activation memory; a 240-frame chunk measured no faster and
# cost about 10.7 GiB more.
ENCODE_CHUNK_FRAMES = 80
# Encoder rows per pass. Inductor miscompiles some larger-batch encoder graphs (B=8 produced
# deterministic garbage / NaN latents), and the encoder already saturates the GPU at 4 rows.
ENCODE_MAX_ROWS = 4
# Latent frames of context a non-start window is decoded against: 1 + 4 * (4 - 1) = 13 clean
# boundary pixel frames, re-encoded into 4 anchor-type latents. The window approximates the
# full-clip decode, not bitwise: on a 41-frame 96x160 synthetic clip, LF 6-10 differed by max 9.4e-2,
# mean 5.3e-3 (pixels in [-1, 1]); reusing the 4 full-history latents as the prefix instead measured
# max 1.5e-1, mean 1.1e-2.
DECODE_PREFIX_LF = 4


class Wan22VAENet(nn.Module):
    """The trained modules; state-dict compatible with `Wan2.2_VAE.pth` (196 keys).

    Defaults (dim=160, dec_dim=256, z_dim=48, dim_mult=[1,2,4,4], temperal_downsample=[False,True,True])
    reproduce the Wan2.2 TI2V-5B VAE checkpoint exactly. The module holds no runtime state: every
    causal cache is created by `_new_enc_cache` / `_new_dec_cache` and owned by a caller.
    """

    def __init__(
        self,
        dim=160,
        dec_dim=256,
        z_dim=Z_DIM,
        dim_mult=(1, 2, 4, 4),
        num_res_blocks=2,
        attn_scales=(),
        temperal_downsample=(False, True, True),
        dropout=0.0,
        temporal_window: int = ENCODE_CHUNK_FRAMES,
    ):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = list(dim_mult)
        self.num_res_blocks = num_res_blocks
        self.attn_scales = list(attn_scales)
        self.temperal_downsample = list(temperal_downsample)
        self.temperal_upsample = self.temperal_downsample[::-1]
        self.temporal_window = temporal_window

        # modules
        self.encoder = Encoder3d(
            dim,
            z_dim * 2,
            dim_mult,
            num_res_blocks,
            attn_scales,
            self.temperal_downsample,
            dropout,
        )
        self.conv1 = CausalConv3d(z_dim * 2, z_dim * 2, 1)  # posterior head (mean, log-variance)
        self.conv2 = CausalConv3d(z_dim, z_dim, 1)  # post-quantization projection
        self.decoder = Decoder3d(
            dec_dim,
            z_dim,
            dim_mult,
            num_res_blocks,
            attn_scales,
            self.temperal_upsample,
            dropout,
        )

        self._enc_conv_num = count_conv3d(self.encoder)
        self._dec_conv_num = count_conv3d(self.decoder)

    def _new_enc_cache(self) -> list:
        return [None] * self._enc_conv_num

    def _new_dec_cache(self) -> list:
        return [None] * self._dec_conv_num

    def _normalize_latent(self, z, scale):
        s0 = scale[0].view(1, self.z_dim, 1, 1, 1)
        s1 = scale[1].view(1, self.z_dim, 1, 1, 1)
        return (z - s0) * s1

    def _denormalize_latent(self, z, scale):
        s0 = scale[0].view(1, self.z_dim, 1, 1, 1)
        s1 = scale[1].view(1, self.z_dim, 1, 1, 1)
        return (z / s1 + s0).to(z.dtype)

    def _encode_chunk(self, chunk_px: torch.Tensor, scale, cache: list) -> torch.Tensor:
        """Encode one causal chunk, advancing ``cache`` in place; returns the normalized posterior mean.

        ``chunk_px`` is [B,3,Tc,H,W] with Tc == 1 (the key-frame prime of a fresh cache) or a multiple
        of 4; returns [B,z_dim,1 or Tc//4,H//16,W//16]. ``conv1`` is a kernel-1 CausalConv3d
        (pointwise in time), so the per-chunk projection computes the same values as projecting the
        concatenation. ``cache`` is a ``_new_enc_cache()`` list owned by the caller.
        """
        x = patchify(chunk_px, patch_size=2)  # [B,12,Tc,H//2,W//2]
        out = self.encoder(x.contiguous(memory_format=torch.channels_last_3d), feat_cache=cache)
        with torch.autocast(device_type=out.device.type, dtype=torch.float32):
            mu, _log_var = self.conv1(out.float()).chunk(2, dim=1)
        return self._normalize_latent(mu, scale)

    def encode(
        self, x: torch.Tensor, scale, *, sample_posterior: bool = False, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """Chunked causal encoding: pixel-space [B,3,T,H,W] -> normalized latent [B,z_dim,T_lat,H//16,W//16].

        T must satisfy T == 1 or (T-1) % 4 == 0. The first frame is the key-frame prime; the remaining
        frames are processed in ``temporal_window``-sized windows, with a per-CausalConv3d feature cache
        carrying CACHE_T=2 frames of causal context across chunks. By default return the posterior
        mean; ``sample_posterior=True`` returns a normalized fp32 posterior draw.
        """
        # Batch is chunked HERE, exactly like time is (``temporal_window`` below), so no caller ever
        # runs an encoder graph with more than ENCODE_MAX_ROWS rows.
        if x.shape[0] > ENCODE_MAX_ROWS:
            parts = [
                self.encode(x_rows, scale, sample_posterior=sample_posterior, generator=generator)
                for x_rows in x.split(ENCODE_MAX_ROWS)
            ]
            return torch.cat(parts, dim=0)

        T, H, W = x.shape[2], x.shape[3], x.shape[4]
        temporal_window = self.temporal_window
        assert T == 1 or (T - 1) % 4 == 0, f"Input temporal length must be 4n+1 (got {T})."

        enc_cache = self._new_enc_cache()

        # Patchify merges each 2x2 spatial patch into the channel dim: [B,3,T,H,W] -> [B,12,T,H//2,W//2].
        x = patchify(x, patch_size=2)

        # Chunk 0: single-frame key-frame prime to seed all causal caches.
        out = self.encoder(x[:, :, :1].contiguous(memory_format=torch.channels_last_3d), feat_cache=enc_cache)
        outs = [out]

        # Chunks 1..N: remaining frames in fixed-size windows.
        for start in range(1, T, temporal_window):
            x_chunk = x[:, :, start : start + temporal_window].contiguous(memory_format=torch.channels_last_3d)
            out = self.encoder(x_chunk, feat_cache=enc_cache)
            outs.append(out)

        out = torch.cat(outs, dim=2) if len(outs) > 1 else outs[0]

        with torch.autocast(device_type=out.device.type, dtype=torch.float32):
            mu, log_var = self.conv1(out.float()).chunk(2, dim=1)
        if sample_posterior:
            # Sample in raw posterior coordinates, then apply Wan channel normalization.
            mu, log_var = mu.double(), log_var.double()
            std = (0.5 * log_var.clamp(-30.0, 20.0)).exp()
            noise = torch.randn(mu.shape, device=mu.device, dtype=torch.float64, generator=generator)
            z = mu + std * noise
            return self._normalize_latent(z, scale).float()
        return self._normalize_latent(mu, scale)

    def decode(self, z, scale):  # z: [B,z_dim,T_lat,H,W] -> [B,3,T,H,W]
        """One-shot decode on a fresh decoder cache. The post-quantization projection runs over all
        latent frames at once; the decoder then runs one pass per latent frame."""
        dec_cache = self._new_dec_cache()
        z = self._denormalize_latent(z, scale)
        # fp32 island: the latent-side input projection.
        with torch.autocast(device_type=z.device.type, dtype=torch.float32):
            x = self.conv2(z.float())
        x = x.to(torch.bfloat16)  # the decoder tower's dtype

        parts = []
        for i in range(x.shape[2]):
            decoder_input = x[:, :, i : i + 1].contiguous(memory_format=torch.channels_last_3d)
            parts.append(self.decoder(decoder_input, feat_cache=dec_cache, first_chunk=i == 0))

        decoded = unpatchify(torch.cat(parts, dim=2), patch_size=2)  # [B,3,T,H,W]
        return decoded


# ---------------------------------------------------------------------------
# Wan 2.2 latent normalization statistics (z_dim=48).
# Value-identical to the official Wan 2.2 VAE (`Wan2_2_VAE.__init__`) and the cosmos-framework
# `wan2pt2_vae_4x16x16` tokenizer, used as `scale = (mean, 1/std)` to normalize/denormalize latents.
# ---------------------------------------------------------------------------
WAN22_LATENTS_MEAN = [
    -0.2289,
    -0.0052,
    -0.1323,
    -0.2339,
    -0.2799,
    0.0174,
    0.1838,
    0.1557,
    -0.1382,
    0.0542,
    0.2813,
    0.0891,
    0.1570,
    -0.0098,
    0.0375,
    -0.1825,
    -0.2246,
    -0.1207,
    -0.0698,
    0.5109,
    0.2665,
    -0.2108,
    -0.2158,
    0.2502,
    -0.2055,
    -0.0322,
    0.1109,
    0.1567,
    -0.0729,
    0.0899,
    -0.2799,
    -0.1230,
    -0.0313,
    -0.1649,
    0.0117,
    0.0723,
    -0.2839,
    -0.2083,
    -0.0520,
    0.3748,
    0.0152,
    0.1957,
    0.1433,
    -0.2944,
    0.3573,
    -0.0548,
    -0.1681,
    -0.0667,
]
WAN22_LATENTS_STD = [
    0.4765,
    1.0364,
    0.4514,
    1.1677,
    0.5313,
    0.4990,
    0.4818,
    0.5013,
    0.8158,
    1.0344,
    0.5894,
    1.0901,
    0.6885,
    0.6165,
    0.8454,
    0.4978,
    0.5759,
    0.3523,
    0.7135,
    0.6804,
    0.5833,
    1.4146,
    0.8986,
    0.5659,
    0.7069,
    0.5338,
    0.4889,
    0.4917,
    0.4069,
    0.4999,
    0.6866,
    0.4093,
    0.5709,
    0.6065,
    0.6415,
    0.4944,
    0.5726,
    1.2042,
    0.5458,
    1.6887,
    0.3971,
    1.0600,
    0.3943,
    0.5537,
    0.5444,
    0.4089,
    0.7468,
    0.7744,
]


def _check_pixels(name: str, pixels: Tensor, device: torch.device, *, clip: bool = True) -> None:
    """`clip=True` requires T = 1 + 4n (a clip from its key frame); `clip=False` checks a
    continuation chunk, whose T the caller checks."""
    assert pixels.ndim == 5 and pixels.shape[1] == 3, f"{name} must be [B, 3, T, H, W], got {[*pixels.shape]}"
    _, _, T, H, W = pixels.shape
    if clip:
        assert (T - 1) % TEMPORAL_COMPRESSION == 0, f"{name} must have T = 1 + 4n frames, got {[*pixels.shape]}"
    assert H % SPATIAL_COMPRESSION == 0 and W % SPATIAL_COMPRESSION == 0, (
        f"{name} H and W must be multiples of {SPATIAL_COMPRESSION}, got {[*pixels.shape]}"
    )
    assert pixels.is_floating_point(), f"{name} must be floating pixels in [-1, 1], got {pixels.dtype}"
    assert pixels.device == device, f"{name} is on {pixels.device}, the VAE on {device}"


def _check_latents(name: str, latents: Tensor, device: torch.device) -> None:
    assert latents.ndim == 5 and latents.shape[1] == Z_DIM, (
        f"{name} must be [B, {Z_DIM}, n, h, w], got {[*latents.shape]}"
    )
    assert latents.is_floating_point(), f"{name} must be floating latents, got {latents.dtype}"
    assert latents.device == device, f"{name} is on {latents.device}, the VAE on {device}"


class Wan22VAE:
    """The frozen Wan2.2 VAE codec.

    A plain object, not an nn.Module: the codec is never trained, sharded or checkpointed. It holds
    the inner `Wan22VAENet` as `model` in bf16 (the `IO_CONVOLUTIONS` stay fp32), the latent
    statistics as `scale = (mean, 1 / std)` in fp32, and runs on the device it was loaded to; every
    input must already be there. Convolution towers run under bf16 autocast inside their own
    forward; the input and output convolutions, RMS norm reductions and nearest-neighbour
    upsampling are fp32 islands; posterior draws are fp64 before normalization. Encoded latents and
    decoded pixels are fp32.
    """

    dtype = torch.bfloat16  # the towers

    def __init__(self, checkpoint_path: str | os.PathLike, *, device: torch.device | str, fast_convs: bool = False):
        """Load `Wan2.2_VAE.pth` (a plain state dict, or one under `"model_state_dict"`) strictly.

        Low-peak load: the module is built on `meta`, the checkpoint is memory-mapped on the CPU,
        `assign=True` makes the mapped tensors the module's storage, and one `.to(device, bf16)` is
        the only model-sized device allocation. The IO convolutions are then restored to the
        checkpoint's fp32 values, and convolution weights are stored channels-last.

        `fast_convs` replaces the towers' native convolutions and norms by the Winograd and Triton
        paths of `fast_conv.py`. They exist for ROCm, where MIOpen's 3D convolutions are slow; on
        NVIDIA the native cuDNN path is usually the faster one. The two paths agree to rounding and
        are not bit-equal, so an application chooses one and states it.
        """
        with torch.device("meta"):
            model = Wan22VAENet()
        state = torch.load(checkpoint_path, map_location="cpu", mmap=True, weights_only=True)
        if isinstance(state, Mapping) and "model_state_dict" in state:
            state = state["model_state_dict"]
        model.load_state_dict(state, strict=True, assign=True)

        # The IO convolutions keep the checkpoint's fp32 values through the towers' dtype cast.
        io_state = {name: model.get_submodule(name).state_dict() for name in IO_CONVOLUTIONS}
        self.model = model.eval().requires_grad_(False).to(device=device, dtype=self.dtype)
        for name, values in io_state.items():
            self.model.get_submodule(name).float().load_state_dict(values)
        del io_state, state
        _convert_convolution_weights_to_channels_last(self.model)
        if fast_convs:
            from .fast_conv import attach_fast_convs

            attach_fast_convs(self.model)

        mean = torch.tensor(WAN22_LATENTS_MEAN, dtype=torch.float32, device=self.device)  # [z_dim]
        std = torch.tensor(WAN22_LATENTS_STD, dtype=torch.float32, device=self.device)  # [z_dim]
        self.scale = (mean, 1.0 / std)

    @property
    def device(self) -> torch.device:
        return self.model.conv2.weight.device

    @property
    def pixel_dtype(self) -> torch.dtype:
        """What pixels are cast to on entry: the dtype of the encoder's input convolution."""
        return self.model.encoder.conv1.weight.dtype

    @property
    def latent_dtype(self) -> torch.dtype:
        """What latents are cast to before decoding: the dtype of the post-quantization projection."""
        return self.model.conv2.weight.dtype

    def compile(
        self, *, compile_decoder: bool = True, fullgraph: bool = True, dynamic: bool = False, **compile_kwargs
    ) -> "Wan22VAE":
        """Compile the convolution towers in place, fullgraph with static shapes.

        Only the towers compile: the per-chunk loops, the posterior head and the normalization stay
        eager. Each tower compiles one graph per input shape and cache state; every decode path
        runs one latent frame per decoder pass. A caller whose decoder inputs vary at runtime (for
        example visualization batches) passes `compile_decoder=False` rather than collect one
        static decoder graph per variant.
        """
        self.model.encoder.compile(fullgraph=fullgraph, dynamic=dynamic, **compile_kwargs)
        if compile_decoder:
            self.model.decoder.compile(fullgraph=fullgraph, dynamic=dynamic, **compile_kwargs)
        return self

    @torch.no_grad()
    def encode(
        self, pixels: Tensor, *, sample_posterior: bool = False, generator: torch.Generator | None = None
    ) -> Tensor:
        """[B, 3, T, H, W] in [-1, 1] (T = 1 + 4n) -> normalized [B, 48, 1 + n, H / 16, W / 16] fp32.

        Encodes the lone key frame followed by `ENCODE_CHUNK_FRAMES` (80-frame) chunks, padding the tail by
        repeating the last frame and cropping the padded latents. At bf16 kernel precision, a 48-frame tail
        chunk and an 80-frame padded chunk differ by up to 3.1e-2 (mean 4e-4), so fixed 80-frame chunking
        pins both encode semantics and the static compiled graph shapes. `sample_posterior=True` draws
        `mu + exp(0.5 * clamp(logvar, -30, 20)) * eps` in fp64 from `generator`."""
        _check_pixels("pixels", pixels, self.device)
        n_frames = pixels.shape[2]
        x = pixels.to(self.pixel_dtype)
        padded_frames = 1 + math.ceil((n_frames - 1) / ENCODE_CHUNK_FRAMES) * ENCODE_CHUNK_FRAMES
        if padded_frames > n_frames:
            tail = x[:, :, -1:].expand(-1, -1, padded_frames - n_frames, -1, -1)
            x = torch.cat([x, tail], dim=2)  # [B, 3, padded_frames, H, W]
        latents = self.model.encode(x, self.scale, sample_posterior=sample_posterior, generator=generator)
        return latents[:, :, : 1 + (n_frames - 1) // TEMPORAL_COMPRESSION]  # causal: the padding never reached these

    @torch.no_grad()
    def decode(self, latents: Tensor) -> Tensor:
        """Normalized [B, 48, n, h, w] -> [B, 3, 1 + 4(n - 1), 16h, 16w] fp32 pixels, not clamped.

        Latent frame 0 decodes as the key frame. Latents are denormalized and projected in fp32.
        Range clamping and finiteness checks are the caller's.
        """
        _check_latents("latents", latents, self.device)
        return self.model.decode(latents.to(self.latent_dtype), self.scale).float()

    @torch.no_grad()
    def decode_window(self, window_latents: Tensor, boundary_pixels: Tensor) -> Tensor:
        """Decode a latent window that does not start its clip.

        window_latents: [B, 48, n, h, w] normalized latents.
        boundary_pixels: [B, 3, 13, H, W] in [-1, 1], the clean pixel frames immediately before the
            window's first frame.
        -> [B, 3, 4n, H, W] fp32 in [-1, 1] (clamped after checking finiteness).

        The boundary is re-encoded on a throwaway encoder cache into DECODE_PREFIX_LF anchor-type
        latents (fp32), prepended to the window, decoded from a fresh decoder cache, and its pixels
        are dropped. No stream is touched.
        """
        model, scale = self.model, self.scale
        n_boundary = 1 + TEMPORAL_COMPRESSION * (DECODE_PREFIX_LF - 1)
        _check_latents("window_latents", window_latents, self.device)
        assert boundary_pixels.ndim == 5 and boundary_pixels.shape[2] == n_boundary, (
            f"boundary_pixels must be [B, 3, {n_boundary}, H, W], got {[*boundary_pixels.shape]}"
        )
        _check_pixels("boundary_pixels", boundary_pixels, self.device)
        cache = model._new_enc_cache()  # throwaway
        b = boundary_pixels.to(self.pixel_dtype)
        prefix = [model._encode_chunk(b[:, :, :1], scale, cache)]  # re-encoded anchor latent
        for start in range(1, n_boundary, TEMPORAL_COMPRESSION):
            prefix.append(model._encode_chunk(b[:, :, start : start + TEMPORAL_COMPRESSION], scale, cache))
        prefix_latents = torch.cat(prefix, dim=2)  # [B, 48, DECODE_PREFIX_LF, h, w] fp32

        z = torch.cat([prefix_latents, window_latents.to(self.latent_dtype)], dim=2)  # fp32
        pixels = model.decode(z, scale)[:, :, n_boundary:].float()  # [B, 3, 4n, H, W]
        if not torch.isfinite(pixels).all():
            raise ValueError("decode_window produced non-finite pixels")
        return pixels.clamp_(-1, 1)


class Wan22EncodeStream:
    """A persistent causal encoder cache over a shared `Wan22VAE`.

    `prefill` encodes a clip from a fresh cache and leaves it primed; `update` advances it by one
    chunk (the key frame on a fresh stream, else four frames) into one latent frame; `reset` starts
    a new clip; `fork` returns an independent stream with a deep-copied cache. `reset + update * N`
    over a clip's chunks is bit-identical to `prefill(clip, chunk_frames=4)`. Returned latents are
    normalized fp32 `[B, 48, n, h, w]`.

    `fork` is how a caller encodes a hypothetical continuation (a plan, a candidate observation)
    against the true full-history cache: the encoder's receptive field is long, so re-encoding a
    short boundary of pixels does not converge to the full-history latents.
    """

    def __init__(self, vae: Wan22VAE):
        self.vae = vae
        self._cache = vae.model._new_enc_cache()

    @property
    def is_fresh(self) -> bool:
        """True until the key frame has been encoded."""
        return all(entry is None for entry in self._cache)

    @torch.no_grad()
    def prefill(self, frames: Tensor, chunk_frames: int = TEMPORAL_COMPRESSION) -> Tensor:
        """[B, 3, T, H, W] in [-1, 1], T = 1 + 4n -> [B, 48, 1 + n, H / 16, W / 16] fp32.

        Resets the cache, then encodes the key frame and `chunk_frames` pixel frames per encoder
        call (a multiple of 4), feeding a ragged remainder in four-frame chunks, the shape of an
        online `update`. Larger chunks raise arithmetic intensity per launch at the cost of
        activation memory. `chunk_frames=4` reproduces `update` bitwise; larger chunks carry the same
        causal recurrence and agree with it to bf16 kernel precision, not bitwise. Under compilation,
        pass at most `ENCODE_MAX_ROWS` batch rows (`Wan22VAE.encode` splits larger batches; `prefill`
        runs the supplied stream batch directly).
        """
        assert chunk_frames > 0 and chunk_frames % TEMPORAL_COMPRESSION == 0, (
            f"chunk_frames must be a positive multiple of {TEMPORAL_COMPRESSION}, got {chunk_frames}"
        )
        _check_pixels("frames", frames, self.vae.device)
        model, scale = self.vae.model, self.vae.scale
        T = frames.shape[2]
        x = frames.to(self.vae.pixel_dtype)
        self._cache = model._new_enc_cache()  # clean stream start
        outs = [model._encode_chunk(x[:, :, :1], scale, self._cache)]  # key-frame prime
        full_end = 1 + ((T - 1) // chunk_frames) * chunk_frames
        for start in range(1, full_end, chunk_frames):
            outs.append(model._encode_chunk(x[:, :, start : start + chunk_frames], scale, self._cache))
        # A ragged tail is logical length, not a new compiled geometry: feed it through the same
        # four-frame continuation shape used by online updates.
        for start in range(full_end, T, TEMPORAL_COMPRESSION):
            outs.append(model._encode_chunk(x[:, :, start : start + TEMPORAL_COMPRESSION], scale, self._cache))
        lat = torch.cat(outs, dim=2) if len(outs) > 1 else outs[0]  # [B,48,T_lat,h,w]
        return lat.float()

    @torch.no_grad()
    def update(self, chunk: Tensor) -> Tensor:
        """[B, 3, 1, H, W] on a fresh stream (the key frame), else [B, 3, 4, H, W]
        -> [B, 48, 1, H / 16, W / 16] fp32."""
        expected = 1 if self.is_fresh else TEMPORAL_COMPRESSION
        assert chunk.ndim == 5 and chunk.shape[2] == expected, (
            f"{'a fresh' if expected == 1 else 'a primed'} stream takes {expected} frame(s), got {[*chunk.shape]}"
        )
        _check_pixels("chunk", chunk, self.vae.device, clip=False)
        x = chunk.to(self.vae.pixel_dtype)
        return self.vae.model._encode_chunk(x, self.vae.scale, self._cache).float()

    def reset(self) -> None:
        """Start a new clip: clear the encoder cache."""
        self._cache = self.vae.model._new_enc_cache()

    def fork(self) -> "Wan22EncodeStream":
        """A new stream sharing the weights, with a deep-copied cache preserving its memory format:
        `update` on the fork continues exactly as the parent would, without disturbing the parent."""
        forked = Wan22EncodeStream(self.vae)
        forked._cache = [
            None if entry is None else entry.clone(memory_format=torch.preserve_format) for entry in self._cache
        ]
        return forked


class Wan22DecodeStream:
    """A persistent causal decoder cache over a shared `Wan22VAE`.

    `update` decodes latents as the continuation of everything this stream decoded before: on a
    fresh stream latent frame 0 is the key frame (one pixel frame), every later latent frame
    decodes to four. The post-quantization projection and the decoder both run one latent frame
    per pass, so the pixels of a latent frame never depend on how many frames one call carries:
    `update(a); update(b)` equals `update(cat(a, b))` bitwise. `fork` deep-copies the cache, so a
    caller decodes a hypothetical continuation without disturbing the stream. To restart, build a
    new stream.
    """

    def __init__(self, vae: Wan22VAE):
        self.vae = vae
        self._cache = vae.model._new_dec_cache()

    @property
    def is_fresh(self) -> bool:
        """True until the key frame has been decoded."""
        return all(entry is None for entry in self._cache)

    @torch.no_grad()
    def update(self, latents: Tensor) -> Tensor:
        """Normalized [B, 48, n, h, w] -> fp32 [B, 3, T, H, W], T = 1 + 4(n - 1) on a fresh stream,
        else 4n; not clamped. Latents are denormalized and projected in fp32."""
        _check_latents("latents", latents, self.vae.device)
        model, scale = self.vae.model, self.vae.scale
        z = model._denormalize_latent(latents.to(self.vae.latent_dtype), scale)
        parts = []
        for index in range(z.shape[2]):
            first_chunk = self.is_fresh
            # fp32 island: the latent-side input projection.
            with torch.autocast(device_type=z.device.type, dtype=torch.float32):
                projected = model.conv2(z[:, :, index : index + 1].float())  # [B, 48, 1, h, w]
            decoder_input = projected.to(torch.bfloat16).contiguous(memory_format=torch.channels_last_3d)
            parts.append(model.decoder(decoder_input, feat_cache=self._cache, first_chunk=first_chunk))
        return unpatchify(torch.cat(parts, dim=2), patch_size=2).float()  # [B, 3, T, H, W]

    def fork(self) -> "Wan22DecodeStream":
        """A new stream sharing the weights, with a deep-copied cache in its own memory format, so the
        fork runs the same compiled decoder specialization the parent runs."""
        forked = Wan22DecodeStream(self.vae)
        forked._cache = [
            None if entry is None else entry.clone(memory_format=torch.preserve_format) for entry in self._cache
        ]
        return forked
