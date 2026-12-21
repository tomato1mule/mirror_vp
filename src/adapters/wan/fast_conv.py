# Optional Winograd / Triton NHWC convolution kernels for frozen Wan22VAE (`fast_convs=True`).
# - Spatial F(2x2, 3x3) Winograd 3D conv uses exact power-of-two constants {0, +/-1, +/-0.5}, cutting
#   3x3x3 MACs by 2.25x within 1 BF16 ULP (`max_abs <= 7.8e-3`), fusing 3 temporal taps across 16 planes.
# - On ROCm, replaces tower/pointwise convs and fuses Triton `RMS_norm`+`SiLU` in NHWC/NDHWC, eliminating
#   MIOpen layout transposes, M-dependent 1x1x1 FP32 drift, and stride-2 split-K non-determinism (keeping
#   `decoder.head.2` on native FP32 `F.conv3d`).
# - On NVIDIA Hopper (`sm90`), native cuDNN 9 WGMMA+TMA is typically faster on short streaming encodes
#   and avoids ~2 GiB of non-persistent (`persistent=False`) Winograd weight buffers.
# - Custom ops register fake implementations under `mirror_vp::*` so `Wan22VAE.compile` traces with
#   `fullgraph=True, dynamic=False` and zero graph breaks.

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import Tensor

_IS_ROCM = torch.version.hip is not None
_NV_WINO_MIN_PIXELS = 256  # Below this T_out*H*W threshold cuDNN beats 3-kernel Winograd launch overhead.


def _winograd_transform_weight_3d(weight: Tensor) -> Tensor:
    """Transform `[CO, CI, 3, 3, 3]` filter into `[16, 3 * CI, CO]` in exact FP32, cast to `weight.dtype`."""
    co, ci = weight.shape[:2]
    g = torch.tensor(
        [[1.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0.0, 0.0, 1.0]],
        device=weight.device,
        dtype=torch.float32,
    )
    u = torch.einsum("uh,ockhw,vw->uvkco", g, weight.float(), g)
    return u.reshape(16, 3 * ci, co).to(weight.dtype).contiguous()


def _winograd_transform_weight_2d(weight: Tensor) -> Tensor:
    """Transform `[CO, CI, 3, 3]` filter into `[16, CI, CO]` in exact FP32, cast to `weight.dtype`."""
    co, ci = weight.shape[:2]
    g = torch.tensor(
        [[1.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0.0, 0.0, 1.0]],
        device=weight.device,
        dtype=torch.float32,
    )
    u = torch.einsum("uh,ochw,vw->uvco", g, weight.float(), g)
    return u.reshape(16, ci, co).to(weight.dtype).contiguous()


def _pick_bp_bc(channels: int) -> tuple[int, int]:
    if channels % 64 == 0:
        return 8, 64
    if channels % 32 == 0:
        return 16, 32
    return 16, 16


# ---------------------------------------------------------------------------
# Triton kernels: single-pointer Winograd F(2x2, 3x3) input, 3-tap GEMM, output
# ---------------------------------------------------------------------------
@triton.jit
def _load_patch_px(
    x_ptr,
    bt_base,
    h0,
    w0,
    dr: tl.constexpr,
    dc: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    CI: tl.constexpr,
    p_mask,
    offs_c,
    c_mask,
):
    ih = h0 + dr
    iw = w0 + dc
    ok = (
        p_mask[:, None]
        & c_mask[None, :]
        & (ih[:, None] >= 0)
        & (ih[:, None] < H)
        & (iw[:, None] >= 0)
        & (iw[:, None] < W)
    )
    ptr = x_ptr + bt_base[:, None] + (ih[:, None] * W + iw[:, None]).to(tl.int64) * CI + offs_c[None, :]
    return tl.load(ptr, mask=ok, other=0.0).to(tl.float32)


@triton.jit
def _wino_in_2d_kernel(
    x_ptr,
    v_ptr,
    t_src_start,
    t_src_full,
    t_dst_start,
    t_dst_full,
    t_count,
    H: tl.constexpr,
    W: tl.constexpr,
    CI: tl.constexpr,
    TH: tl.constexpr,
    TW: tl.constexpr,
    BP: tl.constexpr,
    BC: tl.constexpr,
):
    """Transform `t_count` contiguous frames from `x_ptr[t_src_start:]` into `v_ptr[:, :, t_dst_start:]`."""
    pid_p = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1)
    pid_b = tl.program_id(2).to(tl.int64)
    tiles: tl.constexpr = TH * TW
    n_tot = t_count * tiles

    offs_p = pid_p * BP + tl.arange(0, BP)
    p_mask = offs_p < n_tot
    offs_c = pid_c * BC + tl.arange(0, BC)
    c_mask = offs_c < CI
    pc_mask = p_mask[:, None] & c_mask[None, :]

    t_loc = offs_p // tiles
    rem = offs_p % tiles
    th = rem // TW
    tw = rem % TW
    h0 = th * 2 - 1
    w0 = tw * 2 - 1

    bt_base = (pid_b * t_src_full + (t_src_start + t_loc)).to(tl.int64) * (H * W * CI)

    d00 = _load_patch_px(x_ptr, bt_base, h0, w0, 0, 0, H, W, CI, p_mask, offs_c, c_mask)
    d01 = _load_patch_px(x_ptr, bt_base, h0, w0, 0, 1, H, W, CI, p_mask, offs_c, c_mask)
    d02 = _load_patch_px(x_ptr, bt_base, h0, w0, 0, 2, H, W, CI, p_mask, offs_c, c_mask)
    d03 = _load_patch_px(x_ptr, bt_base, h0, w0, 0, 3, H, W, CI, p_mask, offs_c, c_mask)
    d10 = _load_patch_px(x_ptr, bt_base, h0, w0, 1, 0, H, W, CI, p_mask, offs_c, c_mask)
    d11 = _load_patch_px(x_ptr, bt_base, h0, w0, 1, 1, H, W, CI, p_mask, offs_c, c_mask)
    d12 = _load_patch_px(x_ptr, bt_base, h0, w0, 1, 2, H, W, CI, p_mask, offs_c, c_mask)
    d13 = _load_patch_px(x_ptr, bt_base, h0, w0, 1, 3, H, W, CI, p_mask, offs_c, c_mask)
    d20 = _load_patch_px(x_ptr, bt_base, h0, w0, 2, 0, H, W, CI, p_mask, offs_c, c_mask)
    d21 = _load_patch_px(x_ptr, bt_base, h0, w0, 2, 1, H, W, CI, p_mask, offs_c, c_mask)
    d22 = _load_patch_px(x_ptr, bt_base, h0, w0, 2, 2, H, W, CI, p_mask, offs_c, c_mask)
    d23 = _load_patch_px(x_ptr, bt_base, h0, w0, 2, 3, H, W, CI, p_mask, offs_c, c_mask)
    d30 = _load_patch_px(x_ptr, bt_base, h0, w0, 3, 0, H, W, CI, p_mask, offs_c, c_mask)
    d31 = _load_patch_px(x_ptr, bt_base, h0, w0, 3, 1, H, W, CI, p_mask, offs_c, c_mask)
    d32 = _load_patch_px(x_ptr, bt_base, h0, w0, 3, 2, H, W, CI, p_mask, offs_c, c_mask)
    d33 = _load_patch_px(x_ptr, bt_base, h0, w0, 3, 3, H, W, CI, p_mask, offs_c, c_mask)

    t00 = d00 - d20
    t01 = d01 - d21
    t02 = d02 - d22
    t03 = d03 - d23
    t10 = d10 + d20
    t11 = d11 + d21
    t12 = d12 + d22
    t13 = d13 + d23
    t20 = d20 - d10
    t21 = d21 - d11
    t22 = d22 - d12
    t23 = d23 - d13
    t30 = d10 - d30
    t31 = d11 - d31
    t32 = d12 - d32
    t33 = d13 - d33

    stride_uv = tl.cast(t_dst_full * tiles, tl.int64) * CI
    dst_p = (t_dst_start + t_loc) * tiles + rem
    base_out = pid_b * (16 * stride_uv) + dst_p[:, None].to(tl.int64) * CI + offs_c[None, :]
    dt = v_ptr.dtype.element_ty

    tl.store(v_ptr + 0 * stride_uv + base_out, (t00 - t02).to(dt), mask=pc_mask)
    tl.store(v_ptr + 1 * stride_uv + base_out, (t01 + t02).to(dt), mask=pc_mask)
    tl.store(v_ptr + 2 * stride_uv + base_out, (t02 - t01).to(dt), mask=pc_mask)
    tl.store(v_ptr + 3 * stride_uv + base_out, (t01 - t03).to(dt), mask=pc_mask)
    tl.store(v_ptr + 4 * stride_uv + base_out, (t10 - t12).to(dt), mask=pc_mask)
    tl.store(v_ptr + 5 * stride_uv + base_out, (t11 + t12).to(dt), mask=pc_mask)
    tl.store(v_ptr + 6 * stride_uv + base_out, (t12 - t11).to(dt), mask=pc_mask)
    tl.store(v_ptr + 7 * stride_uv + base_out, (t11 - t13).to(dt), mask=pc_mask)
    tl.store(v_ptr + 8 * stride_uv + base_out, (t20 - t22).to(dt), mask=pc_mask)
    tl.store(v_ptr + 9 * stride_uv + base_out, (t21 + t22).to(dt), mask=pc_mask)
    tl.store(v_ptr + 10 * stride_uv + base_out, (t22 - t21).to(dt), mask=pc_mask)
    tl.store(v_ptr + 11 * stride_uv + base_out, (t21 - t23).to(dt), mask=pc_mask)
    tl.store(v_ptr + 12 * stride_uv + base_out, (t30 - t32).to(dt), mask=pc_mask)
    tl.store(v_ptr + 13 * stride_uv + base_out, (t31 + t32).to(dt), mask=pc_mask)
    tl.store(v_ptr + 14 * stride_uv + base_out, (t32 - t31).to(dt), mask=pc_mask)
    tl.store(v_ptr + 15 * stride_uv + base_out, (t31 - t33).to(dt), mask=pc_mask)


@triton.jit
def _load_plane(m_ptr, uv: tl.constexpr, stride_uv, base_in, pc_mask):
    return tl.load(m_ptr + uv * stride_uv + base_in, mask=pc_mask, other=0.0).to(tl.float32)


@triton.jit
def _wino_out_2d_kernel(
    m_ptr,
    b_ptr,
    y_ptr,
    t_start,
    t_out_full,
    t_sub_out,
    H: tl.constexpr,
    W: tl.constexpr,
    CO: tl.constexpr,
    TH: tl.constexpr,
    TW: tl.constexpr,
    BP: tl.constexpr,
    BC: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid_p = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1)
    pid_b = tl.program_id(2).to(tl.int64)
    tiles: tl.constexpr = TH * TW
    n_tot = t_sub_out * tiles

    offs_p = pid_p * BP + tl.arange(0, BP)
    p_mask = offs_p < n_tot
    offs_c = pid_c * BC + tl.arange(0, BC)
    c_mask = offs_c < CO
    pc_mask = p_mask[:, None] & c_mask[None, :]

    stride_uv = tl.cast(n_tot, tl.int64) * CO
    base_in = pid_b * (16 * stride_uv) + offs_p[:, None].to(tl.int64) * CO + offs_c[None, :]

    m00 = _load_plane(m_ptr, 0, stride_uv, base_in, pc_mask)
    m01 = _load_plane(m_ptr, 1, stride_uv, base_in, pc_mask)
    m02 = _load_plane(m_ptr, 2, stride_uv, base_in, pc_mask)
    m03 = _load_plane(m_ptr, 3, stride_uv, base_in, pc_mask)
    m10 = _load_plane(m_ptr, 4, stride_uv, base_in, pc_mask)
    m11 = _load_plane(m_ptr, 5, stride_uv, base_in, pc_mask)
    m12 = _load_plane(m_ptr, 6, stride_uv, base_in, pc_mask)
    m13 = _load_plane(m_ptr, 7, stride_uv, base_in, pc_mask)
    m20 = _load_plane(m_ptr, 8, stride_uv, base_in, pc_mask)
    m21 = _load_plane(m_ptr, 9, stride_uv, base_in, pc_mask)
    m22 = _load_plane(m_ptr, 10, stride_uv, base_in, pc_mask)
    m23 = _load_plane(m_ptr, 11, stride_uv, base_in, pc_mask)
    m30 = _load_plane(m_ptr, 12, stride_uv, base_in, pc_mask)
    m31 = _load_plane(m_ptr, 13, stride_uv, base_in, pc_mask)
    m32 = _load_plane(m_ptr, 14, stride_uv, base_in, pc_mask)
    m33 = _load_plane(m_ptr, 15, stride_uv, base_in, pc_mask)

    t00 = m00 + m10 + m20
    t01 = m01 + m11 + m21
    t02 = m02 + m12 + m22
    t03 = m03 + m13 + m23
    t10 = m10 - m20 - m30
    t11 = m11 - m21 - m31
    t12 = m12 - m22 - m32
    t13 = m13 - m23 - m33

    if HAS_BIAS:
        bias = tl.load(b_ptr + offs_c, mask=c_mask, other=0.0).to(tl.float32)[None, :]
        y00 = t00 + t01 + t02 + bias
        y01 = t01 - t02 - t03 + bias
        y10 = t10 + t11 + t12 + bias
        y11 = t11 - t12 - t13 + bias
    else:
        y00 = t00 + t01 + t02
        y01 = t01 - t02 - t03
        y10 = t10 + t11 + t12
        y11 = t11 - t12 - t13

    t_loc = offs_p // tiles
    rem = offs_p % tiles
    th = rem // TW
    tw = rem % TW
    h0 = th * 2
    w0 = tw * 2

    bt_base = (pid_b * t_out_full + (t_start + t_loc)).to(tl.int64) * (H * W * CO)
    dt = y_ptr.dtype.element_ty

    ok_h0 = p_mask & (h0 < H)
    ok_h1 = p_mask & ((h0 + 1) < H)
    ok_w0 = w0 < W
    ok_w1 = (w0 + 1) < W

    tl.store(
        y_ptr + bt_base[:, None] + (h0[:, None] * W + w0[:, None]).to(tl.int64) * CO + offs_c[None, :],
        y00.to(dt),
        mask=(ok_h0 & ok_w0)[:, None] & c_mask[None, :],
    )
    tl.store(
        y_ptr + bt_base[:, None] + (h0[:, None] * W + (w0 + 1)[:, None]).to(tl.int64) * CO + offs_c[None, :],
        y01.to(dt),
        mask=(ok_h0 & ok_w1)[:, None] & c_mask[None, :],
    )
    tl.store(
        y_ptr + bt_base[:, None] + ((h0 + 1)[:, None] * W + w0[:, None]).to(tl.int64) * CO + offs_c[None, :],
        y10.to(dt),
        mask=(ok_h1 & ok_w0)[:, None] & c_mask[None, :],
    )
    tl.store(
        y_ptr + bt_base[:, None] + ((h0 + 1)[:, None] * W + (w0 + 1)[:, None]).to(tl.int64) * CO + offs_c[None, :],
        y11.to(dt),
        mask=(ok_h1 & ok_w1)[:, None] & c_mask[None, :],
    )


@triton.jit
def _wino_3tap_gemm_kernel(
    v_ptr,
    u_ptr,
    m_ptr,
    t_out,
    TILES: tl.constexpr,
    CI: tl.constexpr,
    CO: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid_buv = tl.program_id(1).to(tl.int64)
    uv = pid_buv % 16
    m_tot = t_out * TILES
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(m_tot, BM)
    num_pid_n = tl.cdiv(CO, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_mask = offs_m < m_tot
    n_mask = offs_n < CO

    v_plane_base = pid_buv * tl.cast(t_out + 2, tl.int64) * (TILES * CI)
    u_plane_base = uv * (3 * CI * CO)
    m_plane_base = pid_buv * tl.cast(m_tot, tl.int64) * CO

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    k_iters: tl.constexpr = (CI + BK - 1) // BK
    ci_div: tl.constexpr = (CI % BK) == 0
    ci_align16: tl.constexpr = (CI % 16) == 0
    n_div: tl.constexpr = (CO % BN) == 0

    for step in range(3 * k_iters):
        kt = step // k_iters
        ci = (step % k_iters) * BK
        v_row_raw = (offs_m + kt * TILES).to(tl.int64) * CI
        v_row = tl.multiple_of(v_row_raw, 16) if ci_align16 else v_row_raw
        k_idx = tl.max_contiguous(tl.multiple_of(ci + offs_k, 16), 16)
        u_row = kt * CI + k_idx
        if ci_div:
            a = tl.load(v_ptr + v_plane_base + v_row[:, None] + k_idx[None, :], mask=m_mask[:, None], other=0.0)
            if n_div:
                b_val = tl.load(u_ptr + u_plane_base + u_row[:, None] * CO + offs_n[None, :])
            else:
                b_val = tl.load(
                    u_ptr + u_plane_base + u_row[:, None] * CO + offs_n[None, :],
                    mask=n_mask[None, :],
                    other=0.0,
                )
        else:
            k_ok = k_idx < CI
            a = tl.load(
                v_ptr + v_plane_base + v_row[:, None] + k_idx[None, :],
                mask=m_mask[:, None] & k_ok[None, :],
                other=0.0,
            )
            b_val = tl.load(
                u_ptr + u_plane_base + u_row[:, None] * CO + offs_n[None, :],
                mask=k_ok[:, None] & n_mask[None, :],
                other=0.0,
            )
        acc = tl.dot(a, b_val, acc)

    tl.store(
        m_ptr + m_plane_base + offs_m[:, None].to(tl.int64) * CO + offs_n[None, :],
        acc.to(m_ptr.dtype.element_ty),
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit
def _wino_3tap_gemm_dual160_kernel(
    v_ptr,
    u_ptr,
    m_ptr,
    t_out,
    TILES: tl.constexpr,
    CI: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    pid_buv = tl.program_id(1).to(tl.int64)
    uv = pid_buv % 16
    m_tot = t_out * TILES
    pid_m = tl.program_id(0)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n0 = tl.arange(0, 128)
    offs_n1 = 128 + tl.arange(0, 32)
    offs_k = tl.arange(0, BK)
    m_mask = offs_m < m_tot

    v_plane_base = pid_buv * tl.cast(t_out + 2, tl.int64) * (TILES * CI)
    u_plane_base = uv * (3 * CI * 160)
    m_plane_base = pid_buv * tl.cast(m_tot, tl.int64) * 160

    acc0 = tl.zeros((BM, 128), dtype=tl.float32)
    acc1 = tl.zeros((BM, 32), dtype=tl.float32)
    k_iters: tl.constexpr = (CI + BK - 1) // BK
    ci_div: tl.constexpr = (CI % BK) == 0
    ci_align16: tl.constexpr = (CI % 16) == 0

    for step in range(3 * k_iters):
        kt = step // k_iters
        ci = (step % k_iters) * BK
        v_row_raw = (offs_m + kt * TILES).to(tl.int64) * CI
        v_row = tl.multiple_of(v_row_raw, 16) if ci_align16 else v_row_raw
        k_idx = tl.max_contiguous(tl.multiple_of(ci + offs_k, 16), 16)
        u_row = kt * CI + k_idx
        if ci_div:
            a = tl.load(v_ptr + v_plane_base + v_row[:, None] + k_idx[None, :], mask=m_mask[:, None], other=0.0)
            b0 = tl.load(u_ptr + u_plane_base + u_row[:, None] * 160 + offs_n0[None, :])
            b1 = tl.load(u_ptr + u_plane_base + u_row[:, None] * 160 + offs_n1[None, :])
        else:
            k_ok = k_idx < CI
            a = tl.load(
                v_ptr + v_plane_base + v_row[:, None] + k_idx[None, :],
                mask=m_mask[:, None] & k_ok[None, :],
                other=0.0,
            )
            b0 = tl.load(u_ptr + u_plane_base + u_row[:, None] * 160 + offs_n0[None, :], mask=k_ok[:, None], other=0.0)
            b1 = tl.load(u_ptr + u_plane_base + u_row[:, None] * 160 + offs_n1[None, :], mask=k_ok[:, None], other=0.0)
        acc0 = tl.dot(a, b0, acc0)
        acc1 = tl.dot(a, b1, acc1)

    dt = m_ptr.dtype.element_ty
    out_row = offs_m[:, None].to(tl.int64) * 160
    tl.store(m_ptr + m_plane_base + out_row + offs_n0[None, :], acc0.to(dt), mask=m_mask[:, None])
    tl.store(m_ptr + m_plane_base + out_row + offs_n1[None, :], acc1.to(dt), mask=m_mask[:, None])


# ---------------------------------------------------------------------------
# Single-pass channel-last Triton RMS_norm (+ optional fused SiLU)
# ---------------------------------------------------------------------------
@triton.jit
def _rms_norm_cl_kernel(
    x_ptr,
    g_ptr,
    b_ptr,
    y_ptr,
    n_rows,
    scale,
    C: tl.constexpr,
    C_PAD: tl.constexpr,
    BP: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    APPLY_SILU: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs_m = pid * BP + tl.arange(0, BP)
    m_mask = offs_m < n_rows
    offs_c = tl.arange(0, C_PAD)
    c_mask = offs_c < C
    mc_mask = m_mask[:, None] & c_mask[None, :]

    row_ptr = offs_m[:, None].to(tl.int64) * C + offs_c[None, :]
    x = tl.load(x_ptr + row_ptr, mask=mc_mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs_c, mask=c_mask, other=0.0).to(tl.float32)
    inv = scale / tl.maximum(tl.sqrt(tl.sum(x * x, axis=1)), 1e-12)
    y = x * inv[:, None] * g[None, :]
    if HAS_BIAS:
        bias = tl.load(b_ptr + offs_c, mask=c_mask, other=0.0).to(tl.float32)
        y = y + bias[None, :]
    dt = y_ptr.dtype.element_ty
    if APPLY_SILU:
        y_bf = y.to(dt).to(tl.float32)
        y_out = (y_bf * tl.sigmoid(y_bf)).to(dt)
    else:
        y_out = y.to(dt)
    tl.store(y_ptr + row_ptr, y_out, mask=mc_mask)


# ---------------------------------------------------------------------------
# ROCm specialized single-pointer kernels: 160->160 BF16, 12->160 FP32, stride-2 Conv2d
# ---------------------------------------------------------------------------
@triton.jit
def _implicit_conv3d_160_kernel(
    x_ptr,
    w0_ptr,
    w1_ptr,
    b_ptr,
    y_ptr,
    t_in,
    t_out,
    t_out_full,
    t_dst_start,
    H: tl.constexpr,
    W: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    USE_I64: tl.constexpr,
):
    pid_b = tl.program_id(1).to(tl.int64)
    pid_m = tl.program_id(0)
    hw: tl.constexpr = H * W
    m_tot = t_out * hw
    offs_m = pid_m * BM + tl.arange(0, BM)
    m_mask = offs_m < m_tot

    ot = offs_m // hw
    rem = offs_m % hw
    oh = rem // W
    ow = rem % W

    offs_n0 = tl.arange(0, 128)
    offs_n1 = tl.arange(0, 32)
    offs_k = tl.arange(0, BK)

    x_b_ptr = x_ptr + pid_b * tl.cast(t_in, tl.int64) * (hw * 160)
    y_b_ptr = y_ptr + (pid_b * tl.cast(t_out_full, tl.int64) + t_dst_start) * (hw * 160)

    acc0 = tl.zeros((BM, 128), dtype=tl.float32)
    acc1 = tl.zeros((BM, 32), dtype=tl.float32)
    k_iters: tl.constexpr = 160 // BK

    for step in range(27 * k_iters):
        tap = step // k_iters
        ci = (step % k_iters) * BK
        kt = tap // 9
        rem2 = tap % 9
        kh = rem2 // 3
        kw = rem2 % 3

        ih = oh + kh - 1
        iw = ow + kw - 1
        it = ot + kt
        valid = m_mask & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
        idx_raw = (it * H + ih) * W + iw
        x_row = tl.multiple_of((idx_raw.to(tl.int64) if USE_I64 else idx_raw) * 160, 32)
        k_idx = tl.max_contiguous(tl.multiple_of(ci + offs_k, 32), 32)
        k_flat = tap * 160 + k_idx
        a = tl.load(x_b_ptr + x_row[:, None] + k_idx[None, :], mask=valid[:, None], other=0.0)
        b0 = tl.load(w0_ptr + k_flat[:, None] * 128 + offs_n0[None, :])
        b1 = tl.load(w1_ptr + k_flat[:, None] * 32 + offs_n1[None, :])
        acc0 = tl.dot(a, b0, acc0)
        acc1 = tl.dot(a, b1, acc1)

    if HAS_BIAS:
        acc0 = acc0 + tl.load(b_ptr + offs_n0).to(tl.float32)[None, :]
        acc1 = acc1 + tl.load(b_ptr + 128 + offs_n1).to(tl.float32)[None, :]
    dt = y_ptr.dtype.element_ty
    out_row = offs_m[:, None].to(tl.int64) * 160
    tl.store(y_b_ptr + out_row + offs_n0[None, :], acc0.to(dt), mask=m_mask[:, None])
    tl.store(y_b_ptr + out_row + (128 + offs_n1)[None, :], acc1.to(dt), mask=m_mask[:, None])


@triton.jit
def _conv1_fp32_12_160_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    y_ptr,
    t_in,
    t_out,
    t_out_full,
    t_dst_start,
    H: tl.constexpr,
    W: tl.constexpr,
    BM: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid_b = tl.program_id(1).to(tl.int64)
    pid_m = tl.program_id(0)
    hw: tl.constexpr = H * W
    m_tot = t_out * hw
    offs_m = pid_m * BM + tl.arange(0, BM)
    m_mask = offs_m < m_tot

    ot = offs_m // hw
    rem = offs_m % hw
    oh = rem // W
    ow = rem % W

    offs_n0 = tl.arange(0, 128)
    offs_n1 = 128 + tl.arange(0, 32)
    offs_k = tl.arange(0, 16)
    k_ok = offs_k < 12

    x_b_base = pid_b * tl.cast(t_in, tl.int64) * (hw * 12)
    y_b_base = (pid_b * tl.cast(t_out_full, tl.int64) + t_dst_start) * (hw * 160)

    acc0 = tl.zeros((BM, 128), dtype=tl.float32)
    acc1 = tl.zeros((BM, 32), dtype=tl.float32)

    for tap in range(27):
        kt = tap // 9
        rem2 = tap % 9
        kh = rem2 // 3
        kw = rem2 % 3
        ih = oh + kh - 1
        iw = ow + kw - 1
        it = ot + kt
        valid = m_mask & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
        x_row = ((it * H + ih) * W + iw).to(tl.int64) * 12
        a = tl.load(x_ptr + x_b_base + x_row[:, None] + offs_k[None, :], mask=valid[:, None] & k_ok[None, :], other=0.0)
        w_base = tap * (16 * 160) + offs_k[:, None] * 160
        b0 = tl.load(w_ptr + w_base + offs_n0[None, :])
        b1 = tl.load(w_ptr + w_base + offs_n1[None, :])
        acc0 = tl.dot(a, b0, acc0, input_precision="ieee")
        acc1 = tl.dot(a, b1, acc1, input_precision="ieee")

    if HAS_BIAS:
        acc0 = acc0 + tl.load(b_ptr + offs_n0)[None, :]
        acc1 = acc1 + tl.load(b_ptr + offs_n1)[None, :]
    out_row = offs_m[:, None].to(tl.int64) * 160
    tl.store(y_ptr + y_b_base + out_row + offs_n0[None, :], acc0, mask=m_mask[:, None])
    tl.store(y_ptr + y_b_base + out_row + offs_n1[None, :], acc1, mask=m_mask[:, None])


@triton.jit
def _conv2d_s2_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    y_ptr,
    n_batch,
    H_in: tl.constexpr,
    W_in: tl.constexpr,
    H_out: tl.constexpr,
    W_out: tl.constexpr,
    CI: tl.constexpr,
    CO: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    PAD_RB: tl.constexpr,
):
    m_tot = n_batch * H_out * W_out
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(m_tot, BM)
    num_pid_n = tl.cdiv(CO, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_mask = offs_m < m_tot
    n_mask = offs_n < CO

    hw_out: tl.constexpr = H_out * W_out
    n_idx = offs_m // hw_out
    rem = offs_m % hw_out
    oh = rem // W_out
    ow = rem % W_out

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    k_iters: tl.constexpr = (CI + BK - 1) // BK
    ci_div: tl.constexpr = (CI % BK) == 0
    ci_align16: tl.constexpr = (CI % 16) == 0

    for step in range(9 * k_iters):
        tap = step // k_iters
        ci = (step % k_iters) * BK
        kh = tap // 3
        kw = tap % 3
        ih = oh * 2 + kh
        iw = ow * 2 + kw
        valid = m_mask & (ih < H_in) & (iw < W_in) if PAD_RB else m_mask
        x_row_raw = ((n_idx * H_in + ih) * W_in + iw).to(tl.int64) * CI
        x_row = tl.multiple_of(x_row_raw, 16) if ci_align16 else x_row_raw
        k_idx = tl.max_contiguous(tl.multiple_of(ci + offs_k, 16), 16)
        w_row = (tap * CI + k_idx).to(tl.int64) * CO
        if ci_div:
            a = tl.load(x_ptr + x_row[:, None] + k_idx[None, :], mask=valid[:, None], other=0.0)
            b_val = tl.load(w_ptr + w_row[:, None] + offs_n[None, :], mask=n_mask[None, :], other=0.0)
        else:
            k_ok = k_idx < CI
            a = tl.load(x_ptr + x_row[:, None] + k_idx[None, :], mask=valid[:, None] & k_ok[None, :], other=0.0)
            b_val = tl.load(w_ptr + w_row[:, None] + offs_n[None, :], mask=k_ok[:, None] & n_mask[None, :], other=0.0)
        acc = tl.dot(a, b_val, acc)

    if HAS_BIAS:
        acc = acc + tl.load(b_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)[None, :]
    tl.store(
        y_ptr + offs_m[:, None].to(tl.int64) * CO + offs_n[None, :],
        acc.to(y_ptr.dtype.element_ty),
        mask=m_mask[:, None] & n_mask[None, :],
    )


# ---------------------------------------------------------------------------
# Static per-architecture launch configs (no runtime autotune latency)
# ---------------------------------------------------------------------------
def _wino_gemm_launch(m_tot: int, co: int) -> tuple[int, int, int, dict[str, int]]:
    if _IS_ROCM:
        if m_tot <= 128:
            return 64, 64, 64, {"num_warps": 4, "num_stages": 2, "waves_per_eu": 2, "matrix_instr_nonkdim": 16}
        if co <= 96:
            return 64, 128, 64, {"num_warps": 4, "num_stages": 2, "waves_per_eu": 2, "matrix_instr_nonkdim": 16}
        return 128, 128, 64, {"num_warps": 4, "num_stages": 2, "waves_per_eu": 2, "matrix_instr_nonkdim": 16}
    if m_tot < 2048:
        return 64, 128, 64, {"num_warps": 4, "num_stages": 3}
    return 128, 128, 32, {"num_warps": 4, "num_stages": 3}


def _wino_dual160_launch() -> tuple[int, int, dict[str, int]]:
    if _IS_ROCM:
        return 128, 32, {"num_warps": 4, "num_stages": 2, "waves_per_eu": 2, "matrix_instr_nonkdim": 16}
    return 128, 32, {"num_warps": 4, "num_stages": 3}


def _auto_tsub(b: int, t_out: int, tiles: int, ci: int, co: int, elem_bytes: int) -> int:
    max_bytes = (220 if _IS_ROCM else 160) * 1024 * 1024
    per_t = b * 16 * tiles * (ci + co) * elem_bytes
    if per_t * t_out <= max_bytes:
        return t_out
    raw = max(2, max_bytes // max(1, per_t))
    for divisor in (40, 20, 16, 10, 8, 4, 2):
        if divisor <= raw and t_out % divisor == 0:
            return divisor
    return min(t_out, raw)


def _ensure_cl3d(t: Tensor) -> Tensor:
    return t if t.is_contiguous(memory_format=torch.channels_last_3d) else t.contiguous(memory_format=torch.channels_last_3d)


def _ensure_cl2d(t: Tensor) -> Tensor:
    return t if t.is_contiguous(memory_format=torch.channels_last) else t.contiguous(memory_format=torch.channels_last)


def _build_causal_head(x: Tensor, cache_x: Tensor, n_head_out: int) -> Tensor:
    """Materialize only the tiny `(n_head_out + 2)`-frame causal prefix (`<= 4` frames) in `NDHWC`."""
    head = x[:, :, :n_head_out]
    t_pad = 2
    if cache_x.numel() > 0:
        head = torch.cat([cache_x, head], dim=2)
        t_pad -= cache_x.shape[2]
    if t_pad > 0:
        head = F.pad(head, (0, 0, 0, 0, t_pad, 0))
    return _ensure_cl3d(head)


def _run_winograd_3d_batch(x: Tensor, cache_x: Tensor, u_wino: Tensor, bias: Tensor) -> Tensor:
    b, ci, t_out_full, h, w = x.shape
    cache_t = cache_x.shape[2] if cache_x.numel() > 0 else 0
    co = u_wino.shape[2]
    th, tw = (h + 1) // 2, (w + 1) // 2
    tiles = th * tw
    t_sub = _auto_tsub(b, t_out_full, tiles, ci, co, x.element_size())

    y = torch.empty((b, co, t_out_full, h, w), device=x.device, dtype=x.dtype, memory_format=torch.channels_last_3d)
    v_buf = torch.empty((b, 16, t_sub + 2, tiles, ci), device=x.device, dtype=x.dtype)
    m_buf = torch.empty((b, 16, t_sub, tiles, co), device=x.device, dtype=x.dtype)
    bp_in, bc_in = _pick_bp_bc(ci)
    bp_out, bc_out = _pick_bp_bc(co)
    has_bias = bias.numel() > 0

    for t0 in range(0, t_out_full, t_sub):
        ts = min(t_sub, t_out_full - t0)
        ts_in = ts + 2
        v_cur = v_buf if ts == t_sub else v_buf[:, :, :ts_in].contiguous()
        m_cur = m_buf if ts == t_sub else m_buf[:, :, :ts].contiguous()

        if t0 == 0:
            t_pad = 2 - cache_t
            if t_pad > 0:
                v_cur[:, :, :t_pad].zero_()
            if cache_t > 0:
                _wino_in_2d_kernel[(triton.cdiv(cache_t * tiles, bp_in), triton.cdiv(ci, bc_in), b)](
                    cache_x, v_cur, 0, cache_t, t_pad, ts_in, cache_t, h, w, ci, th, tw, BP=bp_in, BC=bc_in, num_warps=4
                )
            _wino_in_2d_kernel[(triton.cdiv(ts * tiles, bp_in), triton.cdiv(ci, bc_in), b)](
                x, v_cur, 0, t_out_full, 2, ts_in, ts, h, w, ci, th, tw, BP=bp_in, BC=bc_in, num_warps=4
            )
        else:
            _wino_in_2d_kernel[(triton.cdiv(ts_in * tiles, bp_in), triton.cdiv(ci, bc_in), b)](
                x, v_cur, t0 - 2, t_out_full, 0, ts_in, ts_in, h, w, ci, th, tw, BP=bp_in, BC=bc_in, num_warps=4
            )

        m_tot = ts * tiles
        if co == 160:
            bm, bk, kw = _wino_dual160_launch()
            _wino_3tap_gemm_dual160_kernel[(triton.cdiv(m_tot, bm), b * 16)](
                v_cur, u_wino, m_cur, ts, tiles, ci, BM=bm, BK=bk, **kw
            )
        else:
            bm, bn, bk, kw = _wino_gemm_launch(m_tot, co)
            _wino_3tap_gemm_kernel[(triton.cdiv(m_tot, bm) * triton.cdiv(co, bn), b * 16)](
                v_cur, u_wino, m_cur, ts, tiles, ci, co, BM=bm, BN=bn, BK=bk, GROUP_M=8, **kw
            )
        _wino_out_2d_kernel[(triton.cdiv(m_tot, bp_out), triton.cdiv(co, bc_out), b)](
            m_cur, bias, y, t0, t_out_full, ts, h, w, co, th, tw, BP=bp_out, BC=bc_out, HAS_BIAS=has_bias, num_warps=4
        )
    return y


# ---------------------------------------------------------------------------
# PyTorch custom ops (`fullgraph=True, dynamic=False` safe)
# ---------------------------------------------------------------------------
@torch.library.custom_op("mirror_vp::rms_norm_cl", mutates_args=())
def rms_norm_cl_op(x: Tensor, gamma: Tensor, bias: Tensor, scale: float, apply_silu: bool) -> Tensor:
    if x.ndim == 5:
        x = _ensure_cl3d(x)
        y = torch.empty(x.shape, device=x.device, dtype=x.dtype, memory_format=torch.channels_last_3d)
    elif x.ndim == 4:
        x = _ensure_cl2d(x)
        y = torch.empty(x.shape, device=x.device, dtype=x.dtype, memory_format=torch.channels_last)
    else:
        raise ValueError(f"rms_norm_cl expects 4D or 5D tensor, got {x.ndim}D")
    c = x.shape[1]
    n_rows = x.numel() // c
    c_pad = max(16, triton.next_power_of_2(c))
    bp = 16 if c_pad <= 256 else (8 if c_pad <= 512 else 4)
    _rms_norm_cl_kernel[(triton.cdiv(n_rows, bp),)](
        x,
        gamma,
        bias,
        y,
        n_rows,
        scale,
        C=c,
        C_PAD=c_pad,
        BP=bp,
        HAS_BIAS=(bias.numel() > 0),
        APPLY_SILU=apply_silu,
        num_warps=4,
    )
    return y


@rms_norm_cl_op.register_fake
def _(x: Tensor, gamma: Tensor, bias: Tensor, scale: float, apply_silu: bool) -> Tensor:
    fmt = torch.channels_last_3d if x.ndim == 5 else torch.channels_last
    return torch.empty(x.shape, device=x.device, dtype=x.dtype, memory_format=fmt)


@torch.library.custom_op("mirror_vp::winograd_conv3d", mutates_args=())
def winograd_conv3d_op(x: Tensor, cache_x: Tensor, u_wino: Tensor, bias: Tensor) -> Tensor:
    x = _ensure_cl3d(x)
    if cache_x.numel() > 0:
        cache_x = _ensure_cl3d(cache_x)
    b, ci, t_out, h, w = x.shape
    co = u_wino.shape[2]
    tiles = ((h + 1) // 2) * ((w + 1) // 2)
    max_bytes = (220 if _IS_ROCM else 160) * 1024 * 1024
    if b > 1 and b * 16 * min(4, t_out) * tiles * (ci + co) * x.element_size() > max_bytes:
        y = torch.empty((b, co, t_out, h, w), device=x.device, dtype=x.dtype, memory_format=torch.channels_last_3d)
        for row in range(b):
            c_row = cache_x[row : row + 1] if cache_x.numel() > 0 else cache_x
            y[row : row + 1].copy_(_run_winograd_3d_batch(x[row : row + 1], c_row, u_wino, bias))
        return y
    return _run_winograd_3d_batch(x, cache_x, u_wino, bias)


@winograd_conv3d_op.register_fake
def _(x: Tensor, cache_x: Tensor, u_wino: Tensor, bias: Tensor) -> Tensor:
    b, _ci, t_out, h, w = x.shape
    co = u_wino.shape[2]
    return torch.empty((b, co, t_out, h, w), device=x.device, dtype=x.dtype, memory_format=torch.channels_last_3d)


@torch.library.custom_op("mirror_vp::implicit_conv3d_160", mutates_args=())
def implicit_conv3d_160_op(x: Tensor, cache_x: Tensor, w0: Tensor, w1: Tensor, bias: Tensor) -> Tensor:
    x = _ensure_cl3d(x)
    if cache_x.numel() > 0:
        cache_x = _ensure_cl3d(cache_x)
    b, _ci, t_out_full, h, w = x.shape
    y = torch.empty((b, 160, t_out_full, h, w), device=x.device, dtype=x.dtype, memory_format=torch.channels_last_3d)
    has_bias = bias.numel() > 0

    n_head = min(2, t_out_full)
    x_head = _build_causal_head(x, cache_x, n_head)
    kw_head = {"num_warps": 4, "num_stages": 2}
    if _IS_ROCM:
        kw_head["waves_per_eu"] = 2
        kw_head["matrix_instr_nonkdim"] = 16
    _implicit_conv3d_160_kernel[(triton.cdiv(n_head * h * w, 128), b)](
        x_head,
        w0,
        w1,
        bias,
        y,
        n_head + 2,
        n_head,
        t_out_full,
        0,
        h,
        w,
        BM=128,
        BK=32,
        HAS_BIAS=has_bias,
        USE_I64=((n_head + 2) * h * w * 160 >= (1 << 31)),
        **kw_head,
    )

    if t_out_full > 2:
        n_body = t_out_full - 2
        bm = 256 if (n_body * h * w >= 65536 and _IS_ROCM) else 128
        kw_body = {"num_warps": 8 if bm == 256 else 4, "num_stages": 2}
        if _IS_ROCM:
            kw_body["waves_per_eu"] = 2
            kw_body["matrix_instr_nonkdim"] = 32 if bm == 256 else 16
        _implicit_conv3d_160_kernel[(triton.cdiv(n_body * h * w, bm), b)](
            x,
            w0,
            w1,
            bias,
            y,
            t_out_full,
            n_body,
            t_out_full,
            2,
            h,
            w,
            BM=bm,
            BK=32,
            HAS_BIAS=has_bias,
            USE_I64=(t_out_full * h * w * 160 >= (1 << 31)),
            **kw_body,
        )
    return y


@implicit_conv3d_160_op.register_fake
def _(x: Tensor, cache_x: Tensor, w0: Tensor, w1: Tensor, bias: Tensor) -> Tensor:
    b, _ci, t_out, h, w = x.shape
    return torch.empty((b, 160, t_out, h, w), device=x.device, dtype=x.dtype, memory_format=torch.channels_last_3d)


@torch.library.custom_op("mirror_vp::conv1_fp32_12_160", mutates_args=())
def conv1_fp32_12_160_op(x: Tensor, cache_x: Tensor, w_pad: Tensor, bias: Tensor) -> Tensor:
    assert x.dtype == torch.float32, f"conv1_fp32_12_160 requires float32 input, got {x.dtype}"
    x = _ensure_cl3d(x)
    if cache_x.numel() > 0:
        cache_x = _ensure_cl3d(cache_x)
    b, _ci, t_out_full, h, w = x.shape
    y = torch.empty((b, 160, t_out_full, h, w), device=x.device, dtype=torch.float32, memory_format=torch.channels_last_3d)
    has_bias = bias.numel() > 0
    kw = {"num_warps": 4, "num_stages": 2}
    if _IS_ROCM:
        kw["waves_per_eu"] = 2

    n_head = min(2, t_out_full)
    x_head = _build_causal_head(x, cache_x, n_head)
    _conv1_fp32_12_160_kernel[(triton.cdiv(n_head * h * w, 64), b)](
        x_head, w_pad, bias, y, n_head + 2, n_head, t_out_full, 0, h, w, BM=64, HAS_BIAS=has_bias, **kw
    )

    if t_out_full > 2:
        n_body = t_out_full - 2
        bm = 128 if n_body * h * w >= 16384 else 64
        _conv1_fp32_12_160_kernel[(triton.cdiv(n_body * h * w, bm), b)](
            x, w_pad, bias, y, t_out_full, n_body, t_out_full, 2, h, w, BM=bm, HAS_BIAS=has_bias, **kw
        )
    return y


@conv1_fp32_12_160_op.register_fake
def _(x: Tensor, cache_x: Tensor, w_pad: Tensor, bias: Tensor) -> Tensor:
    b, _ci, t_out, h, w = x.shape
    return torch.empty((b, 160, t_out, h, w), device=x.device, dtype=torch.float32, memory_format=torch.channels_last_3d)


@torch.library.custom_op("mirror_vp::winograd_conv2d", mutates_args=())
def winograd_conv2d_op(x: Tensor, u_wino: Tensor, bias: Tensor) -> Tensor:
    x = _ensure_cl2d(x)
    n, ci, h, w = x.shape
    co = u_wino.shape[2]
    th, tw = (h + 1) // 2, (w + 1) // 2
    tiles = th * tw
    x5 = x.unsqueeze(0).permute(0, 2, 1, 3, 4)  # zero-copy NDHWC view with B=1, T=N
    bp_in, bc_in = _pick_bp_bc(ci)
    bp_out, bc_out = _pick_bp_bc(co)
    has_bias = bias.numel() > 0

    max_bytes = 220 * 1024 * 1024
    per_n = 16 * tiles * (ci + co) * x.element_size()
    n_sub = n if per_n * n <= max_bytes else max(1, max_bytes // max(1, per_n))

    y5 = torch.empty((1, co, n, h, w), device=x.device, dtype=x.dtype, memory_format=torch.channels_last_3d)
    v_buf = torch.empty((1, 16, n_sub, tiles, ci), device=x.device, dtype=x.dtype)
    for n0 in range(0, n, n_sub):
        ns = min(n_sub, n - n0)
        v_cur = v_buf if ns == n_sub else v_buf[:, :, :ns].contiguous()
        _wino_in_2d_kernel[(triton.cdiv(ns * tiles, bp_in), triton.cdiv(ci, bc_in), 1)](
            x5, v_cur, n0, n, 0, ns, ns, h, w, ci, th, tw, BP=bp_in, BC=bc_in, num_warps=4
        )
        m_cur = torch.bmm(v_cur[0].reshape(16, ns * tiles, ci), u_wino).reshape(1, 16, ns, tiles, co)
        _wino_out_2d_kernel[(triton.cdiv(ns * tiles, bp_out), triton.cdiv(co, bc_out), 1)](
            m_cur, bias, y5, n0, n, ns, h, w, co, th, tw, BP=bp_out, BC=bc_out, HAS_BIAS=has_bias, num_warps=4
        )
    return y5[0].permute(1, 0, 2, 3)


@winograd_conv2d_op.register_fake
def _(x: Tensor, u_wino: Tensor, bias: Tensor) -> Tensor:
    n, _ci, h, w = x.shape
    co = u_wino.shape[2]
    return torch.empty((n, co, h, w), device=x.device, dtype=x.dtype, memory_format=torch.channels_last)


@torch.library.custom_op("mirror_vp::conv2d_s2", mutates_args=())
def conv2d_s2_op(x: Tensor, w_mat: Tensor, bias: Tensor, pad_rb: bool) -> Tensor:
    x = _ensure_cl2d(x)
    n, ci, h_in, w_in = x.shape
    co = w_mat.shape[1]
    h_out = (h_in + (1 if pad_rb else 0) - 3) // 2 + 1
    w_out = (w_in + (1 if pad_rb else 0) - 3) // 2 + 1
    y = torch.empty((n, co, h_out, w_out), device=x.device, dtype=x.dtype, memory_format=torch.channels_last)
    m_tot = n * h_out * w_out
    bm = 64 if m_tot <= 4096 else 128
    kw = {"num_warps": 4, "num_stages": 2}
    if _IS_ROCM:
        kw["waves_per_eu"] = 2
        kw["matrix_instr_nonkdim"] = 16
    _conv2d_s2_kernel[(triton.cdiv(m_tot, bm) * triton.cdiv(co, 128),)](
        x,
        w_mat,
        bias,
        y,
        n,
        h_in,
        w_in,
        h_out,
        w_out,
        ci,
        co,
        BM=bm,
        BN=128,
        BK=64,
        GROUP_M=8,
        HAS_BIAS=(bias.numel() > 0),
        PAD_RB=pad_rb,
        **kw,
    )
    return y


@conv2d_s2_op.register_fake
def _(x: Tensor, w_mat: Tensor, bias: Tensor, pad_rb: bool) -> Tensor:
    n, _ci, h_in, w_in = x.shape
    co = w_mat.shape[1]
    h_out = (h_in + (1 if pad_rb else 0) - 3) // 2 + 1
    w_out = (w_in + (1 if pad_rb else 0) - 3) // 2 + 1
    return torch.empty((n, co, h_out, w_out), device=x.device, dtype=x.dtype, memory_format=torch.channels_last)


# ---------------------------------------------------------------------------
# Module attachment (`Wan22VAENet` encoder/decoder towers + pointwise IO convs)
# ---------------------------------------------------------------------------
def _bias_arg(mod: nn.Module, ref: Tensor) -> Tensor:
    return mod.bias if mod.bias is not None else ref.new_empty(0)


def _cache_arg(x: Tensor, cache_x: Tensor | None) -> Tensor:
    if cache_x is None:
        return x.new_empty(0)
    assert cache_x.device == x.device, f"cache_x on {cache_x.device}, x on {x.device}"
    return cache_x


def _causal_temporal_pad(mod: nn.Module, x: Tensor, cache_x: Tensor | None) -> Tensor:
    temporal_left_padding = mod._temporal_left_padding
    if cache_x is not None and temporal_left_padding > 0:
        assert cache_x.device == x.device, f"cache_x on {cache_x.device}, x on {x.device}"
        x = torch.cat([cache_x, x], dim=2)
        temporal_left_padding -= cache_x.shape[2]
    if temporal_left_padding > 0:
        x = F.pad(x, (0, 0, 0, 0, temporal_left_padding, 0))
    return x


def _forward_identity(self, x: Tensor) -> Tensor:
    return x


def _make_rms_norm_forward(*, apply_silu: bool):
    def _forward(self, x: Tensor) -> Tensor:
        bias = self._fast_norm_bias if hasattr(self, "_fast_norm_bias") else x.new_empty(0)
        return rms_norm_cl_op(x, self._fast_norm_gamma, bias, float(self.scale), apply_silu)

    return _forward


def _make_wino3d_forward(*, fallback_small_pixels: bool):
    def _forward(self, x: Tensor, cache_x: Tensor | None = None) -> Tensor:
        if fallback_small_pixels and x.shape[2] * x.shape[3] * x.shape[4] <= _NV_WINO_MIN_PIXELS:
            x_pad = _causal_temporal_pad(self, x, cache_x)
            return F.conv3d(x_pad, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
        return winograd_conv3d_op(x, _cache_arg(x, cache_x), self._fast_u_wino, _bias_arg(self, x))

    return _forward


def _forward_implicit_160(self, x: Tensor, cache_x: Tensor | None = None) -> Tensor:
    return implicit_conv3d_160_op(x, _cache_arg(x, cache_x), self._fast_w0, self._fast_w1, _bias_arg(self, x))


def _forward_conv1_fp32(self, x: Tensor, cache_x: Tensor | None = None) -> Tensor:
    return conv1_fp32_12_160_op(x, _cache_arg(x, cache_x), self._fast_w_fp32, _bias_arg(self, x))


def _forward_pointwise_3d(self, x: Tensor, cache_x: Tensor | None = None) -> Tensor:
    return F.linear(x.permute(0, 2, 3, 4, 1), self._fast_w_pw, self.bias).permute(0, 4, 1, 2, 3)


def _make_temporal_3x1x1_forward(stride_t: int):
    def _forward(self, x: Tensor, cache_x: Tensor | None = None) -> Tensor:
        x = _causal_temporal_pad(self, x, cache_x)
        xt = x.permute(0, 2, 3, 4, 1)
        t_in = xt.shape[1]
        y = F.linear(xt[:, 0 : t_in - 2 : stride_t], self._fast_wt0, self.bias)
        y = y + F.linear(xt[:, 1 : t_in - 1 : stride_t], self._fast_wt1)
        y = y + F.linear(xt[:, 2:t_in:stride_t], self._fast_wt2)
        return y.permute(0, 4, 1, 2, 3)

    return _forward


def _forward_wino2d(self, x: Tensor) -> Tensor:
    return winograd_conv2d_op(x, self._fast_u_wino2d, _bias_arg(self, x))


def _make_conv2d_s2_forward(*, pad_rb: bool):
    def _forward(self, x: Tensor) -> Tensor:
        return conv2d_s2_op(x, self._fast_w_s2, _bias_arg(self, x), pad_rb)

    return _forward


def _forward_pointwise_2d(self, x: Tensor) -> Tensor:
    return F.linear(x.permute(0, 2, 3, 1), self._fast_w_pw2d, self.bias).permute(0, 3, 1, 2)


def _is_channel_first_rms_norm(mod: nn.Module) -> bool:
    return (
        hasattr(mod, "gamma")
        and hasattr(mod, "scale")
        and getattr(mod, "channel_first", False)
        and isinstance(mod.gamma, nn.Parameter)
        and mod.gamma.device.type == "cuda"
    )


def _attach_rms_norm(mod: nn.Module, *, apply_silu: bool) -> None:
    mod.register_buffer("_fast_norm_gamma", mod.gamma.detach().reshape(-1).float().contiguous(), persistent=False)
    if isinstance(mod.bias, Tensor):
        mod.register_buffer("_fast_norm_bias", mod.bias.detach().reshape(-1).float().contiguous(), persistent=False)
    mod.forward = _make_rms_norm_forward(apply_silu=apply_silu).__get__(mod, type(mod))


def attach_fast_convs(model: nn.Module) -> None:
    """Attach precomputed non-persistent fast convolution and norm paths to `Wan22VAENet` on GPU.

    Preserves `state_dict()` keys, original parameter dtypes/layouts, and CPU behavior verbatim.
    """
    fused_norms: set[int] = set()
    fused_s2_convs: set[int] = set()
    with torch.no_grad():
        # Pass 1: fuse adjacent (RMS_norm, SiLU) and ROCm (ZeroPad2d((0,1,0,1)), Conv2d s=2) inside nn.Sequential.
        for name, mod in model.named_modules():
            if not (name.startswith("encoder.") or name.startswith("decoder.")):
                continue
            if not isinstance(mod, nn.Sequential):
                continue
            children = list(mod)
            for idx in range(len(children) - 1):
                cur, nxt = children[idx], children[idx + 1]
                if _is_channel_first_rms_norm(cur) and isinstance(nxt, nn.SiLU):
                    _attach_rms_norm(cur, apply_silu=True)
                    nxt.forward = _forward_identity.__get__(nxt, type(nxt))
                    fused_norms.add(id(cur))
                elif (
                    _IS_ROCM
                    and isinstance(cur, nn.ZeroPad2d)
                    and cur.padding == (0, 1, 0, 1)
                    and isinstance(nxt, nn.Conv2d)
                    and nxt.weight.device.type == "cuda"
                    and nxt.weight.dtype == torch.bfloat16
                    and nxt.groups == 1
                    and nxt.kernel_size == (3, 3)
                    and nxt.stride == (2, 2)
                    and nxt.padding == (0, 0)
                ):
                    w = nxt.weight.detach()
                    w_s2 = w.permute(2, 3, 1, 0).reshape(9 * nxt.in_channels, nxt.out_channels).contiguous()
                    nxt.register_buffer("_fast_w_s2", w_s2, persistent=False)
                    nxt.forward = _make_conv2d_s2_forward(pad_rb=True).__get__(nxt, type(nxt))
                    cur.forward = _forward_identity.__get__(cur, type(cur))
                    fused_s2_convs.add(id(nxt))

        # Pass 2: attach standalone RMS_norm and all tower / pointwise convolutions.
        for name, mod in model.named_modules():
            if not (name.startswith("encoder.") or name.startswith("decoder.") or name in ("conv1", "conv2")):
                continue
            if _is_channel_first_rms_norm(mod) and id(mod) not in fused_norms:
                _attach_rms_norm(mod, apply_silu=False)
                continue
            if isinstance(mod, nn.Conv3d) and hasattr(mod, "_temporal_left_padding"):
                w = mod.weight.detach()
                if w.device.type != "cuda":
                    continue
                if (
                    mod.kernel_size == (3, 3, 3)
                    and mod.stride == (1, 1, 1)
                    and mod.padding == (0, 1, 1)
                    and mod._temporal_left_padding == 2
                    and mod.groups == 1
                ):
                    if w.dtype == torch.bfloat16:
                        if _IS_ROCM and mod.in_channels == 160 and mod.out_channels == 160:
                            w_mat = w.permute(2, 3, 4, 1, 0).reshape(27 * 160, 160)
                            mod.register_buffer("_fast_w0", w_mat[:, :128].contiguous(), persistent=False)
                            mod.register_buffer("_fast_w1", w_mat[:, 128:].contiguous(), persistent=False)
                            mod.forward = _forward_implicit_160.__get__(mod, type(mod))
                        else:
                            mod.register_buffer("_fast_u_wino", _winograd_transform_weight_3d(w), persistent=False)
                            mod.forward = _make_wino3d_forward(fallback_small_pixels=not _IS_ROCM).__get__(
                                mod, type(mod)
                            )
                    elif _IS_ROCM and w.dtype == torch.float32 and mod.in_channels == 12 and mod.out_channels == 160:
                        w_pad = torch.zeros(27, 16, 160, device=w.device, dtype=torch.float32)
                        w_pad[:, :12, :] = w.permute(2, 3, 4, 1, 0).reshape(27, 12, 160)
                        mod.register_buffer("_fast_w_fp32", w_pad, persistent=False)
                        mod.forward = _forward_conv1_fp32.__get__(mod, type(mod))
                elif _IS_ROCM and mod.groups == 1:
                    if (
                        w.dtype in (torch.bfloat16, torch.float32)
                        and mod.kernel_size == (1, 1, 1)
                        and mod.stride == (1, 1, 1)
                        and mod.padding == (0, 0, 0)
                    ):
                        w_pw = w.reshape(mod.out_channels, mod.in_channels).contiguous()
                        mod.register_buffer("_fast_w_pw", w_pw, persistent=False)
                        mod.forward = _forward_pointwise_3d.__get__(mod, type(mod))
                    elif (
                        w.dtype == torch.bfloat16
                        and mod.kernel_size == (3, 1, 1)
                        and mod.stride[1:] == (1, 1)
                        and mod.padding == (0, 0, 0)
                    ):
                        w3 = w.reshape(mod.out_channels, mod.in_channels, 3)
                        mod.register_buffer("_fast_wt0", w3[:, :, 0].contiguous(), persistent=False)
                        mod.register_buffer("_fast_wt1", w3[:, :, 1].contiguous(), persistent=False)
                        mod.register_buffer("_fast_wt2", w3[:, :, 2].contiguous(), persistent=False)
                        mod.forward = _make_temporal_3x1x1_forward(mod.stride[0]).__get__(mod, type(mod))
            elif (
                _IS_ROCM
                and isinstance(mod, nn.Conv2d)
                and id(mod) not in fused_s2_convs
                and mod.weight.dtype == torch.bfloat16
                and mod.groups == 1
            ):
                w = mod.weight.detach()
                if w.device.type != "cuda":
                    continue
                if mod.kernel_size == (3, 3) and mod.stride == (1, 1) and mod.padding == (1, 1):
                    mod.register_buffer("_fast_u_wino2d", _winograd_transform_weight_2d(w), persistent=False)
                    mod.forward = _forward_wino2d.__get__(mod, type(mod))
                elif mod.kernel_size == (3, 3) and mod.stride == (2, 2) and mod.padding == (0, 0):
                    w_s2 = w.permute(2, 3, 1, 0).reshape(9 * mod.in_channels, mod.out_channels).contiguous()
                    mod.register_buffer("_fast_w_s2", w_s2, persistent=False)
                    mod.forward = _make_conv2d_s2_forward(pad_rb=False).__get__(mod, type(mod))
                elif mod.kernel_size == (1, 1) and mod.stride == (1, 1) and mod.padding == (0, 0):
                    w_pw2 = w.reshape(mod.out_channels, mod.in_channels).contiguous()
                    mod.register_buffer("_fast_w_pw2d", w_pw2, persistent=False)
                    mod.forward = _forward_pointwise_2d.__get__(mod, type(mod))
