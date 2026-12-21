# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

from collections.abc import Callable, Collection, Sequence

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor

from ...adapters.wan.tokenizer import WanDecodeStream
from .loss import VideoVisualization
from .trainer import GeneratedVideo
from .windows import PredictionWindow

# Conventions across all panel builders:
#   - Pixels: uint8 `[T, H, W, 3]`; latents: floating `[n, h, w, C]`.
#   - LF 0 is pixel frame 0 alone; LF `k >= 1` is pixel frames `[stride * (k - 1) + 1, stride * k]`.
Decode = Callable[[Tensor], Tensor]  # latents [n + 1, h, w, C] from LF 0 -> uint8 [1 + stride * n, H, W, 3]
DecodeWindow = Callable[[Tensor, Tensor], Tensor]  # ([n, h, w, C], uint8 [boundary_frames, H, W, 3]) -> uint8 [stride * n, H, W, 3]
DecodeStreamFactory = Callable[[], WanDecodeStream]


# ===============================================================================================
# Frame primitives.
# ===============================================================================================
def _check_frames(name: str, video: Tensor) -> None:
    assert video.dtype == torch.uint8 and video.ndim == 4 and video.shape[-1] == 3, (
        f"{name} must be uint8 [T, H, W, 3], got {video.dtype} {[*video.shape]}"
    )


def vcat(videos: list[Tensor]) -> Tensor:
    """Stack panels vertically: uint8 `[T_i, H_i, W, 3]` each, one width -> `[min T_i, sum H_i, W, 3]`.
    T is cropped to the shortest; equalize first with `stack_rows` when the rows must keep every
    frame."""
    assert videos, "vcat needs at least one video"
    frames = min(video.shape[0] for video in videos)
    widths = {video.shape[2] for video in videos}
    assert len(widths) == 1, f"vcat needs one width, got {widths}"
    return torch.cat([video[:frames] for video in videos], dim=1)  # dim 1 is height


def hcat(videos: list[Tensor]) -> Tensor:
    """Concatenate time-aligned videos side by side: uint8 `[T, H, W_i, 3]` -> `[T, H, sum W_i, 3]`."""
    assert videos, "hcat needs at least one video"
    return torch.cat(videos, dim=2)  # dim 2 is width


def to_viz_res(video: Tensor, target_h: int) -> Tensor:
    """Downscale uint8 `[T, H, W, 3]` to height `target_h` keeping the aspect, both sides even (h264
    needs them) -> uint8 `[T, target_h', target_w', 3]`. `target_h <= 0` or `>= H` returns the input."""
    _check_frames("video", video)
    T, H, W, C = video.shape  # noqa: F841 — self-documenting shape unpack
    if target_h <= 0 or target_h >= H:
        return video
    target_h -= target_h % 2
    target_w = max(2, round(W * target_h / H))
    target_w -= target_w % 2
    resized = F.interpolate(
        video.permute(0, 3, 1, 2).float() / 255.0,
        size=(target_h, target_w),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )  # [T, 3, target_h, target_w] fp32 in [0, 1]
    return (resized.clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous()


def draw_border(video: Tensor, *, green: bool, border_width: int = 6) -> Tensor:
    """Paint a solid border on every frame of uint8 `[T, H, W, 3]` (same shape out): GREEN marks the
    playing pane, red otherwise."""
    _check_frames("video", video)
    assert border_width >= 0, f"border_width must be non-negative, got {border_width}"
    bordered = video.clone()
    if border_width == 0:
        return bordered
    color = video.new_zeros(3)
    color[1 if green else 0] = 255  # channel 1 = green, channel 0 = red
    bordered[:, :border_width, :, :] = color
    bordered[:, -border_width:, :, :] = color
    bordered[:, :, :border_width, :] = color
    bordered[:, :, -border_width:, :] = color
    return bordered


def pad_time_grey(video: Tensor, n_frames: int, *, grey: float = 0.25, marker_px: int = 2) -> Tensor:
    """Pad uint8 `[T, H, W, 3]` (`T <= n_frames`) to `[n_frames, H, W, 3]` with grey tail frames."""
    _check_frames("video", video)
    assert 0.0 <= grey <= 1.0, f"grey must lie in [0, 1], got {grey}"
    assert marker_px >= 0, f"marker_px must be non-negative, got {marker_px}"
    T, H, W, C = video.shape
    assert T <= n_frames, f"strip has {T} frames, cannot grey-pad DOWN to {n_frames}"
    if T == n_frames:
        return video
    tail = video.new_full((n_frames - T, H, W, C), round(grey * 255))
    if marker_px > 0:
        tail[:, :marker_px, :, 0] = 255  # red top edge: reads as "past this video's end", not content
        tail[:, :marker_px, :, 1:] = 0
    return torch.cat([video, tail], dim=0)


def pad_width_letterbox(video: Tensor, width: int) -> Tensor:
    """Center uint8 `[T, H, W, 3]` on a black field `[T, H, width, 3]`, so that strips of mixed
    resolution can `vcat` (which asserts one width). A strip already at `width` passes through;
    a wider one crashes."""
    _check_frames("video", video)
    T, H, W, C = video.shape
    assert W <= width, f"strip is {W} wide, cannot letterbox DOWN to {width}"
    if W == width:
        return video
    left = (width - W) // 2
    boxed = video.new_zeros((T, H, width, C))
    boxed[:, :, left : left + W] = video
    return boxed


def stack_rows(videos: list[Tensor]) -> Tensor:
    """Stack panels of possibly different lengths and widths, top to bottom, keeping every frame:
    uint8 `[T_i, H_i, W_i, 3]` -> `[max T_i, sum H_i, max W_i, 3]`. A shorter row is grey-padded (the
    red-edged grey tail is the "this row ended here" mark), a narrower one letterboxed."""
    assert videos, "stack_rows needs at least one video"
    n_frames = max(video.shape[0] for video in videos)
    width = max(video.shape[2] for video in videos)
    return vcat([pad_width_letterbox(pad_time_grey(video, n_frames), width) for video in videos])


# ===============================================================================================
# Latent frames and pixel frames.
# ===============================================================================================
def window_pixel_span(window: PredictionWindow, *, temporal_stride: int) -> tuple[int, int]:
    """The pixel frames `[first, end)` that a window's latent frames decode to: `1 + stride * (num_lf
    - 1)` frames for a window from LF 0, `stride * num_lf` for any other."""
    first_px = 0 if window.start_lf == 0 else temporal_stride * (window.start_lf - 1) + 1
    return first_px, temporal_stride * (window.end_lf - 1) + 1


def window_boundary(frames: Tensor, window: PredictionWindow, *, temporal_stride: int, boundary_frames: int) -> Tensor:
    """The `boundary_frames` clean pixel frames immediately before a window's first pixel frame:
    uint8 `[T, H, W, 3]` -> `[boundary_frames, H, W, 3]`. Requires room for them before the window."""
    _check_frames("frames", frames)
    first_px, _ = window_pixel_span(window, temporal_stride=temporal_stride)
    assert first_px >= boundary_frames, (
        f"window from LF {window.start_lf} starts at pixel {first_px}: no room for the {boundary_frames}-frame boundary"
    )
    assert first_px <= frames.shape[0], (
        f"boundary before LF {window.start_lf} needs pixel {first_px}, the clip has {frames.shape[0]}: a window "
        f"past the video's real content should have been impossible"
    )
    return frames[first_px - boundary_frames : first_px]


def _decode_after_clean_prefix(decode: Decode, clean_latents: Tensor, window_latents: Tensor, first_px: int) -> Tensor:
    """Decode `clean_latents` followed by `window_latents` from LF 0 and keep the window's pixels,
    from `first_px` on (cloned, so that the full decode is not retained)."""
    decoded = decode(torch.cat([clean_latents, window_latents], dim=0))
    _check_frames("decoded video", decoded)
    return decoded[first_px:].clone()


# ===============================================================================================
# The x_pred panel.
# ===============================================================================================
def stitch_windows(
    rows: Tensor,
    windows: Sequence[PredictionWindow],
    *,
    clean_latents: Tensor,
    frames: Tensor,
    decode: Decode,
    decode_window: DecodeWindow,
    temporal_stride: int,
    boundary_frames: int,
    viz_h: int,
) -> Tensor:
    """Decode each window in `windows` against clean history and concatenate in `start_lf` order.

    Windows with at least `boundary_frames` preceding clean pixels use `decode_window`; earlier windows
    decode from LF 0 after `clean_latents[:start_lf]`.

    Args:
        rows: `[sum num_lf, h, w, C]` window latents packed in `windows` order
        clean_latents: `[n, h, w, C]` clean video latents from LF 0
        frames: uint8 `[T, H, W, 3]` clean pixels from frame 0
        decode: `[n + 1, h, w, C]` -> uint8 `[1 + temporal_stride * n, H, W, 3]`
        decode_window: `([n, h, w, C], uint8 [boundary_frames, H, W, 3])` -> uint8 `[temporal_stride * n, H, W, 3]`
    Returns:
        uint8 `[sum n_px, viz_h', viz_w', 3]`.
    """
    assert windows, "no window to stitch"
    assert rows.shape[0] == sum(window.num_lf for window in windows), (
        f"{rows.shape[0]} latent rows for windows covering {sum(window.num_lf for window in windows)} LFs"
    )
    offsets, offset = [], 0  # row where each window's latent frames start, in the given order
    for window in windows:
        offsets.append(offset)
        offset += window.num_lf
    segments = []  # per window: uint8 [n_px, H, W, 3] decoded pixels, in TIME order
    for window, window_offset in sorted(zip(windows, offsets, strict=True), key=lambda pair: pair[0].start_lf):
        window_latents = rows[window_offset : window_offset + window.num_lf]  # [num_lf, h, w, C]
        first_px, end_px = window_pixel_span(window, temporal_stride=temporal_stride)
        if first_px >= boundary_frames:  # enough clean pixels before the window for the boundary
            boundary = window_boundary(frames, window, temporal_stride=temporal_stride, boundary_frames=boundary_frames)
            decoded = decode_window(window_latents, boundary)
            _check_frames("decoded window", decoded)
        else:  # too early for a boundary: decode from the start of the clip
            assert window.start_lf <= clean_latents.shape[0], (
                f"window from LF {window.start_lf} needs that many clean latents, {clean_latents.shape[0]} given"
            )
            decoded = _decode_after_clean_prefix(decode, clean_latents[: window.start_lf], window_latents, first_px)
        assert decoded.shape[0] == end_px - first_px, (
            f"LF {window.start_lf}+{window.num_lf}: decoded {decoded.shape[0]} pixel frames, expected {end_px - first_px}"
        )
        segments.append(decoded)
    return to_viz_res(torch.cat(segments, dim=0), viz_h)


def x_pred_panel(
    visualization: VideoVisualization,
    frames: Tensor,
    *,
    decode: Decode,
    decode_window: DecodeWindow,
    temporal_stride: int,
    boundary_frames: int,
    viz_h: int,
) -> Tensor:
    """Side-by-side `targets | x_pred | x_t` uint8 `[T_out, viz_h', 3 * viz_w', 3]`."""
    columns = [
        stitch_windows(
            rows,
            visualization.windows,
            clean_latents=visualization.latents,
            frames=frames,
            decode=decode,
            decode_window=decode_window,
            temporal_stride=temporal_stride,
            boundary_frames=boundary_frames,
            viz_h=viz_h,
        )
        for rows in (visualization.x_target, visualization.x_pred, visualization.x_t)
    ]
    return hcat(columns)


# ===============================================================================================
# The plan panel.
# ===============================================================================================
def one_dense_cover(
    windows: Sequence[PredictionWindow], generated: Sequence[Tensor], *, start_lf: int, end_lf: int
) -> tuple[tuple[PredictionWindow, ...], tuple[Tensor, ...]]:
    """Extract one contiguous ascending tiling of LF `[start_lf, end_lf)` and its `[num_lf, h, w, C]` tensors."""
    assert len(windows) == len(generated), f"{len(windows)} windows, {len(generated)} latent tensors"
    assert start_lf < end_lf, f"empty span [{start_lf}, {end_lf})"
    unused = set(range(len(windows)))
    picked: list[int] = []
    next_lf = start_lf
    while next_lf < end_lf:
        matches = [i for i in sorted(unused) if windows[i].start_lf == next_lf]
        assert matches, (
            f"no unused window starts at LF {next_lf}: the draw holds no dense cover of [{start_lf}, {end_lf})"
        )
        picked.append(matches[0])
        unused.remove(matches[0])
        next_lf += windows[matches[0]].num_lf
    assert next_lf == end_lf, f"the cover overruns: it ends at LF {next_lf}, the span at {end_lf}"
    return tuple(windows[i] for i in picked), tuple(generated[i] for i in picked)


def decode_plan_windows_with_gt_context(
    decode: Decode,
    windows: Sequence[PredictionWindow],
    generated: Sequence[Tensor],
    gt_latents: Tensor,
    *,
    temporal_stride: int,
    decode_stream: DecodeStreamFactory | None = None,
) -> Tensor:
    """Decode a contiguous ascending window cover, each window conditioned only on its clean GT prefix
    `gt_latents[:window.start_lf]` (never inheriting a preceding generated window's decoder cache).
    When `decode_stream` is supplied, one causal GT stream advances in O(W) and forks per window.

    Args:
        decode: `[n + 1, h, w, C]` -> uint8 `[1 + temporal_stride * n, H, W, 3]`
        windows: contiguous LF-ascending cover (`one_dense_cover`)
        generated: per window `[num_lf, h, w, C]`
        gt_latents: `[N, h, w, C]` clean latents from LF 0
        decode_stream: optional causal `WanDecodeStream` factory
    Returns:
        uint8 `[end_px, H, W, 3]` aligned to GT pixel time (`end_px` = end of last window).
    """
    assert windows, "plan visualization needs at least one window"
    assert len(windows) == len(generated), f"{len(windows)} windows, {len(generated)} latent tensors"
    assert gt_latents.ndim == 4, f"expected GT latents [N, h, w, C], got {[*gt_latents.shape]}"
    next_lf = windows[0].start_lf
    for window, window_latents in zip(windows, generated, strict=True):
        assert window.start_lf == next_lf, (
            f"plan visualization needs a contiguous LF-ascending cover: expected LF {next_lf}, got {window.start_lf}"
        )
        assert window_latents.shape[0] == window.num_lf, (
            f"window LF {window.start_lf}+{window.num_lf} has {window_latents.shape[0]} generated latent frames"
        )
        assert window.start_lf <= gt_latents.shape[0], (
            f"window starts at LF {window.start_lf}, past the {gt_latents.shape[0]} GT latents"
        )
        next_lf = window.end_lf

    if decode_stream is not None:
        stream = decode_stream()
        cursor = 0
        anchor: Tensor | None = None
        if windows[0].start_lf > 0:
            first_px, _ = window_pixel_span(windows[0], temporal_stride=temporal_stride)
            gt_decoded = stream.update(gt_latents[: windows[0].start_lf])
            _check_frames("decoded video", gt_decoded)
            assert gt_decoded.shape[0] == first_px, (
                f"GT prefix LF 0..{windows[0].start_lf}: decoded {gt_decoded.shape[0]} frames, expected {first_px}"
            )
            anchor = gt_decoded.clone()
            cursor = windows[0].start_lf
        segments = []
        for window, window_latents in zip(windows, generated, strict=True):
            first_px, end_px = window_pixel_span(window, temporal_stride=temporal_stride)
            if window.start_lf > cursor:
                gt_decoded = stream.update(gt_latents[cursor : window.start_lf])
                _check_frames("decoded video", gt_decoded)
                cursor = window.start_lf
            decoded = stream.fork().update(window_latents)
            _check_frames("decoded video", decoded)
            assert decoded.shape[0] == end_px - first_px, (
                f"LF {window.start_lf}+{window.num_lf}: decoder returned {decoded.shape[0]} pixel frames, "
                f"expected {end_px - first_px}"
            )
            segments.append(decoded.clone())
        return torch.cat(segments, dim=0) if anchor is None else torch.cat([anchor, *segments], dim=0)

    anchor = None
    segments = []
    for window, window_latents in zip(windows, generated, strict=True):
        decoded = decode(torch.cat([gt_latents[: window.start_lf], window_latents], dim=0))
        _check_frames("decoded video", decoded)
        first_px, end_px = window_pixel_span(window, temporal_stride=temporal_stride)
        assert decoded.shape[0] == end_px, (
            f"LF {window.start_lf}+{window.num_lf}: decoder returned {decoded.shape[0]} pixel frames, expected {end_px}"
        )
        if anchor is None:
            anchor = decoded[:first_px].clone()  # the decoded GT prefix before the cover
        # Clone the kept interval so the small slice does not retain every full GT-prefix decode
        # until the final concatenation (late windows can each be almost a full clip).
        segments.append(decoded[first_px:end_px].clone())
    return torch.cat([anchor, *segments], dim=0)


def plan_vs_actual_windows(
    windows: Sequence[PredictionWindow], gt: Tensor, plan: Tensor, *, temporal_stride: int, viz_h: int
) -> Tensor:
    """Phased `ACTUAL (left) | PLAN (right)` panel per window (phase A: plan plays with green border while
    actual holds pre-window frame; phase B: actual plays with green border while plan holds final frame).
    `gt`: uint8 `[T, H, W, 3]`, `plan`: time-aligned uint8 `[T', H, W, 3]` -> uint8 `[2 * sum n_px, viz_h', 2 * viz_w', 3]`."""
    _check_frames("gt", gt)
    _check_frames("plan", plan)
    assert gt.device == plan.device, f"gt is on {gt.device}, plan on {plan.device}"
    assert gt.shape[1:] == plan.shape[1:], f"gt frames {[*gt.shape[1:]]} differ from plan frames {[*plan.shape[1:]]}"
    left_segments, right_segments = [], []  # ACTUAL / PLAN pane chunks
    for window in windows:
        first_px, end_px = window_pixel_span(window, temporal_stride=temporal_stride)
        n_px = end_px - first_px
        assert end_px <= gt.shape[0] and end_px <= plan.shape[0], (
            f"window LF {window.start_lf}+{window.num_lf} needs pixels up to {end_px}, gt has {gt.shape[0]} / plan "
            f"has {plan.shape[0]}: a silent slice-truncation here would desync the two panes (broken viz must crash)"
        )
        # Each segment below is uint8 [n_px, viz_h', viz_w', 3] after to_viz_res.
        before = gt[first_px - 1 : first_px] if first_px > 0 else torch.zeros_like(gt[:1])  # [1, H, W, 3]
        anchor = to_viz_res(before, viz_h).expand(n_px, -1, -1, -1)
        actual = to_viz_res(gt[first_px:end_px], viz_h)
        planned = to_viz_res(plan[first_px:end_px], viz_h)
        last_plan = to_viz_res(plan[end_px - 1 : end_px], viz_h).expand(n_px, -1, -1, -1)
        left_segments += [anchor, draw_border(actual, green=True)]  # phase A frozen | phase B playing
        right_segments += [draw_border(planned, green=True), last_plan]  # phase A playing | phase B frozen
    return hcat([torch.cat(left_segments, dim=0), torch.cat(right_segments, dim=0)])


def generated_plan_panel(
    video: GeneratedVideo,
    frames: Tensor,
    *,
    decode: Decode,
    temporal_stride: int,
    start_lf: int,
    end_lf: int,
    viz_h: int,
    decode_stream: DecodeStreamFactory | None = None,
) -> Tensor:
    """ACTUAL | PLAN panel over one dense cover of LF `[start_lf, end_lf)` -> uint8 `[2 * n_px, viz_h', 2 * viz_w', 3]`."""
    cover, generated = one_dense_cover(video.windows, video.generated, start_lf=start_lf, end_lf=end_lf)
    plan = decode_plan_windows_with_gt_context(
        decode, cover, generated, video.latents, temporal_stride=temporal_stride, decode_stream=decode_stream
    )
    return plan_vs_actual_windows(cover, frames, plan, temporal_stride=temporal_stride, viz_h=viz_h)


# ===============================================================================================
# Across ranks.
# ===============================================================================================
def viz_source_rank(step: int, every: int, extra_steps: Collection[int], world_size: int) -> int:
    # Index by emission ordinal rather than `step // every` so front-loaded extra steps do not all map to rank 0.
    if every <= 0:
        n_before = sum(1 for extra in sorted(set(extra_steps)) if 0 < extra < step)
    else:
        n_before = (step - 1) // every + sum(
            1 for extra in sorted(set(extra_steps)) if 0 < extra < step and extra % every
        )
    return n_before % world_size


def _send_to_main(video: Tensor | None, *, src_rank: int, rank: int, device: torch.device | None) -> Tensor | None:
    """Move ONE rank's uint8 video to rank 0, point to point. -> the video on rank 0, else None.
    The shape travels first, because window draws differ per rank and the receiver cannot
    preallocate blind. Ranks that are neither source nor sink do nothing."""
    if src_rank == 0:  # the source IS the sink: nothing to send (also the world_size == 1 case)
        return video
    if rank == src_rank:
        dist.send(torch.tensor(video.shape, dtype=torch.int64, device=video.device), dst=0)
        dist.send(video.contiguous(), dst=0)
        return None
    if rank == 0:
        shape = torch.empty(4, dtype=torch.int64, device=device)
        dist.recv(shape, src=src_rank)
        received = torch.empty(tuple(shape.tolist()), dtype=torch.uint8, device=device)
        dist.recv(received, src=src_rank)
        return received
    return None


def gather_two_rows(video: Tensor | None, *, src_rank: int, rank: int) -> Tensor | None:
    """Collective across default process group: stack rank 0 (top) and `src_rank` (bottom) panels on rank 0.
    `video` is uint8 `[T, H, W, 3]` on rank 0 and `src_rank` (`None` elsewhere) -> uint8 `[max T, H_0 + H_src, max W, 3]` on rank 0, `None` elsewhere."""
    if rank in (0, src_rank):
        assert video is not None, f"rank {rank} is a source of the panel and must pass its video"
        _check_frames("video", video)
    device = video.device if rank == 0 else None  # where rank 0 receives
    top = _send_to_main(video, src_rank=0, rank=rank, device=device)
    bottom = _send_to_main(video, src_rank=src_rank, rank=rank, device=device)
    if rank != 0:
        return None
    return stack_rows([top, bottom])
