from collections.abc import Sequence
from typing_extensions import Self

import torch
from torch import Tensor

from .vae import (
    DECODE_PREFIX_LF,
    ENCODE_CHUNK_FRAMES,
    SPATIAL_COMPRESSION,
    TEMPORAL_COMPRESSION,
    Z_DIM,
    Wan22DecodeStream,
    Wan22EncodeStream,
    Wan22VAE,
)

BOUNDARY_PIXEL_FRAMES = 1 + TEMPORAL_COMPRESSION * (DECODE_PREFIX_LF - 1)  # 13


class WanVideoTokenizer:
    temporal_stride = TEMPORAL_COMPRESSION
    spatial_stride = SPATIAL_COMPRESSION
    latent_channels = Z_DIM

    def __init__(self, vae: Wan22VAE, *, compile_decoder: bool = False):
        """`compile_decoder`: whether `compile_modules` also compiles the decoder. A decode STREAM
        runs one latent frame per decoder pass, a static shape, so an inference entrypoint sets it;
        a trainer decodes windows of many lengths for its panels and leaves it off."""
        if not isinstance(vae, Wan22VAE):
            raise TypeError(f"vae must be a Wan22VAE, got {type(vae).__name__}")
        self.vae = vae
        self.compile_decoder = compile_decoder

    @property
    def device(self) -> torch.device:
        return self.vae.device

    @torch.no_grad()
    def encode(
        self,
        videos: Sequence[Tensor],
        *,
        sample_posterior: bool,
        generator: torch.Generator | None = None,
    ) -> list[Tensor]:
        """
        Args:
            videos: each uint8 `[1 + 4n, H, W, 3]`, H and W multiples of 16, on the CPU or on the
                codec's device.
            sample_posterior: draw `mu + std * eps` (fp64, from `generator`) instead of the mean.
            generator: on the codec's device; required iff `sample_posterior`.
        Returns:
            One fp32 `[n + 1, H / 16, W / 16, 48]` tensor per video, on the codec's device.
        """
        if isinstance(videos, Tensor) or len(videos) < 1:
            raise ValueError(f"videos must be a non-empty sequence of tensors, got {type(videos).__name__}")
        if sample_posterior and generator is None:
            raise ValueError("a posterior draw needs an explicit generator")
        if generator is not None and generator.device != self.device:
            raise ValueError(f"generator is on {generator.device}, the codec on {self.device}")
        latents = []
        for index, video in enumerate(videos):
            n_lf = _check_video(f"videos[{index}]", video, device=self.device)
            pixels = _to_codec_pixels(video, device=self.device)  # [1, 3, 1 + 4n, H, W] fp32
            encoded = self.vae.encode(pixels, sample_posterior=sample_posterior, generator=generator)
            assert encoded.shape[2] == n_lf, f"videos[{index}]: {n_lf} latent frames expected, got {[*encoded.shape]}"
            latents.append(encoded[0].permute(1, 2, 3, 0).float().contiguous())  # [n + 1, h, w, 48]
        return latents

    @torch.no_grad()
    def decode(self, latents: Tensor) -> Tensor:
        """`[n + 1, h, w, 48]` latents that start at LF 0 -> uint8 `[1 + 4n, 16h, 16w, 3]`."""
        _check_latents("latents", latents, device=self.device)
        pixels = self.vae.decode(_to_codec_latents(latents, device=self.device))  # [1, 3, 1 + 4n, H, W] fp32
        return _to_uint8(pixels, name="decoded video")[0]

    @torch.no_grad()
    def decode_window(self, window_latents: Tensor, boundary: Tensor) -> Tensor:
        """Decode latents that do not start their clip.

        Args:
            window_latents: `[n, h, w, 48]`, the window's latent frames (LF `s .. s + n - 1`, `s >= 4`).
            boundary: uint8 `[13, 16h, 16w, 3]`, the clean pixel frames immediately before the
                window's first pixel frame.
        Returns:
            uint8 `[4n, 16h, 16w, 3]`. A window that starts before LF 4 has no 13-frame boundary
            and is decoded with `decode` from LF 0 instead.
        """
        _check_latents("window_latents", window_latents, device=self.device)
        assert boundary.dtype == torch.uint8 and boundary.ndim == 4 and boundary.shape[0] == BOUNDARY_PIXEL_FRAMES, (
            f"boundary must be uint8 [{BOUNDARY_PIXEL_FRAMES}, H, W, 3], got {boundary.dtype} {[*boundary.shape]}"
        )
        expected_hw = (window_latents.shape[1] * SPATIAL_COMPRESSION, window_latents.shape[2] * SPATIAL_COMPRESSION)
        assert tuple(boundary.shape[1:3]) == expected_hw and boundary.shape[3] == 3, (
            f"boundary {[*boundary.shape]} does not fit window latents {[*window_latents.shape]}"
        )
        _check_device("boundary", boundary, device=self.device)
        pixels = self.vae.decode_window(
            _to_codec_latents(window_latents, device=self.device), _to_codec_pixels(boundary, device=self.device)
        )
        return _to_uint8(pixels, name="decoded window")[0]

    def compile_modules(self, **compile_kwargs) -> Self:
        # Only compile the decoder when requested (streaming inference decodes 1 LF/step statically,
        # whereas training panels decode variable-length windows that would trigger repeated compiles).
        self.vae.compile(compile_decoder=self.compile_decoder, **compile_kwargs)
        return self

    def encode_stream(self) -> "WanEncodeStream":
        return WanEncodeStream(self, Wan22EncodeStream(self.vae))

    def decode_stream(self) -> "WanDecodeStream":
        return WanDecodeStream(self, Wan22DecodeStream(self.vae))


class WanEncodeStream:
    """Causal posterior-mean encode stream: uint8 `[T, H, W, 3]` -> fp32 `[n (+ 1), H / 16, W / 16, 48]`.
    Fresh prefill runs the key frame + 80-frame chunks + 4-frame remainder; subsequent updates advance in
    4-frame steps (agreeing with whole-clip `encode` to bf16 kernel precision, not bitwise)."""

    def __init__(self, tokenizer: WanVideoTokenizer, stream: Wan22EncodeStream):
        self.tokenizer, self.stream = tokenizer, stream

    @torch.no_grad()
    def update(self, frames: Tensor) -> Tensor:
        """uint8 `[T, H, W, 3]`: `T = 1 + 4n` on a fresh stream, else `4n` -> fp32 `[n (+ 1), h, w, 48]`."""
        device, stream = self.tokenizer.device, self.stream
        if not isinstance(frames, Tensor) or frames.dtype != torch.uint8 or frames.ndim != 4 or frames.shape[-1] != 3:
            raise ValueError("frames must be uint8 [T, H, W, 3]")
        lead = 1 if stream.is_fresh else 0
        n_frames = int(frames.shape[0])
        if n_frames < 1 or (n_frames - lead) % TEMPORAL_COMPRESSION:
            raise ValueError(
                f"{n_frames} frames: a {'fresh' if lead else 'primed'} stream takes "
                f"{'1 + ' if lead else ''}{TEMPORAL_COMPRESSION}n frames"
            )
        _check_device("frames", frames, device=device)
        pixels = _to_codec_pixels(frames, device=device)  # [1, 3, T, H, W] fp32
        if lead:
            latents = stream.prefill(pixels, chunk_frames=ENCODE_CHUNK_FRAMES)  # [1, 48, 1 + n, h, w]
        else:
            latents = torch.cat(
                [
                    stream.update(pixels[:, :, begin : begin + TEMPORAL_COMPRESSION])
                    for begin in range(0, n_frames, TEMPORAL_COMPRESSION)
                ],
                dim=2,
            )  # [1, 48, n, h, w]
        return latents[0].permute(1, 2, 3, 0).float().contiguous()

    def fork(self) -> "WanEncodeStream":
        return WanEncodeStream(self.tokenizer, self.stream.fork())


class WanDecodeStream:
    """A causal decode stream over the codec's decoder cache: channel-last
    latents in, uint8 channel-last frames out, each latent frame decoded once as the continuation
    of everything before it. Non-finite output raises."""

    def __init__(self, tokenizer: WanVideoTokenizer, stream: Wan22DecodeStream):
        self.tokenizer, self.stream = tokenizer, stream

    @torch.no_grad()
    def update(self, latents: Tensor) -> Tensor:
        """`[n, h, w, 48]` -> uint8 `[T, 16h, 16w, 3]`: `T = 1 + 4(n - 1)` on a fresh stream, else `4n`."""
        device = self.tokenizer.device
        _check_latents("latents", latents, device=device)
        pixels = self.stream.update(_to_codec_latents(latents, device=device))  # [1, 3, T, H, W] fp32
        return _to_uint8(pixels, name="decode stream")[0]

    def fork(self) -> "WanDecodeStream":
        return WanDecodeStream(self.tokenizer, self.stream.fork())


def _check_device(name: str, tensor: Tensor, *, device: torch.device) -> None:
    if tensor.device.type != "cpu" and tensor.device != device:
        raise ValueError(f"{name} is on {tensor.device}; expected the CPU or the codec's {device}")


def _check_video(name: str, video: Tensor, *, device: torch.device) -> int:
    """-> the number of latent frames, `n + 1`."""
    if not isinstance(video, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(video).__name__}")
    if video.dtype != torch.uint8 or video.ndim != 4 or video.shape[-1] != 3:
        raise ValueError(f"{name} must be uint8 [1 + 4n, H, W, 3], got {video.dtype} {[*video.shape]}")
    n_frames, height, width, _ = video.shape
    if (n_frames - 1) % TEMPORAL_COMPRESSION:
        raise ValueError(f"{name}: T={n_frames} frames must be 1 + {TEMPORAL_COMPRESSION}n")
    if height % SPATIAL_COMPRESSION or width % SPATIAL_COMPRESSION:
        raise ValueError(f"{name}: H={height}, W={width} must be multiples of {SPATIAL_COMPRESSION}")
    _check_device(name, video, device=device)
    return 1 + (n_frames - 1) // TEMPORAL_COMPRESSION


def _check_latents(name: str, latents: Tensor, *, device: torch.device) -> None:
    if not isinstance(latents, Tensor) or not latents.is_floating_point():
        raise TypeError(f"{name} must be a floating tensor")
    if latents.ndim != 4 or latents.shape[-1] != Z_DIM or latents.shape[0] < 1:
        raise ValueError(f"{name} must be [n, h, w, {Z_DIM}] with n >= 1, got {[*latents.shape]}")
    _check_device(name, latents, device=device)


def _to_codec_pixels(video: Tensor, *, device: torch.device) -> Tensor:
    """uint8 `[T, H, W, 3]` -> fp32 `[1, 3, T, H, W]` in [-1, 1] on the codec's device. The codec
    casts it to the dtype of its input convolution (fp32)."""
    video = video.to(device, non_blocking=True)
    return (video.float() / 255.0 * 2.0 - 1.0).permute(3, 0, 1, 2)[None]


def _to_codec_latents(latents: Tensor, *, device: torch.device) -> Tensor:
    """`[n, h, w, 48]` -> fp32 `[1, 48, n, h, w]` on the codec's device. The codec casts it to
    the dtype of its input projection (fp32)."""
    return latents.to(device, non_blocking=True).float().permute(3, 0, 1, 2)[None]


def _to_uint8(pixels: Tensor, *, name: str) -> Tensor:
    """fp32 `[B, 3, T, H, W]` in about [-1, 1] -> uint8 `[B, T, H, W, 3]`."""
    if not torch.isfinite(pixels).all():
        raise RuntimeError(f"the VAE produced nonfinite values in the {name}")
    return (
        pixels.clamp(-1, 1)
        .add_(1.0)
        .mul_(127.5)
        .round_()
        .clamp_(0, 255)
        .to(torch.uint8)
        .permute(0, 2, 3, 4, 1)
        .contiguous()
    )
