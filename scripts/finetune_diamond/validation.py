# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist
from torch import Tensor

from mirror_vp.planner.captions import GlobalCaption
from mirror_vp.planner.trainer.windows import VideoSample
from scripts.finetune_diamond import captions, data
from scripts.finetune_diamond.rendering import NATIVE_HW, read_cursor_states, render_clip
from scripts.finetune_diamond.windows import SampledWindows

BASALT_TASKS = (
    "MineRLBasaltFindCave-v0",
    "MineRLBasaltMakeWaterfall-v0",
    "MineRLBasaltCreateVillageAnimalPen-v0",
    "MineRLBasaltBuildVillageHouse-v0",
)
ARMS = ("vpt_control", *BASALT_TASKS)
EVAL_SEED = 20260818  # the only seed of the panel

# Salts of an item's host generators; the device generator's is `DEVICE_SALT`.
SALT_ORDER, SALT_START, SALT_WINDOWS, SALT_CAPTION, DEVICE_SALT = 1, 2, 3, 4, 5


def item_seed(arm_index: int, item_index: int, salt: int) -> int:
    return EVAL_SEED + 1_000_003 * arm_index + 97 * item_index + salt


def item_rng(arm_index: int, item_index: int, salt: int) -> torch.Generator:
    """A host generator keyed by the item's identity: the same at any world size and any `--seed`."""
    return torch.Generator(device=torch.device("cpu")).manual_seed(item_seed(arm_index, item_index, salt))


@dataclass(frozen=True)
class Item:
    mp4: Path
    start: int  # the crop's first video frame
    video: data.VideoItem | None  # the eligible list's entry (vpt_control); None for BASALT


def build_items(
    arm: str,
    arm_index: int,
    n_items: int,
    clip_frames: int,
    *,
    eligible: list[data.VideoItem],
    data_root,
    basalt_root,
) -> list[Item]:
    """The first `n_items` usable items of `arm`, the same on every rank (module docstring)."""
    if arm == "vpt_control":
        # Every eligible video is at least one clip long (`data.eligible_videos`).
        candidates = [(Path(data_root, video.rel_path), video) for video in eligible]
        if len(candidates) < n_items:
            raise ValueError(f"vpt_control: only {len(candidates)} eligible videos")
        passed_over, usable = "defective videos", "usable tasks"
    else:
        mp4s = sorted(path for path in Path(basalt_root, arm).glob("*.mp4") if path.with_suffix(".jsonl").exists())
        if len(mp4s) < n_items:
            raise ValueError(f"{arm}: only {len(mp4s)} demos on disk under {Path(basalt_root, arm)}")
        candidates = [(path, None) for path in mp4s]
        passed_over, usable = "defective/short demos", "usable demos"
    order = torch.randperm(len(candidates), generator=item_rng(arm_index, 0, SALT_ORDER)).tolist()
    picked: list[Item] = []
    rejected = 0
    for index in order:
        mp4, video = candidates[index]
        try:
            n_frames = video.n_frames if video is not None else data.frame_count(mp4)
            if n_frames < clip_frames:
                rejected += 1
                continue
            start_rng = item_rng(arm_index, len(picked), SALT_START)  # keyed by the SLOT
            start = int(torch.randint(n_frames - clip_frames + 1, (), generator=start_rng))
            read_cursor_states(mp4.with_suffix(".jsonl"), start, clip_frames)  # validate the slice
        except data.DECODE_ERRORS:  # ValueError included: a short decode, a corrupt recorder slice
            rejected += 1
            continue
        picked.append(Item(mp4=mp4, start=start, video=video))
        if len(picked) == n_items:
            if rejected:
                print(f"[items] {arm}: passed over {rejected} {passed_over}", flush=True)
            return picked
    raise ValueError(f"{arm}: only {len(picked)}/{n_items} {usable}")


def read_item(mp4, start: int, clip_frames: int, *, model_hw: tuple[int, int]) -> Tensor:
    """One clip through the training read path: decode, the hotbar and the cursor at the native
    resolution, the antialiased resize. -> uint8 `[clip_frames, *model_hw, 3]` on the host."""
    frames = data.read_clip(mp4, start, clip_frames)
    if tuple(frames.shape[1:3]) != NATIVE_HW:
        raise ValueError(f"{mp4}: native {tuple(frames.shape[1:3])}, the recorder format is {NATIVE_HW}")
    return render_clip(frames, Path(mp4).with_suffix(".jsonl"), start, model_hw=model_hw)


@dataclass(frozen=True)
class PanelEntry:
    arm_index: int
    item_index: int
    sample: VideoSample
    seed: int  # of the item's device generator: every draw of `trainer.evaluate`


def build_panel(
    *,
    clips_per_arm: int,
    rank: int,
    world_size: int,
    corpus: data.Corpus,
    eligible: list[data.VideoItem],
    basalt_root,
    clip_lf: int,
    temporal_stride: int,
    sample_windows: Callable[..., SampledWindows],
    regime: captions.Regime,
    device: torch.device,
) -> list[PanelEntry]:
    """This rank's share of the panel, its clips read once and kept on the host (pinned when
    `device`, the rank's device, is an accelerator). `sample_windows` and `regime` are the stage's
    training window sampler and caption regime. `clips_per_arm` must be a positive multiple of
    `world_size`."""
    if clips_per_arm < 1 or clips_per_arm % world_size:
        raise ValueError(
            f"--val-clips-per-arm={clips_per_arm} must be a positive multiple of the world size {world_size}: "
            "unequal per-rank item counts desynchronize the sharded validation forwards (a collective timeout, "
            "not an error message)"
        )
    clip_frames = 1 + temporal_stride * clip_lf

    def select_all_arms() -> list[list[Item]]:
        return [
            build_items(
                arm,
                arm_index,
                clips_per_arm,
                clip_frames,
                eligible=eligible,
                data_root=corpus.data_root,
                basalt_root=basalt_root,
            )
            for arm_index, arm in enumerate(ARMS)
        ]

    if dist.is_initialized() and world_size > 1:
        payload: list = [None]
        if rank == 0:
            try:
                payload[0] = ("ok", select_all_arms())
            except Exception as exc:  # noqa: BLE001 -- propagate rank-0 error cleanly to every rank
                payload[0] = ("err", f"{type(exc).__name__}: {exc}")
        dist.broadcast_object_list(payload, src=0)
        status, value = payload[0]
        if status != "ok":
            raise RuntimeError(f"validation item selection failed on rank 0: {value}")
        all_items = value
    else:
        all_items = select_all_arms()

    panel = []
    for arm_index, items in enumerate(all_items):
        for item_index in range(rank, clips_per_arm, world_size):
            item = items[item_index]
            frames = read_item(item.mp4, item.start, clip_frames, model_hw=corpus.model_hw)
            if device.type != "cpu":
                frames = frames.pin_memory()
            drawn = sample_windows(n_lf=clip_lf, rng=item_rng(arm_index, item_index, SALT_WINDOWS))
            if item.video is not None:  # the training regime, captions and all
                annotation = data.read_annotation(
                    corpus.caption_root,
                    item.video.rel_path.removesuffix(".mp4"),
                    expected_sha256=item.video.annotation_sha256,
                    pipeline_version=corpus.pipeline_version,
                )
                info = {
                    "path": item.video.rel_path,
                    "start": item.start,
                    "start_s": item.start / data.FPS,
                    "n_frames": clip_frames,
                    **annotation,
                }
                caption, windows, _stats = captions.draw_caption(
                    info,
                    drawn,
                    rng=item_rng(arm_index, item_index, SALT_CAPTION),
                    temporal_stride=temporal_stride,
                    regime=regime,
                )
            else:  # no caption corpus: metadata-only, the unconditional regime of training
                caption, windows = GlobalCaption(), tuple(drawn.windows)
            panel.append(
                PanelEntry(
                    arm_index=arm_index,
                    item_index=item_index,
                    sample=VideoSample(frames=frames, windows=windows, caption=caption),
                    seed=item_seed(arm_index, item_index, DEVICE_SALT),
                )
            )
    return panel


def run_panel(trainer, panel: list[PanelEntry], *, device: torch.device) -> dict[str, float]:
    """Score every entry, one clip per `trainer.evaluate` call, and return per arm the mean over
    clips (and ranks) of the per-clip `loss_video`. COLLECTIVE: one all-reduce."""
    sums = torch.zeros(len(ARMS), 2, dtype=torch.float64, device=device)  # [arm][loss sum, clips]
    for entry in panel:
        generator = torch.Generator(device=device).manual_seed(entry.seed)  # the same draws at every tick
        scalars = trainer.evaluate([entry.sample], generator=generator)
        sums[entry.arm_index, 0] += scalars["loss_video"]
        sums[entry.arm_index, 1] += 1.0
    dist.all_reduce(sums)
    return {f"val/{arm}/loss_video": float(sums[i, 0] / sums[i, 1]) for i, arm in enumerate(ARMS)}


def summary(scalars: dict[str, float]) -> str:
    """`<arm>=<loss>` per arm, for the `[val]` lines."""
    return "  ".join(f"{key.split('/')[1]}={value:.4f}" for key, value in scalars.items())
