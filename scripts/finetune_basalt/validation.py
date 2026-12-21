# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist
from torch import Tensor

from mirror_vp.planner.trainer.windows import VideoSample
from scripts.finetune_basalt import captions, data
from scripts.finetune_basalt.rendering import NATIVE_HW, read_cursor_states, render_clip
from scripts.finetune_basalt.windows import sample_windows

BASALT_TASKS = (
    "MineRLBasaltFindCave-v0",
    "MineRLBasaltMakeWaterfall-v0",
    "MineRLBasaltCreateVillageAnimalPen-v0",
    "MineRLBasaltBuildVillageHouse-v0",
)
ARMS = ("vpt_control", *BASALT_TASKS)
EVAL_SEED = 20260818  # the panel's ONLY seed
SALT_ORDER, SALT_START, SALT_WINDOWS, SALT_CAPTIONS, SALT_DIFFUSION = 1, 2, 3, 4, 5
# The VPT corpus as its pretraining loader filters it: these recorder versions are left out (their
# mouse coordinates leave the 1280x720 recorder space). The index file is the pretraining's.
VPT_EXCLUDED_VERSIONS = ("6.9",)
VPT_INDEX_VERSION = 1
VPT_INDEX_FILE = "video_index.json"


def item_seed(arm_index: int, item_index: int, salt: int) -> int:
    return EVAL_SEED + 1_000_003 * arm_index + 97 * item_index + salt


def item_rng(arm_index: int, item_index: int, salt: int) -> torch.Generator:
    """A host generator keyed by the item's identity alone."""
    return torch.Generator(device=torch.device("cpu")).manual_seed(item_seed(arm_index, item_index, salt))


# ===============================================================================================
# Candidates and items.
# ===============================================================================================
def vpt_candidates(index_path, *, data_root, clip_len: int) -> list[tuple[str, int]]:
    """-> [(mp4 path, frame count)] of the VPT video index, in the index's order: every video
    outside `VPT_EXCLUDED_VERSIONS` with at least `clip_len` frames."""
    index = json.loads(Path(index_path).read_text())
    if index.get("version") != VPT_INDEX_VERSION:
        raise ValueError(f"{index_path}: index version {index.get('version')!r}, expected {VPT_INDEX_VERSION}")
    root = Path(data_root).resolve()
    if index["root"] != str(root):
        raise ValueError(f"{index_path} indexes {index['root']}, not {root}")
    candidates = [
        (str(root / rel_path), int(n_frames))
        for rel_path, n_frames in index["videos"]
        if rel_path.split("/", 1)[0] not in VPT_EXCLUDED_VERSIONS and int(n_frames) >= clip_len
    ]
    if not candidates:
        raise ValueError(f"{index_path}: no VPT video of at least {clip_len} frames")
    return candidates


def basalt_candidates(task_dir) -> list[tuple[str, int]]:
    """-> [(mp4 path, 0)] of every mp4 with a recorder file beside it, sorted by path; the frame
    count (0: not read yet) is read when the candidate is tried."""
    return [
        (path, 0) for path in sorted(str(p) for p in Path(task_dir).glob("*.mp4") if p.with_suffix(".jsonl").is_file())
    ]


def build_items(
    arm: str, arm_index: int, candidates: list[tuple[str, int]], n_items: int, clip_len: int
) -> list[tuple[str, int]]:
    """-> [(mp4 path, start)] of `n_items` clips of `clip_len` frames: the candidates in a seeded
    order, each tried in turn. A candidate shorter than a clip, undecodable, or whose recorder file
    does not cover the clip, is passed over; the start is drawn for the SLOT being filled."""
    if len(candidates) < n_items:
        raise ValueError(f"{arm}: only {len(candidates)} videos on disk for {n_items} items")
    order = torch.randperm(len(candidates), generator=item_rng(arm_index, 0, SALT_ORDER)).tolist()
    picked: list[tuple[str, int]] = []
    passed_over = 0
    for candidate in order:
        mp4_path, n_frames = candidates[candidate]
        try:
            if n_frames == 0:
                n_frames = data.frame_count(mp4_path)
            if n_frames < clip_len:
                passed_over += 1
                continue
            start_rng = item_rng(arm_index, len(picked), SALT_START)
            start = int(torch.randint(n_frames - clip_len + 1, (), generator=start_rng))
            read_cursor_states(Path(mp4_path).with_suffix(".jsonl"), start, clip_len)  # the slice is covered
        except data.DECODE_ERRORS:
            passed_over += 1
            continue
        picked.append((mp4_path, start))
        if len(picked) == n_items:
            if passed_over:
                print(f"[items] {arm}: passed over {passed_over} defective/short demos", flush=True)
            return picked
    raise ValueError(f"{arm}: only {len(picked)}/{n_items} usable videos")


def read_item(mp4_path: str, start: int, clip_len: int, *, model_hw: tuple[int, int]) -> Tensor:
    """One clip through the BASALT clip path: decode, the cursor at the native resolution, resize."""
    frames = data.read_clip(mp4_path, start, clip_len)  # [clip_len, H, W, 3] uint8
    if tuple(frames.shape[1:3]) != NATIVE_HW:
        raise ValueError(f"{mp4_path}: native {tuple(frames.shape[1:3])} != {NATIVE_HW}")
    return render_clip(frames, Path(mp4_path).with_suffix(".jsonl"), start, model_hw=model_hw)


# ===============================================================================================
# The panel.
# ===============================================================================================
@dataclass(frozen=True)
class PanelItem:
    arm_index: int
    item_index: int  # the item's index within its arm, over all ranks
    sample: VideoSample  # frames on the host
    seed: int  # of the item's diffusion draws


def rank_share(n_per_arm: int, *, rank: int, world_size: int) -> range:
    """The item indices of each arm this rank scores."""
    if n_per_arm % world_size:
        raise ValueError(
            f"--val-clips-per-arm={n_per_arm} must be a multiple of the world size {world_size}: unequal "
            "per-rank item counts desynchronize the sharded validation forwards (an NCCL timeout, not an error "
            "message)"
        )
    return range(rank, n_per_arm, world_size)


def panel_sample(frames: Tensor, start: int, arm_index: int, item_index: int, *, temporal_stride: int) -> VideoSample:
    """The item's windows (the training sampler over the whole clip) and captions, from its own
    generators."""
    windows = sample_windows(
        n_lf=(frames.shape[0] - 1) // temporal_stride, rng=item_rng(arm_index, item_index, SALT_WINDOWS)
    )
    caption, captioned, _stats = captions.draw_caption(
        {"start_s": start / data.FPS},
        windows,
        rng=item_rng(arm_index, item_index, SALT_CAPTIONS),
        temporal_stride=temporal_stride,
    )
    return VideoSample(frames=frames, windows=captioned, caption=caption)


def build_val_panel(
    *,
    n_per_arm: int,
    rank: int,
    world_size: int,
    clip_lf: int,
    temporal_stride: int,
    model_hw: tuple[int, int],
    basalt_root,
    vpt_data_root,
    vpt_index_path,
) -> list[PanelItem]:
    """This rank's share of the panel, its clips read. Under distributed launch rank 0 selects
    every arm's item list once and broadcasts it so ranks do not duplicate NFS directory scans."""
    share = rank_share(n_per_arm, rank=rank, world_size=world_size)
    clip_len = 1 + temporal_stride * clip_lf

    def select_all_arms() -> list[list[tuple[str, int]]]:
        selected = []
        for arm_index, arm in enumerate(ARMS):
            if arm == "vpt_control":
                candidates = vpt_candidates(vpt_index_path, data_root=vpt_data_root, clip_len=clip_len)
            else:
                candidates = basalt_candidates(Path(basalt_root) / arm)
            selected.append(build_items(arm, arm_index, candidates, n_per_arm, clip_len))
        return selected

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
        for item_index in share:
            mp4_path, start = items[item_index]
            frames = read_item(mp4_path, start, clip_len, model_hw=model_hw)
            sample = panel_sample(frames, start, arm_index, item_index, temporal_stride=temporal_stride)
            seed = item_seed(arm_index, item_index, SALT_DIFFUSION)
            panel.append(PanelItem(arm_index=arm_index, item_index=item_index, sample=sample, seed=seed))
    return panel


def run_val_panel(trainer, panel: list[PanelItem], *, device: torch.device) -> dict[str, float]:
    """Score every item of this rank, one clip per `trainer.evaluate` call, and reduce the per-arm
    sums ONCE. COLLECTIVE: every rank holds the same number of items, so the calls align.
    -> {"val/<arm>/loss_video": the mean over the arm's clips of the per-clip loss}."""
    sums = torch.zeros(len(ARMS), 2, dtype=torch.float64, device=device)  # [arm][loss sum, clips]
    for item in panel:
        generator = torch.Generator(device=device).manual_seed(item.seed)
        scalars = trainer.evaluate([item.sample], generator=generator)
        sums[item.arm_index, 0] += scalars["loss_video"].to(torch.float64)
        sums[item.arm_index, 1] += 1.0
    dist.all_reduce(sums)
    means = (sums[:, 0] / sums[:, 1]).tolist()
    return {f"val/{arm}/loss_video": mean for arm, mean in zip(ARMS, means, strict=True)}


def format_val(scalars: dict[str, float]) -> str:
    return "  ".join(f"{key.split('/')[1]}={value:.4f}" for key, value in scalars.items())
