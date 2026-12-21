# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import argparse
import json
import os
import time
from pathlib import Path

from scripts.vpt_pretrain.data import (
    EXCLUDED_VERSIONS,
    FPS,
    build_annotation_snapshot,
    build_video_index,
    eligible_videos,
    load_annotation_snapshot,
    load_video_index,
)

VIDEO_INDEX = "video_index.json"
ANNOTATION_SNAPSHOT = "annotation_snapshot.json"


def _write(path: Path, payload: dict) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, separators=(",", ":")))
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=os.environ.get("VPT_DATA_ROOT") or None)
    parser.add_argument("--caption-root", type=Path, default=os.environ.get("VPT_CAPTION_ROOT") or None)
    parser.add_argument("--index-dir", type=Path, default=os.environ.get("VPT_INDEX_DIR") or None)
    parser.add_argument("--clip-frames", type=int, default=641, help="reported as the eligibility floor")
    parser.add_argument("--force", action="store_true", help="rebuild files that already exist")
    args = parser.parse_args()
    for name in ("data_root", "caption_root", "index_dir"):
        if getattr(args, name) is None:
            parser.error(f"--{name.replace('_', '-')} is required (or its environment variable)")
    args.index_dir.mkdir(parents=True, exist_ok=True)

    for name, build, root in (
        (VIDEO_INDEX, build_video_index, args.data_root),
        (ANNOTATION_SNAPSHOT, build_annotation_snapshot, args.caption_root),
    ):
        path = args.index_dir / name
        if path.exists() and not args.force:
            print(f"[skip] {path} exists; --force rebuilds it", flush=True)
            continue
        print(f"[build] {name} from {root} ...", flush=True)
        started = time.monotonic()
        _write(path, build(root))
        print(f"[build] {path} in {time.monotonic() - started:.1f} s", flush=True)

    index = load_video_index(args.index_dir / VIDEO_INDEX, data_root=args.data_root)
    snapshot = load_annotation_snapshot(args.index_dir / ANNOTATION_SNAPSHOT, caption_root=args.caption_root)
    items, stats = eligible_videos(index, snapshot, min_frames=args.clip_frames)
    hours = sum(item.n_frames for item in items) / FPS / 3600
    print(f"videos       {stats['n_indexed']} indexed, {len(items)} eligible ({hours:.1f} h)")
    print(f"excluded     {stats['n_excluded_version']} of versions {EXCLUDED_VERSIONS}")
    print(f"unannotated  {stats['n_missing_annotation']}")
    print(f"too short    {stats['n_too_short']} (< {args.clip_frames} frames)")
    print(
        f"annotations  {snapshot['n_annotations']} ({snapshot['pipeline_version']}), digest {snapshot['snapshot_sha256']}"
    )
    print(f"task covers  {json.dumps(snapshot['task_covers'])}")


if __name__ == "__main__":
    main()
