# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import argparse
import json
import os

VIDEO_SUFFIX = ".mp4"
SIDECAR_SUFFIX = ".jsonl"


def build_index(video_root: str) -> list[tuple[str, str]]:
    """`(shard, stem)` for every `<video_root>/<shard>/<stem>.mp4`, sorted."""
    entries = []
    for shard in sorted(os.listdir(video_root)):
        shard_dir = os.path.join(video_root, shard)
        if not os.path.isdir(shard_dir):
            continue
        for name in sorted(os.listdir(shard_dir)):
            if name.endswith(VIDEO_SUFFIX):
                entries.append((shard, name[: -len(VIDEO_SUFFIX)]))
    return entries


def write_index(entries: list[tuple[str, str]], path: str) -> None:
    """Atomic, so a worker started early reads either no index or the complete one."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        for shard, stem in entries:
            fh.write(json.dumps({"shard": shard, "stem": stem}) + "\n")
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build sorted index.jsonl of <shard>/<stem>.mp4 videos.")
    ap.add_argument("--video-root", required=True, help="directory holding <shard>/<stem>.mp4")
    ap.add_argument("--out", required=True, help="index.jsonl to write")
    args = ap.parse_args()
    entries = build_index(args.video_root)
    no_sidecar = sum(
        not os.path.exists(os.path.join(args.video_root, shard, stem + SIDECAR_SUFFIX)) for shard, stem in entries
    )
    write_index(entries, args.out)
    print(f"{len(entries)} videos ({no_sidecar} without a recorder sidecar) -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
