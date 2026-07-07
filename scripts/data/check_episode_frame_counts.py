#!/usr/bin/env python3
"""Check parquet row counts and video frame counts for selected LeRobot episodes."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Iterable

import pandas as pd


DEFAULT_EPISODES: list[tuple[str, int]] = [
    ("/workspace2/dataset/BAIHU2.0_link/Genie1/d6dda62849b54765aee1551f1c1a7779", 244),
    ("/workspace2/dataset/BAIHU2.0_link/Genie1/d6dda62849b54765aee1551f1c1a7779", 245),
    ("/workspace2/dataset/BAIHU2.0_link/DualUR5e/6729726aaa2343738d6334e157acefb1", 272),
    ("/workspace2/dataset/BAIHU2.0_link/DualUR5e/6729726aaa2343738d6334e157acefb1", 273),
    ("/workspace2/dataset/BAIHU2.0_link/Genie1/7d1d88bd4b934bb6b8b3f7162e57f5c9", 21),
    ("/workspace2/dataset/BAIHU2.0_link/lejukuafu/6d1f6736db3b4912a029926b7a6985fe", 269),
    ("/workspace2/dataset/BAIHU2.0_link/lejukuafu/6d1f6736db3b4912a029926b7a6985fe", 270),
    ("/workspace2/dataset/BAIHU2.0_link/lejukuafu/6d1f6736db3b4912a029926b7a6985fe", 271),
    ("/workspace2/dataset/BAIHU2.0_link/lejukuafu/6d1f6736db3b4912a029926b7a6985fe", 272),
    ("/workspace2/dataset/BAIHU2.0_link/lejukuafu/6d1f6736db3b4912a029926b7a6985fe", 273),
    ("/workspace2/dataset/BAIHU2.0_link/Genie1/64383f85e3fd41f982fb3ed67dbca651", 22),
    ("/workspace2/dataset/BAIHU2.0_link/xinghaitu_r1/76e6fc2452e74a5a80c68c6b45878aa9", 46),
    ("/workspace2/dataset/BAIHU2.0_link/xinghaitu_r1/76e6fc2452e74a5a80c68c6b45878aa9", 47),
    ("/workspace2/dataset/BAIHU2.0_link/xinghaitu_r1/76e6fc2452e74a5a80c68c6b45878aa9", 48),
    ("/workspace2/dataset/BAIHU2.0_link/Genie1/a37082a845ec45f380c592186f874635", 289),
    ("/workspace2/dataset/BAIHU2.0_link/GR2/7d6f9254f8774c618cdb95342eca7b71", 229),
    ("/workspace2/dataset/BAIHU2.0_link/GR2/7d6f9254f8774c618cdb95342eca7b71", 230),
    ("/workspace2/dataset/BAIHU2.0_link/GR2/7d6f9254f8774c618cdb95342eca7b71", 231),
    ("/workspace2/dataset/BAIHU2.0_link/GR2/7d6f9254f8774c618cdb95342eca7b71", 232),
    ("/workspace2/dataset/BAIHU2.0_link/GR2/7d6f9254f8774c618cdb95342eca7b71", 233),
    ("/workspace2/dataset/BAIHU2.0_link/GR2/7d6f9254f8774c618cdb95342eca7b71", 234),
]

VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def parse_episode_specs(specs: Iterable[str]) -> list[tuple[str, int]]:
    episodes = []
    for spec in specs:
        try:
            dataset_path, episode_id = spec.rsplit(":", 1)
            episodes.append((dataset_path, int(episode_id)))
        except ValueError as exc:
            raise ValueError(
                f"Invalid episode spec '{spec}'. Expected '<dataset_path>:<episode_id>'."
            ) from exc
    return episodes


def find_parquet(dataset_path: Path, episode_id: int) -> Path | None:
    matches = sorted(dataset_path.glob(f"data/*/episode_{episode_id:06d}.parquet"))
    return matches[0] if matches else None


def find_videos(dataset_path: Path, episode_id: int) -> list[Path]:
    episode_name = f"episode_{episode_id:06d}"
    return sorted(
        path
        for path in dataset_path.rglob(f"{episode_name}.*")
        if path.suffix.lower() in VIDEO_SUFFIXES
    )


def count_video_frames(video_path: Path) -> int | None:
    try:
        import decord

        return len(decord.VideoReader(str(video_path)))
    except Exception:
        pass

    try:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return frame_count if frame_count > 0 else None
    except Exception:
        pass

    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=nb_read_frames",
                "-of",
                "default=nokey=1:noprint_wrappers=1",
                str(video_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        value = result.stdout.strip()
        return int(value) if value.isdigit() else None
    except Exception:
        return None


def inspect_episode(dataset_path: Path, episode_id: int) -> dict:
    parquet_path = find_parquet(dataset_path, episode_id)
    parquet_rows = None
    timestamp_count = None
    if parquet_path is not None:
        parquet_df = pd.read_parquet(parquet_path)
        parquet_rows = len(parquet_df)
        timestamp_count = len(parquet_df["timestamp"]) if "timestamp" in parquet_df.columns else None

    videos = []
    for video_path in find_videos(dataset_path, episode_id):
        videos.append(
            {
                "path": video_path.as_posix(),
                "frame_count": count_video_frames(video_path),
            }
        )

    frame_counts = [video["frame_count"] for video in videos if video["frame_count"] is not None]
    return {
        "dataset_path": dataset_path.as_posix(),
        "episode_id": episode_id,
        "parquet_path": parquet_path.as_posix() if parquet_path else None,
        "parquet_rows": parquet_rows,
        "timestamp_count": timestamp_count,
        "num_video_files": len(videos),
        "min_video_frames": min(frame_counts) if frame_counts else None,
        "max_video_frames": max(frame_counts) if frame_counts else None,
        "videos": videos,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Check total frame counts for LeRobot episodes. By default, checks the "
            "episodes seen near the reported DataLoader worker crash."
        )
    )
    parser.add_argument(
        "episodes",
        nargs="*",
        help="Episode specs in '<dataset_path>:<episode_id>' format.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print full JSON output including all video file paths.",
    )
    args = parser.parse_args()

    episodes = parse_episode_specs(args.episodes) if args.episodes else DEFAULT_EPISODES
    results = [inspect_episode(Path(dataset_path), episode_id) for dataset_path, episode_id in episodes]

    if args.json:
        print(json.dumps(results, indent=2, ensure_ascii=False))
        return

    header = (
        "dataset_path\tepisode_id\tparquet_rows\ttimestamp_count\t"
        "num_video_files\tmin_video_frames\tmax_video_frames"
    )
    print(header)
    for result in results:
        print(
            "\t".join(
                str(result[key])
                for key in (
                    "dataset_path",
                    "episode_id",
                    "parquet_rows",
                    "timestamp_count",
                    "num_video_files",
                    "min_video_frames",
                    "max_video_frames",
                )
            )
        )


if __name__ == "__main__":
    main()
