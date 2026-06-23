from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

from tqdm import tqdm


VIDEO_EXTENSIONS = ("mp4", "mkv", "webm", "flv", "avi")


def _repo_mmmu_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _read_unique_video_ids(val_element_txt: Path, limit: int | None) -> list[str]:
    video_ids: list[str] = []
    seen: set[str] = set()

    with val_element_txt.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            video_id = line.strip().split("_")[0]
            if video_id in seen:
                continue
            seen.add(video_id)
            video_ids.append(video_id)
            if limit is not None and len(video_ids) >= limit:
                break

    return video_ids


def _find_video(video_root: Path, video_id: str) -> Path | None:
    for ext in VIDEO_EXTENSIONS:
        candidate = video_root / f"{video_id}.{ext}"
        if candidate.exists():
            return candidate
    return None


def download_videos(
    val_element_txt: Path,
    video_root: Path,
    download_limit: int | None,
    max_retries: int,
) -> None:
    """按 FineGym 验证文件下载唯一视频。

    这是 FineGym 数据准备的唯一下载入口。默认建议先限制下载数量，完整下载时传
    `--download-limit -1`。
    """
    video_root.mkdir(parents=True, exist_ok=True)
    video_ids = _read_unique_video_ids(val_element_txt, download_limit)
    print(f"FineGym videos to check/download: {len(video_ids)}")

    for video_id in video_ids:
        if _find_video(video_root, video_id) is not None:
            print(f"Video {video_id} already exists. Skip.")
            continue

        youtube_url = f"https://www.youtube.com/watch?v={video_id}"
        print(f"Downloading {video_id}: {youtube_url}")

        for retry in range(max_retries):
            command = [
                "yt-dlp",
                "--output",
                str(video_root / "%(id)s.%(ext)s"),
                "--retries",
                "10",
                "--no-mtime",
                youtube_url,
            ]
            try:
                subprocess.run(command, check=True, text=True, capture_output=True)
                print(f"Downloaded {video_id}")
                break
            except subprocess.CalledProcessError as exc:
                stderr = exc.stderr or ""
                print(f"Download failed for {video_id} ({retry + 1}/{max_retries}): {stderr}")
                if any(word in stderr.lower() for word in ("unavailable", "private", "copyright")):
                    print(f"Video {video_id} is unavailable. Skip.")
                    break
                if retry < max_retries - 1:
                    time.sleep(5)


def _check_ffmpeg() -> None:
    try:
        subprocess.run(["ffmpeg", "-version"], check=True, capture_output=True)
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        raise RuntimeError("FFmpeg is required. Install it before extracting FineGym frames.") from exc


def _load_valid_segments(val_element_txt: Path, video_root: Path) -> dict[str, list[dict[str, str]]]:
    pattern = re.compile(r"(?P<full_instance_id>\S+)\s(?P<element_id>\d+)")
    valid_video_data: dict[str, list[dict[str, str]]] = {}

    with val_element_txt.open("r", encoding="utf-8") as f:
        lines = f.readlines()

    for line in tqdm(lines, desc="Checking FineGym videos"):
        match = pattern.match(line.strip())
        if not match:
            continue

        data = match.groupdict()
        full_instance_id = data["full_instance_id"]
        video_id = full_instance_id.split("_")[0]
        video_path = _find_video(video_root, video_id)
        if video_path is None:
            continue

        valid_video_data.setdefault(video_id, []).append(
            {
                "full_instance_id": full_instance_id,
                "video_id": video_id,
                "element_id": data["element_id"],
                "video_file_path": str(video_path),
            }
        )

    return valid_video_data


def extract_frames(
    val_element_txt: Path,
    annotation_json: Path,
    video_root: Path,
    frame_root: Path,
    n_frames: int,
) -> None:
    """从已下载 FineGym 视频中抽取评测帧。

    输出结构保持为 `video_id/full_instance_id/frame_XXX.jpg`，与当前
    `finegym_inference.py` 的加载逻辑一致。
    """
    _check_ffmpeg()
    frame_root.mkdir(parents=True, exist_ok=True)

    print("Loading FineGym validation entries...")
    valid_video_data = _load_valid_segments(val_element_txt, video_root)
    if not valid_video_data:
        print("No FineGym videos found under video root. Nothing to extract.")
        return

    print("Loading FineGym temporal annotations...")
    with annotation_json.open("r", encoding="utf-8") as f:
        annotations = json.load(f)

    total_segments = sum(len(segments) for segments in valid_video_data.values())
    processed = 0

    for video_id, segments in valid_video_data.items():
        for segment in segments:
            processed += 1
            full_instance_id = segment["full_instance_id"]
            video_file_path = segment["video_file_path"]
            element_id = segment["element_id"]

            try:
                parts = full_instance_id.split("_")
                event_key = f"{parts[1]}_{parts[2]}_{parts[3]}"
                seg_key = f"{parts[4]}_{parts[5]}_{parts[6]}"
            except IndexError:
                print(f"Cannot parse FineGym instance id: {full_instance_id}. Skip.")
                continue

            try:
                event_timestamps = annotations[video_id][event_key]["timestamps"][0]
                event_start_time = event_timestamps[0]
                segment_timestamps = annotations[video_id][event_key]["segments"][seg_key]["timestamps"][0]
                absolute_start_time = event_start_time + segment_timestamps[0]
                absolute_end_time = event_start_time + segment_timestamps[1]
            except (KeyError, IndexError, TypeError):
                print(f"Incomplete annotation for {full_instance_id}. Skip.")
                continue

            duration = absolute_end_time - absolute_start_time
            if duration <= 0:
                print(f"Non-positive segment duration for {full_instance_id}. Skip.")
                continue

            output_dir = frame_root / video_id / full_instance_id
            output_dir.mkdir(parents=True, exist_ok=True)

            if n_frames > 1:
                interval = duration / (n_frames - 1)
                time_points = [absolute_start_time + i * interval for i in range(n_frames)]
            else:
                time_points = [absolute_start_time]

            print(
                f"Extracting {processed}/{total_segments}: {full_instance_id} "
                f"(element {element_id}, {absolute_start_time:.2f}s-{absolute_end_time:.2f}s)"
            )

            for frame_idx, time_point in enumerate(time_points, start=1):
                frame_path = output_dir / f"frame_{frame_idx:03d}.jpg"
                command = [
                    "ffmpeg",
                    "-ss",
                    str(time_point),
                    "-i",
                    video_file_path,
                    "-vframes",
                    "1",
                    "-q:v",
                    "2",
                    "-f",
                    "image2",
                    "-y",
                    str(frame_path),
                ]
                try:
                    subprocess.run(command, check=True, capture_output=True)
                except subprocess.CalledProcessError as exc:
                    stderr = exc.stderr.decode("utf-8", errors="ignore") if exc.stderr else ""
                    print(f"FFmpeg failed for {frame_path}: {stderr}")


def parse_args() -> argparse.Namespace:
    mmmu_root = _repo_mmmu_root()
    finegym_root = mmmu_root / "fineGym"

    parser = argparse.ArgumentParser(description="统一的 FineGym 下载与抽帧入口。")
    parser.add_argument("mode", choices=["download", "extract", "all"], help="执行下载、抽帧，或二者都执行。")
    parser.add_argument("--val-element-txt", type=Path, default=finegym_root / "gym99_val_element.txt")
    parser.add_argument("--annotation-json", type=Path, default=finegym_root / "finegym_annotation_info_v1.1.json")
    parser.add_argument("--video-root", type=Path, default=Path("/data/share/finegym"))
    parser.add_argument("--frame-root", type=Path, default=finegym_root / "extracted_frames")
    parser.add_argument("--download-limit", type=int, default=10, help="下载唯一视频数量；-1 表示全部。")
    parser.add_argument("--max-retries", type=int, default=10)
    parser.add_argument("--n-frames", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    download_limit = None if args.download_limit < 0 else args.download_limit

    if args.mode in {"download", "all"}:
        download_videos(args.val_element_txt, args.video_root, download_limit, args.max_retries)

    if args.mode in {"extract", "all"}:
        extract_frames(
            args.val_element_txt,
            args.annotation_json,
            args.video_root,
            args.frame_root,
            args.n_frames,
        )


if __name__ == "__main__":
    main()
