from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path


def _safe_symlink(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    try:
        dst.symlink_to(src)
    except OSError:
        # 某些文件系统不允许 symlink 时退化为硬链接；仍然避免复制大图。
        os.link(src, dst)


def prepare_pope(question_file: Path, output_root: Path, limit: int) -> Path:
    out_file = output_root / "pope" / "llava_pope_test_random_100.jsonl"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    selected = []
    with question_file.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("category") == "random":
                selected.append(row)
            if len(selected) >= limit:
                break
    if len(selected) != limit:
        raise RuntimeError(f"POPE selected {len(selected)} samples, expected {limit}")
    with out_file.open("w", encoding="utf-8") as f:
        for row in selected:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out_file


def _find_finegym_video(video_root: Path, video_id: str) -> Path | None:
    for ext in ("mp4", "mkv", "webm", "avi", "flv"):
        video_path = video_root / f"{video_id}.{ext}"
        if video_path.is_file():
            return video_path
    return None


def _finegym_time_from_tag(tag: str) -> float:
    # FineGym instance id 中的 E/A 时间戳按秒保存，前导 0 只用于固定宽度。
    return float(int(tag))


def _extract_finegym_frames_from_video(video_path: Path, full_instance_id: str, output_dir: Path, n_frames: int) -> int:
    parts = full_instance_id.split("_")
    if len(parts) < 7 or parts[1] != "E" or parts[4] != "A":
        return 0

    event_start = _finegym_time_from_tag(parts[2])
    segment_start = _finegym_time_from_tag(parts[5])
    segment_end = _finegym_time_from_tag(parts[6])
    abs_start = event_start + segment_start
    abs_end = event_start + segment_end

    if n_frames <= 1 or abs_end <= abs_start:
        time_points = [abs_start] * n_frames
    else:
        interval = (abs_end - abs_start) / (n_frames - 1)
        time_points = [abs_start + i * interval for i in range(n_frames)]

    output_dir.mkdir(parents=True, exist_ok=True)
    extracted = 0
    for i, time_point in enumerate(time_points, start=1):
        frame_path = output_dir / f"frame_{i:03d}.jpg"
        if frame_path.is_file():
            extracted += 1
            continue
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{time_point:.3f}",
            "-i",
            str(video_path),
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
            subprocess.run(cmd, check=True, capture_output=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            continue
        if frame_path.is_file():
            extracted += 1
    return extracted


def prepare_finegym(
    val_element_txt: Path,
    image_root: Path,
    output_root: Path,
    limit: int,
    n_frames: int,
    video_root: Path | None = None,
    extract_missing: bool = False,
) -> Path:
    out_file = output_root / "finegym" / "gym99_val_element_100.txt"
    smoke_image_root = output_root / "finegym" / "extracted_frames"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    selected_lines = []
    selected_questions = 0
    pattern = re.compile(r"(?P<full_instance_id>\S+)\s(?P<element_id>\d+)")

    with val_element_txt.open("r", encoding="utf-8") as f:
        for line in f:
            match = pattern.match(line.strip())
            if not match:
                continue
            full_instance_id = match.group("full_instance_id")
            video_id = full_instance_id.split("_")[0]
            frame_count = 0
            for i in range(1, n_frames + 1):
                frame = image_root / video_id / full_instance_id / f"frame_{i:03d}.jpg"
                if frame.is_file():
                    frame_count += 1
            if frame_count == 0 and extract_missing and video_root is not None:
                video_path = _find_finegym_video(video_root, video_id)
                if video_path is not None:
                    output_dir = smoke_image_root / video_id / full_instance_id
                    frame_count = _extract_finegym_frames_from_video(
                        video_path,
                        full_instance_id,
                        output_dir,
                        n_frames,
                    )
                    image_root = smoke_image_root
            if frame_count == 0:
                continue
            if selected_questions + frame_count > limit:
                continue
            selected_lines.append(line.rstrip("\n"))
            selected_questions += frame_count
            if selected_questions == limit:
                break

    if selected_questions != limit:
        raise RuntimeError(f"FineGym selected {selected_questions} questions, expected {limit}")
    out_file.write_text("\n".join(selected_lines) + "\n", encoding="utf-8")
    return out_file


def prepare_android(image_root: Path, output_root: Path, limit: int) -> Path:
    out_root = output_root / "android_control" / "images_100"
    selected = 0
    for subdir in sorted(p for p in image_root.iterdir() if p.is_dir()):
        for image_file in sorted(subdir.glob("*.png")):
            rel = image_file.relative_to(image_root)
            _safe_symlink(image_file, out_root / rel)
            selected += 1
            if selected == limit:
                return out_root
    raise RuntimeError(f"AndroidControl selected {selected} images, expected {limit}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare deterministic 100-sample inputs for before/after smoke tests.")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="允许部分数据集缺失，仍输出已准备好的数据路径和缺失原因。",
    )
    parser.add_argument("--pope-question-file", type=Path, required=True)
    parser.add_argument("--finegym-val-element-txt", type=Path, required=True)
    parser.add_argument("--finegym-image-root", type=Path, required=True)
    parser.add_argument("--finegym-video-root", type=Path, default=None)
    parser.add_argument(
        "--finegym-extract-missing",
        action="store_true",
        help="FineGym 缺少抽帧图片时，从已有视频按 instance id 的时间戳抽取 smoke 验证帧。",
    )
    parser.add_argument("--finegym-n-frames", type=int, default=5)
    parser.add_argument("--android-image-root", type=Path, required=True)
    args = parser.parse_args()

    args.output_root.mkdir(parents=True, exist_ok=True)
    outputs = {}
    errors = {}

    tasks = {
        "pope_question_file": lambda: prepare_pope(args.pope_question_file, args.output_root, args.limit),
        "finegym_val_element_txt": lambda: prepare_finegym(
            args.finegym_val_element_txt,
            args.finegym_image_root,
            args.output_root,
            args.limit,
            args.finegym_n_frames,
            args.finegym_video_root,
            args.finegym_extract_missing,
        ),
        "android_image_root": lambda: prepare_android(args.android_image_root, args.output_root, args.limit),
    }
    for name, task in tasks.items():
        try:
            outputs[name] = str(task())
        except Exception as exc:
            errors[name] = str(exc)

    if errors:
        outputs["errors"] = errors
        if not args.allow_missing:
            summary_path = args.output_root / "smoke_inputs.json"
            summary_path.write_text(json.dumps(outputs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            raise RuntimeError(f"Smoke input preparation failed: {errors}")

    summary_path = args.output_root / "smoke_inputs.json"
    summary_path.write_text(json.dumps(outputs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(outputs, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
