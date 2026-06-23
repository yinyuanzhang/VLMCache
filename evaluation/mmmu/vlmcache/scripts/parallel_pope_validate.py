from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


EVAL_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = EVAL_ROOT.parents[1]

DEFAULT_LABEL_FILE = Path("/home/zyy/autodl-tmp/playground/data/eval/pope/coco/coco_pope_random.json")
DEFAULT_NATIVE_RESULT_FILE = Path(
    "/data/yinyuan/output_finetune/inference_validation/"
    "qwen25_pope_key_limit400_20260616/pope/"
    "pope_Qwen2.5-VL-3B-Instruct_native_read_only.jsonl"
)
DEFAULT_OUTPUT_ROOT = Path("/data/yinyuan/output_finetune/inference_validation")

BLOCKED_FORWARD_ARGS = {
    "--answers-file",
    "--cuda-visible-devices",
    "--dataset",
    "--dry-run",
    "--limit",
    "--offset",
    "--output-root",
    "--pipeline",
    "--run-name",
}


def _parse_gpus(text: str) -> list[str]:
    gpus = [item.strip() for item in text.split(",") if item.strip()]
    if not gpus:
        raise ValueError("--gpus must contain at least one GPU id, e.g. 4,5,6,7")
    return gpus


def _validate_forward_args(args: list[str]) -> None:
    for item in args:
        key = item.split("=", 1)[0]
        if key in BLOCKED_FORWARD_ARGS:
            blocked = ", ".join(sorted(BLOCKED_FORWARD_ARGS))
            raise ValueError(f"{key} is managed by parallel_pope_validate.py; blocked forwarded args: {blocked}")


def _split_work(offset: int, limit: int, workers: int) -> list[tuple[int, int]]:
    if limit <= 0:
        raise ValueError("--limit must be positive")
    workers = max(1, min(workers, limit))
    base = limit // workers
    remainder = limit % workers
    shards = []
    cursor = offset
    for idx in range(workers):
        size = base + (1 if idx < remainder else 0)
        shards.append((cursor, size))
        cursor += size
    return shards


def _normalize_yes_no(text: str) -> str:
    text = (text or "").strip()
    if "." in text:
        text = text.split(".", 1)[0]
    text = text.replace(",", "")
    words = text.split()
    if "No" in words or "not" in words or "no" in words:
        return "no"
    return "yes"


def _load_predictions(path: Path) -> list[str]:
    preds = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            preds.append(_normalize_yes_no(json.loads(line).get("text", "")))
    return preds


def _load_labels(path: Path, offset: int, limit: int) -> list[str]:
    labels = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            labels.append(json.loads(line)["label"].lower())
    selected = labels[offset : offset + limit]
    if len(selected) != limit:
        raise ValueError(f"Label file {path} has {len(labels)} labels, cannot select offset={offset}, limit={limit}")
    return selected


def _align_reference(preds: list[str], offset: int, limit: int, name: str) -> list[str]:
    if len(preds) == limit:
        return preds
    if len(preds) >= offset + limit:
        return preds[offset : offset + limit]
    raise ValueError(f"{name} has {len(preds)} predictions, cannot align offset={offset}, limit={limit}")


def _compute_metrics(preds: list[str], labels: list[str], native: list[str] | None) -> dict[str, object]:
    if len(preds) != len(labels):
        raise ValueError(f"Prediction/label length mismatch: {len(preds)} vs {len(labels)}")

    total = len(preds)
    tp = sum(p == "yes" and y == "yes" for p, y in zip(preds, labels))
    fp = sum(p == "yes" and y == "no" for p, y in zip(preds, labels))
    tn = sum(p == "no" and y == "no" for p, y in zip(preds, labels))
    fn = sum(p == "no" and y == "yes" for p, y in zip(preds, labels))
    metrics: dict[str, object] = {
        "count": total,
        "accuracy": (tp + tn) / total,
        "yes_ratio": sum(p == "yes" for p in preds) / total,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }
    if native is not None:
        if len(native) != total:
            raise ValueError(f"Prediction/native length mismatch: {total} vs {len(native)}")
        diff_indices = [idx for idx, (pred, ref) in enumerate(zip(preds, native)) if pred != ref]
        metrics.update(
            {
                "native_agreement": 1 - len(diff_indices) / total,
                "native_diff_count": len(diff_indices),
                "native_diff_indices": diff_indices,
            }
        )
    return metrics


def _print_metrics(metrics: dict[str, object]) -> None:
    print("[parallel_pope_validate] metrics")
    print(f"  count: {metrics['count']}")
    print(f"  accuracy: {float(metrics['accuracy']) * 100:.2f}%")
    print(f"  yes_ratio: {float(metrics['yes_ratio']) * 100:.2f}%")
    print(f"  TP/FP/TN/FN: {metrics['tp']}/{metrics['fp']}/{metrics['tn']}/{metrics['fn']}")
    if "native_agreement" in metrics:
        print(f"  native_agreement: {float(metrics['native_agreement']) * 100:.2f}%")
        print(f"  native_diff_count: {metrics['native_diff_count']}")
        print(f"  native_diff_indices: {metrics['native_diff_indices']}")


def _tail(path: Path, lines: int = 30) -> str:
    if not path.exists():
        return ""
    content = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(content[-lines:])


def _launch_shards(args: argparse.Namespace, forward_args: list[str]) -> list[Path]:
    gpus = _parse_gpus(args.gpus)
    shards = _split_work(args.offset, args.limit, len(gpus))
    run_root = Path(args.output_root).expanduser() / args.run_name
    shard_root = run_root / "pope" / "shards"
    log_root = run_root / "logs"
    shard_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)

    processes: list[tuple[subprocess.Popen[object], Path, Path, int]] = []
    shard_files: list[Path] = []
    for shard_idx, ((shard_offset, shard_limit), gpu) in enumerate(zip(shards, gpus)):
        shard_file = shard_root / f"shard_{shard_idx:03d}_offset_{shard_offset}_limit_{shard_limit}.jsonl"
        log_file = log_root / f"shard_{shard_idx:03d}.log"
        shard_files.append(shard_file)
        command = [
            args.python_executable,
            str(EVAL_ROOT / "run_inference.py"),
            "--dataset",
            "pope",
            "--pipeline",
            "single",
            "--output-root",
            str(Path(args.output_root).expanduser()),
            "--run-name",
            f"{args.run_name}_shard_{shard_idx:03d}",
            "--answers-file",
            str(shard_file),
            "--offset",
            str(shard_offset),
            "--limit",
            str(shard_limit),
            "--cuda-visible-devices",
            gpu,
            *forward_args,
        ]
        print("[parallel_pope_validate] launch:")
        print("  " + " ".join(command))
        if args.dry_run:
            continue
        log_handle = log_file.open("w", encoding="utf-8")
        process = subprocess.Popen(command, cwd=str(REPO_ROOT), stdout=log_handle, stderr=subprocess.STDOUT)
        processes.append((process, log_file, shard_file, shard_limit))

    if args.dry_run:
        return shard_files

    failed = []
    while processes:
        next_round = []
        for process, log_file, shard_file, shard_limit in processes:
            code = process.poll()
            if code is None:
                next_round.append((process, log_file, shard_file, shard_limit))
                continue
            if code != 0:
                failed.append((code, log_file))
            else:
                line_count = sum(1 for _ in shard_file.open("r", encoding="utf-8")) if shard_file.exists() else 0
                if line_count != shard_limit:
                    failed.append((code, log_file))
                    print(
                        f"[parallel_pope_validate] shard count mismatch: "
                        f"{shard_file} expected {shard_limit}, got {line_count}"
                    )
        if failed:
            for code, log_file in failed:
                print(f"[parallel_pope_validate] shard failed with code {code}: {log_file}")
                print(_tail(log_file))
            raise SystemExit(1)
        processes = next_round
        if processes:
            done = len(shard_files) - len(processes)
            print(f"[parallel_pope_validate] waiting: {done}/{len(shard_files)} shards finished")
            time.sleep(args.poll_interval)

    return shard_files


def _merge_and_score(args: argparse.Namespace, shard_files: list[Path]) -> None:
    run_root = Path(args.output_root).expanduser() / args.run_name
    output_file = Path(args.merged_file).expanduser() if args.merged_file else run_root / "pope" / "merged.jsonl"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as out:
        for shard_file in shard_files:
            out.write(shard_file.read_text(encoding="utf-8"))

    line_count = sum(1 for _ in output_file.open("r", encoding="utf-8"))
    if line_count != args.limit:
        raise ValueError(f"Merged result has {line_count} lines, expected {args.limit}: {output_file}")
    print(f"[parallel_pope_validate] merged: {output_file}")

    labels = _load_labels(Path(args.label_file).expanduser(), args.offset, args.limit)
    preds = _load_predictions(output_file)
    native = None
    native_path = Path(args.native_result_file).expanduser() if args.native_result_file else None
    if native_path and native_path.exists():
        native = _align_reference(_load_predictions(native_path), args.offset, args.limit, "native result")
    elif native_path:
        print(f"[parallel_pope_validate] native result not found, skip native agreement: {native_path}")
    metrics = _compute_metrics(preds, labels, native)
    metrics.update(
        {
            "offset": args.offset,
            "limit": args.limit,
            "merged_file": str(output_file),
            "label_file": str(Path(args.label_file).expanduser()),
            "native_result_file": str(native_path) if native_path else "",
        }
    )
    metrics_file = Path(args.metrics_file).expanduser() if args.metrics_file else output_file.with_suffix(".metrics.json")
    metrics_file.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _print_metrics(metrics)
    print(f"[parallel_pope_validate] metrics_file: {metrics_file}")


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="并行运行 POPE 400 条左右验证：多 GPU 分片推理、按顺序合并、计算 acc/native 一致率。",
    )
    parser.add_argument("--gpus", default="0", help="逗号分隔的 GPU id，例如 4,5,6,7。")
    parser.add_argument("--offset", type=int, default=0, help="POPE random 子集起始位置。")
    parser.add_argument("--limit", type=int, default=400, help="总验证样本数，会平均切到各 GPU。")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--merged-file", default=None)
    parser.add_argument("--metrics-file", default=None)
    parser.add_argument("--label-file", default=str(DEFAULT_LABEL_FILE))
    parser.add_argument("--native-result-file", default=str(DEFAULT_NATIVE_RESULT_FILE))
    parser.add_argument("--python-executable", default=sys.executable)
    parser.add_argument("--poll-interval", type=float, default=15.0)
    parser.add_argument("--dry-run", action="store_true")
    args, forward_args = parser.parse_known_args()
    _validate_forward_args(forward_args)
    return args, forward_args


def main() -> None:
    args, forward_args = parse_args()
    if not Path(args.label_file).expanduser().exists():
        raise FileNotFoundError(f"POPE label file not found: {args.label_file}")
    shard_files = _launch_shards(args, forward_args)
    if args.dry_run:
        return
    _merge_and_score(args, shard_files)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
