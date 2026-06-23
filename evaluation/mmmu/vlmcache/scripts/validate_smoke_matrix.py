from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_ROOT = SCRIPT_DIR.parents[1]
if str(EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(EVAL_ROOT))

from vlmcache.compare_outputs import compare_outputs  # noqa: E402


@dataclass(frozen=True)
class SmokeCase:
    model: str
    dataset: str
    method_mode: str
    before: str
    after: str
    expected_count: int
    expected_mismatch_count: int
    note: str


SMOKE_CASES = [
    SmokeCase(
        "Qwen2.5-VL-3B",
        "pope",
        "native/read_only",
        "before/pope/native_read_only.jsonl",
        "after/pope/native_read_only.jsonl",
        100,
        0,
        "原生路径一致",
    ),
    SmokeCase(
        "Qwen2.5-VL-3B",
        "pope",
        "vlmcache/read_only",
        "before/pope/vlmcache_read_only.jsonl",
        "after/pope/vlmcache_read_only.jsonl",
        100,
        0,
        "worst-case 双流 ViT 一致",
    ),
    SmokeCase(
        "Qwen2.5-VL-3B",
        "android_control",
        "native/read_only",
        "before/android_control/native_read_only.jsonl",
        "after/android_control/native_read_only.jsonl",
        100,
        0,
        "原生路径一致",
    ),
    SmokeCase(
        "Qwen2.5-VL-3B",
        "android_control",
        "vlmcache/read_only",
        "before/android_control/vlmcache_read_only.jsonl",
        "after/android_control/vlmcache_read_only.jsonl",
        100,
        0,
        "使用 GUI detector",
    ),
    SmokeCase(
        "Qwen2.5-VL-3B",
        "finegym",
        "native/read_only",
        "before_finegym/finegym/native_read_only.json",
        "after_finegym/finegym/native_read_only.json",
        100,
        0,
        "原生路径一致",
    ),
    SmokeCase(
        "Qwen2.5-VL-3B",
        "finegym",
        "vlmcache/read_load",
        "before_finegym/finegym/vlmcache_read_load.json",
        "after_finegym/finegym/vlmcache_read_load.json",
        100,
        3,
        "新实现命中后真正只重算前景 ViT",
    ),
    SmokeCase(
        "Qwen2-VL-2B",
        "pope",
        "native/read_only",
        "qwen2_before_full/pope/native_read_only.jsonl",
        "qwen2_after_full/pope/native_read_only.jsonl",
        100,
        0,
        "原生路径一致",
    ),
    SmokeCase(
        "Qwen2-VL-2B",
        "pope",
        "vlmcache/read_only",
        "qwen2_before_full/pope/vlmcache_read_only.jsonl",
        "qwen2_after_full/pope/vlmcache_read_only.jsonl",
        100,
        0,
        "worst-case 双流 ViT 一致",
    ),
    SmokeCase(
        "Qwen2-VL-2B",
        "android_control",
        "native/read_only",
        "qwen2_before_full/android_control/native_read_only.jsonl",
        "qwen2_after_full/android_control/native_read_only.jsonl",
        100,
        0,
        "原生路径一致",
    ),
    SmokeCase(
        "Qwen2-VL-2B",
        "android_control",
        "vlmcache/read_only",
        "qwen2_before_full/android_control/vlmcache_read_only.jsonl",
        "qwen2_after_full/android_control/vlmcache_read_only.jsonl",
        100,
        0,
        "使用 GUI detector",
    ),
    SmokeCase(
        "Qwen2-VL-2B",
        "finegym",
        "native/read_only",
        "qwen2_before_full/finegym/native_read_only.json",
        "qwen2_after_full/finegym/native_read_only.json",
        100,
        0,
        "原生路径一致",
    ),
    SmokeCase(
        "Qwen2-VL-2B",
        "finegym",
        "vlmcache/read_only",
        "qwen2_before_full/finegym/vlmcache_read_only.json",
        "qwen2_after_full/finegym/vlmcache_read_only.json",
        100,
        16,
        "旧 FineGym 会把 read_only 隐式改成 read_load",
    ),
]


def _case_matches(case: SmokeCase, datasets: set[str] | None, models: set[str] | None) -> bool:
    if datasets is not None and case.dataset not in datasets:
        return False
    if models is not None and case.model not in models:
        return False
    return True


def _validate_case(smoke_root: Path, case: SmokeCase) -> dict[str, Any]:
    before_path = smoke_root / case.before
    after_path = smoke_root / case.after
    if not before_path.exists() or not after_path.exists():
        return {
            **asdict(case),
            "status": "missing",
            "before_path": str(before_path),
            "after_path": str(after_path),
            "missing_before": not before_path.exists(),
            "missing_after": not after_path.exists(),
        }

    summary = compare_outputs(before_path, after_path, expected_count=case.expected_count)
    status = "pass"
    if (
        not summary["expected_count_matched"]
        or summary["before_only_count"]
        or summary["after_only_count"]
        or summary["mismatch_count"] != case.expected_mismatch_count
    ):
        status = "fail"

    return {
        **asdict(case),
        "status": status,
        "before_path": str(before_path),
        "after_path": str(after_path),
        **summary,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate the recorded VLMCache before/after smoke matrix.")
    parser.add_argument(
        "--smoke-root",
        type=Path,
        default=EVAL_ROOT / "vlmcache_runs" / "smoke_100",
        help="包含 before/after/qwen2_before_full 等目录的 smoke 根目录。",
    )
    parser.add_argument("--summary-file", type=Path, default=None)
    parser.add_argument("--dataset", action="append", choices=["pope", "finegym", "android_control"])
    parser.add_argument("--model", action="append", choices=["Qwen2.5-VL-3B", "Qwen2-VL-2B"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    datasets = set(args.dataset) if args.dataset else None
    models = set(args.model) if args.model else None
    selected_cases = [case for case in SMOKE_CASES if _case_matches(case, datasets, models)]

    results = [_validate_case(args.smoke_root, case) for case in selected_cases]
    summary = {
        "smoke_root": str(args.smoke_root),
        "case_count": len(results),
        "pass_count": sum(result["status"] == "pass" for result in results),
        "fail_count": sum(result["status"] == "fail" for result in results),
        "missing_count": sum(result["status"] == "missing" for result in results),
        "results": results,
    }

    text = json.dumps(summary, ensure_ascii=False, indent=2)
    print(text)
    if args.summary_file is not None:
        args.summary_file.parent.mkdir(parents=True, exist_ok=True)
        args.summary_file.write_text(text + "\n", encoding="utf-8")

    if summary["fail_count"] or summary["missing_count"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
