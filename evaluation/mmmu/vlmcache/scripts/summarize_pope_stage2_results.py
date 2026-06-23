from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any


DEFAULT_OUTPUT_ROOT = Path("/data/yinyuan/output_finetune/inference_validation")
DEFAULT_RUN_NAME_PREFIX = "qwen25_stage2_ve31_llm_sft"


def _load_metrics(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} does not contain a JSON object")
    return payload


def _run_kind(run_name: str) -> tuple[int, str]:
    match = re.search(r"step-(\d{6})", run_name)
    if match:
        return int(match.group(1)), "delta"
    if "_native_" in run_name:
        return -1, "native"
    return 10**9, "unknown"


def _format_percent(value: Any) -> str:
    if value is None:
        return ""
    return f"{float(value) * 100:.2f}"


def collect_metrics(output_root: Path, run_name_prefix: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for metrics_path in sorted(output_root.glob(f"{run_name_prefix}*/pope/merged.metrics.json")):
        run_name = metrics_path.parents[1].name
        step, kind = _run_kind(run_name)
        metrics = _load_metrics(metrics_path)
        rows.append(
            {
                "kind": kind,
                "step": "" if step < 0 or step == 10**9 else step,
                "run_name": run_name,
                "count": metrics.get("count"),
                "accuracy": metrics.get("accuracy"),
                "accuracy_pct": _format_percent(metrics.get("accuracy")),
                "yes_ratio": metrics.get("yes_ratio"),
                "yes_ratio_pct": _format_percent(metrics.get("yes_ratio")),
                "native_agreement": metrics.get("native_agreement"),
                "native_agreement_pct": _format_percent(metrics.get("native_agreement")),
                "native_diff_count": metrics.get("native_diff_count"),
                "tp": metrics.get("tp"),
                "fp": metrics.get("fp"),
                "tn": metrics.get("tn"),
                "fn": metrics.get("fn"),
                "metrics_path": str(metrics_path),
            }
        )
    rows.sort(key=lambda row: (_run_kind(str(row["run_name"]))[0], str(row["run_name"])))
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "kind",
        "step",
        "run_name",
        "count",
        "accuracy_pct",
        "yes_ratio_pct",
        "native_agreement_pct",
        "native_diff_count",
        "tp",
        "fp",
        "tn",
        "fn",
        "metrics_path",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def write_json(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def print_table(rows: list[dict[str, Any]]) -> None:
    if not rows:
        print("No POPE metrics found.")
        return
    header = (
        "kind",
        "step",
        "acc%",
        "yes%",
        "native_agree%",
        "diff",
        "tp/fp/tn/fn",
        "run_name",
    )
    print("\t".join(header))
    for row in rows:
        confusion = f"{row.get('tp')}/{row.get('fp')}/{row.get('tn')}/{row.get('fn')}"
        print(
            "\t".join(
                [
                    str(row.get("kind", "")),
                    str(row.get("step", "")),
                    str(row.get("accuracy_pct", "")),
                    str(row.get("yes_ratio_pct", "")),
                    str(row.get("native_agreement_pct", "")),
                    str(row.get("native_diff_count", "")),
                    confusion,
                    str(row.get("run_name", "")),
                ]
            )
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize Stage2 POPE validation metrics.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--run-name-prefix", default=DEFAULT_RUN_NAME_PREFIX)
    parser.add_argument("--csv-out", type=Path)
    parser.add_argument("--json-out", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = collect_metrics(args.output_root.expanduser(), args.run_name_prefix)
    print_table(rows)
    if args.csv_out:
        write_csv(args.csv_out.expanduser(), rows)
        print(f"wrote_csv={args.csv_out}")
    if args.json_out:
        write_json(args.json_out.expanduser(), rows)
        print(f"wrote_json={args.json_out}")


if __name__ == "__main__":
    main()
