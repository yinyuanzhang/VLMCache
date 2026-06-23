from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load_json_or_jsonl(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".jsonl":
        rows = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return [row for row in data if isinstance(row, dict) and "summary" not in row]
    if isinstance(data, dict):
        return [data]
    raise ValueError(f"Unsupported JSON payload: {path}")


def _extract_id(row: dict[str, Any]) -> str:
    for key in ("question_id", "id", "index"):
        if key in row:
            return str(row[key])
    raise KeyError(f"Cannot find sample id in row keys={sorted(row)}")


def _extract_text(row: dict[str, Any]) -> str:
    for key in ("text", "llm_output", "answer", "prediction"):
        if key in row:
            return str(row[key]).strip()
    raise KeyError(f"Cannot find model output in row keys={sorted(row)}")


def _to_map(path: Path) -> dict[str, str]:
    rows = _load_json_or_jsonl(path)
    result = {}
    for row in rows:
        result[_extract_id(row)] = _extract_text(row)
    return result


def compare_outputs(before_path: Path, after_path: Path, expected_count: int | None = None) -> dict[str, Any]:
    before = _to_map(before_path)
    after = _to_map(after_path)

    shared_ids = sorted(set(before) & set(after))
    before_only = sorted(set(before) - set(after))
    after_only = sorted(set(after) - set(before))
    mismatches = [
        {
            "question_id": sample_id,
            "before": before[sample_id],
            "after": after[sample_id],
        }
        for sample_id in shared_ids
        if before[sample_id] != after[sample_id]
    ]

    summary = {
        "before_count": len(before),
        "after_count": len(after),
        "expected_count": expected_count,
        "shared_count": len(shared_ids),
        "before_only_count": len(before_only),
        "after_only_count": len(after_only),
        "mismatch_count": len(mismatches),
        "expected_count_matched": (
            True
            if expected_count is None
            else len(before) == expected_count and len(after) == expected_count
        ),
        "before_only": before_only[:20],
        "after_only": after_only[:20],
        "mismatches": mismatches[:20],
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare 100-sample refactor smoke outputs.")
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--expected-count", type=int, default=None)
    parser.add_argument("--summary-file", type=Path, default=None)
    args = parser.parse_args()

    summary = compare_outputs(args.before, args.after, expected_count=args.expected_count)
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    print(text)
    if args.summary_file is not None:
        args.summary_file.parent.mkdir(parents=True, exist_ok=True)
        args.summary_file.write_text(text + "\n", encoding="utf-8")

    if (
        not summary["expected_count_matched"]
        or summary["before_only_count"]
        or summary["after_only_count"]
        or summary["mismatch_count"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
