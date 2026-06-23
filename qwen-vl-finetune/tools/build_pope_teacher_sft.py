#!/usr/bin/env python3
"""Build Qwen SFT data from POPE questions and native teacher answers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
        f.write("\n")


def normalize_answer(answer: str) -> str:
    text = str(answer).strip()
    if not text:
        raise ValueError("empty teacher answer")
    return text


def load_pope_questions(question_file: Path, category: str, offset: int, limit: int | None) -> list[dict]:
    questions = [
        row for row in read_jsonl(question_file)
        if not category or row.get("category") == category
    ]
    if offset:
        questions = questions[offset:]
    if limit is not None:
        questions = questions[:limit]
    return questions


def load_teacher_answers(answer_file: Path, answer_field: str) -> dict[int, dict]:
    answers = {}
    for row in read_jsonl(answer_file):
        question_id = int(row["question_id"])
        if question_id in answers:
            raise ValueError(f"duplicate teacher answer for question_id={question_id}")
        if answer_field not in row:
            raise ValueError(f"{answer_file} row for question_id={question_id} lacks {answer_field!r}")
        answers[question_id] = row
    return answers


def normalize_yes_no(text: str) -> str:
    answer = str(text or "")
    if "." in answer:
        answer = answer.split(".")[0]
    answer = answer.replace(",", "")
    words = answer.split(" ")
    return "no" if ("No" in words or "not" in words or "no" in words) else "yes"


def load_target_detection_filter(path: Path, mode: str) -> set[int]:
    allowed = set()
    rows = read_jsonl(path)
    for row in rows:
        if "question_id" not in row:
            raise ValueError(f"{path} row lacks 'question_id': {row}")
        question_id = int(row["question_id"])
        target_detected = bool(row.get("target_detected", False))
        if mode == "target_detected" and target_detected:
            allowed.add(question_id)
        elif mode == "target_miss" and not target_detected:
            allowed.add(question_id)
    return allowed


def load_prediction_filter(path: Path, mode: str) -> set[int]:
    allowed = set()
    for row in read_jsonl(path):
        if "question_id" not in row:
            raise ValueError(f"{path} row lacks 'question_id': {row}")
        pred = normalize_yes_no(row.get("text", ""))
        if pred == mode:
            allowed.add(int(row["question_id"]))
    return allowed


def load_margin_filter(path: Path, mode: str, threshold: float, require_target_miss: bool) -> set[int]:
    if threshold < 0:
        raise ValueError("--margin-threshold must be >= 0")

    allowed = set()
    for row in read_jsonl(path):
        if "question_id" not in row:
            raise ValueError(f"{path} row lacks 'question_id': {row}")
        if "yes_no_margin" not in row:
            raise ValueError(f"{path} row lacks 'yes_no_margin': {row}")
        if require_target_miss and bool(row.get("target_detected", False)):
            continue

        margin = abs(float(row["yes_no_margin"]))
        if mode == "low" and margin < threshold:
            allowed.add(int(row["question_id"]))
        elif mode == "high" and margin >= threshold:
            allowed.add(int(row["question_id"]))
    return allowed


def filter_questions(
    questions: list[dict],
    target_detection_file: Path | None,
    target_detection_mode: str,
    prediction_file: Path | None,
    prediction_mode: str,
    margin_file: Path | None,
    margin_mode: str,
    margin_threshold: float,
    margin_require_target_miss: bool,
) -> list[dict]:
    allowed_sets: list[set[int]] = []
    if target_detection_file and target_detection_mode != "all":
        allowed_sets.append(load_target_detection_filter(target_detection_file, target_detection_mode))
    if prediction_file and prediction_mode != "all":
        allowed_sets.append(load_prediction_filter(prediction_file, prediction_mode))
    if margin_mode != "all":
        if not margin_file:
            raise ValueError("--margin-file is required when --margin-mode is not all")
        allowed_sets.append(
            load_margin_filter(
                margin_file,
                margin_mode,
                margin_threshold,
                require_target_miss=margin_require_target_miss,
            )
        )
    if not allowed_sets:
        return questions

    filtered = []
    for question in questions:
        question_id = int(question["question_id"])
        if all(question_id in allowed for allowed in allowed_sets):
            filtered.append(question)
    return filtered


def build_sft_rows(
    questions: list[dict],
    answers: dict[int, dict],
    answer_field: str,
    image_root: Path | None,
    strict_prompt: bool,
) -> list[dict]:
    rows = []
    missing = []
    for question in questions:
        question_id = int(question["question_id"])
        answer = answers.get(question_id)
        if answer is None:
            missing.append(question_id)
            continue

        prompt = question["text"].strip()
        teacher_prompt = str(answer.get("prompt", "")).strip()
        if strict_prompt and teacher_prompt and teacher_prompt != prompt:
            raise ValueError(
                f"prompt mismatch for question_id={question_id}: "
                f"question_file={prompt!r}, teacher_answers={teacher_prompt!r}"
            )

        image = question["image"]
        if image_root is not None and not (image_root / image).exists():
            raise FileNotFoundError(f"missing image for question_id={question_id}: {image_root / image}")

        rows.append(
            {
                "id": str(question_id),
                "image": image,
                "conversations": [
                    {"from": "human", "value": f"{prompt}\n<image>"},
                    {"from": "gpt", "value": normalize_answer(answer[answer_field])},
                ],
                "metadata": {
                    "dataset": "pope",
                    "category": question.get("category"),
                    "teacher_model": answer.get("model_id", "native"),
                },
            }
        )

    if missing:
        preview = ", ".join(str(x) for x in missing[:10])
        raise ValueError(f"missing {len(missing)} teacher answers, first ids: {preview}")
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question-file", type=Path, required=True)
    parser.add_argument("--teacher-answers", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--write-question-slice", type=Path)
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--category", default="random")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--answer-field", default="text")
    parser.add_argument("--target-detection-file", type=Path)
    parser.add_argument(
        "--target-detection-mode",
        choices=["all", "target_detected", "target_miss"],
        default="all",
    )
    parser.add_argument("--prediction-file", type=Path)
    parser.add_argument("--prediction-mode", choices=["all", "yes", "no"], default="all")
    parser.add_argument("--margin-file", type=Path)
    parser.add_argument("--margin-mode", choices=["all", "low", "high"], default="all")
    parser.add_argument("--margin-threshold", type=float, default=1.0)
    parser.add_argument(
        "--margin-require-target-miss",
        action="store_true",
        help="Only keep margin-filtered rows whose POPE target was not detected by YOLO.",
    )
    parser.add_argument("--no-strict-prompt", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    questions = load_pope_questions(args.question_file, args.category, args.offset, args.limit)
    if not questions:
        raise ValueError("selected 0 POPE questions")
    questions = filter_questions(
        questions,
        args.target_detection_file,
        args.target_detection_mode,
        args.prediction_file,
        args.prediction_mode,
        args.margin_file,
        args.margin_mode,
        args.margin_threshold,
        args.margin_require_target_miss,
    )
    if not questions:
        raise ValueError("selected 0 POPE questions after filters")

    if args.write_question_slice:
        write_jsonl(args.write_question_slice, questions)
        print(f"Wrote question slice: {args.write_question_slice} ({len(questions)} rows)")

    if args.teacher_answers:
        if not args.output:
            raise ValueError("--output is required when --teacher-answers is set")
        answers = load_teacher_answers(args.teacher_answers, args.answer_field)
        rows = build_sft_rows(
            questions,
            answers,
            args.answer_field,
            args.image_root,
            strict_prompt=not args.no_strict_prompt,
        )
        yes = sum(row["conversations"][1]["value"].strip().lower().startswith("yes") for row in rows)
        write_json(args.output, rows)
        print(f"Wrote SFT data: {args.output} ({len(rows)} rows, yes_ratio={yes / len(rows):.4f})")
    elif not args.write_question_slice:
        raise ValueError("nothing to do: set --teacher-answers and/or --write-question-slice")


if __name__ == "__main__":
    main()
