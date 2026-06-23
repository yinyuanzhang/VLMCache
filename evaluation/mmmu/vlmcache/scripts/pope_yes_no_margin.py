#!/usr/bin/env python3
"""Collect first-token yes/no logit margins for POPE Qwen2.5-VL runs."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from tqdm import tqdm


EVAL_ROOT = Path(__file__).resolve().parents[2]
if str(EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(EVAL_ROOT))

from dataset_utils import dump_image  # noqa: E402
from qwen2_vl.model import Qwen2VLChat  # noqa: E402
from vlmcache.cli import add_vlmcache_args, normalize_vlmcache_args  # noqa: E402
from vlmcache.config import CACHE_MODE_WRITE_ONLY, METHOD_NATIVE, METHOD_VLMCACHE  # noqa: E402
from vlmcache.runtime import build_qwen_chat_kwargs, finalize_qwen_chat_run  # noqa: E402


def read_pope_questions(question_file: Path, offset: int, limit: int | None) -> list[dict]:
    questions = []
    with question_file.open("r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            if item.get("category") == "random":
                questions.append(item)
    if offset:
        questions = questions[offset:]
    if limit is not None:
        questions = questions[:limit]
    return questions


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def first_token_ids(tokenizer, variants: list[str]) -> list[int]:
    ids = set()
    for text in variants:
        token_ids = tokenizer(text, add_special_tokens=False).input_ids
        if token_ids:
            ids.add(int(token_ids[0]))
    return sorted(ids)


def prepare_model_inputs(chat: Qwen2VLChat, message: list[dict], dataset: str):
    from qwen_vl_utils import process_vision_info

    messages = []
    if chat.system_prompt is not None:
        messages.append({"role": "system", "content": chat.system_prompt})
    messages.append({"role": "user", "content": chat._prepare_content(message, dataset=dataset)})

    text = chat.processor.apply_chat_template([messages], tokenize=False, add_generation_prompt=True)
    images, videos = process_vision_info([messages])

    forward_kwargs = {}
    target_detected = None
    target = None
    detected_classes: list[str] = []

    if chat.method_type == METHOD_NATIVE:
        inputs = chat.processor(text=text, images=images, videos=videos, padding=True, return_tensors="pt")
    elif chat.method_type == METHOD_VLMCACHE:
        if images:
            first_image = images[0]
            seg_debug_path = Path(
                os.environ.get(
                    "VLMCACHE_MARGIN_SEG_DEBUG_PATH",
                    "/data/yinyuan/output_finetune/tmp/vlmcache_margin_seg.png",
                )
            )
            seg_debug_path.parent.mkdir(parents=True, exist_ok=True)
            masks = chat._generate_and_process_mask(first_image, save_path=str(seg_debug_path))
            question = messages[-1]["content"][-1]["text"]
            target = chat._extract_pope_target_class(question)
            detected_set = getattr(chat.yolo_segmentor, "last_detected_classes", set())
            detected_classes = sorted(detected_set)
            target_detected = chat._target_class_detected(target, detected_set)
            chat._maybe_apply_query_aware_target_route(question)

            if masks:
                inputs, mask_inputs = chat.processor(
                    text=text,
                    images=images,
                    videos=videos,
                    masks=masks,
                    padding=True,
                    return_tensors="pt",
                )
                if mask_inputs and "pixel_values" in mask_inputs:
                    is_foreground_mask = (mask_inputs.pixel_values == 1).any(dim=1)
                    forward_kwargs["is_foreground_mask"] = is_foreground_mask
            else:
                inputs = chat.processor(text=text, images=images, videos=videos, padding=True, return_tensors="pt")
        else:
            inputs = chat.processor(text=text, images=images, videos=videos, padding=True, return_tensors="pt")
    else:
        raise ValueError(f"Unsupported method_type: {chat.method_type}")

    return inputs.to("cuda"), forward_kwargs, {
        "target": target,
        "target_detected": target_detected,
        "detected_classes": detected_classes,
    }


@torch.inference_mode()
def score_yes_no(chat: Qwen2VLChat, message: list[dict], dataset: str, yes_ids: list[int], no_ids: list[int]) -> dict:
    inputs, forward_kwargs, metadata = prepare_model_inputs(chat, message, dataset)
    outputs = chat.model(
        **inputs,
        use_cache=False,
        return_dict=True,
        **forward_kwargs,
    )
    logits = outputs.logits[0, -1].float()
    yes_logits = logits[yes_ids]
    no_logits = logits[no_ids]
    yes_logit = float(yes_logits.max().item())
    no_logit = float(no_logits.max().item())
    margin = yes_logit - no_logit
    pred = "yes" if margin >= 0 else "no"

    del outputs
    torch.cuda.empty_cache()
    return {
        "yes_logit": yes_logit,
        "no_logit": no_logit,
        "yes_no_margin": margin,
        "logit_pred": pred,
        **metadata,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--image-folder", type=Path, required=True)
    parser.add_argument("--question-file", type=Path, required=True)
    parser.add_argument("--output-file", type=Path, required=True)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=400)
    parser.add_argument("--cuda-visible-devices", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.001)
    parser.add_argument("--top-k", type=int, default=1)
    add_vlmcache_args(parser, default_dataset="pope")
    args = normalize_vlmcache_args(parser.parse_args())
    if args.offset < 0:
        raise ValueError("--offset must be >= 0")
    return args


def main() -> None:
    args = parse_args()
    if args.cuda_visible_devices is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.cuda_visible_devices)
    if args.cache_mode == CACHE_MODE_WRITE_ONLY:
        raise ValueError("Margin diagnostics are not meaningful for write_only.")

    questions = read_pope_questions(args.question_file, args.offset, args.limit)
    print(f"Selected POPE random questions: {len(questions)} (offset={args.offset}, limit={args.limit})")

    chat_kwargs = build_qwen_chat_kwargs(args)
    chat_kwargs.update(
        {
            "min_pixels": 576 * 28 * 28,
            "max_pixels": 5120 * 28 * 28,
            "max_new_tokens": args.max_new_tokens,
        }
    )
    chat = Qwen2VLChat(**chat_kwargs)

    def qwen_dump_image_wrapper(line_dict):
        return dump_image(line_dict, str(args.image_folder))

    chat.set_dump_image(qwen_dump_image_wrapper)

    tokenizer = chat.processor.tokenizer
    yes_ids = first_token_ids(tokenizer, ["Yes", "yes", " Yes", " yes"])
    no_ids = first_token_ids(tokenizer, ["No", "no", " No", " no"])
    print("yes token ids:", [(i, tokenizer.decode([i])) for i in yes_ids])
    print("no token ids:", [(i, tokenizer.decode([i])) for i in no_ids])

    rows = []
    try:
        for idx, q_line in enumerate(tqdm(questions, desc="Scoring yes/no margins")):
            global_idx = args.offset + idx
            qwen_input = {
                "image_path": str(args.image_folder / q_line["image"]),
                "question": q_line["text"],
                "task": "pope",
                "index": q_line["question_id"],
            }
            message = chat.build_prompt(qwen_input, dataset=args.dataset)
            scores = score_yes_no(chat, message, args.dataset, yes_ids, no_ids)
            rows.append(
                {
                    "idx": idx,
                    "global_idx": global_idx,
                    "question_id": q_line["question_id"],
                    "image": q_line["image"],
                    "question": q_line["text"].split("\n", 1)[0],
                    **scores,
                }
            )
    finally:
        finalize_qwen_chat_run(chat)

    write_jsonl(args.output_file, rows)
    print(f"Wrote margin diagnostics: {args.output_file}")


if __name__ == "__main__":
    main()
