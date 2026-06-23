#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import median

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoConfig, AutoProcessor, AutoTokenizer


REPO_ROOT = Path(__file__).resolve().parents[4]
EVAL_ROOT = REPO_ROOT / "evaluation" / "mmmu"
sys.path.insert(0, str(EVAL_ROOT))

from qwen2_vl.qwen25vl.custom_qwen_vision_transformer import (  # noqa: E402
    CustomQwen2_5_VisionTransformerPretrainedModel,
)
from qwen2_vl.qwen25vl.custom_processor import CustomQwen2_5_VLProcessor  # noqa: E402
from qwen2_vl.yolo_segmentor import YOLOSegmentor  # noqa: E402


def parse_int_list(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def load_pope_random_questions(question_file: Path, offset: int, limit: int | None) -> list[dict]:
    questions = []
    with question_file.open() as f:
        for line in f:
            row = json.loads(line)
            if row.get("category", "random") == "random":
                questions.append(row)
    if offset:
        questions = questions[offset:]
    if limit is not None:
        questions = questions[:limit]
    return questions


def make_layout_helper(model_path: str) -> CustomQwen2_5_VisionTransformerPretrainedModel:
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    vision_config = config.vision_config
    helper = object.__new__(CustomQwen2_5_VisionTransformerPretrainedModel)
    helper.spatial_merge_size = int(vision_config.spatial_merge_size)
    helper.spatial_merge_unit = helper.spatial_merge_size * helper.spatial_merge_size
    helper.patch_size = int(vision_config.patch_size)
    helper.window_size = int(vision_config.window_size)
    helper.mask_windows_granularity_size = 4
    helper.vlmcache_halo_radius = 0
    return helper


def process_mask(processor, image: Image.Image, masks, question: str):
    messages = [
        [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": question},
                ],
            }
        ]
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs, mask_inputs = processor(
        text=text,
        images=[image],
        masks=masks,
        padding=True,
        return_tensors="pt",
    )
    is_foreground_mask = (mask_inputs.pixel_values == 1).any(dim=1)
    return inputs["image_grid_thw"], is_foreground_mask


def summarize(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    return sum(values) / len(values), median(values)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stat Qwen2.5-VL VLMCache mask granularity coverage on POPE.")
    parser.add_argument("--model-path", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument(
        "--question-file",
        type=Path,
        default=Path("/home/zyy/autodl-tmp/playground/data/eval/pope/coco/coco_pope_random.json"),
    )
    parser.add_argument(
        "--image-folder",
        type=Path,
        default=Path("/home/zyy/autodl-tmp/playground/data/eval/pope/val2014"),
    )
    parser.add_argument("--dataset", default="pope")
    parser.add_argument("--yolo-model-path", default=None)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=400)
    parser.add_argument("--granularities", default="1,2,4,8")
    parser.add_argument("--halos", default="0")
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-csv", type=Path, default=None)
    args = parser.parse_args()

    granularities = parse_int_list(args.granularities)
    halos = parse_int_list(args.halos)
    if not granularities:
        raise ValueError("--granularities must contain at least one integer")
    if not halos:
        raise ValueError("--halos must contain at least one integer")

    base_processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    processor = CustomQwen2_5_VLProcessor(
        image_processor=base_processor.image_processor,
        tokenizer=tokenizer,
        chat_template=tokenizer.chat_template,
    )
    segmentor = YOLOSegmentor(args.dataset, args.yolo_model_path)
    helper = make_layout_helper(args.model_path)
    questions = load_pope_random_questions(args.question_file, args.offset, args.limit)

    stats = {
        (granularity, halo): {
            "final_ratios": [],
            "fg_context_ratios": [],
            "full_context_count": 0,
            "samples": 0,
        }
        for granularity in granularities
        for halo in halos
    }

    for row in tqdm(questions, desc="mask stats"):
        image_path = args.image_folder / row["image"]
        image = Image.open(image_path).convert("RGB")
        masks = segmentor.generate_mask(image)
        image_grid_thw, is_foreground_mask = process_mask(processor, image, masks, row["text"])

        total_physical_tokens = int(is_foreground_mask.numel())
        total_logical_tokens = total_physical_tokens // helper.spatial_merge_unit

        for granularity in granularities:
            for halo in halos:
                helper.mask_windows_granularity_size = int(granularity)
                helper.vlmcache_halo_radius = int(halo)
                layout = helper.build_vlmcache_layout(
                    image_grid_thw,
                    is_foreground_mask,
                    torch.device("cpu"),
                )
                final_ratio = float(layout["final_is_foreground_mask"].sum().item()) / max(total_logical_tokens, 1)
                fg_context_ratio = float(layout["foreground_context_indices"].numel()) / max(total_physical_tokens, 1)
                bucket = stats[(granularity, halo)]
                bucket["final_ratios"].append(final_ratio)
                bucket["fg_context_ratios"].append(fg_context_ratio)
                bucket["full_context_count"] += int(fg_context_ratio >= 0.999999)
                bucket["samples"] += 1

    rows = []
    for granularity in granularities:
        for halo in halos:
            bucket = stats[(granularity, halo)]
            final_mean, final_median = summarize(bucket["final_ratios"])
            context_mean, context_median = summarize(bucket["fg_context_ratios"])
            rows.append(
                {
                    "granularity": granularity,
                    "halo": halo,
                    "samples": bucket["samples"],
                    "final_fg_mean": final_mean,
                    "final_fg_median": final_median,
                    "fg_context_mean": context_mean,
                    "fg_context_median": context_median,
                    "full_context_count": bucket["full_context_count"],
                }
            )

    print(
        "granularity\thalo\tfinal_fg_mean\tfinal_fg_median\t"
        "fg_context_mean\tfg_context_median\tfull_context_count/samples"
    )
    for row in rows:
        print(
            f"{row['granularity']}\t{row['halo']}\t"
            f"{row['final_fg_mean'] * 100:.2f}%\t{row['final_fg_median'] * 100:.2f}%\t"
            f"{row['fg_context_mean'] * 100:.2f}%\t{row['fg_context_median'] * 100:.2f}%\t"
            f"{row['full_context_count']}/{row['samples']}"
        )

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if args.output_csv:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.output_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
