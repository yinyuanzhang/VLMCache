#!/usr/bin/env python3
"""Evaluate Stage-1 visual-token distillation loss on fixed LLaVA samples."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
EVAL_ROOT = REPO_ROOT / "evaluation" / "mmmu"
for path in (PROJECT_ROOT, EVAL_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from qwen2_vl.qwen25vl.custom_qwen_generation import (  # noqa: E402
    CustomQwen2_5_VLForConditionalGeneration as VLMCacheQwen25VLForConditionalGeneration,
)
from qwen2_vl.qwen2vl.custom_qwen_generation import (  # noqa: E402
    CustomQwen2_VLForConditionalGeneration as VLMCacheQwen2VLForConditionalGeneration,
)
import qwenvl.data as data_registry  # noqa: E402
from qwenvl.data.data_qwen import make_supervised_data_module  # noqa: E402
from qwenvl.train.argument import DataArguments, ModelArguments  # noqa: E402
from qwenvl.train.train_qwen import (  # noqa: E402
    build_training_vlmcache_config,
    infer_model_type,
    load_image_processor,
    load_trainable_delta,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute VLMCache Stage-1 visual distill loss. This reuses the "
            "training read_only path and compares split-ViT visual tokens to "
            "native full-image ViT tokens."
        )
    )
    parser.add_argument("--model-name-or-path", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--dataset-use", default="llava")
    parser.add_argument("--llava-data-root", default=None)
    parser.add_argument("--llava-annotation-path", default=None)
    parser.add_argument("--llava-image-root", default=None)
    parser.add_argument("--yolo-model-path", default="/home/zyy/LLaVA/checkpoints/yolov/yolov8l-seg.pt")
    parser.add_argument("--delta-path", action="append", default=[], help="Stage-1 delta checkpoint. Repeatable.")
    parser.add_argument("--include-base", action="store_true", help="Evaluate the initialized, untrained adapter first.")
    parser.add_argument("--output", default=None, help="Optional JSON output path.")
    parser.add_argument("--max-batches", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-pixels", type=int, default=50176)
    parser.add_argument("--min-pixels", type=int, default=784)
    parser.add_argument("--model-max-length", type=int, default=8192)
    parser.add_argument("--mask-windows-granularity-size", type=int, default=4)
    parser.add_argument("--visual-exchange-layers", default="31")
    parser.add_argument("--visual-exchange-gate-init", type=float, default=0.1)
    parser.add_argument("--visual-exchange-init-source", default="vit_same")
    parser.add_argument("--visual-exchange-num-heads", type=int, default=16)
    parser.add_argument("--attn-implementation", default="flash_attention_2")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def maybe_set_llava_env(args: argparse.Namespace) -> None:
    if args.llava_data_root:
        os.environ["LLAVA_DATA_ROOT"] = args.llava_data_root
    if args.llava_annotation_path:
        os.environ["LLAVA_ANNOTATION_PATH"] = args.llava_annotation_path
    if args.llava_image_root:
        os.environ["LLAVA_IMAGE_ROOT"] = args.llava_image_root
    if args.llava_data_root or args.llava_annotation_path or args.llava_image_root:
        root = Path(os.environ.get("LLAVA_DATA_ROOT", args.llava_data_root or "/data/datasets/llava"))
        data_registry.data_dict["llava"] = {
            "annotation_path": os.environ.get("LLAVA_ANNOTATION_PATH", str(root / "llava_v1_5_mix665k.json")),
            "data_path": os.environ.get("LLAVA_IMAGE_ROOT", str(root)),
        }


def build_args(args: argparse.Namespace) -> tuple[ModelArguments, DataArguments]:
    model_args = ModelArguments(
        model_name_or_path=args.model_name_or_path,
        method_type="vlmcache",
        cache_mode="read_only",
        mask_windows_granularity_size=args.mask_windows_granularity_size,
        vlmcache_visual_exchange_enabled=True,
        vlmcache_visual_exchange_layers=args.visual_exchange_layers,
        vlmcache_visual_exchange_num_heads=args.visual_exchange_num_heads,
        vlmcache_visual_exchange_gate_init=args.visual_exchange_gate_init,
        vlmcache_visual_exchange_zero_init_output=True,
        vlmcache_visual_exchange_init_source=args.visual_exchange_init_source,
        vlmcache_visual_distill_enabled=True,
        vlmcache_visual_distill_weight=1.0,
        vlmcache_visual_distill_foreground_only=True,
        vlmcache_visual_distill_only=True,
    )
    data_args = DataArguments(
        dataset_use=args.dataset_use,
        data_flatten=False,
        max_pixels=args.max_pixels,
        min_pixels=args.min_pixels,
        train_yolo_model_path=args.yolo_model_path,
        yolo_model_path=args.yolo_model_path,
    )
    data_args.method_type = "vlmcache"
    data_args.use_image_segmentation = True
    data_args.model_type = infer_model_type(args.model_name_or_path)
    data_args.image_processor = load_image_processor(args.model_name_or_path, data_args.model_type)
    return model_args, data_args


def build_model(args: argparse.Namespace, model_args: ModelArguments, data_args: DataArguments) -> torch.nn.Module:
    custom_config = build_training_vlmcache_config(model_args)
    hf_config = AutoConfig.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    model_cls = (
        VLMCacheQwen25VLForConditionalGeneration
        if data_args.model_type == "qwen2.5vl"
        else VLMCacheQwen2VLForConditionalGeneration
    )
    model = model_cls.from_pretrained(
        args.model_name_or_path,
        my_cache_config=custom_config,
        config=hf_config,
        torch_dtype=torch.bfloat16,
        attn_implementation=args.attn_implementation,
        trust_remote_code=True,
    )
    if hasattr(model, "prepare_vlmcache_exchange_after_pretrained_load"):
        model.prepare_vlmcache_exchange_after_pretrained_load()
    model.config.use_cache = False
    return model


def move_batch(batch: dict, device: torch.device) -> dict:
    moved = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            moved[key] = value.to(device, non_blocking=True)
        else:
            moved[key] = value
    return moved


@torch.no_grad()
def evaluate_label(model: torch.nn.Module, loader: DataLoader, device: torch.device, max_batches: int) -> dict:
    model.train()
    losses_all = []
    losses_nonempty = []
    weighted_loss_sum = 0.0
    fg_token_count = 0
    total_tokens = 0
    total_samples = 0

    for batch_idx, batch in enumerate(loader):
        if batch_idx >= max_batches:
            break
        mask = batch.get("is_foreground_mask")
        fg_tokens = int(mask.sum().item()) if torch.is_tensor(mask) else 0
        mask_tokens = int(mask.numel()) if torch.is_tensor(mask) else 0
        batch = move_batch(batch, device)
        output = model(**batch, return_dict=True)
        loss = float(output.loss.detach().float().cpu().item())

        losses_all.append(loss)
        total_samples += int(batch["input_ids"].shape[0])
        total_tokens += mask_tokens
        if fg_tokens > 0:
            losses_nonempty.append(loss)
            weighted_loss_sum += loss * fg_tokens
            fg_token_count += fg_tokens

    mean_all = sum(losses_all) / len(losses_all) if losses_all else None
    mean_nonempty = sum(losses_nonempty) / len(losses_nonempty) if losses_nonempty else None
    weighted = weighted_loss_sum / fg_token_count if fg_token_count else None
    return {
        "batches": len(losses_all),
        "samples": total_samples,
        "foreground_tokens": fg_token_count,
        "mask_tokens": total_tokens,
        "foreground_token_ratio": (fg_token_count / total_tokens) if total_tokens else None,
        "mean_loss_per_batch_all": mean_all,
        "mean_loss_per_batch_nonempty": mean_nonempty,
        "foreground_token_weighted_loss": weighted,
    }


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    maybe_set_llava_env(args)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    device = torch.device(args.device if args.device != "cuda" else "cuda:0")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        model_max_length=args.model_max_length,
        padding_side="right",
        use_fast=False,
    )
    model_args, data_args = build_args(args)
    tokenizer.model_max_length = args.model_max_length

    data_module = make_supervised_data_module(
        tokenizer=tokenizer,
        data_args=data_args,
        training_args=SimpleNamespace(),
    )
    loader = DataLoader(
        data_module["train_dataset"],
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=data_module["data_collator"],
        pin_memory=(device.type == "cuda"),
    )

    model = build_model(args, model_args, data_args).to(device)
    labels_to_eval: list[tuple[str, str | None]] = []
    if args.include_base or not args.delta_path:
        labels_to_eval.append(("base_untrained_visual_exchange", None))
    for delta_path in args.delta_path:
        labels_to_eval.append((Path(delta_path).stem, delta_path))

    results = []
    for label, delta_path in labels_to_eval:
        if delta_path:
            load_trainable_delta(model, delta_path)
        metrics = evaluate_label(model, loader, device, args.max_batches)
        metrics.update({"label": label, "delta_path": delta_path})
        print(json.dumps(metrics, ensure_ascii=False, sort_keys=True), flush=True)
        results.append(metrics)

    payload = {
        "model_name_or_path": args.model_name_or_path,
        "dataset_use": args.dataset_use,
        "max_batches": args.max_batches,
        "batch_size": args.batch_size,
        "visual_exchange_layers": args.visual_exchange_layers,
        "visual_exchange_gate_init": args.visual_exchange_gate_init,
        "results": results,
    }
    if args.output:
        output_path = Path(args.output).expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
