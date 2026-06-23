from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from vlmcache.config import (
    CACHE_MODE_READ_LOAD,
    CACHE_MODE_READ_ONLY,
    CACHE_MODE_WRITE_ONLY,
    METHOD_NATIVE,
    METHOD_VLMCACHE,
    VLMCACHE_ABLATION_CURRENT,
    normalize_cache_mode,
    normalize_dataset_name,
    normalize_method_type,
    normalize_vlmcache_ablation_mode,
    resolve_yolo_model_path,
    resolve_cache_root,
)


EVAL_ROOT = Path(__file__).resolve().parent
REPO_ROOT = EVAL_ROOT.parents[1]


MODEL_ALIASES = {
    "qwen25": "Qwen/Qwen2.5-VL-3B-Instruct",
    "qwen2.5": "Qwen/Qwen2.5-VL-3B-Instruct",
    "qwen2_5": "Qwen/Qwen2.5-VL-3B-Instruct",
    "qwen2": "Qwen/Qwen2-VL-2B-Instruct",
}


@dataclass(frozen=True)
class DatasetPaths:
    entrypoint: str
    default_output_ext: str
    default_image_root: Path
    default_write_image_root: Path | None = None
    question_file: Path | None = None
    annotation_dir: Path | None = None
    val_element_txt: Path | None = None
    categories_txt: Path | None = None
    set_categories_txt: Path | None = None
    eval_file: Path | None = None


def _home_path(*parts: str) -> Path:
    return Path.home().joinpath(*parts)


DEFAULT_DATASETS = {
    "pope": DatasetPaths(
        entrypoint="pope_inference.py",
        default_output_ext=".jsonl",
        default_image_root=_home_path("autodl-tmp", "playground", "data", "eval", "pope", "val2014"),
        default_write_image_root=_home_path("autodl-tmp", "playground", "data", "eval", "pope", "val2014_bagle"),
        question_file=_home_path("autodl-tmp", "playground", "data", "eval", "pope", "llava_pope_test.jsonl"),
        annotation_dir=_home_path("autodl-tmp", "playground", "data", "eval", "pope", "coco"),
    ),
    "finegym": DatasetPaths(
        entrypoint="finegym_inference.py",
        default_output_ext=".json",
        default_image_root=EVAL_ROOT / "fineGym" / "extracted_frames",
        val_element_txt=EVAL_ROOT / "fineGym" / "gym99_val_element.txt",
        categories_txt=EVAL_ROOT / "fineGym" / "gym99_categories.txt",
        set_categories_txt=EVAL_ROOT / "fineGym" / "set_categories.txt",
    ),
    "android_control": DatasetPaths(
        entrypoint="android_control_inference.py",
        default_output_ext=".jsonl",
        default_image_root=Path("/home/zyy/AndroidControl/android_control_images1"),
        default_write_image_root=Path("/home/zyy/AndroidControl/android_control_images2"),
        eval_file=Path("/home/zyy/AndroidControl/android_control_test.json"),
    ),
}


def _as_cli_path(path: Path | str | None) -> str:
    if path is None:
        raise ValueError("Internal error: required path is None")
    return str(Path(path).expanduser())


def _model_path(args: argparse.Namespace) -> str:
    if args.model_path:
        return args.model_path
    key = args.model.lower()
    if key not in MODEL_ALIASES:
        valid = ", ".join(sorted(MODEL_ALIASES))
        raise ValueError(f"Unknown model alias: {args.model}. Valid aliases: {valid}")
    return MODEL_ALIASES[key]


def _model_label(model_path: str) -> str:
    return model_path.rstrip("/").split("/")[-1]


def _answers_file(args: argparse.Namespace, stage: str, threshold: float | None = None) -> Path:
    if args.answers_file and stage == "single":
        return Path(args.answers_file).expanduser()

    model_label = _model_label(_model_path(args))
    run_parts = [args.dataset, model_label, args.method_type]
    if args.method_type == METHOD_VLMCACHE:
        effective_cache_mode = args.cache_mode if stage == "single" else stage
        run_parts.append(effective_cache_mode)
        if args.is_flexible_route and effective_cache_mode == CACHE_MODE_READ_LOAD:
            run_parts.append("flexible")
        if args.vlmcache_ablation_mode != VLMCACHE_ABLATION_CURRENT:
            run_parts.append(args.vlmcache_ablation_mode)
        if args.vlmcache_halo_radius > 0:
            run_parts.append(f"halo_{args.vlmcache_halo_radius}")
        if getattr(args, "vlmcache_query_aware_target_route", False):
            run_parts.append("targetroute")
        if getattr(args, "vlmcache_low_margin_route", False):
            run_parts.append("lowmargin")
            run_parts.append(f"t_{args.vlmcache_low_margin_threshold:g}")
            run_parts.append(args.vlmcache_low_margin_fallback)
        if getattr(args, "vlmcache_exchange", False):
            run_parts.append("exchange")
            run_parts.append(f"heads_{args.vlmcache_exchange_num_heads}")
            if args.vlmcache_exchange_checkpoint_path:
                run_parts.append("adapter")
            if args.vlmcache_exchange_init_source not in {"", "random", "none"}:
                run_parts.append(args.vlmcache_exchange_init_source.replace(":", "_"))
            if args.vlmcache_exchange_zero_init_output:
                run_parts.append("zeroinit")
            if args.vlmcache_exchange_gate_init != 0.0:
                run_parts.append(f"gate_{args.vlmcache_exchange_gate_init:g}")
            if args.vlmcache_exchange_max_bg_tokens > 0:
                run_parts.append(f"maxbg_{args.vlmcache_exchange_max_bg_tokens}")
        if getattr(args, "vlmcache_visual_refine", False):
            run_parts.append("visualrefine")
            run_parts.append(args.vlmcache_visual_refine_init_source.replace("_block", ""))
            if args.vlmcache_visual_refine_gate_init != 0.1:
                run_parts.append(f"vgate_{args.vlmcache_visual_refine_gate_init:g}")
        if getattr(args, "vlmcache_visual_exchange", False):
            run_parts.append("visualexchange")
            run_parts.append(args.vlmcache_visual_exchange_layers.replace(":", "_").replace(",", "_"))
            run_parts.append(args.vlmcache_visual_exchange_init_source.replace(":", "_"))
            if args.vlmcache_visual_exchange_gate_init != 0.0:
                run_parts.append(f"vxgate_{args.vlmcache_visual_exchange_gate_init:g}")
        if getattr(args, "vlmcache_trainable_delta_path", None):
            run_parts.append("delta")
        run_parts.append(args.query_key_extractor_type)
        run_parts.append(f"window_{args.mask_windows_granularity_size}")
        run_parts.append(args.pooling_type)
        if threshold is None and effective_cache_mode == CACHE_MODE_READ_LOAD:
            threshold = args.similarity_threshold
        if threshold is not None:
            run_parts.append(f"threshold_{threshold:g}")
    else:
        run_parts.append(CACHE_MODE_READ_ONLY)

    filename = "_".join(run_parts) + DEFAULT_DATASETS[args.dataset].default_output_ext
    return Path(args.output_root).expanduser() / args.run_name / args.dataset / filename


def _base_common_args(args: argparse.Namespace, answers_file: Path, image_root: Path, cache_mode: str, threshold: float) -> list[str]:
    method = args.method_type
    command = [
        sys.executable,
        DEFAULT_DATASETS[args.dataset].entrypoint,
        "--model-path",
        _model_path(args),
        "--answers-file",
        str(answers_file),
        "--temperature",
        str(args.temperature),
        "--dataset",
        args.dataset,
        "--method-type",
        method,
        "--cache-mode",
        cache_mode,
    ]

    if method == METHOD_VLMCACHE:
        command.extend(
            [
                "--yolo-model-path",
                resolve_yolo_model_path(args.dataset, args.yolo_model_path),
                "--query-key-extractor-type",
                args.query_key_extractor_type,
                "--pooling-type",
                args.pooling_type,
                "--similarity-threshold",
                str(threshold),
                "--mask-windows-granularity-size",
                str(args.mask_windows_granularity_size),
                "--vlmcache-ablation-mode",
                args.vlmcache_ablation_mode,
                "--vlmcache-halo-radius",
                str(args.vlmcache_halo_radius),
                "--cache-root",
                str(resolve_cache_root(args.cache_root)),
                "--use-image-segmentation",
            ]
        )
        if args.vlmcache_exchange:
            command.extend(
                [
                    "--vlmcache-exchange",
                    "--vlmcache-exchange-num-heads",
                    str(args.vlmcache_exchange_num_heads),
                    "--vlmcache-exchange-dropout",
                    str(args.vlmcache_exchange_dropout),
                    "--vlmcache-exchange-gate-init",
                    str(args.vlmcache_exchange_gate_init),
                    "--vlmcache-exchange-max-bg-tokens",
                    str(args.vlmcache_exchange_max_bg_tokens),
                    "--vlmcache-exchange-init-source",
                    args.vlmcache_exchange_init_source,
                ]
            )
            if args.vlmcache_exchange_zero_init_output:
                command.append("--vlmcache-exchange-zero-init-output")
            if args.vlmcache_exchange_checkpoint_path:
                command.extend(
                    [
                        "--vlmcache-exchange-checkpoint-path",
                        str(Path(args.vlmcache_exchange_checkpoint_path).expanduser()),
                    ]
                )
        if args.vlmcache_visual_refine:
            command.extend(
                [
                    "--vlmcache-visual-refine",
                    "--vlmcache-visual-refine-gate-init",
                    str(args.vlmcache_visual_refine_gate_init),
                    "--vlmcache-visual-refine-init-source",
                    args.vlmcache_visual_refine_init_source,
                ]
            )
        if args.vlmcache_visual_exchange:
            command.extend(
                [
                    "--vlmcache-visual-exchange",
                    "--vlmcache-visual-exchange-layers",
                    args.vlmcache_visual_exchange_layers,
                    "--vlmcache-visual-exchange-num-heads",
                    str(args.vlmcache_visual_exchange_num_heads),
                    "--vlmcache-visual-exchange-dropout",
                    str(args.vlmcache_visual_exchange_dropout),
                    "--vlmcache-visual-exchange-gate-init",
                    str(args.vlmcache_visual_exchange_gate_init),
                    "--vlmcache-visual-exchange-max-bg-tokens",
                    str(args.vlmcache_visual_exchange_max_bg_tokens),
                    "--vlmcache-visual-exchange-init-source",
                    args.vlmcache_visual_exchange_init_source,
                ]
            )
            if args.vlmcache_visual_exchange_zero_init_output:
                command.append("--vlmcache-visual-exchange-zero-init-output")
        if args.vlmcache_trainable_delta_path:
            command.extend(
                [
                    "--vlmcache-trainable-delta-path",
                    str(Path(args.vlmcache_trainable_delta_path).expanduser()),
                ]
            )
        if args.use_lightweight_query_key:
            command.append("--use-lightweight-query-key")
        else:
            command.append("--no-use-lightweight-query-key")
        if args.is_flexible_route and cache_mode == CACHE_MODE_READ_LOAD:
            command.append("--is-flexible-route")
        if getattr(args, "vlmcache_query_aware_target_route", False):
            command.append("--vlmcache-query-aware-target-route")
        if getattr(args, "vlmcache_low_margin_route", False):
            command.extend(
                [
                    "--vlmcache-low-margin-route",
                    "--vlmcache-low-margin-threshold",
                    str(args.vlmcache_low_margin_threshold),
                    "--vlmcache-low-margin-fallback",
                    args.vlmcache_low_margin_fallback,
                ]
            )

    if args.dataset == "pope":
        spec = DEFAULT_DATASETS["pope"]
        if args.offset:
            command.extend(["--offset", str(args.offset)])
        if args.limit is not None:
            command.extend(["--limit", str(args.limit)])
        command.extend(
            [
                "--image-folder",
                str(image_root),
                "--question-file",
                _as_cli_path(args.question_file or spec.question_file),
                "--top-p",
                str(args.top_p),
                "--top-k",
                str(args.top_k),
                "--max-new-tokens",
                str(_max_new_tokens(args)),
            ]
        )
    elif args.dataset == "finegym":
        if args.limit is not None:
            command.extend(["--limit", str(args.limit)])
        spec = DEFAULT_DATASETS["finegym"]
        command.extend(
            [
                "--image-folder",
                str(image_root),
                "--val-element-txt",
                _as_cli_path(args.val_element_txt or spec.val_element_txt),
                "--categories-txt",
                _as_cli_path(args.categories_txt or spec.categories_txt),
                "--set-categories-txt",
                _as_cli_path(args.set_categories_txt or spec.set_categories_txt),
                "--n-frames",
                str(args.n_frames),
            ]
        )
    elif args.dataset == "android_control":
        if args.limit is not None:
            command.extend(["--limit", str(args.limit)])
        spec = DEFAULT_DATASETS["android_control"]
        command.extend(
            [
                "--eval-file",
                _as_cli_path(args.eval_file or spec.eval_file),
                "--image-root",
                str(image_root),
                "--output-dir",
                str(Path(args.output_root).expanduser() / args.run_name),
                "--eval-type",
                args.android_eval_type,
                "--max-new-tokens",
                str(_max_new_tokens(args)),
                "--seed",
                str(args.seed),
            ]
        )
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")

    return command


def _max_new_tokens(args: argparse.Namespace) -> int:
    if args.max_new_tokens is not None:
        return args.max_new_tokens
    return 4096 if args.dataset == "android_control" else 128


def _run_command(command: list[str], args: argparse.Namespace) -> None:
    print("\n[run_inference] command:")
    print(" ".join(shlex.quote(part) for part in command))
    if args.dry_run:
        return

    env = os.environ.copy()
    if args.cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices

    subprocess.run(command, cwd=EVAL_ROOT, env=env, check=True)


def _run_pope_eval(args: argparse.Namespace, answers_file: Path) -> None:
    if args.dataset != "pope" or not args.run_eval:
        return

    spec = DEFAULT_DATASETS["pope"]
    command = [
        sys.executable,
        "eval_pope.py",
        "--annotation-dir",
        _as_cli_path(args.annotation_dir or spec.annotation_dir),
        "--question-file",
        _as_cli_path(args.question_file or spec.question_file),
        "--result-file",
        str(answers_file),
    ]
    _run_command(command, args)


def _image_root_for(args: argparse.Namespace, cache_mode: str) -> Path:
    spec = DEFAULT_DATASETS[args.dataset]
    if cache_mode == CACHE_MODE_WRITE_ONLY:
        candidate = args.write_image_root or spec.default_write_image_root or args.image_root
    else:
        candidate = args.image_root or spec.default_image_root
    return Path(candidate).expanduser()


def run_single(args: argparse.Namespace) -> None:
    image_root = _image_root_for(args, args.cache_mode)
    answers_file = _answers_file(args, "single")
    answers_file.parent.mkdir(parents=True, exist_ok=True)
    command = _base_common_args(args, answers_file, image_root, args.cache_mode, args.similarity_threshold)
    _run_command(command, args)
    _run_pope_eval(args, answers_file)


def run_write_then_read(args: argparse.Namespace) -> None:
    if args.method_type != METHOD_VLMCACHE:
        raise ValueError("--pipeline write_then_read only supports --method-type vlmcache")

    write_answers = _answers_file(args, "write_only")
    write_answers.parent.mkdir(parents=True, exist_ok=True)
    write_command = _base_common_args(
        args,
        write_answers,
        _image_root_for(args, CACHE_MODE_WRITE_ONLY),
        CACHE_MODE_WRITE_ONLY,
        args.write_similarity_threshold,
    )
    _run_command(write_command, args)

    for threshold in args.thresholds:
        read_answers = _answers_file(args, "read_load", threshold)
        read_answers.parent.mkdir(parents=True, exist_ok=True)
        read_command = _base_common_args(
            args,
            read_answers,
            _image_root_for(args, CACHE_MODE_READ_LOAD),
            CACHE_MODE_READ_LOAD,
            threshold,
        )
        _run_command(read_command, args)
        _run_pope_eval(args, read_answers)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="统一的 Qwen2/Qwen2.5-VL native/VLMCache 推理启动入口。",
    )
    parser.add_argument("--dataset", default="pope", choices=["pope", "finegym", "android_control"])
    parser.add_argument("--model", default="qwen25", help="模型别名：qwen25/qwen2.5/qwen2，或配合 --model-path 使用。")
    parser.add_argument("--model-path", default=None, help="显式模型路径；传入后覆盖 --model。")
    parser.add_argument("--method-type", default=METHOD_NATIVE, help="native 或 vlmcache；旧名会被规范化。")
    parser.add_argument("--cache-mode", default=CACHE_MODE_READ_ONLY, help="read_only/write_only/read_load。")
    parser.add_argument("--pipeline", default="single", choices=["single", "write_then_read"])
    parser.add_argument("--run-name", default="manual", help="输出目录下的运行名称。")
    parser.add_argument("--output-root", default=str(EVAL_ROOT / "vlmcache_runs"), help="日志/结果统一输出根目录。")
    parser.add_argument("--answers-file", default=None, help="仅 pipeline=single 时覆盖输出文件路径。")
    parser.add_argument("--cuda-visible-devices", default=None, help="设置 CUDA_VISIBLE_DEVICES。")
    parser.add_argument("--dry-run", action="store_true", help="只打印将要执行的命令，不启动推理。")
    parser.add_argument("--offset", type=int, default=0, help="POPE random 子集内跳过前 N 条，用于非重叠验证。")
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 条实际样本，用于 smoke 验证。")

    # 数据集路径。默认值集中在 DEFAULT_DATASETS 中；这里显式参数用于实验覆盖。
    parser.add_argument("--image-root", type=Path, default=None, help="read_only/read_load 使用的图片或帧根目录。")
    parser.add_argument("--write-image-root", type=Path, default=None, help="write_only 离线缓存阶段使用的图片根目录。")
    parser.add_argument("--question-file", type=Path, default=None)
    parser.add_argument("--annotation-dir", type=Path, default=None)
    parser.add_argument("--val-element-txt", type=Path, default=None)
    parser.add_argument("--categories-txt", type=Path, default=None)
    parser.add_argument("--set-categories-txt", type=Path, default=None)
    parser.add_argument("--eval-file", type=Path, default=None)
    parser.add_argument("--android-eval-type", default="high", choices=["high", "low"])

    # 生成参数。
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.001)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-frames", type=int, default=5)
    parser.add_argument("--run-eval", action="store_true", help="POPE 推理后自动运行 eval_pope.py。")

    # VLMCache 参数。
    parser.add_argument("--yolo-model-path", default=None)
    parser.add_argument("--cache-root", default=None, help="VLMCache 缓存根目录；默认仓库下 faiss/。")
    query_key_group = parser.add_mutually_exclusive_group()
    query_key_group.add_argument("--use-lightweight-query-key", dest="use_lightweight_query_key", action="store_true")
    query_key_group.add_argument("--no-use-lightweight-query-key", dest="use_lightweight_query_key", action="store_false")
    parser.set_defaults(use_lightweight_query_key=True)
    parser.add_argument("--query-key-extractor-type", default="resnet18")
    parser.add_argument("--pooling-type", default="avg", choices=["avg", "max", "avg_max"])
    parser.add_argument("--similarity-threshold", type=float, default=0.5)
    parser.add_argument("--write-similarity-threshold", type=float, default=0.5)
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.2], help="write_then_read 的 read_load 阈值列表。")
    parser.add_argument("--mask-windows-granularity-size", type=int, default=4)
    parser.add_argument("--is-flexible-route", action="store_true")
    parser.add_argument(
        "--vlmcache-ablation-mode",
        default=VLMCACHE_ABLATION_CURRENT,
        choices=[
            "current",
            "native_vit_original_order",
            "native_vit_bg_first",
            "native_vit_bg_first_original_causal",
            "split_vit_original_order",
        ],
        help="Qwen2.5-VL read_only 消融模式，用于拆分 ViT 分流和 LLM 重排影响。",
    )
    parser.add_argument(
        "--vlmcache-halo-radius",
        type=int,
        default=0,
        help="Qwen2.5-VL read_only 前景 ViT 的背景上下文窗口半径；0 表示关闭。",
    )
    parser.add_argument("--vlmcache-exchange", action="store_true", help="启用 Qwen2.5-VL foreground-to-background exchange。")
    parser.add_argument("--vlmcache-exchange-num-heads", type=int, default=8)
    parser.add_argument("--vlmcache-exchange-dropout", type=float, default=0.0)
    parser.add_argument("--vlmcache-exchange-gate-init", type=float, default=0.0)
    parser.add_argument("--vlmcache-exchange-max-bg-tokens", type=int, default=0)
    parser.add_argument("--vlmcache-exchange-zero-init-output", action="store_true")
    parser.add_argument("--vlmcache-exchange-checkpoint-path", default=None)
    parser.add_argument("--vlmcache-exchange-init-source", default="random")
    parser.add_argument("--vlmcache-trainable-delta-path", default=None)
    parser.add_argument("--vlmcache-visual-refine", action="store_true")
    parser.add_argument("--vlmcache-visual-refine-gate-init", type=float, default=0.1)
    parser.add_argument("--vlmcache-visual-refine-init-source", default="last_block")
    parser.add_argument("--vlmcache-visual-exchange", action="store_true")
    parser.add_argument("--vlmcache-visual-exchange-layers", default="fullatt")
    parser.add_argument("--vlmcache-visual-exchange-num-heads", type=int, default=16)
    parser.add_argument("--vlmcache-visual-exchange-dropout", type=float, default=0.0)
    parser.add_argument("--vlmcache-visual-exchange-gate-init", type=float, default=0.0)
    parser.add_argument("--vlmcache-visual-exchange-max-bg-tokens", type=int, default=0)
    parser.add_argument("--vlmcache-visual-exchange-zero-init-output", action="store_true")
    parser.add_argument("--vlmcache-visual-exchange-init-source", default="vit_same")
    parser.add_argument(
        "--vlmcache-query-aware-target-route",
        action="store_true",
        help="POPE 诊断路由：目标类别未被 YOLO 检出时临时走 native_vit_bg_first。",
    )
    parser.add_argument(
        "--vlmcache-low-margin-route",
        action="store_true",
        help="POPE 诊断二阶段路由：target_miss 且 Yes/No margin 低于阈值时临时 fallback。",
    )
    parser.add_argument("--vlmcache-low-margin-threshold", type=float, default=1.0)
    parser.add_argument(
        "--vlmcache-low-margin-fallback",
        default="native_vit_bg_first",
        choices=[
            "native_vit_bg_first",
            "native_vit_original_order",
            "native_vit_bg_first_original_causal",
        ],
    )

    args = parser.parse_args()
    args.dataset = normalize_dataset_name(args.dataset)
    args.method_type = normalize_method_type(args.method_type)
    args.cache_mode = normalize_cache_mode(args.cache_mode)
    args.vlmcache_ablation_mode = normalize_vlmcache_ablation_mode(args.vlmcache_ablation_mode)
    if args.vlmcache_halo_radius < 0:
        raise ValueError("--vlmcache-halo-radius must be >= 0")
    if args.vlmcache_exchange_num_heads <= 0:
        raise ValueError("--vlmcache-exchange-num-heads must be positive")
    if not 0.0 <= args.vlmcache_exchange_dropout < 1.0:
        raise ValueError("--vlmcache-exchange-dropout must be in [0, 1)")
    if args.vlmcache_exchange_max_bg_tokens < 0:
        raise ValueError("--vlmcache-exchange-max-bg-tokens must be >= 0")
    if args.vlmcache_exchange_checkpoint_path and not args.vlmcache_exchange:
        raise ValueError("--vlmcache-exchange-checkpoint-path requires --vlmcache-exchange")
    args.vlmcache_exchange_init_source = (args.vlmcache_exchange_init_source or "random").strip().lower()
    if args.vlmcache_exchange_init_source not in {"random", "none", "llm_first", "llm_last"} and not args.vlmcache_exchange_init_source.startswith("llm_layer:"):
        raise ValueError("--vlmcache-exchange-init-source must be random, none, llm_first, llm_last, or llm_layer:<index>")
    if args.vlmcache_exchange_init_source not in {"random", "none"} and not args.vlmcache_exchange:
        raise ValueError("--vlmcache-exchange-init-source requires --vlmcache-exchange")
    args.vlmcache_visual_refine_init_source = (args.vlmcache_visual_refine_init_source or "last_block").strip().lower()
    if args.vlmcache_visual_refine_init_source not in {"last", "last_block", "vit_last", "random", "none"}:
        raise ValueError("--vlmcache-visual-refine-init-source must be last_block or random")
    if args.vlmcache_visual_refine and args.method_type != METHOD_VLMCACHE:
        raise ValueError("--vlmcache-visual-refine requires --method-type vlmcache")
    if args.vlmcache_visual_refine and args.cache_mode != CACHE_MODE_READ_ONLY:
        raise ValueError("--vlmcache-visual-refine requires --cache-mode read_only")
    if args.vlmcache_visual_refine and args.vlmcache_ablation_mode != VLMCACHE_ABLATION_CURRENT:
        raise ValueError("--vlmcache-visual-refine requires --vlmcache-ablation-mode current")
    args.vlmcache_visual_exchange_layers = (args.vlmcache_visual_exchange_layers or "fullatt").strip().lower()
    args.vlmcache_visual_exchange_init_source = (args.vlmcache_visual_exchange_init_source or "vit_same").strip().lower()
    if args.vlmcache_visual_exchange_num_heads <= 0:
        raise ValueError("--vlmcache-visual-exchange-num-heads must be positive")
    if not 0.0 <= args.vlmcache_visual_exchange_dropout < 1.0:
        raise ValueError("--vlmcache-visual-exchange-dropout must be in [0, 1)")
    if args.vlmcache_visual_exchange_max_bg_tokens < 0:
        raise ValueError("--vlmcache-visual-exchange-max-bg-tokens must be >= 0")
    if args.vlmcache_visual_exchange:
        if args.method_type != METHOD_VLMCACHE:
            raise ValueError("--vlmcache-visual-exchange requires --method-type vlmcache")
        if args.cache_mode != CACHE_MODE_READ_ONLY:
            raise ValueError("--vlmcache-visual-exchange requires --cache-mode read_only")
        if args.vlmcache_ablation_mode != VLMCACHE_ABLATION_CURRENT:
            raise ValueError("--vlmcache-visual-exchange requires --vlmcache-ablation-mode current")
    if args.vlmcache_query_aware_target_route:
        if args.method_type != METHOD_VLMCACHE:
            raise ValueError("--vlmcache-query-aware-target-route requires --method-type vlmcache")
        if args.cache_mode != CACHE_MODE_READ_ONLY:
            raise ValueError("--vlmcache-query-aware-target-route requires --cache-mode read_only")
        if args.vlmcache_ablation_mode != VLMCACHE_ABLATION_CURRENT:
            raise ValueError("--vlmcache-query-aware-target-route requires --vlmcache-ablation-mode current")
    args.vlmcache_low_margin_fallback = normalize_vlmcache_ablation_mode(args.vlmcache_low_margin_fallback)
    if args.vlmcache_low_margin_threshold < 0:
        raise ValueError("--vlmcache-low-margin-threshold must be >= 0")
    if args.vlmcache_low_margin_route:
        if args.method_type != METHOD_VLMCACHE:
            raise ValueError("--vlmcache-low-margin-route requires --method-type vlmcache")
        if args.cache_mode != CACHE_MODE_READ_ONLY:
            raise ValueError("--vlmcache-low-margin-route requires --cache-mode read_only")
        if args.vlmcache_ablation_mode != VLMCACHE_ABLATION_CURRENT:
            raise ValueError("--vlmcache-low-margin-route requires --vlmcache-ablation-mode current")
        if args.vlmcache_query_aware_target_route:
            raise ValueError("--vlmcache-low-margin-route and --vlmcache-query-aware-target-route are mutually exclusive")
    return args


def main() -> None:
    args = parse_args()
    if args.pipeline == "single":
        run_single(args)
    else:
        run_write_then_read(args)


if __name__ == "__main__":
    main()
