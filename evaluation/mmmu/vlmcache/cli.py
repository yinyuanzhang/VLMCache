from __future__ import annotations

import os
from argparse import ArgumentParser, Namespace

from .config import (
    CACHE_MODE_READ_ONLY,
    METHOD_VLMCACHE,
    normalize_cache_mode,
    normalize_dataset_name,
    normalize_method_type,
    normalize_vlmcache_ablation_mode,
    resolve_cache_root,
    resolve_yolo_model_path,
)


def add_boolean_optional_arg(parser: ArgumentParser, name: str, default: bool, help_text: str) -> None:
    """兼容 Python 3.8 的 BooleanOptionalAction。

    qwen2 环境里 argparse 可能没有 BooleanOptionalAction，因此这里显式添加
    `--xxx` 和 `--no-xxx` 两个互斥开关。
    """
    dest = name.replace("-", "_")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(f"--{name}", dest=dest, action="store_true", help=help_text)
    group.add_argument(f"--no-{name}", dest=dest, action="store_false", help=f"关闭：{help_text}")
    parser.set_defaults(**{dest: default})


def add_vlmcache_args(parser: ArgumentParser, default_dataset: str) -> None:
    """添加 native/VLMCache 公共推理参数。

    这里保留历史参数别名，避免旧脚本立刻失效；但 normalize 后传给模型的
    都是 `vlmcache`、`read_only`、`write_only`、`read_load` 这些规范名称。
    """
    parser.add_argument(
        "--method-type",
        type=str,
        default="native",
        metavar="{native,vlmcache}",
        help="推理方法：native 或 vlmcache。旧名 segmentation-cache 仍兼容。",
    )
    parser.add_argument(
        "--cache-mode",
        "--cache_mode",
        dest="cache_mode",
        type=str,
        default=CACHE_MODE_READ_ONLY,
        metavar="{read_only,write_only,read_load}",
        help="VLMCache 模式。旧写法 read-only/write-only/read-load 仍兼容。",
    )
    parser.add_argument("--dataset", type=str, default=default_dataset)
    parser.add_argument("--use-image-segmentation", action="store_true", default=False)
    parser.add_argument(
        "--yolo-model-path",
        type=str,
        default=None,
        help="目标检测/分割模型路径。不传或传 '.' 时按数据集选择默认检测器。",
    )
    parser.add_argument(
        "--cache-root",
        type=str,
        default=None,
        help="VLMCache 缓存根目录；默认使用仓库下 faiss/，也可用 VLM_CACHE_ROOT 覆盖。",
    )
    add_boolean_optional_arg(
        parser,
        "use-lightweight-query-key",
        True,
        "是否启用轻量 query_key 提取器。",
    )
    parser.add_argument(
        "--query-key-extractor-type",
        type=str,
        default="resnet18",
        choices=[
            "resnet18",
            "resnet34",
            "resnet50",
            "resnet101",
            "vgg11",
            "vgg13",
            "vgg16",
            "vgg19",
            "mobilenet",
            "mobilenet_v3_large",
            "mobilenet_v3_small",
            "yolov8n",
            "yolov8",
        ],
        help="轻量 query_key 提取器类型。",
    )
    parser.add_argument(
        "--pooling-type",
        type=str,
        default="avg",
        choices=["avg", "max", "avg_max"],
        help="轻量 query_key 池化方式。",
    )
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=0.5,
        help="缓存命中的相似度/距离阈值。",
    )
    parser.add_argument(
        "--is-flexible-route",
        action="store_true",
        default=False,
        help="最终 VLMCache 路由：命中走缓存，未命中回退 native。",
    )
    parser.add_argument(
        "--mask-windows-granularity-size",
        type=int,
        default=4,
        help="mask 聚合窗口粒度，用于 VLMCache 消融实验。",
    )
    parser.add_argument(
        "--vlmcache-ablation-mode",
        type=str,
        default="current",
        choices=[
            "current",
            "native_vit_original_order",
            "native_vit_bg_first",
            "native_vit_bg_first_original_causal",
            "split_vit_original_order",
        ],
        help=(
            "Qwen2.5-VL read_only 消融：current=当前实现；"
            "native_vit_original_order=原生ViT+原始顺序；"
            "native_vit_bg_first=原生ViT+背景在前；"
            "native_vit_bg_first_original_causal=物理bg-first但LLM图像token按原始顺序causal；"
            "split_vit_original_order=分离ViT+原始顺序。"
        ),
    )
    parser.add_argument(
        "--vlmcache-halo-radius",
        type=int,
        default=0,
        help="Qwen2.5-VL read_only 前景 ViT 的背景上下文窗口半径；0 表示关闭 halo。",
    )
    add_boolean_optional_arg(
        parser,
        "vlmcache-exchange",
        False,
        "是否启用 foreground-to-background 轻量交换模块；默认关闭。",
    )
    parser.add_argument(
        "--vlmcache-exchange-num-heads",
        type=int,
        default=8,
        help="VLMCache exchange cross-attention 的 head 数。",
    )
    parser.add_argument(
        "--vlmcache-exchange-dropout",
        type=float,
        default=0.0,
        help="VLMCache exchange cross-attention dropout。",
    )
    parser.add_argument(
        "--vlmcache-exchange-gate-init",
        type=float,
        default=0.0,
        help="VLMCache exchange residual gate 初值；0 表示开启模块但初始为恒等映射。",
    )
    parser.add_argument(
        "--vlmcache-exchange-max-bg-tokens",
        type=int,
        default=0,
        help="限制 exchange 可见的背景 token 数；0 表示不限制。",
    )
    add_boolean_optional_arg(
        parser,
        "vlmcache-exchange-zero-init-output",
        False,
        "将 exchange cross-attn 的 out_proj 初始化为 0，使模块初始严格恒等但可训练 residual。",
    )
    parser.add_argument(
        "--vlmcache-exchange-checkpoint-path",
        type=str,
        default=None,
        help="加载已训练的 VLMCache exchange 小权重；不传则使用随机初始化/gate_init。",
    )
    parser.add_argument(
        "--vlmcache-exchange-init-source",
        type=str,
        default="random",
        help="exchange 初始化来源：random、llm_first、llm_last 或 llm_layer:<index>。",
    )
    parser.add_argument(
        "--vlmcache-trainable-delta-path",
        type=str,
        default=None,
        help="加载 partial LLM/exchange 训练保存的 trainable delta 小权重。",
    )
    add_boolean_optional_arg(
        parser,
        "vlmcache-visual-refine",
        False,
        "启用 ViT 后一层全局 refine；只采用前景输出，背景输出保持 split-ViT/cache 语义。",
    )
    parser.add_argument(
        "--vlmcache-visual-refine-gate-init",
        type=float,
        default=0.1,
        help="VLMCache visual refine residual gate 初值。",
    )
    parser.add_argument(
        "--vlmcache-visual-refine-init-source",
        type=str,
        default="last_block",
        help="visual refine 初始化来源：last_block 或 random。",
    )
    add_boolean_optional_arg(
        parser,
        "vlmcache-visual-exchange",
        False,
        "启用 ViT 内部 foreground-to-background 轻量交换模块。",
    )
    parser.add_argument(
        "--vlmcache-visual-exchange-layers",
        type=str,
        default="fullatt",
        help="ViT 内部 exchange 插入层：fullatt、last、last:N、逗号列表或区间。",
    )
    parser.add_argument("--vlmcache-visual-exchange-num-heads", type=int, default=16)
    parser.add_argument("--vlmcache-visual-exchange-dropout", type=float, default=0.0)
    parser.add_argument("--vlmcache-visual-exchange-gate-init", type=float, default=0.0)
    parser.add_argument("--vlmcache-visual-exchange-max-bg-tokens", type=int, default=0)
    add_boolean_optional_arg(
        parser,
        "vlmcache-visual-exchange-zero-init-output",
        False,
        "将 ViT 内部 exchange 的 out_proj 初始化为 0，使模块初始为恒等残差。",
    )
    parser.add_argument(
        "--vlmcache-visual-exchange-init-source",
        type=str,
        default="vit_same",
        help="ViT 内部 exchange 初始化来源：vit_same、vit_last、vit_layer:<index> 或 random。",
    )
    add_boolean_optional_arg(
        parser,
        "vlmcache-query-aware-target-route",
        False,
        (
            "POPE 诊断路由：若问题目标类别未被 YOLO 检出，则本样本临时走 "
            "native_vit_bg_first 高保真整图 ViT。"
        ),
    )
    add_boolean_optional_arg(
        parser,
        "vlmcache-low-margin-route",
        False,
        (
            "POPE 诊断二阶段路由：先用当前 read_only/halo 做 Yes/No margin 前向；"
            "若目标未被 YOLO 检出且 abs(margin) 低于阈值，再临时切到 fallback 消融模式生成。"
        ),
    )
    parser.add_argument(
        "--vlmcache-low-margin-threshold",
        type=float,
        default=1.0,
        help="低置信度二阶段路由的 abs(yes_logit-no_logit) 阈值。",
    )
    parser.add_argument(
        "--vlmcache-low-margin-fallback",
        type=str,
        default="native_vit_bg_first",
        choices=[
            "native_vit_bg_first",
            "native_vit_original_order",
            "native_vit_bg_first_original_causal",
        ],
        help=(
            "低 margin 触发后的 fallback。native_vit_bg_first 保持 bg-first 顺序；"
            "native_vit_original_order 作为接近 native 的诊断上界；"
            "native_vit_bg_first_original_causal 用于诊断 causal mask 偏移。"
        ),
    )


def normalize_vlmcache_args(args: Namespace) -> Namespace:
    args.dataset = normalize_dataset_name(getattr(args, "dataset", None))
    args.method_type = normalize_method_type(getattr(args, "method_type", None))
    args.cache_mode = normalize_cache_mode(getattr(args, "cache_mode", None))
    args.vlmcache_ablation_mode = normalize_vlmcache_ablation_mode(
        getattr(args, "vlmcache_ablation_mode", None)
    )
    args.vlmcache_halo_radius = int(getattr(args, "vlmcache_halo_radius", 0))
    if args.vlmcache_halo_radius < 0:
        raise ValueError("--vlmcache-halo-radius must be >= 0")
    args.vlmcache_exchange = bool(getattr(args, "vlmcache_exchange", False))
    args.vlmcache_exchange_num_heads = int(getattr(args, "vlmcache_exchange_num_heads", 8))
    args.vlmcache_exchange_dropout = float(getattr(args, "vlmcache_exchange_dropout", 0.0))
    args.vlmcache_exchange_gate_init = float(getattr(args, "vlmcache_exchange_gate_init", 0.0))
    args.vlmcache_exchange_max_bg_tokens = int(getattr(args, "vlmcache_exchange_max_bg_tokens", 0))
    args.vlmcache_exchange_zero_init_output = bool(getattr(args, "vlmcache_exchange_zero_init_output", False))
    args.vlmcache_exchange_checkpoint_path = getattr(args, "vlmcache_exchange_checkpoint_path", None)
    args.vlmcache_exchange_init_source = (getattr(args, "vlmcache_exchange_init_source", "random") or "random").strip().lower()
    args.vlmcache_trainable_delta_path = getattr(args, "vlmcache_trainable_delta_path", None)
    args.vlmcache_visual_refine = bool(getattr(args, "vlmcache_visual_refine", False))
    args.vlmcache_visual_refine_gate_init = float(getattr(args, "vlmcache_visual_refine_gate_init", 0.1))
    args.vlmcache_visual_refine_init_source = (getattr(args, "vlmcache_visual_refine_init_source", "last_block") or "last_block").strip().lower()
    args.vlmcache_visual_exchange = bool(getattr(args, "vlmcache_visual_exchange", False))
    args.vlmcache_visual_exchange_layers = (getattr(args, "vlmcache_visual_exchange_layers", "fullatt") or "fullatt").strip().lower()
    args.vlmcache_visual_exchange_num_heads = int(getattr(args, "vlmcache_visual_exchange_num_heads", 16))
    args.vlmcache_visual_exchange_dropout = float(getattr(args, "vlmcache_visual_exchange_dropout", 0.0))
    args.vlmcache_visual_exchange_gate_init = float(getattr(args, "vlmcache_visual_exchange_gate_init", 0.0))
    args.vlmcache_visual_exchange_max_bg_tokens = int(getattr(args, "vlmcache_visual_exchange_max_bg_tokens", 0))
    args.vlmcache_visual_exchange_zero_init_output = bool(getattr(args, "vlmcache_visual_exchange_zero_init_output", False))
    args.vlmcache_visual_exchange_init_source = (
        getattr(args, "vlmcache_visual_exchange_init_source", "vit_same") or "vit_same"
    ).strip().lower()
    args.vlmcache_query_aware_target_route = bool(
        getattr(args, "vlmcache_query_aware_target_route", False)
    )
    args.vlmcache_low_margin_route = bool(getattr(args, "vlmcache_low_margin_route", False))
    args.vlmcache_low_margin_threshold = float(getattr(args, "vlmcache_low_margin_threshold", 1.0))
    if args.vlmcache_low_margin_threshold < 0:
        raise ValueError("--vlmcache-low-margin-threshold must be >= 0")
    args.vlmcache_low_margin_fallback = normalize_vlmcache_ablation_mode(
        getattr(args, "vlmcache_low_margin_fallback", "native_vit_bg_first")
    )

    # VLMCache 必须生成 mask；native 强制关闭，避免脚本误传产生混淆。
    args.use_image_segmentation = args.method_type == METHOD_VLMCACHE

    if args.method_type == METHOD_VLMCACHE:
        args.yolo_model_path = resolve_yolo_model_path(
            args.dataset,
            getattr(args, "yolo_model_path", None),
        )
        args.cache_root = str(resolve_cache_root(getattr(args, "cache_root", None)))

        if not os.path.exists(os.path.expanduser(args.yolo_model_path)):
            raise FileNotFoundError(
                f"VLMCache requires detector weights, but not found: {args.yolo_model_path}"
            )
    else:
        # native 不使用 detector/cache 参数；显式置空避免日志和模型状态误导。
        args.yolo_model_path = None
        args.cache_root = None
        args.vlmcache_ablation_mode = "current"
        args.vlmcache_halo_radius = 0
        args.vlmcache_exchange = False
        args.vlmcache_exchange_zero_init_output = False
        args.vlmcache_exchange_checkpoint_path = None
        args.vlmcache_exchange_init_source = "random"
        args.vlmcache_visual_refine = False
        args.vlmcache_visual_refine_init_source = "last_block"
        args.vlmcache_visual_exchange = False
        args.vlmcache_visual_exchange_init_source = "vit_same"
        args.vlmcache_query_aware_target_route = False
        args.vlmcache_low_margin_route = False

    return args
