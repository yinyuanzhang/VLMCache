from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


METHOD_NATIVE = "native"
METHOD_VLMCACHE = "vlmcache"

CACHE_MODE_READ_ONLY = "read_only"
CACHE_MODE_WRITE_ONLY = "write_only"
CACHE_MODE_READ_LOAD = "read_load"
CACHE_MODE_READ_LOAD_WRITE = "read_load_write"

VLMCACHE_ABLATION_CURRENT = "current"
VLMCACHE_ABLATION_NATIVE_VIT_ORIGINAL_ORDER = "native_vit_original_order"
VLMCACHE_ABLATION_NATIVE_VIT_BG_FIRST = "native_vit_bg_first"
VLMCACHE_ABLATION_NATIVE_VIT_BG_FIRST_ORIGINAL_CAUSAL = "native_vit_bg_first_original_causal"
VLMCACHE_ABLATION_SPLIT_VIT_ORIGINAL_ORDER = "split_vit_original_order"


_METHOD_ALIASES = {
    METHOD_NATIVE: METHOD_NATIVE,
    METHOD_VLMCACHE: METHOD_VLMCACHE,
    "vlm-cache": METHOD_VLMCACHE,
    "vlm_cache": METHOD_VLMCACHE,
    # 历史名称：原 segmentation-cache 即当前论文/项目中的 VLMCache。
    "segmentation-cache": METHOD_VLMCACHE,
    "segmentation_cache": METHOD_VLMCACHE,
    "segement-cache": METHOD_VLMCACHE,
    "segement_cache": METHOD_VLMCACHE,
}

_CACHE_MODE_ALIASES = {
    CACHE_MODE_READ_ONLY: CACHE_MODE_READ_ONLY,
    "read-only": CACHE_MODE_READ_ONLY,
    "readonly": CACHE_MODE_READ_ONLY,
    "read": CACHE_MODE_READ_ONLY,
    CACHE_MODE_WRITE_ONLY: CACHE_MODE_WRITE_ONLY,
    "write-only": CACHE_MODE_WRITE_ONLY,
    "writeonly": CACHE_MODE_WRITE_ONLY,
    "write": CACHE_MODE_WRITE_ONLY,
    CACHE_MODE_READ_LOAD: CACHE_MODE_READ_LOAD,
    "read-load": CACHE_MODE_READ_LOAD,
    "readload": CACHE_MODE_READ_LOAD,
    CACHE_MODE_READ_LOAD_WRITE: CACHE_MODE_READ_LOAD_WRITE,
    "read-load-write": CACHE_MODE_READ_LOAD_WRITE,
    "readloadwrite": CACHE_MODE_READ_LOAD_WRITE,
}

_VLMCACHE_ABLATION_ALIASES = {
    VLMCACHE_ABLATION_CURRENT: VLMCACHE_ABLATION_CURRENT,
    "split_vit_bg_first": VLMCACHE_ABLATION_CURRENT,
    "native-vit's-original-order": VLMCACHE_ABLATION_NATIVE_VIT_ORIGINAL_ORDER,
    "native-vit-original-order": VLMCACHE_ABLATION_NATIVE_VIT_ORIGINAL_ORDER,
    VLMCACHE_ABLATION_NATIVE_VIT_ORIGINAL_ORDER: VLMCACHE_ABLATION_NATIVE_VIT_ORIGINAL_ORDER,
    "native-vit's-bg-first": VLMCACHE_ABLATION_NATIVE_VIT_BG_FIRST,
    "native-vit-bg-first": VLMCACHE_ABLATION_NATIVE_VIT_BG_FIRST,
    VLMCACHE_ABLATION_NATIVE_VIT_BG_FIRST: VLMCACHE_ABLATION_NATIVE_VIT_BG_FIRST,
    "native-vit-bg-first-original-causal": VLMCACHE_ABLATION_NATIVE_VIT_BG_FIRST_ORIGINAL_CAUSAL,
    VLMCACHE_ABLATION_NATIVE_VIT_BG_FIRST_ORIGINAL_CAUSAL: VLMCACHE_ABLATION_NATIVE_VIT_BG_FIRST_ORIGINAL_CAUSAL,
    "split-vit-original-order": VLMCACHE_ABLATION_SPLIT_VIT_ORIGINAL_ORDER,
    VLMCACHE_ABLATION_SPLIT_VIT_ORIGINAL_ORDER: VLMCACHE_ABLATION_SPLIT_VIT_ORIGINAL_ORDER,
}


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    display_name: str
    default_yolo_model_path: str
    detector_kind: str


@dataclass(frozen=True)
class VLMCacheRuntimeConfig:
    """传给 Qwen custom generation 的 VLMCache 运行配置。

    这里故意保持 key 名与 custom_qwen_generation.py 读取的字段一致，
    让模型封装层只负责构造配置，generation 层只负责执行推理逻辑。
    """

    use_image_segmentation: bool
    cache_mode: str
    method_type: str
    similarity_threshold: float
    path: str
    use_lightweight_query_key: bool
    query_key_extractor_type: str
    pooling_type: str
    is_flexible_route: bool
    dataset: str
    mask_windows_granularity_size: int
    vlmcache_ablation_mode: str
    vlmcache_halo_radius: int
    vlmcache_exchange_enabled: bool
    vlmcache_exchange_num_heads: int
    vlmcache_exchange_dropout: float
    vlmcache_exchange_gate_init: float
    vlmcache_exchange_max_bg_tokens: int
    vlmcache_exchange_zero_init_output: bool
    vlmcache_exchange_checkpoint_path: str | None
    vlmcache_exchange_init_source: str
    vlmcache_visual_refine_enabled: bool
    vlmcache_visual_refine_gate_init: float
    vlmcache_visual_refine_init_source: str
    vlmcache_visual_exchange_enabled: bool
    vlmcache_visual_exchange_layers: str
    vlmcache_visual_exchange_num_heads: int
    vlmcache_visual_exchange_dropout: float
    vlmcache_visual_exchange_gate_init: float
    vlmcache_visual_exchange_max_bg_tokens: int
    vlmcache_visual_exchange_zero_init_output: bool
    vlmcache_visual_exchange_init_source: str
    vlmcache_query_aware_target_route: bool
    vlmcache_low_margin_route: bool
    vlmcache_low_margin_threshold: float
    vlmcache_low_margin_fallback: str

    def to_generation_config(self) -> dict:
        return {
            "use_image_segmentation": self.use_image_segmentation,
            "cache_mode": self.cache_mode,
            "method_type": self.method_type,
            "similarity_threshold": self.similarity_threshold,
            "path": self.path,
            "use_lightweight_query_key": self.use_lightweight_query_key,
            "query_key_extractor_type": self.query_key_extractor_type,
            "pooling_type": self.pooling_type,
            "is_flexible_route": self.is_flexible_route,
            "dataset": self.dataset,
            "mask_windows_granularity_size": self.mask_windows_granularity_size,
            "vlmcache_ablation_mode": self.vlmcache_ablation_mode,
            "vlmcache_halo_radius": self.vlmcache_halo_radius,
            "vlmcache_exchange_enabled": self.vlmcache_exchange_enabled,
            "vlmcache_exchange_num_heads": self.vlmcache_exchange_num_heads,
            "vlmcache_exchange_dropout": self.vlmcache_exchange_dropout,
            "vlmcache_exchange_gate_init": self.vlmcache_exchange_gate_init,
            "vlmcache_exchange_max_bg_tokens": self.vlmcache_exchange_max_bg_tokens,
            "vlmcache_exchange_zero_init_output": self.vlmcache_exchange_zero_init_output,
            "vlmcache_exchange_checkpoint_path": self.vlmcache_exchange_checkpoint_path,
            "vlmcache_exchange_init_source": self.vlmcache_exchange_init_source,
            "vlmcache_visual_refine_enabled": self.vlmcache_visual_refine_enabled,
            "vlmcache_visual_refine_gate_init": self.vlmcache_visual_refine_gate_init,
            "vlmcache_visual_refine_init_source": self.vlmcache_visual_refine_init_source,
            "vlmcache_visual_exchange_enabled": self.vlmcache_visual_exchange_enabled,
            "vlmcache_visual_exchange_layers": self.vlmcache_visual_exchange_layers,
            "vlmcache_visual_exchange_num_heads": self.vlmcache_visual_exchange_num_heads,
            "vlmcache_visual_exchange_dropout": self.vlmcache_visual_exchange_dropout,
            "vlmcache_visual_exchange_gate_init": self.vlmcache_visual_exchange_gate_init,
            "vlmcache_visual_exchange_max_bg_tokens": self.vlmcache_visual_exchange_max_bg_tokens,
            "vlmcache_visual_exchange_zero_init_output": self.vlmcache_visual_exchange_zero_init_output,
            "vlmcache_visual_exchange_init_source": self.vlmcache_visual_exchange_init_source,
            "vlmcache_query_aware_target_route": self.vlmcache_query_aware_target_route,
            "vlmcache_low_margin_route": self.vlmcache_low_margin_route,
            "vlmcache_low_margin_threshold": self.vlmcache_low_margin_threshold,
            "vlmcache_low_margin_fallback": self.vlmcache_low_margin_fallback,
        }


DATASET_SPECS = {
    "pope": DatasetSpec(
        name="pope",
        display_name="POPE",
        default_yolo_model_path="/home/zyy/LLaVA/checkpoints/yolov/yolov8n-seg.pt",
        detector_kind="natural-segmentation",
    ),
    "finegym": DatasetSpec(
        name="finegym",
        display_name="FineGym",
        default_yolo_model_path="/home/zyy/LLaVA/checkpoints/yolov/yolov8n-seg.pt",
        detector_kind="natural-segmentation",
    ),
    "android_control": DatasetSpec(
        name="android_control",
        display_name="AndroidControl",
        default_yolo_model_path="/home/zyy/AndroidControl/yolo_gui/runs/detect/train2/weights/best.pt",
        detector_kind="gui-detection",
    ),
}

_DATASET_ALIASES = {
    "pope": "pope",
    "finegym": "finegym",
    "fine_gym": "finegym",
    "general": "pope",
    "natural": "pope",
    "android": "android_control",
    "android-control": "android_control",
    "android_control": "android_control",
    "null": "pope",
    "none": "pope",
    "": "pope",
}


def _normalize_alias(value: str | None, aliases: dict[str, str], default: str, kind: str) -> str:
    if value is None:
        return default
    key = str(value).strip().lower()
    if key in aliases:
        return aliases[key]
    valid = ", ".join(sorted(aliases))
    raise ValueError(f"Unknown {kind}: {value!r}. Valid aliases: {valid}")


def normalize_method_type(method_type: str | None) -> str:
    return _normalize_alias(method_type, _METHOD_ALIASES, METHOD_NATIVE, "method_type")


def normalize_cache_mode(cache_mode: str | None) -> str:
    return _normalize_alias(cache_mode, _CACHE_MODE_ALIASES, CACHE_MODE_READ_ONLY, "cache_mode")


def normalize_vlmcache_ablation_mode(mode: str | None) -> str:
    return _normalize_alias(
        mode,
        _VLMCACHE_ABLATION_ALIASES,
        VLMCACHE_ABLATION_CURRENT,
        "vlmcache_ablation_mode",
    )


def normalize_dataset_name(dataset: str | None) -> str:
    return _normalize_alias(dataset, _DATASET_ALIASES, "pope", "dataset")


def get_dataset_spec(dataset: str | None) -> DatasetSpec:
    return DATASET_SPECS[normalize_dataset_name(dataset)]


def resolve_yolo_model_path(dataset: str | None, explicit_path: str | None = None) -> str:
    """根据数据集选择目标检测/分割模型。

    旧脚本里经常传入 "." 或空字符串，这里统一视为“未显式指定”，
    转而使用数据集默认检测器，避免参数看起来传了但实际含义不清。
    """
    if explicit_path is not None:
        expanded = os.path.expanduser(str(explicit_path).strip())
        if expanded and expanded != ".":
            return expanded
    return get_dataset_spec(dataset).default_yolo_model_path


def default_cache_root() -> Path:
    """VLMCache 默认缓存根目录。

    最终缓存路径会在该根目录下追加 `vlmcache/<model>/<dataset>/...`。
    可通过环境变量 `VLM_CACHE_ROOT` 覆盖，方便不同机器/磁盘放置缓存。
    """
    env_cache_root = os.environ.get("VLM_CACHE_ROOT")
    if env_cache_root:
        return Path(env_cache_root).expanduser()
    return Path(__file__).resolve().parents[3] / "faiss"


def resolve_cache_root(explicit_cache_root: str | os.PathLike | None = None) -> Path:
    if explicit_cache_root is not None:
        value = str(explicit_cache_root).strip()
        if value:
            return Path(value).expanduser()
    return default_cache_root()


def _model_cache_label(model_path: str) -> str:
    return os.path.basename(str(model_path).rstrip("/"))


def _threshold_cache_label(similarity_threshold: float) -> str:
    return f"threshold_{similarity_threshold:.3f}".replace(".", "_")


def build_vlmcache_runtime_config(
    *,
    model_path: str,
    dataset: str | None,
    method_type: str | None,
    cache_mode: str | None,
    similarity_threshold: float,
    use_lightweight_query_key: bool,
    query_key_extractor_type: str,
    pooling_type: str,
    is_flexible_route: bool,
    mask_windows_granularity_size: int,
    vlmcache_ablation_mode: str | None = None,
    vlmcache_halo_radius: int = 0,
    vlmcache_exchange_enabled: bool = False,
    vlmcache_exchange_num_heads: int = 8,
    vlmcache_exchange_dropout: float = 0.0,
    vlmcache_exchange_gate_init: float = 0.0,
    vlmcache_exchange_max_bg_tokens: int = 0,
    vlmcache_exchange_zero_init_output: bool = False,
    vlmcache_exchange_checkpoint_path: str | None = None,
    vlmcache_exchange_init_source: str = "random",
    vlmcache_visual_refine_enabled: bool = False,
    vlmcache_visual_refine_gate_init: float = 0.1,
    vlmcache_visual_refine_init_source: str = "last_block",
    vlmcache_visual_exchange_enabled: bool = False,
    vlmcache_visual_exchange_layers: str = "fullatt",
    vlmcache_visual_exchange_num_heads: int = 16,
    vlmcache_visual_exchange_dropout: float = 0.0,
    vlmcache_visual_exchange_gate_init: float = 0.0,
    vlmcache_visual_exchange_max_bg_tokens: int = 0,
    vlmcache_visual_exchange_zero_init_output: bool = False,
    vlmcache_visual_exchange_init_source: str = "vit_same",
    vlmcache_query_aware_target_route: bool = False,
    vlmcache_low_margin_route: bool = False,
    vlmcache_low_margin_threshold: float = 1.0,
    vlmcache_low_margin_fallback: str = VLMCACHE_ABLATION_NATIVE_VIT_BG_FIRST,
    cache_root: str | os.PathLike | None = None,
) -> VLMCacheRuntimeConfig:
    dataset_name = normalize_dataset_name(dataset)
    method = normalize_method_type(method_type)
    mode = normalize_cache_mode(cache_mode)
    ablation_mode = normalize_vlmcache_ablation_mode(vlmcache_ablation_mode)
    low_margin_fallback = normalize_vlmcache_ablation_mode(vlmcache_low_margin_fallback)
    root = resolve_cache_root(cache_root)

    if method != METHOD_VLMCACHE and ablation_mode != VLMCACHE_ABLATION_CURRENT:
        raise ValueError("vlmcache_ablation_mode is only valid for method_type=vlmcache.")
    if mode != CACHE_MODE_READ_ONLY and ablation_mode != VLMCACHE_ABLATION_CURRENT:
        raise ValueError("vlmcache_ablation_mode is only supported for cache_mode=read_only.")
    if vlmcache_halo_radius < 0:
        raise ValueError("vlmcache_halo_radius must be >= 0.")
    if mode != CACHE_MODE_READ_ONLY and vlmcache_halo_radius > 0:
        raise ValueError("vlmcache_halo_radius is only supported for cache_mode=read_only.")
    if vlmcache_exchange_enabled and method != METHOD_VLMCACHE:
        raise ValueError("vlmcache_exchange is only valid for method_type=vlmcache.")
    if vlmcache_exchange_enabled and mode != CACHE_MODE_READ_ONLY:
        raise ValueError("vlmcache_exchange is currently only supported for cache_mode=read_only.")
    if vlmcache_exchange_enabled and ablation_mode != VLMCACHE_ABLATION_CURRENT:
        raise ValueError("vlmcache_exchange is only supported for the current read_only path, not ablations.")
    if vlmcache_exchange_checkpoint_path and not vlmcache_exchange_enabled:
        raise ValueError("vlmcache_exchange_checkpoint_path requires vlmcache_exchange_enabled=True.")
    vlmcache_exchange_init_source = (vlmcache_exchange_init_source or "random").strip().lower()
    if not (
        vlmcache_exchange_init_source in {"random", "none", "llm_first", "llm_last"}
        or vlmcache_exchange_init_source.startswith("llm_layer:")
    ):
        raise ValueError(
            "vlmcache_exchange_init_source must be random, none, llm_first, llm_last, "
            "or llm_layer:<index>."
        )
    if vlmcache_exchange_num_heads <= 0:
        raise ValueError("vlmcache_exchange_num_heads must be positive.")
    if not 0.0 <= vlmcache_exchange_dropout < 1.0:
        raise ValueError("vlmcache_exchange_dropout must be in [0, 1).")
    if vlmcache_exchange_max_bg_tokens < 0:
        raise ValueError("vlmcache_exchange_max_bg_tokens must be >= 0.")
    vlmcache_visual_refine_init_source = (vlmcache_visual_refine_init_source or "last_block").strip().lower()
    if vlmcache_visual_refine_enabled and method != METHOD_VLMCACHE:
        raise ValueError("vlmcache_visual_refine is only valid for method_type=vlmcache.")
    if vlmcache_visual_refine_enabled and mode != CACHE_MODE_READ_ONLY:
        raise ValueError("vlmcache_visual_refine is currently only supported for cache_mode=read_only.")
    if vlmcache_visual_refine_enabled and ablation_mode != VLMCACHE_ABLATION_CURRENT:
        raise ValueError("vlmcache_visual_refine is only supported for the current read_only path.")
    if vlmcache_visual_refine_init_source not in {"last", "last_block", "vit_last", "random", "none"}:
        raise ValueError("vlmcache_visual_refine_init_source must be last_block or random.")
    vlmcache_visual_exchange_layers = (vlmcache_visual_exchange_layers or "fullatt").strip().lower()
    vlmcache_visual_exchange_init_source = (vlmcache_visual_exchange_init_source or "vit_same").strip().lower()
    if vlmcache_visual_exchange_enabled and method != METHOD_VLMCACHE:
        raise ValueError("vlmcache_visual_exchange is only valid for method_type=vlmcache.")
    if vlmcache_visual_exchange_enabled and mode != CACHE_MODE_READ_ONLY:
        raise ValueError("vlmcache_visual_exchange is currently only supported for cache_mode=read_only.")
    if vlmcache_visual_exchange_enabled and ablation_mode != VLMCACHE_ABLATION_CURRENT:
        raise ValueError("vlmcache_visual_exchange is only supported for the current read_only path.")
    if vlmcache_visual_exchange_num_heads <= 0:
        raise ValueError("vlmcache_visual_exchange_num_heads must be positive.")
    if not 0.0 <= vlmcache_visual_exchange_dropout < 1.0:
        raise ValueError("vlmcache_visual_exchange_dropout must be in [0, 1).")
    if vlmcache_visual_exchange_max_bg_tokens < 0:
        raise ValueError("vlmcache_visual_exchange_max_bg_tokens must be >= 0.")
    if not (
        vlmcache_visual_exchange_init_source in {"vit_same", "same", "vit_last", "last", "last_block", "random", "none"}
        or vlmcache_visual_exchange_init_source.startswith("vit_layer:")
    ):
        raise ValueError(
            "vlmcache_visual_exchange_init_source must be vit_same, vit_last, "
            "vit_layer:<index>, random, or none."
        )
    if vlmcache_query_aware_target_route and method != METHOD_VLMCACHE:
        raise ValueError("vlmcache_query_aware_target_route is only valid for method_type=vlmcache.")
    if vlmcache_query_aware_target_route and mode != CACHE_MODE_READ_ONLY:
        raise ValueError("vlmcache_query_aware_target_route is only supported for cache_mode=read_only.")
    if vlmcache_query_aware_target_route and ablation_mode != VLMCACHE_ABLATION_CURRENT:
        raise ValueError("vlmcache_query_aware_target_route must start from the current read_only path.")
    if vlmcache_low_margin_route and method != METHOD_VLMCACHE:
        raise ValueError("vlmcache_low_margin_route is only valid for method_type=vlmcache.")
    if vlmcache_low_margin_route and mode != CACHE_MODE_READ_ONLY:
        raise ValueError("vlmcache_low_margin_route is only supported for cache_mode=read_only.")
    if vlmcache_low_margin_route and ablation_mode != VLMCACHE_ABLATION_CURRENT:
        raise ValueError("vlmcache_low_margin_route must start from the current read_only path.")
    if vlmcache_low_margin_route and vlmcache_query_aware_target_route:
        raise ValueError("vlmcache_low_margin_route and vlmcache_query_aware_target_route are mutually exclusive.")
    if vlmcache_low_margin_threshold < 0:
        raise ValueError("vlmcache_low_margin_threshold must be >= 0.")
    if vlmcache_low_margin_route and low_margin_fallback not in {
        VLMCACHE_ABLATION_NATIVE_VIT_BG_FIRST,
        VLMCACHE_ABLATION_NATIVE_VIT_ORIGINAL_ORDER,
        VLMCACHE_ABLATION_NATIVE_VIT_BG_FIRST_ORIGINAL_CAUSAL,
    }:
        raise ValueError(
            "vlmcache_low_margin_fallback must be native_vit_bg_first, "
            "native_vit_original_order, or native_vit_bg_first_original_causal."
        )

    cache_parts = [
        root,
        method,
        _model_cache_label(model_path),
        dataset_name,
        query_key_extractor_type,
        f"window_{mask_windows_granularity_size}",
        pooling_type,
    ]
    if dataset_name == "finegym":
        # FineGym 单次运行会按序列动态切换 write/read，不同阈值需要隔离缓存。
        cache_parts.append(_threshold_cache_label(similarity_threshold))

    return VLMCacheRuntimeConfig(
        use_image_segmentation=method == METHOD_VLMCACHE,
        cache_mode=mode,
        method_type=method,
        similarity_threshold=similarity_threshold,
        path=str(Path(*map(str, cache_parts))),
        use_lightweight_query_key=use_lightweight_query_key,
        query_key_extractor_type=query_key_extractor_type,
        pooling_type=pooling_type,
        is_flexible_route=is_flexible_route,
        dataset=dataset_name,
        mask_windows_granularity_size=mask_windows_granularity_size,
        vlmcache_ablation_mode=ablation_mode,
        vlmcache_halo_radius=vlmcache_halo_radius,
        vlmcache_exchange_enabled=vlmcache_exchange_enabled,
        vlmcache_exchange_num_heads=vlmcache_exchange_num_heads,
        vlmcache_exchange_dropout=vlmcache_exchange_dropout,
        vlmcache_exchange_gate_init=vlmcache_exchange_gate_init,
        vlmcache_exchange_max_bg_tokens=vlmcache_exchange_max_bg_tokens,
        vlmcache_exchange_zero_init_output=vlmcache_exchange_zero_init_output,
        vlmcache_exchange_checkpoint_path=vlmcache_exchange_checkpoint_path,
        vlmcache_exchange_init_source=vlmcache_exchange_init_source,
        vlmcache_visual_refine_enabled=vlmcache_visual_refine_enabled,
        vlmcache_visual_refine_gate_init=vlmcache_visual_refine_gate_init,
        vlmcache_visual_refine_init_source=vlmcache_visual_refine_init_source,
        vlmcache_visual_exchange_enabled=vlmcache_visual_exchange_enabled,
        vlmcache_visual_exchange_layers=vlmcache_visual_exchange_layers,
        vlmcache_visual_exchange_num_heads=vlmcache_visual_exchange_num_heads,
        vlmcache_visual_exchange_dropout=vlmcache_visual_exchange_dropout,
        vlmcache_visual_exchange_gate_init=vlmcache_visual_exchange_gate_init,
        vlmcache_visual_exchange_max_bg_tokens=vlmcache_visual_exchange_max_bg_tokens,
        vlmcache_visual_exchange_zero_init_output=vlmcache_visual_exchange_zero_init_output,
        vlmcache_visual_exchange_init_source=vlmcache_visual_exchange_init_source,
        vlmcache_query_aware_target_route=vlmcache_query_aware_target_route,
        vlmcache_low_margin_route=vlmcache_low_margin_route,
        vlmcache_low_margin_threshold=vlmcache_low_margin_threshold,
        vlmcache_low_margin_fallback=low_margin_fallback,
    )


def cache_mode_reads_cache(cache_mode: str | None) -> bool:
    mode = normalize_cache_mode(cache_mode)
    return mode in {CACHE_MODE_READ_LOAD, CACHE_MODE_READ_LOAD_WRITE}


def cache_mode_writes_cache(cache_mode: str | None) -> bool:
    mode = normalize_cache_mode(cache_mode)
    return mode in {CACHE_MODE_WRITE_ONLY, CACHE_MODE_READ_LOAD_WRITE}


def describe_cache_mode(cache_mode: str | None) -> str:
    mode = normalize_cache_mode(cache_mode)
    descriptions = {
        CACHE_MODE_READ_ONLY: "只走背景/前景分离 ViT，不读写缓存，用于衡量 VLMCache worst-case 基础开销。",
        CACHE_MODE_WRITE_ONLY: "离线写缓存：完整处理图片并写入背景 ViT tokens，不读取缓存生成最终加速收益。",
        CACHE_MODE_READ_LOAD: "在线读缓存：命中则复用背景 ViT tokens，未命中则使用当前图片分离后的完整 ViT tokens。",
        CACHE_MODE_READ_LOAD_WRITE: "历史调试模式：读缓存且未命中时可写入；当前主实验默认不使用。",
    }
    return descriptions[mode]


def get_query_key_dim(extractor_type: str, pooling_type: str = "avg") -> int:
    extractor = extractor_type.lower()
    if extractor in {"resnet18", "resnet34"}:
        base_dim = 512
    elif extractor in {"resnet50", "resnet101"}:
        base_dim = 2048
    elif extractor in {"vgg11", "vgg13", "vgg16", "vgg19"}:
        base_dim = 512
    elif extractor in {"mobilenet", "mobilenet_v3_large"}:
        base_dim = 960
    elif extractor == "mobilenet_v3_small":
        base_dim = 576
    elif extractor in {"yolov8n", "yolov8"}:
        base_dim = 256
    else:
        raise ValueError(f"Unknown query_key_extractor_type: {extractor_type}")

    return base_dim * 2 if pooling_type == "avg_max" else base_dim


def supported_method_aliases() -> Iterable[str]:
    return sorted(_METHOD_ALIASES)


def supported_cache_mode_aliases() -> Iterable[str]:
    return sorted(_CACHE_MODE_ALIASES)


def supported_dataset_aliases() -> Iterable[str]:
    return sorted(_DATASET_ALIASES)
