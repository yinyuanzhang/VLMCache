from __future__ import annotations

from argparse import Namespace
from typing import Any

from .config import METHOD_VLMCACHE, normalize_cache_mode


def build_qwen_chat_kwargs(args: Namespace) -> dict[str, Any]:
    """构造三数据集共享的 Qwen2VLChat 初始化参数。

    数据集入口只保留自己的数据加载、prompt 和评测逻辑；模型版本、
    native/VLMCache 方法、缓存路径、query_key、窗口粒度等公共运行参数
    都从这里统一传给模型封装。
    """
    kwargs = {
        "model_path": args.model_path,
        "temperature": args.temperature,
        "use_custom_prompt": True,
        "use_image_segmentation": args.use_image_segmentation,
        "cache_mode": args.cache_mode,
        "dataset": args.dataset,
        "method_type": args.method_type,
    }

    if args.method_type == METHOD_VLMCACHE:
        kwargs.update(
            {
                "yolo_model_path": args.yolo_model_path,
                "cache_root": args.cache_root,
                "use_lightweight_query_key": args.use_lightweight_query_key,
                "query_key_extractor_type": args.query_key_extractor_type,
                "pooling_type": args.pooling_type,
                "similarity_threshold": args.similarity_threshold,
                "is_flexible_route": args.is_flexible_route,
                "mask_windows_granularity_size": args.mask_windows_granularity_size,
                "vlmcache_ablation_mode": args.vlmcache_ablation_mode,
                "vlmcache_halo_radius": args.vlmcache_halo_radius,
                "vlmcache_exchange_enabled": args.vlmcache_exchange,
                "vlmcache_exchange_num_heads": args.vlmcache_exchange_num_heads,
                "vlmcache_exchange_dropout": args.vlmcache_exchange_dropout,
                "vlmcache_exchange_gate_init": args.vlmcache_exchange_gate_init,
                "vlmcache_exchange_max_bg_tokens": args.vlmcache_exchange_max_bg_tokens,
                "vlmcache_exchange_zero_init_output": args.vlmcache_exchange_zero_init_output,
                "vlmcache_exchange_checkpoint_path": args.vlmcache_exchange_checkpoint_path,
                "vlmcache_exchange_init_source": args.vlmcache_exchange_init_source,
                "vlmcache_trainable_delta_path": args.vlmcache_trainable_delta_path,
                "vlmcache_visual_refine_enabled": args.vlmcache_visual_refine,
                "vlmcache_visual_refine_gate_init": args.vlmcache_visual_refine_gate_init,
                "vlmcache_visual_refine_init_source": args.vlmcache_visual_refine_init_source,
                "vlmcache_visual_exchange_enabled": args.vlmcache_visual_exchange,
                "vlmcache_visual_exchange_layers": args.vlmcache_visual_exchange_layers,
                "vlmcache_visual_exchange_num_heads": args.vlmcache_visual_exchange_num_heads,
                "vlmcache_visual_exchange_dropout": args.vlmcache_visual_exchange_dropout,
                "vlmcache_visual_exchange_gate_init": args.vlmcache_visual_exchange_gate_init,
                "vlmcache_visual_exchange_max_bg_tokens": args.vlmcache_visual_exchange_max_bg_tokens,
                "vlmcache_visual_exchange_zero_init_output": args.vlmcache_visual_exchange_zero_init_output,
                "vlmcache_visual_exchange_init_source": args.vlmcache_visual_exchange_init_source,
                "vlmcache_query_aware_target_route": args.vlmcache_query_aware_target_route,
                "vlmcache_low_margin_route": args.vlmcache_low_margin_route,
                "vlmcache_low_margin_threshold": args.vlmcache_low_margin_threshold,
                "vlmcache_low_margin_fallback": args.vlmcache_low_margin_fallback,
            }
        )

    # 这些生成参数在部分数据集入口中存在；存在时必须真实传入模型。
    for optional_name in ("max_new_tokens", "top_p", "top_k"):
        if hasattr(args, optional_name):
            value = getattr(args, optional_name)
            if value is not None:
                kwargs[optional_name] = value

    return kwargs


def set_qwen_cache_mode(model: Any, cache_mode: str) -> None:
    """按样本临时切换 VLMCache cache_mode。

    FineGym 的 read_load 序列模拟需要首帧 write_only、后续帧 read_load。
    这里集中处理，避免数据集入口直接摸到内部 model.cache_mode。
    """
    cache_mode = normalize_cache_mode(cache_mode)
    if hasattr(model, "set_temp_cache_mode"):
        model.set_temp_cache_mode(cache_mode)
        return

    inner_model = getattr(model, "model", None)
    if hasattr(inner_model, "cache_mode"):
        inner_model.cache_mode = cache_mode
        print(f"Cache_mode set to: {cache_mode}")
        return

    print("Model does not support cache_mode setting")


def finalize_qwen_chat_run(model: Any) -> None:
    """统一保存 VLMCache 缓存并打印统计信息。"""
    if hasattr(model, "faiss_cache") and model.faiss_cache is not None:
        print("Evaluation finished. Saving VLMCache...")
        model.faiss_cache.save()

    inner_model = getattr(model, "model", None)
    if hasattr(inner_model, "print_and_reset_stats"):
        inner_model.print_and_reset_stats()
