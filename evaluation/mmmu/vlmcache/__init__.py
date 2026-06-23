"""VLMCache inference utilities.

该包只服务推理阶段，训练代码暂不接入。这里集中维护方法名、缓存模式、
数据集默认路径等配置，避免这些概念散落在各个数据集脚本和模型 wrapper 中。
"""

from .config import (
    CACHE_MODE_READ_LOAD,
    CACHE_MODE_READ_LOAD_WRITE,
    CACHE_MODE_READ_ONLY,
    CACHE_MODE_WRITE_ONLY,
    METHOD_NATIVE,
    METHOD_VLMCACHE,
    DatasetSpec,
    VLMCacheRuntimeConfig,
    build_vlmcache_runtime_config,
    cache_mode_reads_cache,
    cache_mode_writes_cache,
    describe_cache_mode,
    get_dataset_spec,
    get_query_key_dim,
    normalize_cache_mode,
    normalize_dataset_name,
    normalize_method_type,
    resolve_yolo_model_path,
    resolve_cache_root,
)
from .cli import add_vlmcache_args, normalize_vlmcache_args

__all__ = [
    "CACHE_MODE_READ_LOAD",
    "CACHE_MODE_READ_LOAD_WRITE",
    "CACHE_MODE_READ_ONLY",
    "CACHE_MODE_WRITE_ONLY",
    "METHOD_NATIVE",
    "METHOD_VLMCACHE",
    "DatasetSpec",
    "VLMCacheRuntimeConfig",
    "build_vlmcache_runtime_config",
    "cache_mode_reads_cache",
    "cache_mode_writes_cache",
    "describe_cache_mode",
    "get_dataset_spec",
    "get_query_key_dim",
    "normalize_cache_mode",
    "normalize_dataset_name",
    "normalize_method_type",
    "resolve_yolo_model_path",
    "resolve_cache_root",
    "add_vlmcache_args",
    "normalize_vlmcache_args",
]
