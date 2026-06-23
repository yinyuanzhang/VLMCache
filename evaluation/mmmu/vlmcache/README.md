# VLMCache 推理配置说明

本目录只整理推理阶段的公共配置，训练阶段暂不接入。

## 方法

- `native`：官方 Qwen2-VL / Qwen2.5-VL 原生推理，不生成 mask，不走双流 ViT。
- `vlmcache`：本项目方法，历史代码里也叫 `segmentation-cache`。当前代码仍兼容旧参数，但新脚本应使用 `vlmcache`。

## VLMCache 模式

- `read_only`：只做背景/前景分离 ViT，不读写缓存，也不初始化 query_key extractor。用于观察 VLMCache 在 worst-case 下相对 native 的基础开销。
- `write_only`：离线准备缓存。完整处理每张待缓存图片，写入背景 ViT tokens。
- `read_load`：在线复用缓存。轻量 query_key 命中时，先查缓存，只重算当前图片前景 ViT，并把缓存背景 tokens/position_ids 与当前前景 tokens/position_ids 拼接后送入 LLM；未命中时使用当前图片分离后的完整 ViT tokens。
- `--is-flexible-route`：最终效果开关，要求启用轻量 query_key。命中时 cache search 前置，只跑前景 ViT，并把缓存背景 tokens/position_ids 与当前前景 tokens 拼接送入 LLM；未命中时直接回退 native 推理。

## 数据集与检测器

- `pope` / `finegym`：默认使用自然图像 YOLO segmentation 权重。
- `android_control`：默认使用 GUI 检测权重。

旧脚本中 `--yolo-model-path .` 会被视为未显式指定，自动改用数据集默认检测器。

缓存默认写入仓库根目录下的 `faiss/vlmcache/`。如需将缓存放到独立磁盘，可通过统一入口传 `--cache-root /path/to/faiss`，或在 shell 脚本中设置 `CACHE_ROOT=/path/to/faiss`。

## 推理入口

三个数据集的 Python 入口按数据集命名，避免和具体模型版本绑定：

- POPE：[pope_inference.py](../pope_inference.py)
- FineGym：[finegym_inference.py](../finegym_inference.py)
- AndroidControl：[android_control_inference.py](../android_control_inference.py)

这些入口现在共享 `vlmcache.cli` 中的公共参数：

- `--method-type {native,vlmcache}`
- `--cache-mode {read_only,write_only,read_load}`
- `--query-key-extractor-type`
- `--pooling-type`
- `--similarity-threshold`
- `--mask-windows-granularity-size`
- `--cache-root`
- `--is-flexible-route`
- `--limit`

模型初始化与收尾逻辑集中在 `vlmcache.runtime`：

- `build_qwen_chat_kwargs`：把 method/cache/dataset/query_key/window/generation 参数统一传给 `Qwen2VLChat`。
- `set_qwen_cache_mode`：FineGym read_load 序列中按样本切换 `write_only` / `read_load`。
- `finalize_qwen_chat_run`：统一保存 Faiss 缓存并打印 VLMCache 统计。

`native` 路径会显式丢弃 detector、cache root、query_key、window 等 VLMCache-only 参数；只有 `method-type=vlmcache` 时才解析并传入这些字段。

旧参数仍兼容，例如 `--method-type segmentation-cache`、`--cache-mode read-load`。

## 日志与结果目录

推荐新结果统一写到：

```text
evaluation/mmmu/vlmcache_runs/
```

其中：

- `smoke_100/before`：`backup-before-opt-20260615` 的 100 条小规模输出。
- `smoke_100/after`：当前重构分支的 100 条小规模输出。
- `smoke_inputs`：给 before/after 共用的裁剪输入。

旧目录里的历史日志、jsonl、txt 不再作为推荐输出位置；当前分支会清理这些历史产物，旧结果需要时从 `backup-before-opt-20260615` tag 或新的 `vlmcache_runs/` 验证目录查看。

## 位置编码约束

VLMCache 的关键不变量是：背景 tokens 和前景 tokens 可以分开计算或从缓存复用，但它们的 `position_ids` 必须始终对应原图中的原始 logical patch 位置。

- `write_only` 写入背景缓存时，同时保存背景 tokens 和背景 `position_ids`。
- `read_load` 命中时，缓存背景 `position_ids` 与当前前景 `position_ids` 按原图顺序拼接。
- `read_load` 未命中时，使用当前图片背景/前景完整分离后的 tokens 与 `position_ids`。
- `--is-flexible-route` 未命中时直接走 native，避免在无收益场景引入双流 ViT 额外开销。
