# VLMCache 100 条小规模验证

本目录用于重构前/重构后结果对齐验证。目标是每个数据集各跑 100 条：

- POPE
- FineGym
- AndroidControl

默认验证 `native/read_only` 和 `vlmcache/read_only`。`read_only`、`read_load` 都必须逐条样本完整推理，不能因为图片重复跳过 mask 或图像预处理；只有 `write_only` 作为离线缓存准备阶段时，才允许按图片去重。

FineGym 原始数据若只有视频文件，可在准备 smoke 输入时加：

```bash
--finegym-video-root /data/share/finegym --finegym-extract-missing
```

脚本会根据 `gym99_val_element.txt` 中 instance id 的 `E_..._A_...` 时间戳抽出最小 100 帧验证子集。

完整 FineGym 数据集的下载与抽帧统一放在 `evaluation/mmmu/datasets/finegym/prepare_finegym.py`。这里的 smoke 输入准备脚本只负责构造重构前后对齐验证用的小规模子集。

## 轻量结构检查

这些检查不加载模型，适合每轮重构后先跑一遍：

```bash
python evaluation/mmmu/vlmcache/scripts/check_project_structure.py
python evaluation/mmmu/vlmcache/scripts/check_layout_invariants.py
```

- `check_project_structure.py`：确认当前推理目录仍只保留三数据集入口、`native/vlmcache` 两方法和统一脚本，旧入口/旧方法文件没有回潮。
- `check_layout_invariants.py`：确认 VLMCache 背景/前景重排时 tokens 与 `position_ids` 的对应关系没有被破坏。
- `validate_smoke_matrix.py`：复核 `VALIDATION.md` 中记录的 Qwen2/Qwen2.5、三数据集、已知 mismatch 数量。

`check_project_structure.py` 同时会拦住旧实验目录和历史探索产物回流，例如 `cacheblend` / `fuzzy_cache` / `object_only` 文件、`pope_sh` / `finegym_sh` / `android_sh` 脚本目录、`figure`、`MMMU`、旧 `faiss/cacheblend`、以及顶层历史中文笔记。`evaluation/mmmu/vlmcache_runs/` 和 `faiss/vlmcache/` 是本地运行产物，已由 `.gitignore` 忽略，不作为源码结构提交。

## 推荐流程

1. 在 `backup-before-opt-20260615` 对应 worktree 跑 before。
2. 在当前重构分支跑 after。
3. 用 `compare_smoke_100.sh` 比较输出文本和样本数量。

示例：

```bash
conda activate qwen2
RUN_NAME=after CUDA_VISIBLE_DEVICES=0 ./evaluation/mmmu/vlmcache/scripts/run_smoke_100.sh
BEFORE_ROOT=/path/to/before/results AFTER_ROOT=/path/to/after/results ./evaluation/mmmu/vlmcache/scripts/compare_smoke_100.sh
python evaluation/mmmu/vlmcache/scripts/validate_smoke_matrix.py
```

`run_smoke_100.sh` 只面向当前重构后的统一结构，内部调用 `evaluation/mmmu/run_inference.py`，不再包含旧入口名或旧方法参数。默认跑 Qwen2.5-VL-3B；需要跑 Qwen2-VL-2B 时可覆盖 `MODEL=qwen2`；需要只打印命令时可设置 `DRY_RUN=1`。

常用覆盖项：

- `VLM_CACHE_MODE=read_load`：把 VLMCache smoke 改为读缓存模式。
- `FLEXIBLE_ROUTE=1`：开启最终路由；由统一入口保证只传给 `read_load`。
- `USE_LIGHTWEIGHT_QUERY_KEY=0`：关闭轻量 query_key。
- `QUERY_KEY_EXTRACTOR_TYPE=resnet50`、`POOLING_TYPE=max`、`MASK_WINDOWS_GRANULARITY_SIZE=2`：覆盖 VLMCache 消融参数。
- `CACHE_ROOT=/path/to/faiss`：指定缓存根目录。
- `EXTRA_ARGS="--yolo-model-path /path/to/detector.pt"`：追加少量实验参数。

可用 `SIMILARITY_THRESHOLD=0.314160` 为 FineGym 的 read/load 验证创建独立缓存目录，避免复用历史 cache。

`compare_outputs.py` 会检查：

- before 是否 100 条
- after 是否 100 条
- 样本 id 是否一致
- 输出文本是否一致

如果重构修复了旧代码错误导致结果不同，需要在重构记录中单独说明差异原因。

## POPE 400 条并行验证

POPE 前 400 条用于观察 VLMCache/read_only 与 native 的小误差，单卡顺序跑太慢时可以用
`parallel_pope_validate.py`。它不使用 DDP/ZeRO，只是把 POPE random 子集按 `offset/limit`
切到多个独立推理进程，最后按 shard 顺序合并并计算 acc/native 一致率。

示例：

```bash
conda activate qwen2
python evaluation/mmmu/vlmcache/scripts/parallel_pope_validate.py \
  --gpus 4,5,6,7 \
  --limit 400 \
  --output-root /data/yinyuan/output_finetune/inference_validation \
  --run-name qwen25_visualrefine_step50_delta_eval400 \
  --method-type vlmcache \
  --cache-mode read_only \
  --model qwen25 \
  --vlmcache-visual-refine \
  --vlmcache-visual-refine-gate-init 1.0 \
  --vlmcache-visual-refine-init-source last_block \
  --vlmcache-trainable-delta-path /path/to/trainable_delta_steps/step-000050.pt
```

默认会读取：

- label: `/home/zyy/autodl-tmp/playground/data/eval/pope/coco/coco_pope_random.json`
- native reference: `/data/yinyuan/output_finetune/inference_validation/qwen25_pope_key_limit400_20260616/pope/pope_Qwen2.5-VL-3B-Instruct_native_read_only.jsonl`

输出包括：

- shard: `<output-root>/<run-name>/pope/shards/*.jsonl`
- 合并结果: `<output-root>/<run-name>/pope/merged.jsonl`
- 指标: `<output-root>/<run-name>/pope/merged.metrics.json`

调度参数 `--gpus/--offset/--limit/--answers-file/--output-root/--run-name` 由脚本管理，
其余模型和 VLMCache 参数原样转发给 `run_inference.py`。
