# Qwen2/Qwen2.5-VL VLMCache 推理评测

本文档说明本仓库中与 VLMCache 推理重构相关的当前项目结构。官方 Qwen2.5-VL 原始说明保留在 `README.md`，不在这里重复。

## 当前维护范围

| 维度 | 当前内容 |
| --- | --- |
| 模型 | `Qwen2-VL-2B-Instruct`、`Qwen2.5-VL-3B-Instruct` |
| 数据集 | `pope`、`finegym`、`android_control` |
| 方法 | `native`、`vlmcache` |
| 模式 | `read_only`、`write_only`、`read_load`、`--is-flexible-route` |

训练侧暂不纳入本轮重构，仍保留在 `qwen-vl-finetune/`。

## 核心目录

```text
evaluation/mmmu/
  run_inference.py                 # 统一 Python 启动入口
  scripts/run_inference.sh          # 统一 shell 启动入口
  pope_inference.py                 # POPE 数据集入口
  finegym_inference.py              # FineGym 数据集入口
  android_control_inference.py      # AndroidControl 数据集入口
  qwen2_vl/                         # Qwen2/Qwen2.5 模型适配与 VLMCache 接入
    vlmcache_helpers.py             # 两个模型版本共用的 VLMCache 拼接/统计辅助逻辑
  vlmcache/                         # 方法配置、缓存、公共 CLI、验证工具
  datasets/finegym/                 # FineGym 下载与抽帧入口
  vlmcache_runs/                    # 本地结果与验证产物，已 gitignore
```

更细说明见 `evaluation/mmmu/README.md`。

## 统一启动

Native：

```bash
DATASET=pope MODEL=qwen25 METHOD=native CACHE_MODE=read_only LIMIT=100 \
  ./evaluation/mmmu/scripts/run_inference.sh
```

VLMCache worst-case baseline：

```bash
DATASET=pope MODEL=qwen25 METHOD=vlmcache CACHE_MODE=read_only LIMIT=100 \
  ./evaluation/mmmu/scripts/run_inference.sh
```

先离线写缓存，再在线读缓存：

```bash
DATASET=pope MODEL=qwen25 METHOD=vlmcache PIPELINE=write_then_read \
THRESHOLDS="0.1 0.2 0.3" FLEXIBLE_ROUTE=1 \
  ./evaluation/mmmu/scripts/run_inference.sh
```

只打印命令：

```bash
DRY_RUN=1 DATASET=android_control METHOD=vlmcache PIPELINE=write_then_read \
  ./evaluation/mmmu/scripts/run_inference.sh
```

## VLMCache 模式

- `read_only`：逐样本完整生成 mask，并完整执行背景/前景分离 ViT；不读写缓存。
- `write_only`：离线写入背景缓存，可按图片去重准备缓存。
- `read_load`：在线读缓存；命中复用背景 ViT tokens，不命中走分离后的完整 ViT。
- `--is-flexible-route`：命中只跑前景 ViT，不命中直接回退 native。

在线推理阶段的 `read_only` 和 `read_load` 不能因为数据集中存在重复图片就跳过当前样本的 mask 或图片预处理。

## 数据准备与日志

FineGym 下载与抽帧：

```bash
python evaluation/mmmu/datasets/finegym/prepare_finegym.py --help
```

源码结构中只保留数据集入口、模型适配、VLMCache 公共配置和统一脚本。以下内容属于历史探索或本地运行产物，不再作为项目结构维护：

- 旧方法：`cacheblend`、`fuzzy_cache`、`object_only`
- 旧脚本目录：`pope_sh/`、`finegym_sh/`、`android_sh/`
- 旧实验产物：`figure/`、`MMMU/`、`images/MMMU/`、历史中文探索文档、旧日志目录
- 本地运行产物：`evaluation/mmmu/vlmcache_runs/`、`faiss/vlmcache/`

新实验结果默认写入：

```text
evaluation/mmmu/vlmcache_runs/
```

Faiss 缓存默认写入：

```text
faiss/vlmcache/
```

二者均作为运行产物忽略，不作为源码维护。缓存根目录默认是仓库下的 `faiss/`，最终会追加 `vlmcache/<model>/<dataset>/...`；需要覆盖时可传 `--cache-root`，或在 shell 脚本中设置 `CACHE_ROOT`。

## 验证记录

- `evaluation/mmmu/vlmcache/VALIDATION.md`
- `evaluation/mmmu/vlmcache/scripts/README.md`

上游参考：

- `/home/zyy/Qwen2.5-VL-UPSTREAM-BASE-20250515`
- `backup-before-opt-20260615`
