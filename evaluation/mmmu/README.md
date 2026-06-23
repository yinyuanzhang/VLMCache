# Qwen2/Qwen2.5-VL 推理评测结构

本目录现在只维护推理阶段的三类数据集和两类方法：

- 数据集：`pope`、`finegym`、`android_control`
- 模型：`Qwen2-VL-2B-Instruct`、`Qwen2.5-VL-3B-Instruct`
- 方法：`native`、`vlmcache`

训练代码暂不在本轮重构范围内，仍放在仓库原有训练目录中。

## 方法目录

```text
evaluation/mmmu/qwen2_vl/
```

Qwen2-VL 与 Qwen2.5-VL 的模型加载、processor、generation 和 vision transformer 适配都在这里。这里尽量保留官方模型代码结构，只在必要位置接入 VLMCache。

其中 `vlmcache_helpers.py` 放 Qwen2-VL 与 Qwen2.5-VL 共用的 VLMCache 拼接规则、query_key 回退逻辑和统计逻辑。模型版本差异仍留在各自的 `qwen2vl/`、`qwen25vl/` 目录中，避免把官方 forward 签名混在一起。

```text
evaluation/mmmu/vlmcache/
```

VLMCache 的公共配置、缓存实现、命令行参数和验证工具集中在这里：

- `config.py`：统一定义数据集、模型、方法、缓存模式和默认 detector。
- `cli.py`：三套数据集入口共享的命令行参数。
- `runtime.py`：三套数据集入口共享的模型初始化参数、临时 cache mode 切换和收尾逻辑。
- `cache.py`：背景 ViT tokens / position_ids 的 Faiss 缓存实现。
- `compare_outputs.py`：before/after 输出对比工具。
- `VALIDATION.md`：重构前后小规模验证记录。

历史名称 `segmentation-cache` 只作为兼容别名保留；新脚本和新文档统一使用 `vlmcache`。

## 数据集入口

| 数据集 | 推理入口 | 评测/辅助 |
| --- | --- | --- |
| POPE | `pope_inference.py` | `eval_pope.py` |
| FineGym | `finegym_inference.py` | `datasets/finegym/prepare_finegym.py` |
| AndroidControl | `android_control_inference.py` | `evaluate_android_control.py` |

FineGym 的标注和类别文件保留在：

```text
evaluation/mmmu/fineGym/
```

FineGym 的下载与抽帧统一入口放在：

```text
evaluation/mmmu/datasets/finegym/
```

当前重构不再维护旧的 MMMU、SeedBench、Driving、FineAction 入口和历史输出文件。

## 推荐脚本

新的启动、验证和 smoke 脚本集中在：

```text
evaluation/mmmu/scripts/
evaluation/mmmu/vlmcache/scripts/
```

常用脚本：

- `scripts/run_inference.sh`：统一启动入口，支持三数据集、Qwen2/Qwen2.5、native/VLMCache。
- `prepare_smoke_inputs.py`：准备三数据集共用的 100 条 smoke 输入。
- `run_smoke_100.sh`：运行 Qwen2/Qwen2.5 的 100 条小规模验证。
- `compare_smoke_100.sh`：对比重构前后的输出。
- `check_project_structure.py`：检查旧入口、旧方法文件和旧脚本目录没有重新出现。
- `check_layout_invariants.py`：检查 VLMCache 背景/前景 token 与 position_ids 的重排不变量。
- `validate_smoke_matrix.py`：复核 `VALIDATION.md` 记录的 12 个 before/after 条目。

旧的按数据集拆分脚本 `pope_sh/`、`finegym_sh/`、`android_sh/` 已移除，避免继续维护多套重复参数。新实验统一使用 `scripts/run_inference.sh` 和 `vlmcache/scripts/`。

## VLMCache 模式

- `read_only`：每张图片都完整生成 mask，并完整执行背景/前景分离 ViT；不读写缓存，也不初始化 query_key extractor，用于 worst-case baseline。
- `write_only`：离线写入背景缓存，允许针对离线 cache 准备阶段做数据去重。
- `read_load`：在线读取缓存；命中时复用背景 ViT tokens/position_ids，不命中时走分离后的完整 ViT。
- `--is-flexible-route`：最终路线；命中时只跑前景 ViT，不命中时直接回退 native。

注意：`read_only` 和 `read_load` 的在线推理阶段不能因为数据集中存在相同图片就跳过当前样本的图片处理或 mask 生成。

## 日志与运行产物

推荐把新结果统一放到：

```text
evaluation/mmmu/vlmcache_runs/
```

该目录用于本地验证和对比，已加入 `.gitignore`，不作为源码提交。Faiss 缓存默认放在仓库根目录下的 `faiss/vlmcache/`，同样作为运行产物忽略。需要换磁盘时可通过 `--cache-root` 或环境变量 `CACHE_ROOT` / `VLM_CACHE_ROOT` 覆盖缓存根目录。

历史日志、debug jsonl、旧方法输出和临时图片不再放在源码树中维护；需要复查旧结果时，应从 `backup-before-opt-20260615` tag 或当前 `vlmcache_runs/` 验证产物读取。
