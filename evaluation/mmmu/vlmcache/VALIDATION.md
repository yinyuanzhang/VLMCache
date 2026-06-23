# VLMCache 重构验证记录

本文档记录本轮推理侧重构后的 100 条小规模 before/after 验证。before 使用 `backup-before-opt-20260615` 对应的 clean worktree，after 使用当前重构分支。训练阶段未纳入本轮验证。

## 输入与产物

- 统一输入：`evaluation/mmmu/vlmcache_runs/smoke_inputs_full/`
- Qwen2.5 before/after：`evaluation/mmmu/vlmcache_runs/smoke_100/before*` 与 `after*`
- Qwen2 before/after：`evaluation/mmmu/vlmcache_runs/smoke_100/qwen2_before_full` 与 `qwen2_after_full`
- 对比工具：`evaluation/mmmu/vlmcache/compare_outputs.py`
- 矩阵验证：`evaluation/mmmu/vlmcache/scripts/validate_smoke_matrix.py`

POPE 与 AndroidControl 输出为 jsonl；FineGym 输出为 json，末尾包含 summary。

## 当前分支极小真实 smoke

2026-06-16 在 `qwen2` conda 环境、`CUDA_VISIBLE_DEVICES=7` 下，对当前重构分支做了 POPE limit=1 真实推理验证：

| 模型 | 命令目标 | 输出文件 | 行数 | 输出文本 | 关键现象 |
| --- | --- | --- | ---: | --- | --- |
| Qwen2.5-VL-3B | `native/read_only` | `vlmcache_runs/goal_smoke_after/pope/*native_read_only.jsonl` | 1 | `Yes` | native 日志不再携带 detector/cache 参数 |
| Qwen2.5-VL-3B | `vlmcache/read_only` | `vlmcache_runs/goal_smoke_after/pope/*vlmcache_read_only*.jsonl` | 1 | `Yes` | 逐样本生成 mask，No Cache 图像 token 长度 600 |
| Qwen2.5-VL-3B | `vlmcache/write_only` | `vlmcache_runs/goal_smoke_after_cache/pope/*write_only*.jsonl` | 1 | `Yes` | 写入临时缓存 `/tmp/vlmcache-goal-smoke/...`，缓存条目数 1 |
| Qwen2.5-VL-3B | `vlmcache/read_load` | `vlmcache_runs/goal_smoke_after_cache/pope/*read_load*.jsonl` | 1 | `Yes` | 命中缓存 1/1，重算图像 token 长度从 600 降到 32 |
| Qwen2-VL-2B | `native/read_only` | `vlmcache_runs/goal_smoke_qwen2_after/pope/*native_read_only.jsonl` | 1 | `Yes` | native 路径可运行 |
| Qwen2-VL-2B | `vlmcache/read_only` | `vlmcache_runs/goal_smoke_qwen2_after/pope/*vlmcache_read_only*.jsonl` | 1 | `Yes` | Qwen2 custom ViT 双流路径可运行 |
| Qwen2-VL-2B | `vlmcache/write_only` | `vlmcache_runs/goal_smoke_qwen2_after_cache/pope/*write_only*.jsonl` | 1 | `Yes` | 写入临时缓存 `/tmp/vlmcache-goal-smoke-qwen2/...`，缓存条目数 1 |
| Qwen2-VL-2B | `vlmcache/read_load` | `vlmcache_runs/goal_smoke_qwen2_after_cache/pope/*read_load*.jsonl` | 1 | `Yes` | 命中缓存 1/1，重算图像 token 长度从 600 降到 32 |

随后修正了 `read_only` 下不必要的 query_key extractor 初始化。复跑 `vlmcache/read_only limit=1` 到 `vlmcache_runs/goal_smoke_after_no_query/`，输出仍为 `Yes`，日志中不再出现 `Initialized lightweight query_key extractor`，也不再出现 query_key extractor 的 checkpoint 权重 warning。

这组 smoke 只证明当前分支的基本真实推理链路可运行；完整目标仍需要保留 100 条 before/after 对齐验证。

## 结果矩阵

| 模型 | 数据集 | 方法/模式 | before | after | mismatch | 说明 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Qwen2.5-VL-3B | POPE | native/read_only | 100 | 100 | 0 | 原生路径一致 |
| Qwen2.5-VL-3B | POPE | vlmcache/read_only | 100 | 100 | 0 | worst-case 双流 ViT 一致 |
| Qwen2.5-VL-3B | AndroidControl | native/read_only | 100 | 100 | 0 | 原生路径一致 |
| Qwen2.5-VL-3B | AndroidControl | vlmcache/read_only | 100 | 100 | 0 | 使用 GUI detector |
| Qwen2.5-VL-3B | FineGym | native/read_only | 100 | 100 | 0 | 原生路径一致，accuracy 100% |
| Qwen2.5-VL-3B | FineGym | vlmcache/read_load | 100 | 100 | 3 | 新实现命中后真正只重算前景 ViT；before/after accuracy 均为 96% |
| Qwen2-VL-2B | POPE | native/read_only | 100 | 100 | 0 | 原生路径一致 |
| Qwen2-VL-2B | POPE | vlmcache/read_only | 100 | 100 | 0 | worst-case 双流 ViT 一致 |
| Qwen2-VL-2B | AndroidControl | native/read_only | 100 | 100 | 0 | 原生路径一致 |
| Qwen2-VL-2B | AndroidControl | vlmcache/read_only | 100 | 100 | 0 | 使用 GUI detector |
| Qwen2-VL-2B | FineGym | native/read_only | 100 | 100 | 0 | 原生路径一致，accuracy 65% |
| Qwen2-VL-2B | FineGym | vlmcache/read_only | 100 | 100 | 16 | 旧 FineGym 代码会把 segmentation-cache 隐式改成 read-load；新实现按目标保持 read_only，accuracy 65% |

## 已知差异解释

### FineGym 的旧 read_only 并不是真正 read_only

旧 `qwen25_vl_finegym.py` 在 `backup-before-opt-20260615` 中曾把多个历史方法统一改成 read-load：

```python
if args.method_type in ["segmentation-cache", "fuzzy-cache", "cacheblend"]:
    default_cache_mode = "read-load"
```

这里的 `fuzzy-cache` / `cacheblend` 只是解释 before 分支差异的历史代码名称，当前重构后的方法集合只保留 `native` 和 `vlmcache`。因此旧代码即使外部传入 `--cache-mode read-only`，只要方法是 segmentation-cache，就会在 FineGym 内部切成 read-load，并且首帧 write、后续帧 read-load。当前重构修正为：只有显式传 `read_load` 时才做这一套序列缓存模拟；`read_only` 必须逐帧完整走背景/前景分离 ViT，不允许隐式读写缓存。

### Qwen2.5 FineGym read_load 的 3 条差异

当前 `read_load` 已实现真实缓存复用：命中时先查缓存，只运行 foreground-only ViT，然后把缓存背景 tokens/position_ids 与当前前景 tokens/position_ids 拼接送入 LLM。旧实现没有完全做到这一点，所以输出允许出现少量差异；本次 100 条中 accuracy 保持 96%。

## 静态检查

- `python -m py_compile` 覆盖推理入口、Qwen2/Qwen2.5 generation/vision、VLMCache 配置和验证脚本。
- 所有改动 shell 脚本通过 `bash -n`。
- `check_layout_invariants.py` 通过，确认缓存背景 `position_ids` 形状为 `(3, 1, N)`，且对应原图 logical token 位置。
- `validate_smoke_matrix.py` 已对当前 `vlmcache_runs/smoke_100/` 中 12 个 before/after 条目完成复核：12 passed、0 failed、0 missing；summary 写入 `validation_matrix_summary.json` 运行产物。

## Qwen2.5-VL read_only 分布偏移验证

2026-06-16 使用 `conda qwen2`、Qwen2.5-VL-3B-Instruct、POPE random 前 400 条，验证
`vlmcache/read_only` 相对 native 的误差来源。结果路径在：

- 关键三组：`/data/yinyuan/output_finetune/inference_validation/qwen25_pope_key_limit400_20260616/`
- 拆分消融：`/data/yinyuan/output_finetune/inference_validation/qwen25_pope_ablation_more_limit400_20260616/`
- halo 半径 3：`/data/yinyuan/output_finetune/inference_validation/qwen25_pope_halo3_limit400_20260616/`
- halo 上界：`/data/yinyuan/output_finetune/inference_validation/qwen25_pope_halo999_limit400_20260616/`

### 消融结论

| 模式 | 含义 | 与 native 一致率 | 差异数 |
| --- | --- | ---: | ---: |
| `native` | 官方整图 ViT + 原始图像 token 顺序 | 100.00% | 0/400 |
| `native_vit_original_order` | VLMCache wrapper/mask 生成，但 ViT 和 LLM 顺序保持 native | 100.00% | 0/400 |
| `native_vit_bg_first` | 官方整图 ViT + 背景在前、前景在后，并保留原图 `position_ids` | 99.25% | 3/400 |
| `split_vit_original_order` | 背景/前景分离 ViT + 原始图像 token 顺序 | 96.00% | 16/400 |
| 当前 `read_only` | 背景/前景分离 ViT + 背景在前、前景在后 | 96.50% | 14/400 |

因此主要偏移来自 **split ViT 缺少背景/前景交互**，不是 VLMCache wrapper，也不是
bg-first token 重排本身。`native_vit_bg_first` 仍调用 `reorder_vlmcache_image_tokens`，
即图像 token 序列重排后，每个 token 的 `position_ids` 仍对应原图 logical patch 位置。

### Halo 小重算验证

`--vlmcache-halo-radius` 表示前景 ViT 额外带多少圈背景窗口作为上下文；halo 背景输出会丢弃，
最终真实背景输出仍来自背景流。该参数只允许在 `read_only` 中使用，避免污染 `write_only/read_load`
的缓存语义。

| 模式 | 与 native 一致率 | 差异数 | 说明 |
| --- | ---: | ---: | --- |
| `halo=0` | 96.50% | 14/400 | 原始 read_only |
| `halo=2` | 98.50% | 6/400 | 明显减少 split ViT 偏移 |
| `halo=3` | 98.50% | 6/400 | 与 halo=2 完全相同 |
| `halo=999` | 98.50% | 6/400 | 上界实验；继续扩大 halo 不再改善 |

结论：`halo=2` 是当前最合理的无训练候选。剩余 6/400 差异不是继续扩大 halo 能解决的，
下一步应固定 `halo=2` 做 read_only 分布下的 LLM 微调/蒸馏；轻量 foreground-to-background
exchange 放在微调后仍不足时再考虑。

### 训练路径验证

训练侧已接入同一个 `vlmcache_halo_radius` 参数，复用推理中的 Qwen2.5-VL VLMCache visual
forward，不维护第二套窗口/位置编码逻辑。单步 smoke：

```text
Qwen2.5-VL-3B + vlmcache/read_only + halo=2
max_steps=1, skip_final_save=True, SAVE_STRATEGY=no
train_loss=2.2628
```

日志路径：

```text
/data/yinyuan/output_finetune/qwen25_vlmcache_halo2_train_smoke_1step_nosave_20260616.log
```

正式数据 100 step no-save 稳定性验证：

```text
Qwen2.5-VL-3B + vlmcache/read_only + halo=2
dataset=llava, CUDA_VISIBLE_DEVICES=4,6,7, grad_accum_steps=8
max_steps=100, SAVE_STRATEGY=no, skip_final_save=True
train_runtime=5215.9251s, train_loss=0.790020
loss_avg=0.790015
loss_first10=0.848410
loss_11_50=0.785975
loss_51_100=0.781568
```

日志路径：

```text
/data/yinyuan/output_finetune/qwen25_vlmcache_halo2_train_100step_nosave_run2_20260616.log
```

该实验只证明 `halo=2` 的 read_only 训练可稳定加大到 100 step；因为没有保存权重，
不能据此判断 POPE 400 条上和 native 的一致率是否改善。效果验证需要保存一个训练后模型，
再使用同一批 400 条样本复测。

后续保存完整微调模型时需要预留约 8GB 以上空间；当前 `/data` 空间紧张时建议先用
`SAVE_STRATEGY=no` 做 smoke，确认前后向无误后再执行保存版训练。

### 500 step 普通 SFT 结果

2026-06-16/17 跑了一个保存完整权重的 500 step 小规模微调：

```text
Qwen2.5-VL-3B + vlmcache/read_only + halo=2
dataset=llava, CUDA_VISIBLE_DEVICES=4,6,7, grad_accum_steps=8
max_steps=500, SAVE_STRATEGY=no, skip_final_save=False
output=/data/yinyuan/output_finetune/qwen25_vlmcache_readonly_halo2_500step_3gpu_20260616_2335
train_runtime=25436.9241s, train_loss=0.730384
loss_avg=0.730383
loss_1_50=0.801322
loss_51_100=0.768210
loss_101_200=0.760345
loss_201_300=0.717379
loss_301_400=0.682193
loss_401_500=0.707231
```

训练本身是稳定的，最终保存的 HF 权重约 7.0GB，能够被推理脚本直接加载。然后使用同一批
POPE random 400 条复测：

| 模式 | acc | 与 native 一致率 | 差异数 | yes ratio |
| --- | ---: | ---: | ---: | ---: |
| `native` | 89.50% | 100.00% | 0/400 | 43.25% |
| `halo=2` 未训练 | 89.00% | 98.50% | 6/400 | 42.75% |
| `halo=2` 500 step SFT, 推理 YOLO-n | 84.75% | 91.25% | 35/400 | 40.00% |
| `halo=2` 500 step SFT, 推理 YOLO-l | 84.75% | 91.25% | 35/400 | 40.00% |

训练后的模型修复了未训练 `halo=2` 的 4 个差异点：

```text
129, 205, 251, 271
```

但新引入了 33 个相对 native 的回退：

```text
4, 12, 14, 19, 46, 54, 61, 123, 149, 152, 159, 167, 174, 183,
191, 206, 213, 215, 224, 229, 231, 233, 234, 265, 285, 297,
305, 316, 317, 326, 338, 366, 393
```

YOLO-n 和 YOLO-l 的 trained 推理结果完全一致，说明这次回退不是训练/推理分割模型不一致导致的。
更合理的解释是：普通 `llava` SFT 的目标不是“贴近 native teacher”，它会改变 Qwen2.5-VL 原本
在 POPE 上的 yes/no 决策边界；因此继续增加普通 SFT step 不适合作为修复 split-ViT 分布偏移的方法。

下一步训练应改为 native teacher 约束，例如答案级蒸馏或 logits/KL 蒸馏：输入仍使用
`vlmcache/read_only + halo=2`，但监督目标来自 native Qwen2.5-VL 在同一问题上的输出分布/答案，
而不是普通 SFT 数据的标准答案。

### native teacher 答案蒸馏准备

2026-06-17 增加了 POPE native-teacher SFT 数据构造入口：

```text
tool=qwen-vl-finetune/tools/build_pope_teacher_sft.py
dataset_name=pope_teacher
dataset_config=qwen-vl-finetune/qwenvl/data/__init__.py
smoke_script=qwen-vl-finetune/scripts/sft_qwen25_vlmcache_halo2_teacher_smoke.sh
```

`pope_teacher` 的 annotation 和图片根目录由环境变量控制：

```text
POPE_TEACHER_ANNOTATION=/data/yinyuan/output_finetune/teacher_data/pope_native_teacher_sft_401_800.json
POPE_TEACHER_IMAGE_ROOT=/home/zyy/autodl-tmp/playground/data/eval/pope/val2014
```

已准备两组 400 条数据：

| 用途 | 问题范围 | teacher 来源 | SFT 文件 | yes ratio |
| --- | --- | --- | --- | ---: |
| 验证集/历史对齐 | POPE random 1-400 | 已有 native 结果 | `/data/yinyuan/output_finetune/teacher_data/pope_native_teacher_sft_first400.json` | 43.25% |
| 非重叠训练集 | POPE random 401-800 | 新跑 native 结果 | `/data/yinyuan/output_finetune/teacher_data/pope_native_teacher_sft_401_800.json` | 45.25% |

第 401-800 条 native teacher 生成命令的输出：

```text
/data/yinyuan/output_finetune/teacher_data/native_teacher_answers/qwen25_pope_native_teacher_401_800_20260617/pope/pope_Qwen2.5-VL-3B-Instruct_native_read_only.jsonl
/data/yinyuan/output_finetune/teacher_data/qwen25_pope_native_teacher_401_800_20260617.log
```

蒸馏训练链路 smoke：

```text
Qwen2.5-VL-3B + vlmcache/read_only + halo=2
dataset=pope_teacher(first400 teacher file), CUDA_VISIBLE_DEVICES=4,5,6,7
max_steps=5, grad_accum_steps=1, SAVE_STRATEGY=no, skip_final_save=True
train_runtime=71.3969s, train_loss=0.399506
log=/data/yinyuan/output_finetune/qwen25_vlmcache_halo2_teacher_smoke_5step_20260617_065531.log
```

这只证明 native-teacher 数据入口和 `vlmcache/read_only + halo=2` 反传链路可用；不能作为效果结论。

随后使用非重叠的 401-800 teacher 数据做了 100 step no-save 稳定性验证：

```text
Qwen2.5-VL-3B + vlmcache/read_only + halo=2
dataset=pope_teacher(401-800 teacher file), CUDA_VISIBLE_DEVICES=4,5,6,7
max_steps=100, grad_accum_steps=1, SAVE_STRATEGY=no, skip_final_save=True
train_runtime=601.5665s, train_loss=0.336450
loss_1_10=0.396690
loss_11_50=0.353203
loss_51_100=0.311010
log=/data/yinyuan/output_finetune/teacher_data/qwen25_vlmcache_halo2_native_teacher_401_800_100step_nosave_20260617_070224.log
```

100 step no-save 说明答案级 native-teacher 目标可以稳定训练，且区间平均 loss 下降。
随后保存了 10 step 与 100 step 两个完整权重，并在 POPE random 前 400 条上复测。结果表明：
**答案级 native-teacher SFT 会明显拉偏 yes/no 决策边界，不能通过简单加大 step 解决。**

| 模式 | acc | 与 native 一致率 | 差异数 | yes ratio |
| --- | ---: | ---: | ---: | ---: |
| `native` | 89.50% | 100.00% | 0/400 | 43.25% |
| `halo=2` 未训练 | 89.00% | 98.50% | 6/400 | 42.75% |
| `halo=2` 普通 SFT 500 step | 84.75% | 91.25% | 35/400 | 40.00% |
| `halo=2` native-teacher 100 step | 83.50% | 90.00% | 40/400 | 38.75% |
| `halo=2` native-teacher 10 step | 83.00% | 89.50% | 42/400 | 38.25% |

保存权重与日志：

```text
teacher 100 step:
/data/yinyuan/output_finetune/qwen25_vlmcache_halo2_native_teacher_401_800_100step_save_20260617_071424
/data/yinyuan/output_finetune/teacher_data/qwen25_vlmcache_halo2_native_teacher_401_800_100step_save_20260617_071424.log

teacher 10 step:
/home/zyy/output_finetune/qwen25_vlmcache_halo2_native_teacher_401_800_10step_save_20260617_073107
/data/yinyuan/output_finetune/teacher_data/qwen25_vlmcache_halo2_native_teacher_401_800_10step_save_20260617_073107.log
```

10 step 并不是“太少看不出变化”：它已经把与 native 的差异从 6/400 放大到 42/400；
100 step 也没有恢复，仍有 40/400 差异。二者共同说明，当前的 full LLM answer-level CE
目标会全局改变 Qwen2.5-VL 在 POPE yes/no 任务上的输出边界。后续不应继续沿着“增加普通 SFT
或答案级 teacher SFT step”方向推进，而应改为更局部的补偿：例如冻结 LLM、训练一个
foreground-to-background 轻量交换/adapter，或使用 native hidden/logit 对齐目标约束新增模块，
避免让完整 LLM 重新学习 yes/no 决策习惯。

### foreground-to-background exchange 初步接入

2026-06-17 按上述结论接入了一个更局部的补偿模块：

```text
module=evaluation/mmmu/qwen2_vl/qwen25vl/vlmcache_exchange.py
inference_arg=--vlmcache-exchange
training_arg=--vlmcache_exchange_enabled True
train_only_arg=--tune_vlmcache_exchange True --tune_mm_llm False --tune_mm_vision False --tune_mm_mlp False
smoke_script=qwen-vl-finetune/scripts/sft_qwen25_vlmcache_halo2_exchange_smoke.sh
```

模块位置：Qwen2.5-VL split ViT 输出 `image_embeds` 后、bg-first LLM 重排前。背景 token 不更新；
前景 token 通过 cross-attention 查询背景 token，并以 gated residual 写回前景：

```text
foreground <- foreground + tanh(gate) * CrossAttn(foreground, background)
background <- background
```

这样满足当前约束：

- 背景 token 仍在前，前景 token 仍在后；
- 背景表示不被写回修改，未来仍可作为缓存对象；
- 默认关闭，不影响现有 `native`、`vlmcache/read_only`、`write_only/read_load`；
- `gate_init=0.0` 时即使开启模块，初始也是恒等映射，便于做插入点 sanity；
- 空前景/空背景时仍用 1 个 dummy token 调用模块，但不写回真实 token，避免 ZeRO-3 下不同 rank 子模块调用顺序不一致。

已完成 sanity：

| 验证 | 结果 |
| --- | --- |
| `python -m py_compile` | 通过：config/cli/runtime/model/Qwen2.5 generation/exchange/train 参数与脚本 |
| exchange CPU 恒等性 | `gate_init=0.0` 时 `max_abs_diff=0.0` |
| `run_inference.py --dry-run` | 子命令正确携带 `--vlmcache-exchange*`，输出名包含 `halo_2_exchange_heads_8` |
| POPE limit=1 真实推理 | `halo=2 + exchange(gate=0)` 输出 `Yes`，统计为 no-cache 600 image tokens |
| 单卡训练 smoke | 冻结 Vision/Merger/LLM，只训练 exchange，`max_steps=1` 成功，`train_loss=0.057892`，`grad_norm=0.004547`，未保存完整模型 |

单卡训练 smoke 命令要点：

```text
conda=qwen2
CUDA_VISIBLE_DEVICES=7
DATASETS=pope_teacher
VLMCACHE_HALO_RADIUS=2
VLMCACHE_EXCHANGE_ENABLED=True
TUNE_MM_LLM=False
TUNE_VLMCACHE_EXCHANGE=True
GRADIENT_CHECKPOINTING=False
DATALOADER_NUM_WORKERS=0
MAX_STEPS=1
OUTPUT_DIR=/tmp/qwen25-vlmcache-exchange-debug-1step
```

备注：曾尝试 4 卡 ZeRO-3 + `gradient_checkpointing=True` 的 1-step exchange smoke；运行 8 分钟仍无 step
输出后主动中止。GPU 一直处于 100% 利用率，说明不是空转，但该路径不适合作为快速 smoke。
原因是 exchange 位于 LLM 前，即使冻结 LLM，训练 exchange 仍需要梯度穿过完整 LLM 回传到视觉 token；
因此它节省的是可训练参数和优化器状态，不会消除训练时的 LLM backward。后续快速验证建议使用单卡
`GRADIENT_CHECKPOINTING=False`；正式多卡训练再单独评估 ZeRO-3 配置。

### exchange adapter 保存/加载与 100 step 结果

2026-06-17 增加了 exchange adapter-only 保存/加载能力，避免在磁盘空间紧张时保存完整
Qwen2.5-VL 权重：

```text
save_api=model.save_vlmcache_exchange(path)
load_arg=--vlmcache-exchange-checkpoint-path <path>
adapter=/tmp/qwen25-vlmcache-exchange-zeroinit-fixed-gate1-lr1e-4-100step/vlmcache_exchange.pt
```

注意：HuggingFace `from_pretrained` 会在模型构造后初始化 checkpoint 中缺失的新模块参数。
因此 exchange 的 reset/load 必须发生在 `from_pretrained(...)` 之后，否则 zero-init 或 checkpoint
load 会被 missing-key 初始化覆盖。当前已通过 `prepare_vlmcache_exchange_after_pretrained_load()`
修正这一点；更早的 exchange 结果不能作为严格效果结论。

在修正后，做了一个干净的 zero-init exchange adapter 训练：

```text
Qwen2.5-VL-3B + vlmcache/read_only + halo=2 + exchange
dataset=pope_teacher(401-800 teacher file), CUDA_VISIBLE_DEVICES=7
trainable=exchange only, LLM/Vision/Merger frozen
max_steps=100, lr=1e-4, zero_init_output=True, gate_init=1.0
train_runtime=113.9602s, train_loss=0.348866
adapter=/tmp/qwen25-vlmcache-exchange-zeroinit-fixed-gate1-lr1e-4-100step/vlmcache_exchange.pt
```

训练后的 adapter 参数确认发生更新：

```text
gate=1.0
tanh(gate)=0.76171875
out_proj_norm=1.32259
out_proj_bias_norm=0.03066
```

随后在 POPE random 前 400 条复测：

```text
/tmp/vlmcache-eval/qwen25_exchange_zeroinit_fixed_lr1e4_100step_eval400/pope/
pope_Qwen2.5-VL-3B-Instruct_vlmcache_read_only_halo_2_exchange_heads_8_adapter_zeroinit_gate_1_resnet18_window_4_avg.jsonl
```

| 模式 | acc | 与 native 一致率 | 差异数 | yes ratio |
| --- | ---: | ---: | ---: | ---: |
| `native` | 89.50% | 100.00% | 0/400 | 43.25% |
| `halo=2` 未训练 | 89.00% | 98.50% | 6/400 | 42.75% |
| `halo=2 + exchange adapter 100 step` | 89.25% | 98.25% | 7/400 | 42.50% |

差异点：

```text
halo=2 未训练: 129, 205, 251, 263, 271, 295
exchange 100 step: 129, 205, 251, 263, 266, 271, 295
fixed_old: none
new_regression: 266
```

结论：当前 answer-level teacher 目标下，100 step 的轻量 exchange adapter 没有修复原来的 6 个
read_only 差异点，反而新增 1 个回归。因此此结果不支持继续简单加大 step。下一轮应优先改变
监督信号，而不是只加训练步数：例如对齐 native hidden/logits、只训练更靠近视觉侧的小模块，
或直接做 split/full ViT token 级蒸馏。

### visual-token distillation 诊断

2026-06-17 进一步接入了 native ViT visual-token 蒸馏开关，用于验证 split/halo 后的视觉 token
是否仍偏离 native：

```text
training_args:
--vlmcache_visual_distill_enabled
--vlmcache_visual_distill_weight
--vlmcache_visual_distill_foreground_only
--vlmcache_visual_distill_only

script:
qwen-vl-finetune/scripts/sft_qwen25_vlmcache_halo2_visual_distill_exchange_smoke.sh
```

该模式中：

- teacher = 同一个 Qwen2.5-VL 的 native full-image ViT 输出；
- student = `vlmcache/read_only + halo=2 + exchange` 的视觉输出；
- `visual_distill_only=True` 时跳过 LLM CE，只返回 visual MSE loss；
- 默认只训练 exchange adapter，Vision/Merger/LLM 全冻结。

实现过程中修正了两个 ZeRO-3 相关问题：

1. adapter-only 保存必须先 gather ZeRO-3 分片参数，否则 `cross_attn.*weight` 可能保存成空 tensor；
2. `zero_init_output` 的 reset 也必须对 ZeRO-3 参数先 gather 再写入，否则 out_proj 可能保留随机初始化。

验证命令：

```text
LR=0, max_steps=1:
/tmp/qwen25-vlmcache-visual-distill-exchange-zeroreset-lr0/vlmcache_exchange.pt
```

保存出的权重满足：

```text
cross_attn.in_proj_weight shape=(6144, 2048), nonzero=12582912
cross_attn.out_proj.weight shape=(2048, 2048), nonzero=0
cross_attn.out_proj.bias shape=(2048,), nonzero=0
```

因此 adapter 保存和 identity-start reset 已经在 ZeRO-3 下验证通过。

随后做了两个 `LR=0` 诊断：

| 诊断 | max steps | train_loss | 现象 |
| --- | ---: | ---: | --- |
| foreground-only visual MSE | 35/100 后中止 | 逐步均为 0 | `halo=2` 下前景 visual token 已经和 native 对齐，训练没有梯度 |
| all-token visual MSE | 20 | 0.3980 | 全部视觉 token 和 native 仍有明显差异 |

结合差异集合：

```text
native_vit_bg_first: [183, 205, 263]
halo=2 read_only:    [129, 205, 251, 263, 271, 295]
overlap:             [205, 263]
halo_only:           [129, 251, 271, 295]
```

当前判断：

- `halo=2` 已经基本补齐前景局部/全局 visual context；
- 剩余 visual 偏移主要在背景 token，因为背景流仍然看不到前景；
- 但背景 token 未来需要可缓存，不能简单改成 background-attends-foreground；
- 因此 foreground-only visual MSE 不是有效优化方向，不应继续加 step；
- 下一步更合理的是做 LLM 侧或 logits/hidden 级蒸馏，让前景 token 或轻量 adapter 补偿背景不可变带来的输出差异，而不是直接要求前景 visual token 更接近 native。

### logits distillation + exchange 结果

2026-06-17 继续接入 native logits 蒸馏：输入仍是
`vlmcache/read_only + halo=2 + exchange`，teacher 是同一模型的 native full-image 路径，
只在 answer token 位置做 KL 蒸馏；Vision/Merger/LLM 全冻结，只训练 exchange adapter。

训练脚本：

```text
qwen-vl-finetune/scripts/sft_qwen25_vlmcache_halo2_logits_distill_exchange_smoke.sh
```

100 step 配置与产物：

```text
dataset=pope_teacher, CUDA_VISIBLE_DEVICES=7
max_steps=100, logits_distill_only=True, gate_init=1.0, zero_init_output=True
train_runtime=223.7209s, train_loss=0.017194
adapter=/tmp/qwen25-vlmcache-logits-distill-exchange-100step/vlmcache_exchange.pt
```

adapter 确认发生更新：

```text
gate=1.0
fg_norm.bias norm=0.02743
bg_norm.bias norm=0.02174
cross_attn.in_proj_weight norm=55.5333
cross_attn.out_proj.weight norm=1.24489
cross_attn.out_proj.bias norm=0.02752
```

使用该 adapter 在 POPE random 前 400 条复测：

```text
/tmp/vlmcache-eval/qwen25_exchange_logits_distill_100step_eval400/pope/
pope_Qwen2.5-VL-3B-Instruct_vlmcache_read_only_halo_2_exchange_heads_8_adapter_zeroinit_gate_1_resnet18_window_4_avg.jsonl
```

| 模式 | acc | 与 native 一致率 | 差异数 | yes ratio |
| --- | ---: | ---: | ---: | ---: |
| `native` | 89.50% | 100.00% | 0/400 | 43.25% |
| `halo=2` 未训练 | 89.00% | 98.50% | 6/400 | 42.75% |
| `halo=2 + exchange logits distill 100 step` | 88.75% | 98.25% | 7/400 | 42.50% |

差异点：

```text
halo=2 未训练: 129, 205, 251, 263, 271, 295
logits distill 100 step: 129, 183, 205, 251, 263, 271, 295
fixed_old: none
new_regression: 183
```

结论：10 step 确实只适合 smoke，但在当前 exchange adapter + answer-token logits KL
设置下，加到 100 step 仍未改善 POPE 400 与 native 的一致性，反而新增 1 个回归。因此问题不是
“步数太少”这一单点，而是当前可训练模块/监督位置仍不足以修复剩余偏移。下一步应优先换目标：
例如更直接地对齐 LLM 中间 hidden state、对齐图像 token 被 LLM 消费后的首层 hidden，或设计只影响
foreground token 的更强补偿模块；不建议继续盲目把同一配置加到更多 step。

### hidden-state distillation + exchange 结果

2026-06-17 接入 native hidden-state 蒸馏，继续验证上一节提出的“换更密集监督信号”是否有效：

```text
training_args:
--vlmcache_hidden_distill_enabled
--vlmcache_hidden_distill_weight
--vlmcache_hidden_distill_layer
--vlmcache_hidden_distill_token_scope
--vlmcache_hidden_distill_only

script:
qwen-vl-finetune/scripts/sft_qwen25_vlmcache_halo2_hidden_distill_exchange_smoke.sh
```

实现要点：

- teacher = 同一个 Qwen2.5-VL 的 native full-image 路径，`output_hidden_states=True`；
- student = `vlmcache/read_only + halo=2 + exchange`；
- teacher image hidden 会按 VLMCache 的 bg-first/fg-after 图像 token 顺序重排后再对齐；
- 支持 `foreground_image`、`image`、`answer`、`all` 四种 token scope；
- 本次只训练 exchange adapter，Vision/Merger/LLM 全冻结。

1 step 诊断：

| 配置 | train_loss | grad_norm | 结论 |
| --- | ---: | ---: | --- |
| `layer=1, scope=answer` | 0.000095 | 0.000455 | 信号太弱，不适合优先放大 |
| `layer=-1, scope=answer, LR=0` | 0.08145 | 0.07683 | 最终层 answer hidden 有明显偏移 |

因此保存版实验采用 `layer=-1, scope=answer`：

```text
dataset=pope_teacher, CUDA_VISIBLE_DEVICES=7
max_steps=100, hidden_distill_only=True, layer=-1, scope=answer
train_runtime=223.8070s, train_loss=0.030815
adapter=/tmp/qwen25-vlmcache-hidden-distill-final-answer-exchange-100step/vlmcache_exchange.pt
```

adapter 确认发生更新：

```text
gate=1.0
fg_norm.bias norm=0.02867
bg_norm.bias norm=0.02231
cross_attn.in_proj_weight norm=55.5354
cross_attn.out_proj.weight norm=1.2385
cross_attn.out_proj.bias norm=0.02653
```

使用该 adapter 在 POPE random 前 400 条复测：

```text
/tmp/vlmcache-eval/qwen25_exchange_hidden_final_answer_distill_100step_eval400/pope/
pope_Qwen2.5-VL-3B-Instruct_vlmcache_read_only_halo_2_exchange_heads_8_adapter_zeroinit_gate_1_resnet18_window_4_avg.jsonl
```

| 模式 | acc | 与 native 一致率 | 差异数 | yes ratio |
| --- | ---: | ---: | ---: | ---: |
| `native` | 89.50% | 100.00% | 0/400 | 43.25% |
| `halo=2` 未训练 | 89.00% | 98.50% | 6/400 | 42.75% |
| `halo=2 + exchange logits distill 100 step` | 88.75% | 98.25% | 7/400 | 42.50% |
| `halo=2 + exchange hidden distill 100 step` | 88.75% | 98.25% | 7/400 | 42.50% |

差异点：

```text
halo=2 未训练: 129, 205, 251, 263, 271, 295
hidden distill 100 step: 129, 183, 205, 251, 263, 271, 295
fixed_old: none
new_regression: 183
```

结论：final-layer answer hidden distillation 与 answer-token logits distillation 的 400 条结果完全一致。
因此当前问题不是“logits 监督太稀疏”这一点单独造成的；在只更新 foreground-to-background exchange
adapter 的结构下，换成 hidden 监督仍然不能修复原来的 6 个差异点，反而同样新增 `183`。下一步不应
继续在同一 adapter 上简单加 step，而应改变可学习结构或对齐位置，例如：

- 在 LLM 前增加 foreground-only 的更强补偿 MLP/adapter，而不是只用单层 cross-attn residual；
- 针对 `native_vit_bg_first` 的 3 个顺序敏感点单独分析，区分顺序偏移和 split-ViT 偏移；
- 设计不破坏背景缓存的“前景摘要 token / 补偿 token”，让后续答案 token 有额外全局通道，而不是试图改写不可见的背景 token。

### query-aware target-miss route 结果

2026-06-17 基于前面 400 条错误分析，新增一个 POPE 诊断路由：

```text
--vlmcache-query-aware-target-route
```

该路由只用于 `vlmcache/read_only + current`。它会从 POPE 问句中解析目标类别，例如
`Is there a sink in the image?` 中的 `sink`，再检查 YOLO 本次检测到的类别：

- 若目标类别被 YOLO 检出，继续走当前 `split ViT + bg-first + halo` 路径；
- 若目标类别没有被 YOLO 检出，本样本临时切到 `native_vit_bg_first`，即整图 ViT 仍然计算一次，
  但图像 token 仍按 VLMCache 的背景在前、前景在后顺序送入 LLM。

运行配置：

```text
conda=qwen2, CUDA_VISIBLE_DEVICES=7
dataset=pope, model=qwen25, limit=400
method=vlmcache, cache_mode=read_only
vlmcache_halo_radius=2
output=/tmp/vlmcache-eval/qwen25_targetroute_halo2_eval400/pope/
```

400 条结果：

| 模式 | acc | 与 native 一致率 | 差异数 | yes ratio |
| --- | ---: | ---: | ---: | ---: |
| `native` | 89.50% | 100.00% | 0/400 | 43.25% |
| `halo=2` 未训练 | 89.00% | 98.50% | 6/400 | 42.75% |
| `native_vit_bg_first` | 89.25% | 99.25% | 3/400 | 43.00% |
| `halo=2 + target-miss route` | 89.25% | 99.25% | 3/400 | 43.00% |

差异点：

```text
halo=2 未训练: 129, 205, 251, 263, 271, 295
target-miss route: 183, 205, 263
fixed_old: 129, 251, 271, 295
still_old: 205, 263
new_regression: 183
```

结论：

- halo2 的 6 个错误点都属于“问题目标未被 YOLO 检出”，说明目标未检出是 split ViT 偏移的强风险信号；
- target-miss route 将差异从 6/400 降到 3/400，但新增了 `183`，说明“目标未检出就全部切 bg-first”
  不是最优规则；
- 该路由会在大量 target-miss 样本上触发整图 ViT，因此更适合作为质量诊断和选择性高保真重算基线，
  不是最终的省算力 cache-hit 路径；
- 后续更合理的方向是保留 target-miss 这个风险信号，但只对高风险样本做更小范围的补偿，例如
  foreground halo 自适应、少量前景边界重算、或给 LLM 增加前景补偿 token。

#### target-miss 下的两阶段规则分析

同一批 400 条上补算 YOLO target-detected 标记：

```text
target_detected=125
target_miss=275
```

再用已经保存的 `halo=2` 与 `native_vit_bg_first` 输出做离线组合，模拟“两阶段选择性重算”。
这里要区分两个数：

- `重算触发数`：按规则需要额外跑一次 `native_vit_bg_first` 的样本数；
- `输出改变数`：额外重算后，最终 yes/no 相比原始 `halo=2` 真正发生变化的样本数。

| 离线规则 | acc | 与 native 一致率 | 差异数 | yes ratio | 重算触发数 | 输出改变数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `halo=2` | 89.00% | 98.50% | 6/400 | 42.75% | 0 | 0 |
| `target_miss -> bgfirst` | 89.25% | 99.25% | 3/400 | 43.00% | 275 | 5 |
| `target_miss + halo_no -> bgfirst` | 89.75% | 99.25% | 3/400 | 43.50% | 222 | 3 |
| `target_miss + halo_yes -> bgfirst` | 88.50% | 98.50% | 6/400 | 42.25% | 53 | 2 |

其中 `target_miss + halo_no -> bgfirst` 的差异点：

```text
205, 263, 295
```

解释：

- `target_miss -> bgfirst` 是单阶段路由，推理前只看 YOLO 是否检出目标，因此会新增 `183` 回归；
- `target_miss + halo_no -> bgfirst` 是两阶段路由，先跑当前 `halo=2`，只有当前答案为 `no` 且目标未检出时，
  才触发高保真 `native_vit_bg_first` 结果，因此避开了 `183`；
- 该两阶段规则并不使用标签，但 400 条中仍有 222 条需要二次推理，实际输出只改变 3 条；
  所以它是诊断上有用的质量上界，不是最终高效 cache-hit 形态；
- 更重要的是，它指出训练不应该简单把 step 加大，而应优先围绕 `target_miss` 风险样本构造蒸馏/微调数据。

下一步训练建议：

1. 先扩展 `build_pope_teacher_sft.py`，支持按 target-detection JSONL 过滤 `target_miss` 样本；
2. 使用 native teacher，但只在 target-miss 或 `target_miss + halo_no` 风险子集上训练/蒸馏；
3. 训练 step 按 `100 -> 300 -> 1000` 分档推进，每档固定用 POPE random 400 条评估 native 一致率，
   不再只看 train loss；
4. 若风险子集训练仍然不能减少 `205/263/295`，再考虑更强的 foreground-only adapter 或少量 foreground
   边界重算，而不是继续盲目增加同一配置的 step。

已补充数据构建工具过滤参数：

```text
qwen-vl-finetune/tools/build_pope_teacher_sft.py

--target-detection-file
--target-detection-mode {all,target_detected,target_miss}
--prediction-file
--prediction-mode {all,yes,no}
```

用 POPE random 前 400 条实际生成的两个 native-teacher 子集：

```text
/data/yinyuan/output_finetune/teacher_data/pope_native_teacher_sft_first400_target_miss.json
n=275, yes_ratio=0.2000

/data/yinyuan/output_finetune/teacher_data/pope_native_teacher_sft_first400_target_miss_halo_no.json
n=222, yes_ratio=0.0180
```

注意：`target_miss + halo_no` 子集非常偏向 `no`，如果直接做答案级 SFT，很可能继续强化
`no` 偏置，不能解决少数“YOLO 未检出但 native 认为 yes”的关键错误。因此训练上更稳的选择是：

- 用更宽的 `target_miss` 子集做 hidden/logit distillation，而不是普通答案 CE；
- 或者构造 balanced hard subset，显式补足 native teacher 为 `yes` 的 target-miss 样本；
- `target_miss + halo_no` 更适合作为两阶段高保真重算触发条件，而不是直接作为普通 SFT 数据。

#### target_miss 子集 hidden distillation 结果

为了验证“把训练集中到风险分布”是否能改善 exchange adapter，使用 POPE random 401-800 作为训练段，
前 400 条仍作为固定验证段。

训练侧先补算 401-800 的 YOLO target-detected：

```text
/data/yinyuan/output_finetune/teacher_data/pope_random_401_800_yolo_target_detected.jsonl
target_detected=127
target_miss=273
```

生成 native-teacher target_miss 子集：

```text
/data/yinyuan/output_finetune/teacher_data/pope_native_teacher_sft_401_800_target_miss.json
n=273, yes_ratio=0.2125
```

训练配置：

```text
student=vlmcache/read_only + halo=2 + exchange
teacher=native full-image hidden state
distill=final-layer answer hidden MSE
trainable=exchange adapter only
max_steps=100
adapter=/tmp/qwen25-vlmcache-halo2-hidden-distill-exchange-targetmiss-100step/vlmcache_exchange.pt
train_runtime=232.977s
train_loss=0.032107
```

评估 POPE random 前 400 条：

```text
/tmp/vlmcache-eval/qwen25_targetmiss_hidden_final_answer_exchange_100step_eval400/pope/
pope_Qwen2.5-VL-3B-Instruct_vlmcache_read_only_halo_2_exchange_heads_8_adapter_zeroinit_gate_1_resnet18_window_4_avg.jsonl
```

| 模式 | acc | 与 native 一致率 | 差异数 | yes ratio |
| --- | ---: | ---: | ---: | ---: |
| `native` | 89.50% | 100.00% | 0/400 | 43.25% |
| `halo=2` 未训练 | 89.00% | 98.50% | 6/400 | 42.75% |
| `exchange hidden distill 100 step, 全量 401-800` | 88.75% | 98.25% | 7/400 | 42.50% |
| `exchange hidden distill 100 step, target_miss 401-800` | 88.75% | 98.25% | 7/400 | 42.50% |

差异点：

```text
halo=2 未训练: 129, 205, 251, 263, 271, 295
target_miss hidden distill: 129, 183, 205, 251, 263, 271, 295
fixed_old: none
still_old: 129, 205, 251, 263, 271, 295
new_regression: 183
```

结论：把训练数据聚焦到 target_miss 风险分布后，当前 exchange adapter + final-answer hidden
distillation 的结果仍然与全量训练完全一致，没有修复 halo2 的 6 个原始差异点，还新增 `183`。
因此现阶段不应继续在同一 adapter/同一 answer-hidden 目标上简单加到 300/1000 step；更可能需要换结构或换监督位置。

#### yes/no margin 风险触发诊断

为了判断是否值得继续单纯加大训练 step，补充了第一步 `Yes/No` logit margin 诊断。该诊断不替代
完整 `generate` 结果，只用于估计当前回答是否处在低置信度边界附近。

诊断脚本：

```text
evaluation/mmmu/vlmcache/scripts/pope_yes_no_margin.py
```

输出文件：

```text
/tmp/vlmcache-eval/margins/native_limit400.jsonl
/tmp/vlmcache-eval/margins/halo2_limit400.jsonl
```

先用真实 `generate` 输出对齐：

```text
native generate:
/data/yinyuan/output_finetune/inference_validation/qwen25_pope_key_limit400_20260616/pope/pope_Qwen2.5-VL-3B-Instruct_native_read_only.jsonl

halo=2 generate:
/data/yinyuan/output_finetune/inference_validation/qwen25_pope_key_limit400_20260616/pope/pope_Qwen2.5-VL-3B-Instruct_vlmcache_read_only_halo_2_resnet18_window_4_avg.jsonl

native_vit_bg_first generate:
/data/yinyuan/output_finetune/inference_validation/qwen25_pope_ablation_more_limit400_20260616/pope/pope_Qwen2.5-VL-3B-Instruct_vlmcache_read_only_native_vit_bg_first_resnet18_window_4_avg.jsonl
```

真实 `generate` 下，`halo=2` 相对 native 的 6 个差异点仍然是：

```text
129, 205, 251, 263, 271, 295
```

逐点信息：

| idx | native | halo=2 | bg-first | halo margin | target | YOLO target detected |
| ---: | --- | --- | --- | ---: | --- | --- |
| 129 | yes | no | yes | -0.875 | sink | false |
| 205 | yes | no | no | -0.875 | person | false |
| 251 | yes | no | yes | -0.250 | truck | false |
| 263 | no | yes | yes | 0.625 | chair | false |
| 271 | yes | no | yes | -0.250 | handbag | false |
| 295 | no | yes | no | 0.250 | sports ball | false |

`target_miss + abs(halo_margin) < T` 的触发覆盖情况：

| 阈值 T | 触发数 | 覆盖的 halo/native 差异点 | bg-first 兜底后差异点 |
| ---: | ---: | --- | --- |
| 0.25 | 3 | none | 129, 183, 205, 251, 263, 271, 295 |
| 0.50 | 11 | 251, 271, 295 | 129, 183, 205, 263 |
| 0.75 | 17 | 251, 263, 271, 295 | 129, 183, 205, 263 |
| 1.00 | 21 | 129, 205, 251, 263, 271, 295 | 183, 205, 263 |
| 1.50 | 33 | 129, 205, 251, 263, 271, 295 | 183, 205, 263 |
| 2.00 | 55 | 129, 205, 251, 263, 271, 295 | 183, 205, 263 |

结论：

- 6 个真实 `generate` 差异点全部满足 `target_miss + abs(halo_margin) < 1.0`；
- 这说明差异主要集中在“目标未检出 + 回答边界低置信度”的样本，而不是全局分布都坏掉；
- 仅用 `native_vit_bg_first` 做低置信度兜底，400 条中只需触发 21 次，但最终仍有 `183, 205, 263`
  三个差异点，因此 bg-first 兜底只是诊断上界，不是最终解法；
- 继续把同一 full-LLM CE / answer-hidden distill 目标从 100 step 加到 300/1000 step 的优先级较低。
  下一步更应该围绕这 21 个低置信度风险样本验证更强补偿：例如低置信度时做更接近 native 的局部重算、
  训练 foreground compensation adapter，或把蒸馏监督放到更早/更直接影响视觉-token 边界的位置。

#### low-margin 二阶段路由实现与 smoke

基于上面的 margin 诊断，新增一个默认关闭的 POPE 诊断路由：

```text
--vlmcache-low-margin-route
--vlmcache-low-margin-threshold 1.0
--vlmcache-low-margin-fallback {native_vit_bg_first,native_vit_original_order}
```

执行逻辑：

1. 仍先按当前 `vlmcache/read_only + halo` 路径生成 mask 和 split-ViT 输入；
2. 只在 POPE 目标类别未被 YOLO 检出时，多做一次第一步 `Yes/No` logit margin 前向；
3. 如果 `abs(yes_logit - no_logit) < threshold`，则本样本临时切到 fallback 消融模式再 `generate`；
4. 默认 fallback 是 `native_vit_bg_first`，保持 LLM 侧背景在前、前景在后的输入顺序；
5. `native_vit_original_order` 只作为接近 native 的诊断上界，不作为保持 bg-first 约束的主结果。

已验证参数透传与触发分支：

```text
conda=qwen2
GPU=4

smoke limit=1:
/tmp/vlmcache-eval/qwen25_lowmargin_smoke_limit1/pope/
pope_Qwen2.5-VL-3B-Instruct_vlmcache_read_only_halo_2_lowmargin_t_1_native_vit_bg_first_resnet18_window_4_avg.jsonl

idx=129 单样本触发验证:
/tmp/vlmcache-eval/qwen25_lowmargin_idx129/pope/
pope_Qwen2.5-VL-3B-Instruct_vlmcache_read_only_halo_2_lowmargin_t_1_native_vit_bg_first_resnet18_window_4_avg.jsonl
```

idx=129 日志确认：

```text
target='sink' not detected in ['bottle', 'toilet']
margin=-0.8750
pred=no
using native_vit_bg_first for this sample
output is: yes
```

该样本是原 `halo=2` 相对 native 的 6 个差异点之一，low-margin route 成功触发并把输出修到
`native_vit_bg_first` 的结果。由于该路由会先做一次 margin 前向，统计里的 `No Cache (N=2)` 属于预期：
一条样本包含一次诊断前向和一次最终生成前向。

400 条完整评测命令：

```bash
conda run -n qwen2 python evaluation/mmmu/run_inference.py \
  --dataset pope \
  --model qwen25 \
  --limit 400 \
  --cuda-visible-devices 4 \
  --output-root /tmp/vlmcache-eval \
  --run-name qwen25_lowmargin_halo2_eval400 \
  --method-type vlmcache \
  --cache-mode read_only \
  --vlmcache-halo-radius 2 \
  --vlmcache-low-margin-route \
  --vlmcache-low-margin-threshold 1.0 \
  --vlmcache-low-margin-fallback native_vit_bg_first
```

真实 400 条运行结果：

```text
result:
/tmp/vlmcache-eval/qwen25_lowmargin_halo2_eval400/pope/
pope_Qwen2.5-VL-3B-Instruct_vlmcache_read_only_halo_2_lowmargin_t_1_native_vit_bg_first_resnet18_window_4_avg.jsonl

log:
/tmp/qwen25_lowmargin_halo2_eval400.log
```

运行统计：

```text
target_detected -> current halo path: 124
target_parse_failed -> current halo path: 17
target_miss + confidence above threshold -> current halo path: 239
target_miss + low margin -> native_vit_bg_first fallback: 20
No Cache (N=659) = 400 次最终生成前向 + 259 次 target_miss margin 诊断前向
```

这里真实 fallback 触发数是 20/400，而不是离线粗算的 21/400；原因是 runtime 只对成功解析出
POPE target 的问题做 margin 路由，17 条 target 解析为空的问题不会进入 margin 诊断。

400 条真实结果：

| 模式 | POPE acc | 与 native 一致率 | 差异数 | yes ratio |
| --- | ---: | ---: | ---: | ---: |
| `native` | 89.50% | 100.00% | 0/400 | 43.25% |
| `halo=2` | 89.00% | 98.50% | 6/400 | 42.75% |
| `native_vit_bg_first` | 89.25% | 99.25% | 3/400 | 43.00% |
| `low-margin route, T=1.0 -> native_vit_bg_first` | 89.25% | 99.25% | 3/400 | 43.00% |

`low-margin route` 相对 native 的剩余差异点：

```text
183: remote, native=yes, halo2=yes, bgfirst=no, lowmargin=no
205: person, native=yes, halo2=no, bgfirst=no, lowmargin=no
263: chair, native=no, halo2=yes, bgfirst=yes, lowmargin=yes
```

相对 `halo=2`，low-margin route 改变了 5 条输出：

```text
129, 183, 251, 271, 295
```

其中 `129/251/271/295` 修正了原 halo2 差异，`183` 是 bg-first fallback 新增回归，`205/263`
即使触发或处在风险分布中，`native_vit_bg_first` 本身也无法修正。

结论：low-margin route 能把高保真 fallback 触发量从全量 `target_miss -> bgfirst` 的 275/400
降到 20/400，并达到同样的 99.25% native 一致率；但单靠 `native_vit_bg_first` fallback
仍不能完全贴近 native。下一步更有价值的是在这 20 个真实低置信度触发样本上测试更强
fallback/补偿：例如局部 native-order 上界、foreground compensation adapter，或更靠近视觉 token 的蒸馏。

#### low-margin + native-order fallback 上界

为了区分“低 margin 触发集合不准”还是“bg-first fallback 本身不够强”，又跑了一个只用于诊断的上界实验：
触发条件保持完全相同，但 fallback 从 `native_vit_bg_first` 改为 `native_vit_original_order`。

命令：

```bash
conda run -n qwen2 python evaluation/mmmu/run_inference.py \
  --dataset pope \
  --model qwen25 \
  --limit 400 \
  --cuda-visible-devices 4 \
  --output-root /tmp/vlmcache-eval \
  --run-name qwen25_lowmargin_nativeorder_eval400 \
  --method-type vlmcache \
  --cache-mode read_only \
  --vlmcache-halo-radius 2 \
  --vlmcache-low-margin-route \
  --vlmcache-low-margin-threshold 1.0 \
  --vlmcache-low-margin-fallback native_vit_original_order
```

结果文件：

```text
/tmp/vlmcache-eval/qwen25_lowmargin_nativeorder_eval400/pope/
pope_Qwen2.5-VL-3B-Instruct_vlmcache_read_only_halo_2_lowmargin_t_1_native_vit_original_order_resnet18_window_4_avg.jsonl
```

运行统计与 bg-first fallback 完全一致：

```text
target_detected -> current halo path: 124
target_parse_failed -> current halo path: 17
target_miss + confidence above threshold -> current halo path: 239
target_miss + low margin -> native_vit_original_order fallback: 20
No Cache (N=659)
```

400 条结果：

| 模式 | POPE acc | 与 native 一致率 | 差异数 | yes ratio |
| --- | ---: | ---: | ---: | ---: |
| `native` | 89.50% | 100.00% | 0/400 | 43.25% |
| `halo=2` | 89.00% | 98.50% | 6/400 | 42.75% |
| `low-margin -> native_vit_bg_first` | 89.25% | 99.25% | 3/400 | 43.00% |
| `low-margin -> native_vit_original_order` | 89.50% | 100.00% | 0/400 | 43.25% |

`native_vit_original_order` fallback 相对 `halo=2` 只改变了原来的 6 个差异点：

```text
129, 205, 251, 263, 271, 295
```

并且没有新增 `183` 回归。这个结果说明：

- `target_miss + low yes/no margin` 这个触发器已经覆盖 POPE 400 中全部 halo2/native 差异点；
- `native_vit_bg_first` 剩余 3 个差异不是触发器漏掉，而是 bg-first 顺序本身还和 native 有分布差异；
- `native_vit_original_order` 不能作为最终方案，因为它破坏了“背景在前、前景在后”的硬约束；
- 下一步真正要解决的是：在保持 bg-first 的前提下，让这 20 个低置信度样本的 fallback/补偿更接近
  native-order 上界。优先方向应是小范围 foreground compensation adapter 或只在低置信度样本上的
  局部语义交换/重算，而不是继续全量 SFT 加 step。

#### original-causal mask 负结果

进一步验证“剩余差异是否仅由 LLM causal mask 顺序造成”。新增诊断消融：

```text
native_vit_bg_first_original_causal
```

含义：

- 视觉侧仍用 native full-image ViT；
- LLM 物理输入顺序仍是背景在前、前景在后；
- 每个图像 token 仍携带原始 position_ids；
- 额外构造 4D attention mask，让图像 token 间的 causal 关系按原始 raster 顺序，而不是 bg-first
  物理顺序。

因为 flash-attn 路径不能可靠表达任意 4D additive mask，该消融会自动切到 eager attention：

```text
[VLMCache消融模式] original-causal mask requires eager attention
```

idx=183 单样本结果：

```text
question: Is there a remote in the image?
native: yes
halo2: yes
native_vit_bg_first: no
native_vit_bg_first_original_causal: no

use_cache=False margin:
native margin: +0.125
halo2 margin: +0.125
original-causal margin: -0.375
```

6 个 halo2/native 差异点的小规模结果：

| idx | native | halo2 | bg-first | original-causal |
| ---: | --- | --- | --- | --- |
| 129 | yes | no | yes | no |
| 205 | yes | no | no | no |
| 251 | yes | no | yes | no |
| 263 | no | yes | yes | yes |
| 271 | yes | no | yes | no |
| 295 | no | yes | no | no |

结论：original-causal mask 只修正了 `295`，但把 `129/251/271` 这些 bg-first 能修的点又打回
`no`，因此“物理 bg-first + 原始 causal mask”不是有效补偿方向。剩余问题不只是 LLM causal mask
本身，更可能是 bg-first 后背景/前景 hidden state 与 query token 交互边界整体发生了分布变化。

补充的离线组合分析显示：如果只在 `halo2` 和 `native_vit_bg_first` 二者之间切换，通过调 margin
区间最多可把差异降到 2/400：

```text
trigger: target_miss and ((-1 < margin < 0) or (0.2 <= margin < 0.375))
trigger_count=13
changed_outputs=129, 251, 271, 295
remaining_diff=205, 263
```

但这个规则明显依赖当前 400 条的 margin 边界，且 `205/263` 在 halo2 与 bg-first 下都错，
所以不应作为最终方法。它只说明：低置信度触发可以进一步收紧，但真正要解决 0/400 仍需要
比 bg-first 更强的可缓存补偿模块。

#### step 数放大策略：先放大 hard subset，不继续普通 SFT

针对“10 step 是否太少”的问题，结论是：10 step 只能证明训练链路可用，不能证明
`vlmcache/read_only` 已经适应 split-ViT + bg-first 的分布。但已有 500 step 普通 SFT 结果显示，
直接放大普通 SFT 会把 POPE yes/no 决策边界整体带偏：

```text
halo=2 普通 SFT 500 step: acc=84.75%, agree_native=91.25%, diff=35/400
未训练 halo=2:              acc=89.00%, agree_native=98.50%, diff=6/400
```

因此下一步不应继续沿着“全量普通 SFT + 更多 step”推进，而应先把训练集中到
`target_miss + low yes/no margin` 这类真实风险样本。

已补充工具：

```text
evaluation/mmmu/vlmcache/scripts/pope_yes_no_margin.py
  新增 --offset，支持 401-800 held-out margin 诊断。

qwen-vl-finetune/tools/build_pope_teacher_sft.py
  新增 --margin-file / --margin-mode / --margin-threshold / --margin-require-target-miss。

qwen-vl-finetune/scripts/build_pope_lowmargin_teacher_data.sh
  从 held-out margin 和 native teacher answer 构建 hard subset。

qwen-vl-finetune/scripts/sft_qwen25_vlmcache_halo2_teacher_hard.sh
  参数化 hard-subset 微调脚本，默认 MAX_STEPS=100，可覆盖为 50/100/200/500。
```

401-800 held-out margin 诊断命令：

```bash
conda run -n qwen2 python evaluation/mmmu/vlmcache/scripts/pope_yes_no_margin.py \
  --model-path Qwen/Qwen2.5-VL-3B-Instruct \
  --image-folder /home/zyy/autodl-tmp/playground/data/eval/pope/val2014 \
  --question-file /home/zyy/autodl-tmp/playground/data/eval/pope/llava_pope_test.jsonl \
  --output-file /tmp/vlmcache-eval/margins/halo2_offset400_limit400.jsonl \
  --offset 400 \
  --limit 400 \
  --cuda-visible-devices 4 \
  --method-type vlmcache \
  --cache-mode read_only \
  --vlmcache-halo-radius 2
```

结果：

```text
output=/tmp/vlmcache-eval/margins/halo2_offset400_limit400.jsonl
rows=400
target_detected=127
target_miss=273
target_miss & abs(margin)<0.25: 3
target_miss & abs(margin)<0.50: 8
target_miss & abs(margin)<0.75: 13
target_miss & abs(margin)<1.00: 20
target_miss & abs(margin)<1.50: 30
target_miss & abs(margin)<2.00: 41
```

用默认阈值 `1.0` 构建 hard subset：

```bash
qwen-vl-finetune/scripts/build_pope_lowmargin_teacher_data.sh
```

结果：

```text
output=/data/yinyuan/output_finetune/teacher_data/pope_native_teacher_sft_401_800_lowmargin_targetmiss.json
rows=20
yes_ratio=0.5000
global_idx=405,416,419,428,519,532,536,592,602,606,615,625,633,646,651,678,688,690,733,798
```

建议的训练阶梯：

```bash
# 当前磁盘只剩约 2.5G，默认先不保存完整 3B 权重，只看训练是否稳定。
MAX_STEPS=50  qwen-vl-finetune/scripts/sft_qwen25_vlmcache_halo2_teacher_hard.sh
MAX_STEPS=100 qwen-vl-finetune/scripts/sft_qwen25_vlmcache_halo2_teacher_hard.sh
MAX_STEPS=200 qwen-vl-finetune/scripts/sft_qwen25_vlmcache_halo2_teacher_hard.sh
```

如果需要 400 条推理评测，必须先释放或更换输出盘，再设置：

```bash
SKIP_FINAL_SAVE=False SAVE_STRATEGY=steps SAVE_STEPS=100000 MAX_STEPS=<N> \
  qwen-vl-finetune/scripts/sft_qwen25_vlmcache_halo2_teacher_hard.sh
```

该方向的判据不是训练 loss 本身，而是训练后在固定 POPE 400 条上：

- `vlmcache/read_only + halo=2` 与 `native` 的一致率是否高于未训练的 `98.50%`；
- 是否修正原 hard case，同时没有引入类似普通 SFT 500 step 的全局 yes/no 边界漂移；
- 若 50/100/200 step 都不改善，则应停止增加 LLM CE step，转向更局部的 exchange/visual-token
  distillation 或低置信度局部重算。

#### hard subset 梯度累积诊断

2026-06-17 先跑了一个 hard-subset 50 step no-save 训练：

```bash
MAX_STEPS=50 \
RUN_NAME=qwen25-vlmcache-halo2-teacher-hard-50step-nosave-20260617_104417 \
conda run -n qwen2 bash qwen-vl-finetune/scripts/sft_qwen25_vlmcache_halo2_teacher_hard.sh
```

原脚本默认 `GRAD_ACCUM_STEPS=8`，但 hard subset 只有 20 条样本，4 卡、batch=1 时每个 rank
每轮约 5 个 batch。该配置导致 Trainer 没有正常完成 optimizer step，最终日志异常：

```text
train_runtime=3002.8114s
train_loss=15252.6159
epoch=0
progress_bar=0/50
```

这个结果无效，不能用于判断“50 step 是否改善 native 一致率”。

随后同一 hard subset 跑 1 step 诊断，设置 `GRAD_ACCUM_STEPS=1`、`DATALOADER_NUM_WORKERS=0`：

```text
loss=0.4400
grad_norm=46.9167
train_loss=0.4400
train_runtime=13.7668s
```

再跑修正后的 5 step 诊断，默认 `GRAD_ACCUM_STEPS=1`：

```text
step losses: 0.4400, 0.7280, 0.5570, 0.4604, 0.7790
train_loss=0.5929
train_runtime=78.2837s
```

结论：

- hard subset 数据本身正常；
- full LLM hard-subset 训练可以正常反传；
- 之前 50 step 异常来自梯度累积和小数据集规模不匹配；
- `qwen-vl-finetune/scripts/sft_qwen25_vlmcache_halo2_teacher_hard.sh` 已把默认
  `GRAD_ACCUM_STEPS` 改为 `1`，并加入 sanity check：当 `GRAD_ACCUM_STEPS` 大于每 rank
  可用 batch 数时直接退出，避免再白跑几十分钟。

后续如果要真正评估 hard-subset 50/100/200 step，应使用修正后的默认配置，并且需要释放足够磁盘后
保存完整模型，再跑 POPE 400 条 native 一致率。仅 no-save loss 不能证明推理效果改善。

#### hard subset exchange adapter 50 step 结果

2026-06-17 进一步尝试只训练 foreground-to-background exchange adapter，避免保存完整 3B 权重。
先尝试 4 卡 ZeRO-3 训练时触发 NCCL reduce-scatter timeout；该路径对 33MB adapter-only 训练收益很小，
因此脚本默认改为单卡运行：

```text
script=qwen-vl-finetune/scripts/sft_qwen25_vlmcache_halo2_exchange_hard.sh
CUDA_VISIBLE_DEVICES=4
NPROC_PER_NODE=1
dataset=pope_teacher(401-800 low-margin target-miss hard subset, 20 samples)
trainable=exchange only, LLM/Vision/Merger frozen
max_steps=50, grad_accum_steps=1, lr=1e-4
gate_init=1.0, zero_init_output=True
train_runtime=98.544s
train_loss=0.557071
adapter=/data/yinyuan/output_finetune/qwen25-vlmcache-halo2-exchange-hard-50step-single-20260617_115822_20260617_115823/vlmcache_exchange.pt
```

使用该 adapter 在 POPE random 前 400 条复测：

```text
/tmp/vlmcache-eval/qwen25_exchange_hard50_eval400/pope/
pope_Qwen2.5-VL-3B-Instruct_vlmcache_read_only_halo_2_exchange_heads_8_adapter_resnet18_window_4_avg.jsonl
```

| 模式 | acc | 与 native 一致率 | 差异数 | yes ratio |
| --- | ---: | ---: | ---: | ---: |
| `native` | 89.50% | 100.00% | 0/400 | 43.25% |
| `halo=2` 未训练 | 89.00% | 98.50% | 6/400 | 42.75% |
| `halo=2 + exchange hard 50 step` | 88.75% | 98.25% | 7/400 | 42.50% |

差异点：

```text
halo=2 未训练: 129, 205, 251, 263, 271, 295
exchange hard 50 step: 129, 183, 205, 251, 263, 271, 295
fixed_old: none
new_regression: 183
```

结论：10 step 确实只适合 smoke；但在当前 hard-subset answer-level CE + exchange-only 结构下，
加到 50 step 没有改善，反而新增 1 个相对 native 的差异点。因此不建议继续盲目把同一配置加到
100/200/500 step。下一步应改变训练目标或结构，例如使用更密集的 native 对齐目标、增加更强的
前景补偿模块，或基于低置信度/target-miss 做选择性高保真重算。

### 方向修正：halo/low-margin 只作为诊断，不作为最终方案

2026-06-17 复核 halo 覆盖率后，需要重新定位 halo：

| halo | 最终前景占比均值 | 前景流 ViT 覆盖均值 | 中位数 | 覆盖整图样本数 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 61.1% | 61.1% | 62.4% | 22/400 |
| 1 | 61.1% | 91.2% | 100.0% | 204/400 |
| 2 | 61.1% | 98.9% | 100.0% | 376/400 |
| 3 | 61.1% | 99.7% | 100.0% | 394/400 |
| 999 | 61.1% | 100.0% | 100.0% | 400/400 |

因此 `halo=2/3` 虽然显著接近 native，但前景流几乎覆盖整图，不能作为有实质 ViT 加速价值的最终路径。
它的价值是诊断：当前 `vlmcache/read_only` 的偏移确实很大一部分来自 bg/fg 分离后上下文不足。
后续真正主线应回到 `halo=0`，通过可训练交互模块补偿，而不是扩大 ViT 重算范围。

同理，`low-margin route` 也只作为诊断，不作为最终推理策略。它依赖先跑一次 LLM margin 再反向选择
fallback，不符合目标系统“推理前确定路径/尽量省算”的约束。

非重叠 401-800 验证进一步说明 low-margin 不能直接当方案：

| split | 模式 | acc | 与 native 一致率 | 差异数 |
| --- | --- | ---: | ---: | ---: |
| 1-400 | `halo=2` | 89.00% | 98.50% | 6/400 |
| 1-400 | `low-margin -> native_vit_original_order` | 89.50% | 100.00% | 0/400 |
| 401-800 | `halo=2` | 91.50% | 98.75% | 5/400 |
| 401-800 | `low-margin -> native_vit_original_order` | 91.25% | 99.00% | 4/400 |

401-800 上 `halo=2` 相对 native 的 5 个差异点为：

```text
466, 515, 552, 646, 796
```

逐点诊断：

```text
466: target=sheep, target_detected=True,  margin=-1.0,   native=yes, halo=no
515: target=person, target_detected=True, margin=0.0,    native=yes, halo=no
552: target=person, target_detected=True, margin=-0.5,   native=yes, halo=no
646: target=tie, target_detected=False,   margin=0.25,   native=no,  halo=yes
796: target=sports ball, target_detected=False, margin=1.125, native=no, halo=yes
```

结论：

- 只用 `target_miss` 会漏掉 466/515/552，因为 YOLO 已检出目标但 split-ViT/LLM 仍偏移；
- 只用 `abs(margin)<1.0` 会漏掉 796；
- 低 margin 能揭示风险边界，但不适合作为最终推理调控机制；
- 下一步应把这些诊断结果转化为训练/结构设计：`halo=0 + exchange`，并允许只微调 LLM 部分层。

### partial LLM + exchange 训练链路

为避免 full LLM answer-level CE 把 yes/no 边界整体拉偏，同时避免保存完整 3B 模型，新增：

```text
ModelArguments:
--tune_mm_llm_layers last:4 | top:4 | 20-27 | 0,3,7-9
--tune_mm_llm_lm_head
--tune_mm_llm_embed_tokens
--tune_mm_llm_norm
--vlmcache_trainable_delta_save_path <path>

Inference:
--vlmcache-trainable-delta-path <path>

script:
qwen-vl-finetune/scripts/sft_qwen25_vlmcache_exchange_partial_llm_logits_distill.sh
```

设计选择：

- 默认 `VLMCACHE_HALO_RADIUS=0`，对应真正有 ViT 加速潜力的路径；
- 启用 foreground-to-background exchange，背景 token 不写回，仍满足未来缓存约束；
- 冻结 vision/merger，默认只训练 exchange + LLM 最后若干层 + final norm；
- 默认 `logits_distill_only=True`，teacher 是 native full-image 路径，减少 answer CE 改写 yes/no 习惯的风险；
- 保存 trainable delta，而不是完整模型，便于在磁盘紧张环境下做 400 条评测。

1-step smoke 验证：

```text
conda=qwen2
CUDA_VISIBLE_DEVICES=4
MAX_STEPS=1
VLMCACHE_HALO_RADIUS=0
TUNE_MM_LLM_LAYERS=last:1
TUNE_MM_LLM_NORM=True
VLMCACHE_EXCHANGE_MAX_BG_TOKENS=256
OUTPUT_DIR=/tmp/qwen25-vlmcache-partialllm-smoke
train_loss=0.005102
grad_norm=1.714762
train_runtime=6.8859s
delta=/tmp/qwen25-vlmcache-partialllm-smoke/trainable_delta.pt
delta_size=188MB
```

训练日志确认只打开了目标参数：

```text
[LLM partial tuning] layers=[35], embed_tokens=False, norm=True, lm_head=False
LLM Module - Trainable Layer Indices: [35]
Vision Module - Trainable Block Indices: None
```

推理加载 smoke：

```text
run_name=qwen25_partialllm_delta_load_smoke
loaded_delta_tensors=22
result=/tmp/vlmcache-eval/qwen25_partialllm_delta_load_smoke/pope/
output=Yes
```

这只证明链路可训练、可保存、可加载；还不是效果结论。下一轮真正效果实验应使用同一脚本做
`MAX_STEPS=50/100/300`，固定在 POPE random 前 400 条上比较 native 一致率。优先矩阵：

```text
halo=0 + exchange + logits distill + last:1
halo=0 + exchange + logits distill + last:4
halo=0 + exchange + hidden distill(answer/final-layer) + last:4
```

判据仍然是 400 条和 native 的一致率，而不是训练 loss。

50-step 小规模效果验证：

```text
conda=qwen2
CUDA_VISIBLE_DEVICES=4
MAX_STEPS=50
VLMCACHE_HALO_RADIUS=0
TUNE_MM_LLM_LAYERS=last:4
TUNE_MM_LLM_NORM=True
TUNE_MM_LLM_LM_HEAD=False
VLMCACHE_EXCHANGE_MAX_BG_TOKENS=0
LR=1e-6
train_runtime=138.0257s
train_loss=0.0174183
delta=/data/yinyuan/output_finetune/qwen25-vlmcache-exchange-partialllm-logits-halo0-last4-50step-20260617_125229/trainable_delta.pt
delta_size=621MB
delta_tensors=58
```

POPE random 前 400 条结果：

| 模式 | acc | 与 native 一致率 | yes_ratio | 差异数 |
| --- | ---: | ---: | ---: | ---: |
| native | 89.50% | 100.00% | 43.25% | 0/400 |
| `read_only halo=0` | 88.50% | 96.50% | 41.25% | 14/400 |
| `read_only halo=0 + exchange + 50-step delta` | 88.50% | 96.50% | 41.75% | 14/400 |

50-step delta 相比未训练 `halo=0` 只改变 2 个样本：

```text
fixed_vs_native:  [266]
broken_vs_native: [236]
```

结论：10 step 只能验证链路，50 step 仍不足以带来稳定收益；它修复了 1 个 native 差异，
但新增了 1 个差异，总体准确率和 native 一致率不变。下一步若继续训练，不应只机械增加 step，
需要至少改成更稳的实验设计：扩大训练样本、固定 held-out 评测、监控 native teacher logits 一致性，
并比较 `last:1/last:4/last:8` 与不同学习率，而不是只看训练 loss。

### visual_refine 训练与并行验证

为测试“split ViT 后再走一层完整 ViT block，只采用融合后的前景特征”的思路，新增
`vlmcache_visual_refine`。该模块在 ViT merger 前生效，背景 token 仍保持 split/cache 语义，
只用 `fg = fg + tanh(gate) * (refined_fg - fg)` 更新前景 token。初始化来源为 Qwen2.5-VL
视觉塔最后一个 block。

训练侧通过以下参数控制：

```text
VLMCACHE_VISUAL_REFINE_ENABLED=True
TUNE_VLMCACHE_VISUAL_REFINE=True
VLMCACHE_VISUAL_REFINE_GATE_INIT=1.0
VLMCACHE_VISUAL_REFINE_INIT_SOURCE=last_block
VLMCACHE_TRAINABLE_DELTA_SAVE_STEPS=50,100,200,500,1000,1500,2000
```

已确认 4 卡 ZeRO-3 训练可以保存第 50 step trainable delta：

```text
delta=/data/yinyuan/output_finetune/qwen25-vlmcache-visualrefine-lastblock-gate1-last4-2000step-4gpu-20260617_134035/trainable_delta_steps/step-000050.pt
delta_size=626MB
```

POPE random 前 400 条并行验证使用：

```bash
conda activate qwen2
python evaluation/mmmu/vlmcache/scripts/parallel_pope_validate.py \
  --gpus 4,5,6,7 \
  --limit 400 \
  --output-root /tmp/vlmcache-eval \
  --run-name qwen25_visualrefine_step50_delta_eval400_script \
  --method-type vlmcache \
  --cache-mode read_only \
  --model qwen25 \
  --vlmcache-visual-refine \
  --vlmcache-visual-refine-gate-init 1.0 \
  --vlmcache-visual-refine-init-source last_block \
  --vlmcache-trainable-delta-path /data/yinyuan/output_finetune/qwen25-vlmcache-visualrefine-lastblock-gate1-last4-2000step-4gpu-20260617_134035/trainable_delta_steps/step-000050.pt
```

结果：

| 模式 | acc | 与 native 一致率 | yes_ratio | 差异数 |
| --- | ---: | ---: | ---: | ---: |
| native | 89.50% | 100.00% | 43.25% | 0/400 |
| `read_only halo=0` | 88.50% | 96.50% | 41.25% | 14/400 |
| `visual_refine gate=1.0` 未训练 | 88.25% | 96.75% | 41.00% | 13/400 |
| `visual_refine gate=1.0 + step-50 delta` | 88.25% | 96.75% | 41.00% | 13/400 |

`step-50 delta` 与未训练 `visual_refine gate=1.0` 的 400 条输出一致。当前证据说明：

- 第 50 step 快照保存链路可用，不是多 rank 保存同步死锁；
- 50 step 还没有带来额外效果收益；
- 后续若跑 200/500/1000 step，应继续用同一 400 条并行验证脚本监控 acc 和 native 一致率。

### exchange init=llm_last 100-step 验证

为降低 exchange 随机初始化带来的收敛难度，尝试用 Qwen2.5-VL LLM 最后一层 attention
初始化 foreground-to-background exchange：

```text
VLMCACHE_EXCHANGE_INIT_SOURCE=llm_last
VLMCACHE_EXCHANGE_GATE_INIT=0.1
VLMCACHE_EXCHANGE_ZERO_INIT_OUTPUT=False
TUNE_MM_LLM_LAYERS=last:4
TUNE_MM_LLM_NORM=True
MAX_STEPS=100
```

训练输出：

```text
/data/yinyuan/output_finetune/qwen25-vlmcache-exchange-llmlast-logits-halo0-last4-100step-3gpu-20260617_141040/
```

POPE random 前 400 条结果：

| 模式 | acc | 与 native 一致率 | yes_ratio | 差异数 |
| --- | ---: | ---: | ---: | ---: |
| native | 89.50% | 100.00% | 43.25% | 0/400 |
| `read_only halo=0` | 88.50% | 96.50% | 41.25% | 14/400 |
| `exchange llm_last + step-50 delta` | 88.50% | 96.50% | 41.75% | 14/400 |
| `exchange llm_last + step-100 delta` | 88.50% | 96.50% | 41.25% | 14/400 |

差异集合：

```text
step-50:
[16, 105, 129, 131, 133, 183, 205, 236, 251, 263, 269, 271, 317, 326]

step-100:
[16, 105, 129, 131, 133, 183, 205, 251, 263, 266, 269, 271, 317, 326]
```

结论：`llm_last` 初始化没有在 100 step 内改善 400 条 held-out 的 acc/native 一致率。
第 50 step 会改变少量边界样本，但总体收益为 0；第 100 step 基本回到 halo=0 baseline。

### mask granularity 生效与 read_only 复核

2026-06-17 修正 Qwen2.5-VL 路径中 `mask_windows_granularity_size` 未真正生效的问题。
同时修正 batch 训练时 split-ViT full-attention 层的 `cu_seqlens`：此前 batch>1 会把多个样本的
fg/bg token 拼成一个全局视觉序列，现在按 `grid_thw` 的 image/frame 分段，避免跨样本视觉 attention。

轻量 mask 统计不加载 3B 模型，只复用真实推理的 YOLO + custom processor + Qwen2.5 layout：

```bash
conda activate qwen2
python evaluation/mmmu/vlmcache/scripts/mask_granularity_stats.py \
  --limit 400 \
  --granularities 1,2,4,8 \
  --halos 0,1,2 \
  --output-json /tmp/vlmcache_mask_granularity_stats_limit400.json \
  --output-csv /tmp/vlmcache_mask_granularity_stats_limit400.csv
```

POPE random 前 400 条统计：

| granularity | halo | 最终前景占比均值 | 前景流 ViT 覆盖均值 | 中位数 | 覆盖整图样本数 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 38.70% | 38.70% | 37.21% | 0/400 |
| 1 | 1 | 38.70% | 91.18% | 100.00% | 204/400 |
| 1 | 2 | 38.70% | 98.88% | 100.00% | 376/400 |
| 2 | 0 | 46.90% | 46.90% | 47.77% | 0/400 |
| 2 | 1 | 46.90% | 91.18% | 100.00% | 204/400 |
| 2 | 2 | 46.90% | 98.88% | 100.00% | 376/400 |
| 4 | 0 | 61.06% | 61.06% | 62.40% | 22/400 |
| 4 | 1 | 61.06% | 91.18% | 100.00% | 204/400 |
| 4 | 2 | 61.06% | 98.88% | 100.00% | 376/400 |
| 8 | 0 | 80.65% | 80.65% | 92.75% | 139/400 |
| 8 | 1 | 80.65% | 92.25% | 100.00% | 230/400 |
| 8 | 2 | 80.65% | 99.08% | 100.00% | 382/400 |

随后用 4 GPU 并行复核 `read_only/halo=0` 的 400 条 POPE 结果：

| 模式 | acc | 与 native 一致率 | yes_ratio | 差异数 |
| --- | ---: | ---: | ---: | ---: |
| native | 89.50% | 100.00% | 43.25% | 0/400 |
| `granularity=1` | 87.50% | 94.50% | 40.75% | 22/400 |
| `granularity=2` | 88.00% | 95.00% | 41.75% | 20/400 |
| `granularity=4` | 88.50% | 96.50% | 41.25% | 14/400 |

`granularity=4` 复核结果与旧 baseline 完全一致，说明默认路径没有被重构破坏。
`granularity=1/2` 明显降低了前景 ViT 覆盖，更有潜在加速价值，但当前未训练 read_only 质量下降更大。
因此后续如果追求真实加速，不应继续在 `granularity=4` 上只微调 exchange；更值得尝试的是
`granularity=1/2 + exchange/LLM partial distill`，用训练补偿更细 mask 带来的上下文缺失。

训练侧 smoke 也已验证：

```text
4 GPU, zero2, DATA_FLATTEN=False, BATCH_SIZE=8
MASK_WINDOWS_GRANULARITY_SIZE=2
MAX_STEPS=2
VLMCACHE_SAVE_TRAINABLE_DELTA=False
train_runtime=24.8619s
train_samples_per_second=2.574
train_loss=0.0237959
```

该 smoke 只验证 runtime，不保存 delta/checkpoint。
