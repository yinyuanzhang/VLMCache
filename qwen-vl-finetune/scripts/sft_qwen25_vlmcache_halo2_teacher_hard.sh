#!/bin/bash

# Qwen2.5-VL-3B + VLMCache/read_only + halo=2 hard-subset 微调脚本。
# 默认训练数据是 native teacher 在 POPE 401-800 上构建的 target-miss + low-margin hard subset。
# 这不是普通 SFT 扩步数脚本；它用于验证低置信度风险样本上是否能更接近 native。

set -euo pipefail

timestamp=$(date +%Y%m%d_%H%M%S)

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-"4,5,6,7"}
export NPROC_PER_NODE=${NPROC_PER_NODE:-4}
export DATASETS=pope_teacher
export METHOD_TYPE=vlmcache
export VLMCACHE_HALO_RADIUS=${VLMCACHE_HALO_RADIUS:-2}
export MASK_WINDOWS_GRANULARITY_SIZE=${MASK_WINDOWS_GRANULARITY_SIZE:-4}

export TUNE_MM_VISION=${TUNE_MM_VISION:-False}
export TUNE_MM_MLP=${TUNE_MM_MLP:-False}
export TUNE_MM_LLM=${TUNE_MM_LLM:-True}
export TUNE_VLMCACHE_EXCHANGE=${TUNE_VLMCACHE_EXCHANGE:-False}

export BATCH_SIZE=${BATCH_SIZE:-1}
# Hard subset 默认只有几十条样本。4 卡训练时每个 rank 每轮只有少量 batch，
# 梯度累积过大可能导致没有正常 optimizer step，loss 统计会失真。
export GRAD_ACCUM_STEPS=${GRAD_ACCUM_STEPS:-1}
export LR=${LR:-1e-7}
export MAX_STEPS=${MAX_STEPS:-100}

# 当前机器磁盘很紧。默认不保存完整 3B 权重；需要做 400 条推理评测时，
# 先确认 /data 至少有充足空间，再设置 SKIP_FINAL_SAVE=False SAVE_STRATEGY=steps。
export SAVE_STRATEGY=${SAVE_STRATEGY:-no}
export SKIP_FINAL_SAVE=${SKIP_FINAL_SAVE:-True}
export WANDB_MODE=${WANDB_MODE:-offline}
export WANDB_DIR=${WANDB_DIR:-/data/yinyuan/output_finetune/wandb}

export TMPDIR=${TMPDIR:-/data/yinyuan/output_finetune/tmp}
export YOLO_CONFIG_DIR=${YOLO_CONFIG_DIR:-/data/yinyuan/output_finetune/ultralytics_config}
export ULTRALYTICS_CONFIG_DIR=${ULTRALYTICS_CONFIG_DIR:-/data/yinyuan/output_finetune/ultralytics_config}
export MPLCONFIGDIR=${MPLCONFIGDIR:-/data/yinyuan/output_finetune/mpl_config}
mkdir -p "${TMPDIR}" "${YOLO_CONFIG_DIR}" "${MPLCONFIGDIR}" "${WANDB_DIR}"

export POPE_TEACHER_ANNOTATION=${POPE_TEACHER_ANNOTATION:-/data/yinyuan/output_finetune/teacher_data/pope_native_teacher_sft_401_800_lowmargin_targetmiss.json}
export POPE_TEACHER_IMAGE_ROOT=${POPE_TEACHER_IMAGE_ROOT:-/home/zyy/autodl-tmp/playground/data/eval/pope/val2014}

if [[ ! -f "${POPE_TEACHER_ANNOTATION}" ]]; then
    echo "Missing POPE_TEACHER_ANNOTATION: ${POPE_TEACHER_ANNOTATION}" >&2
    echo "Build it with scripts/build_pope_lowmargin_teacher_data.sh after generating held-out margin diagnostics." >&2
    exit 1
fi

python - <<'PY'
import json
import math
import os
from pathlib import Path

annotation = Path(os.environ["POPE_TEACHER_ANNOTATION"])
with annotation.open("r", encoding="utf-8") as f:
    rows = json.load(f)

num_samples = len(rows)
nproc = int(os.environ.get("NPROC_PER_NODE", "1"))
batch_size = int(os.environ.get("BATCH_SIZE", "1"))
grad_accum = int(os.environ.get("GRAD_ACCUM_STEPS", "1"))
if num_samples <= 0:
    raise SystemExit(f"empty POPE_TEACHER_ANNOTATION: {annotation}")

batches_per_rank = math.ceil(num_samples / max(nproc, 1) / max(batch_size, 1))
print(
    f"[hard-subset sanity] samples={num_samples}, nproc={nproc}, "
    f"batch_size={batch_size}, batches_per_rank~={batches_per_rank}, "
    f"grad_accum={grad_accum}",
    flush=True,
)
if grad_accum > batches_per_rank:
    raise SystemExit(
        "GRAD_ACCUM_STEPS is larger than the available per-rank batches for this hard subset. "
        "Use a smaller value, e.g. GRAD_ACCUM_STEPS=1, otherwise Trainer may not perform "
        "normal optimizer steps and the reported loss can be invalid."
    )
PY

export RUN_NAME=${RUN_NAME:-qwen25-vlmcache-halo2-teacher-hard-${MAX_STEPS}step}
export OUTPUT_DIR=${OUTPUT_DIR:-/data/yinyuan/output_finetune/${RUN_NAME}_${timestamp}}

cd "$(dirname "$0")/.."
exec bash scripts/sft.sh
