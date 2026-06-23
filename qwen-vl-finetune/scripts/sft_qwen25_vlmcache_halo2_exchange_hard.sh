#!/bin/bash

# Qwen2.5-VL-3B + VLMCache/read_only + halo=2 的 hard-subset exchange 训练。
# 只训练 foreground-to-background exchange adapter，不保存完整 3B 权重；
# adapter 保存后可直接用 run_inference.py --vlmcache-exchange-checkpoint-path 评估 400 条 POPE。

set -euo pipefail

timestamp=$(date +%Y%m%d_%H%M%S)

# 只训练 exchange 小模块时单卡足够，并且比 ZeRO-3 多卡 reduce-scatter 更稳定。
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-"4"}
export NPROC_PER_NODE=${NPROC_PER_NODE:-1}
export DATASETS=pope_teacher
export METHOD_TYPE=vlmcache
export VLMCACHE_HALO_RADIUS=${VLMCACHE_HALO_RADIUS:-2}
export MASK_WINDOWS_GRANULARITY_SIZE=${MASK_WINDOWS_GRANULARITY_SIZE:-4}

export VLMCACHE_EXCHANGE_ENABLED=True
export VLMCACHE_EXCHANGE_NUM_HEADS=${VLMCACHE_EXCHANGE_NUM_HEADS:-8}
export VLMCACHE_EXCHANGE_DROPOUT=${VLMCACHE_EXCHANGE_DROPOUT:-0.0}
export VLMCACHE_EXCHANGE_GATE_INIT=${VLMCACHE_EXCHANGE_GATE_INIT:-1.0}
export VLMCACHE_EXCHANGE_ZERO_INIT_OUTPUT=${VLMCACHE_EXCHANGE_ZERO_INIT_OUTPUT:-True}
export VLMCACHE_EXCHANGE_MAX_BG_TOKENS=${VLMCACHE_EXCHANGE_MAX_BG_TOKENS:-0}

export TUNE_MM_VISION=False
export TUNE_MM_MLP=False
export TUNE_MM_LLM=False
export TUNE_VLMCACHE_EXCHANGE=True

export BATCH_SIZE=${BATCH_SIZE:-1}
export GRAD_ACCUM_STEPS=${GRAD_ACCUM_STEPS:-1}
export LR=${LR:-1e-4}
export MAX_STEPS=${MAX_STEPS:-50}

export SAVE_STRATEGY=${SAVE_STRATEGY:-no}
export SKIP_FINAL_SAVE=${SKIP_FINAL_SAVE:-True}
export GRADIENT_CHECKPOINTING=${GRADIENT_CHECKPOINTING:-False}
export DATALOADER_NUM_WORKERS=${DATALOADER_NUM_WORKERS:-0}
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
    f"[hard-exchange sanity] samples={num_samples}, nproc={nproc}, "
    f"batch_size={batch_size}, batches_per_rank~={batches_per_rank}, "
    f"grad_accum={grad_accum}",
    flush=True,
)
if grad_accum > batches_per_rank:
    raise SystemExit(
        "GRAD_ACCUM_STEPS is larger than the available per-rank batches for this hard subset. "
        "Use GRAD_ACCUM_STEPS=1 for this small teacher set."
    )
PY

export RUN_NAME=${RUN_NAME:-qwen25-vlmcache-halo2-exchange-hard-${MAX_STEPS}step}
export OUTPUT_DIR=${OUTPUT_DIR:-/data/yinyuan/output_finetune/${RUN_NAME}_${timestamp}}
export VLMCACHE_EXCHANGE_SAVE_PATH=${VLMCACHE_EXCHANGE_SAVE_PATH:-${OUTPUT_DIR}/vlmcache_exchange.pt}

cd "$(dirname "$0")/.."
exec bash scripts/sft.sh
