#!/bin/bash

# Stage 1: 用 LLaVA 图片样本训练 VLMCache 视觉融合层。
# 结构固定为 visual_exchange layers=31，只训练该模块；loss 使用 native visual-token distill。

set -euo pipefail

timestamp=$(date +%Y%m%d_%H%M%S)

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-"4,5,6,7"}
export NPROC_PER_NODE=${NPROC_PER_NODE:-4}
export METHOD_TYPE=vlmcache
export DATASETS=${DATASETS:-llava}
export DATA_FLATTEN=${DATA_FLATTEN:-False}

export MASK_WINDOWS_GRANULARITY_SIZE=${MASK_WINDOWS_GRANULARITY_SIZE:-4}
export VLMCACHE_HALO_RADIUS=${VLMCACHE_HALO_RADIUS:-0}

export VLMCACHE_EXCHANGE_ENABLED=False
export TUNE_VLMCACHE_EXCHANGE=False
export VLMCACHE_VISUAL_REFINE_ENABLED=False
export TUNE_VLMCACHE_VISUAL_REFINE=False

export VLMCACHE_VISUAL_EXCHANGE_ENABLED=True
export TUNE_VLMCACHE_VISUAL_EXCHANGE=True
export VLMCACHE_VISUAL_EXCHANGE_LAYERS=${VLMCACHE_VISUAL_EXCHANGE_LAYERS:-31}
export VLMCACHE_VISUAL_EXCHANGE_GATE_INIT=${VLMCACHE_VISUAL_EXCHANGE_GATE_INIT:-0.1}
export VLMCACHE_VISUAL_EXCHANGE_ZERO_INIT_OUTPUT=${VLMCACHE_VISUAL_EXCHANGE_ZERO_INIT_OUTPUT:-True}
export VLMCACHE_VISUAL_EXCHANGE_INIT_SOURCE=${VLMCACHE_VISUAL_EXCHANGE_INIT_SOURCE:-vit_same}

export VLMCACHE_VISUAL_DISTILL_ENABLED=True
export VLMCACHE_VISUAL_DISTILL_WEIGHT=${VLMCACHE_VISUAL_DISTILL_WEIGHT:-1.0}
export VLMCACHE_VISUAL_DISTILL_FOREGROUND_ONLY=${VLMCACHE_VISUAL_DISTILL_FOREGROUND_ONLY:-True}
export VLMCACHE_VISUAL_DISTILL_ONLY=${VLMCACHE_VISUAL_DISTILL_ONLY:-True}
export VLMCACHE_LOGITS_DISTILL_ENABLED=False
export VLMCACHE_HIDDEN_DISTILL_ENABLED=False

export TUNE_MM_VISION=False
export TUNE_MM_MLP=False
export TUNE_MM_LLM=False
export TUNE_MM_LLM_LAYERS=
export TUNE_MM_LLM_NORM=False
export TUNE_MM_LLM_LM_HEAD=False

export BATCH_SIZE=${BATCH_SIZE:-4}
export GRAD_ACCUM_STEPS=${GRAD_ACCUM_STEPS:-4}
export LR=${LR:-1e-7}
export MAX_STEPS=${MAX_STEPS:--1}
export NUM_TRAIN_EPOCHS=${NUM_TRAIN_EPOCHS:-1}
export GRADIENT_CHECKPOINTING=${GRADIENT_CHECKPOINTING:-False}
export SAVE_STRATEGY=${SAVE_STRATEGY:-no}
export SKIP_FINAL_SAVE=${SKIP_FINAL_SAVE:-True}
export DATALOADER_NUM_WORKERS=${DATALOADER_NUM_WORKERS:-4}
export DATALOADER_PERSISTENT_WORKERS=${DATALOADER_PERSISTENT_WORKERS:-True}
export WANDB_MODE=${WANDB_MODE:-offline}
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}

export RUN_NAME=${RUN_NAME:-qwen25-vlmcache-g4-ve31-visualdistill-llava-${MAX_STEPS}step}
export OUTPUT_DIR=${OUTPUT_DIR:-/data/yinyuan/output_finetune/${RUN_NAME}_${timestamp}}
export VLMCACHE_TRAINABLE_DELTA_SAVE_PATH=${VLMCACHE_TRAINABLE_DELTA_SAVE_PATH:-${OUTPUT_DIR}/trainable_delta.pt}
if [[ -z "${VLMCACHE_TRAINABLE_DELTA_SAVE_STEPS:-}" ]]; then
    VLMCACHE_TRAINABLE_DELTA_SAVE_STEPS=$(
        DATASETS="${DATASETS}" NPROC_PER_NODE="${NPROC_PER_NODE}" BATCH_SIZE="${BATCH_SIZE}" GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS}" \
        python - <<'PY'
import math, os, re
from pathlib import Path

root = os.environ.get("LLAVA_DATA_ROOT", "/home/zyy/autodl-tmp/playground/data")
ann = Path(os.environ.get("LLAVA_ANNOTATION_PATH", str(Path(root) / "llava_v1_5_mix665k.json")))
dataset = os.environ.get("DATASETS", "llava")
rate = 1.0
m = re.search(r"%(\d+)$", dataset)
if m:
    rate = int(m.group(1)) / 100.0
marker = b'"image"'
num_images = 0
carry = b""
with ann.open("rb") as f:
    while True:
        chunk = f.read(1024 * 1024)
        if not chunk:
            break
        buf = carry + chunk
        num_images += buf.count(marker)
        carry = buf[-(len(marker) - 1):]
num_images = max(1, int(num_images * rate))
world = max(1, int(os.environ.get("NPROC_PER_NODE", "1")))
batch = max(1, int(os.environ.get("BATCH_SIZE", "1")))
grad = max(1, int(os.environ.get("GRAD_ACCUM_STEPS", "1")))
steps = max(1, math.ceil(num_images / (world * batch * grad)))
print(",".join(str(max(1, math.ceil(steps * frac / 5))) for frac in range(1, 6)))
PY
    )
fi
export VLMCACHE_TRAINABLE_DELTA_SAVE_STEPS
export VLMCACHE_TRAINABLE_DELTA_SAVE_DIR=${VLMCACHE_TRAINABLE_DELTA_SAVE_DIR:-${OUTPUT_DIR}/trainable_delta_steps}

cd "$(dirname "$0")/.."
exec bash scripts/sft.sh
