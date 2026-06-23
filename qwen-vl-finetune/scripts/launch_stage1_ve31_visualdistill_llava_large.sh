#!/bin/bash

set -euo pipefail

export CONDA_PREFIX=${QWEN2_ENV_PREFIX:-/data/yinyuan/conda_env/qwen2}
export CONDA_DEFAULT_ENV=qwen2
export PATH="${CONDA_PREFIX}/bin:${PATH}"

cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-4,5,6,7}
export NPROC_PER_NODE=${NPROC_PER_NODE:-4}
export DEEPSPEED_CONFIG=${DEEPSPEED_CONFIG:-./scripts/zero2.json}
export OUTPUT_FINETUNE_ROOT=${OUTPUT_FINETUNE_ROOT:-/data/yinyuan/output_finetune}
export WANDB_MODE=${WANDB_MODE:-offline}
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}

export RUN_NAME=${RUN_NAME:-qwen25-vlmcache-stage1-ve31-visualdistill-llava-1epoch-gpu4567-b4ga4}
export MAX_STEPS=${MAX_STEPS:--1}
export NUM_TRAIN_EPOCHS=${NUM_TRAIN_EPOCHS:-1}
export BATCH_SIZE=${BATCH_SIZE:-4}
export GRAD_ACCUM_STEPS=${GRAD_ACCUM_STEPS:-4}
export DATALOADER_NUM_WORKERS=${DATALOADER_NUM_WORKERS:-4}
export DATALOADER_PERSISTENT_WORKERS=${DATALOADER_PERSISTENT_WORKERS:-True}

echo "[stage1-large] $(date)"
echo "[stage1-large] cwd=$(pwd)"
echo "[stage1-large] conda=${CONDA_PREFIX}"
echo "[stage1-large] cuda=${CUDA_VISIBLE_DEVICES} nproc=${NPROC_PER_NODE} batch=${BATCH_SIZE} grad_accum=${GRAD_ACCUM_STEPS}"

if [[ "${DRY_RUN:-False}" == "True" ]]; then
    exit 0
fi

exec bash scripts/sft_qwen25_vlmcache_stage1_visual_exchange_distill_llava.sh
