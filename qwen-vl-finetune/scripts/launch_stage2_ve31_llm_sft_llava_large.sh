#!/bin/bash

set -euo pipefail

if [[ -z "${VLMCACHE_TRAINABLE_DELTA_LOAD_PATH:-}" ]]; then
    echo "Missing VLMCACHE_TRAINABLE_DELTA_LOAD_PATH: set it to Stage 1 trainable_delta.pt" >&2
    exit 1
fi

if [[ "${WAIT_FOR_STAGE1_DELTA:-False}" == "True" ]]; then
    echo "[stage2-large] waiting for ${VLMCACHE_TRAINABLE_DELTA_LOAD_PATH}"
    while [[ ! -s "${VLMCACHE_TRAINABLE_DELTA_LOAD_PATH}" ]]; do
        sleep "${WAIT_INTERVAL_SECONDS:-300}"
    done
    sleep "${POST_STAGE1_WAIT_SECONDS:-120}"
fi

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

export RUN_NAME=${RUN_NAME:-qwen25-vlmcache-stage2-ve31-llm-last4-sft-llava-1epoch-gpu4567-b8ga2}
export MAX_STEPS=${MAX_STEPS:--1}
export NUM_TRAIN_EPOCHS=${NUM_TRAIN_EPOCHS:-1}
export BATCH_SIZE=${BATCH_SIZE:-8}
export GRAD_ACCUM_STEPS=${GRAD_ACCUM_STEPS:-2}
export DATALOADER_NUM_WORKERS=${DATALOADER_NUM_WORKERS:-4}
export DATALOADER_PERSISTENT_WORKERS=${DATALOADER_PERSISTENT_WORKERS:-True}
export VLMCACHE_TRAINABLE_DELTA_SAVE_STEPS=${VLMCACHE_TRAINABLE_DELTA_SAVE_STEPS:-1952,3904,5856,7808,9760}

echo "[stage2-large] $(date)"
echo "[stage2-large] cwd=$(pwd)"
echo "[stage2-large] conda=${CONDA_PREFIX}"
echo "[stage2-large] cuda=${CUDA_VISIBLE_DEVICES} nproc=${NPROC_PER_NODE} batch=${BATCH_SIZE} grad_accum=${GRAD_ACCUM_STEPS}"
echo "[stage2-large] stage1_delta=${VLMCACHE_TRAINABLE_DELTA_LOAD_PATH}"

if [[ "${DRY_RUN:-False}" == "True" ]]; then
    exit 0
fi

exec bash scripts/sft_qwen25_vlmcache_stage2_llm_sft_llava.sh
