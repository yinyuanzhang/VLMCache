#!/bin/bash

# VLMCache native-hidden distillation smoke:
# teacher = Qwen2.5-VL native full-image forward hidden states
# student = vlmcache/read_only + halo=2 + foreground-to-background exchange
# 默认在 answer token 的指定 hidden layer 做 MSE，只训练 exchange adapter。

set -euo pipefail

timestamp=$(date +%Y%m%d_%H%M%S)

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-"7"}
export NPROC_PER_NODE=${NPROC_PER_NODE:-1}
export DATASETS=${DATASETS:-pope_teacher}
export METHOD_TYPE=vlmcache
export VLMCACHE_HALO_RADIUS=${VLMCACHE_HALO_RADIUS:-2}
export VLMCACHE_EXCHANGE_ENABLED=True
export VLMCACHE_EXCHANGE_NUM_HEADS=${VLMCACHE_EXCHANGE_NUM_HEADS:-8}
export VLMCACHE_EXCHANGE_DROPOUT=${VLMCACHE_EXCHANGE_DROPOUT:-0.0}
export VLMCACHE_EXCHANGE_GATE_INIT=${VLMCACHE_EXCHANGE_GATE_INIT:-1.0}
export VLMCACHE_EXCHANGE_ZERO_INIT_OUTPUT=${VLMCACHE_EXCHANGE_ZERO_INIT_OUTPUT:-True}
export VLMCACHE_EXCHANGE_MAX_BG_TOKENS=${VLMCACHE_EXCHANGE_MAX_BG_TOKENS:-0}
export VLMCACHE_VISUAL_DISTILL_ENABLED=False
export VLMCACHE_LOGITS_DISTILL_ENABLED=False
export VLMCACHE_HIDDEN_DISTILL_ENABLED=True
export VLMCACHE_HIDDEN_DISTILL_WEIGHT=${VLMCACHE_HIDDEN_DISTILL_WEIGHT:-1.0}
export VLMCACHE_HIDDEN_DISTILL_LAYER=${VLMCACHE_HIDDEN_DISTILL_LAYER:-1}
export VLMCACHE_HIDDEN_DISTILL_TOKEN_SCOPE=${VLMCACHE_HIDDEN_DISTILL_TOKEN_SCOPE:-answer}
export VLMCACHE_HIDDEN_DISTILL_ONLY=${VLMCACHE_HIDDEN_DISTILL_ONLY:-True}
export TUNE_MM_VISION=False
export TUNE_MM_MLP=False
export TUNE_MM_LLM=False
export TUNE_VLMCACHE_EXCHANGE=True
export LR=${LR:-1e-4}
export MAX_STEPS=${MAX_STEPS:-10}
export GRAD_ACCUM_STEPS=${GRAD_ACCUM_STEPS:-1}
export SAVE_STRATEGY=${SAVE_STRATEGY:-no}
export SKIP_FINAL_SAVE=${SKIP_FINAL_SAVE:-True}
export GRADIENT_CHECKPOINTING=${GRADIENT_CHECKPOINTING:-False}
export DATALOADER_NUM_WORKERS=${DATALOADER_NUM_WORKERS:-0}
export WANDB_MODE=${WANDB_MODE:-offline}
export WANDB_DIR=${WANDB_DIR:-/data/yinyuan/output_finetune/wandb}
export OUTPUT_FINETUNE_ROOT=${OUTPUT_FINETUNE_ROOT:-/data/yinyuan/output_finetune}
export TMPDIR=${TMPDIR:-${OUTPUT_FINETUNE_ROOT}/tmp}

export POPE_TEACHER_ANNOTATION=${POPE_TEACHER_ANNOTATION:-/data/yinyuan/output_finetune/teacher_data/pope_native_teacher_sft_401_800.json}
export POPE_TEACHER_IMAGE_ROOT=${POPE_TEACHER_IMAGE_ROOT:-/home/zyy/autodl-tmp/playground/data/eval/pope/val2014}

export RUN_NAME=${RUN_NAME:-qwen25-vlmcache-halo2-hidden-distill-exchange-${MAX_STEPS}step}
export OUTPUT_DIR=${OUTPUT_DIR:-${OUTPUT_FINETUNE_ROOT}/${RUN_NAME}_${timestamp}}
export VLMCACHE_EXCHANGE_SAVE_PATH=${VLMCACHE_EXCHANGE_SAVE_PATH:-${OUTPUT_DIR}/vlmcache_exchange.pt}

cd "$(dirname "$0")/.."
exec bash scripts/sft.sh
