#!/bin/bash

# Qwen2.5-VL-3B VLMCache/read_only halo=2 小规模微调脚本。
# 用途：在 halo=2 已被 400 条 POPE 验证为最优无训练候选后，
#      训练 LLM 适应 split-ViT + bg-first 的 read_only 输入分布。

set -euo pipefail

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-"4,5,6,7"}
export NPROC_PER_NODE=${NPROC_PER_NODE:-4}
export METHOD_TYPE=vlmcache
export VLMCACHE_HALO_RADIUS=${VLMCACHE_HALO_RADIUS:-2}
export MASK_WINDOWS_GRANULARITY_SIZE=${MASK_WINDOWS_GRANULARITY_SIZE:-4}
export DATASETS=${DATASETS:-llava}

export RUN_NAME=${RUN_NAME:-qwen25-vlmcache-readonly-halo2-10step}
export OUTPUT_DIR=${OUTPUT_DIR:-/data/yinyuan/output_finetune/qwen25_vlmcache_readonly_halo2_10step}

export BATCH_SIZE=${BATCH_SIZE:-1}
export GRAD_ACCUM_STEPS=${GRAD_ACCUM_STEPS:-16}
export LR=${LR:-2e-7}
export MAX_STEPS=${MAX_STEPS:-10}

# 默认保存最终 HF 权重，方便后续直接用 run_inference.py 复测 400 条。
# 磁盘紧张只做 smoke 时，可显式设置 SAVE_STRATEGY=no 并在 sft.sh 中配合 skip_final_save。
export SAVE_STRATEGY=${SAVE_STRATEGY:-steps}
export SAVE_STEPS=${SAVE_STEPS:-100000}
export SKIP_FINAL_SAVE=${SKIP_FINAL_SAVE:-False}

cd "$(dirname "$0")/.."

bash scripts/sft.sh
