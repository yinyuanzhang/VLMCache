#!/bin/bash

# Qwen2.5-VL-3B VLMCache/read_only halo=2 正式小规模微调脚本。
# 用途：保存一个可推理加载的 500 step 模型，用同一批 POPE 400 条验证和 native 的一致率。

set -euo pipefail

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-"4,5,6,7"}
export NPROC_PER_NODE=${NPROC_PER_NODE:-4}
export METHOD_TYPE=vlmcache
export VLMCACHE_HALO_RADIUS=${VLMCACHE_HALO_RADIUS:-2}
export MASK_WINDOWS_GRANULARITY_SIZE=${MASK_WINDOWS_GRANULARITY_SIZE:-4}
export DATASETS=${DATASETS:-llava}

export RUN_NAME=${RUN_NAME:-qwen25-vlmcache-readonly-halo2-500step}
export OUTPUT_DIR=${OUTPUT_DIR:-/data/yinyuan/output_finetune/qwen25_vlmcache_readonly_halo2_500step}

export BATCH_SIZE=${BATCH_SIZE:-1}
export GRAD_ACCUM_STEPS=${GRAD_ACCUM_STEPS:-8}
export LR=${LR:-2e-7}
export MAX_STEPS=${MAX_STEPS:-500}

# 默认不保存中间 checkpoint，只在训练结束保存最终 HF 权重，方便 run_inference.py 直接加载。
export SAVE_STRATEGY=${SAVE_STRATEGY:-steps}
export SAVE_STEPS=${SAVE_STEPS:-100000}
export SKIP_FINAL_SAVE=${SKIP_FINAL_SAVE:-False}

export TMPDIR=${TMPDIR:-/data/yinyuan/output_finetune/tmp}
export YOLO_CONFIG_DIR=${YOLO_CONFIG_DIR:-/data/yinyuan/output_finetune/ultralytics_config}
export ULTRALYTICS_CONFIG_DIR=${ULTRALYTICS_CONFIG_DIR:-/data/yinyuan/output_finetune/ultralytics_config}
export MPLCONFIGDIR=${MPLCONFIGDIR:-/data/yinyuan/output_finetune/mpl_config}
mkdir -p "${TMPDIR}" "${YOLO_CONFIG_DIR}" "${MPLCONFIGDIR}"

cd "$(dirname "$0")/.."

bash scripts/sft.sh
