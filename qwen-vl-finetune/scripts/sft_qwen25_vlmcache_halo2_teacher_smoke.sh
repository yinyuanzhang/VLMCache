#!/bin/bash

# 验证 native-teacher 蒸馏训练链路：
# student 输入使用 vlmcache/read_only + halo=2，target 使用 native Qwen2.5-VL 的答案。
# 默认不保存完整模型，避免 smoke 阶段消耗 7GB 以上磁盘。

set -euo pipefail

timestamp=$(date +%Y%m%d_%H%M%S)

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-"4,5,6,7"}
export NPROC_PER_NODE=${NPROC_PER_NODE:-4}
export DATASETS=pope_teacher
export METHOD_TYPE=vlmcache
export VLMCACHE_HALO_RADIUS=${VLMCACHE_HALO_RADIUS:-2}
export MAX_STEPS=${MAX_STEPS:-5}
export GRAD_ACCUM_STEPS=${GRAD_ACCUM_STEPS:-1}
export SAVE_STRATEGY=${SAVE_STRATEGY:-no}
export SKIP_FINAL_SAVE=${SKIP_FINAL_SAVE:-True}
export WANDB_MODE=${WANDB_MODE:-offline}
export WANDB_DIR=${WANDB_DIR:-/data/yinyuan/output_finetune/wandb}

export POPE_TEACHER_ANNOTATION=${POPE_TEACHER_ANNOTATION:-/data/yinyuan/output_finetune/teacher_data/pope_native_teacher_sft_first400.json}
export POPE_TEACHER_IMAGE_ROOT=${POPE_TEACHER_IMAGE_ROOT:-/home/zyy/autodl-tmp/playground/data/eval/pope/val2014}

export RUN_NAME=${RUN_NAME:-qwen25-vlmcache-halo2-native-teacher-smoke-${MAX_STEPS}step}
export OUTPUT_DIR=${OUTPUT_DIR:-/data/yinyuan/output_finetune/${RUN_NAME}_${timestamp}}

cd "$(dirname "$0")/.."
exec bash scripts/sft.sh
