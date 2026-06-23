#!/bin/bash

# 根据 halo=2 的 yes/no margin 诊断结果，构建 native-teacher hard subset。
# 用途：把后续“加大 step”的训练集中在 target-miss + low-margin 风险样本上，
# 避免继续用普通 SFT 全量数据把 POPE yes/no 决策边界整体带偏。

set -euo pipefail

QUESTION_FILE=${QUESTION_FILE:-/home/zyy/autodl-tmp/playground/data/eval/pope/llava_pope_test.jsonl}
IMAGE_ROOT=${IMAGE_ROOT:-/home/zyy/autodl-tmp/playground/data/eval/pope/val2014}
TEACHER_ANSWERS=${TEACHER_ANSWERS:-/data/yinyuan/output_finetune/teacher_data/native_teacher_answers/qwen25_pope_native_teacher_401_800_20260617/pope/pope_Qwen2.5-VL-3B-Instruct_native_read_only.jsonl}
MARGIN_FILE=${MARGIN_FILE:-/data/yinyuan/output_finetune/inference_validation/margins/halo2_offset400_limit400.jsonl}
OUTPUT=${OUTPUT:-/data/yinyuan/output_finetune/teacher_data/pope_native_teacher_sft_401_800_lowmargin_targetmiss.json}
OFFSET=${OFFSET:-400}
LIMIT=${LIMIT:-400}
MARGIN_THRESHOLD=${MARGIN_THRESHOLD:-1.0}

if [[ ! -f "${MARGIN_FILE}" ]]; then
    echo "Missing MARGIN_FILE: ${MARGIN_FILE}" >&2
    echo "Run evaluation/mmmu/vlmcache/scripts/pope_yes_no_margin.py with --offset ${OFFSET} --limit ${LIMIT} first." >&2
    exit 1
fi

cd "$(dirname "$0")/.."

python tools/build_pope_teacher_sft.py \
    --question-file "${QUESTION_FILE}" \
    --teacher-answers "${TEACHER_ANSWERS}" \
    --output "${OUTPUT}" \
    --image-root "${IMAGE_ROOT}" \
    --category random \
    --offset "${OFFSET}" \
    --limit "${LIMIT}" \
    --margin-file "${MARGIN_FILE}" \
    --margin-mode low \
    --margin-threshold "${MARGIN_THRESHOLD}" \
    --margin-require-target-miss
