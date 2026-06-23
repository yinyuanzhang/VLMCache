#!/usr/bin/env bash
set -euo pipefail

# 统一推理启动脚本。
# 推荐通过环境变量覆盖参数，例如：
#   DATASET=pope MODEL=qwen25 METHOD=vlmcache CACHE_MODE=read_only LIMIT=100 \
#     ./evaluation/mmmu/scripts/run_inference.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVAL_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

DATASET="${DATASET:-pope}"
MODEL="${MODEL:-qwen25}"
METHOD="${METHOD:-native}"
CACHE_MODE="${CACHE_MODE:-read_only}"
PIPELINE="${PIPELINE:-single}"
RUN_NAME="${RUN_NAME:-manual}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/data/yinyuan/output_finetune/inference_validation}"
LIMIT="${LIMIT:-}"
CUDA_DEVICES="${CUDA_VISIBLE_DEVICES:-}"

cmd=(
  python "$EVAL_ROOT/run_inference.py"
  --dataset "$DATASET"
  --model "$MODEL"
  --method-type "$METHOD"
  --cache-mode "$CACHE_MODE"
  --pipeline "$PIPELINE"
  --run-name "$RUN_NAME"
  --output-root "$OUTPUT_ROOT"
)

if [[ -n "$LIMIT" ]]; then
  cmd+=(--limit "$LIMIT")
fi

if [[ -n "$CUDA_DEVICES" ]]; then
  cmd+=(--cuda-visible-devices "$CUDA_DEVICES")
fi

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  cmd+=(--dry-run)
fi

if [[ "${FLEXIBLE_ROUTE:-0}" == "1" ]]; then
  cmd+=(--is-flexible-route)
fi

if [[ -n "${THRESHOLDS:-}" ]]; then
  # shellcheck disable=SC2206
  threshold_args=($THRESHOLDS)
  cmd+=(--thresholds "${threshold_args[@]}")
fi

if [[ -n "${CACHE_ROOT:-}" ]]; then
  cmd+=(--cache-root "$CACHE_ROOT")
fi

if [[ -n "${EXTRA_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  extra_args=($EXTRA_ARGS)
  cmd+=("${extra_args[@]}")
fi

printf '[run_inference.sh] '
printf '%q ' "${cmd[@]}"
printf '\n'
exec "${cmd[@]}"
