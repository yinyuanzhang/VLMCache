#!/bin/bash
set -euo pipefail

# 100条小规模验证模板。
# 当前脚本只面向重构后的统一结构；before 结果应在 backup-before-opt-20260615
# 对应 worktree 中按旧结构生成，然后用 compare_outputs.py 与当前输出比较。
#
# 默认跑 Qwen2.5-VL-3B；可用 MODEL=qwen2 或 MODEL_PATH=/path/to/model 覆盖。

REPO_ROOT=${REPO_ROOT:-"$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"}
EVAL_ROOT="$REPO_ROOT/evaluation/mmmu"
RUN_NAME=${RUN_NAME:-"after"}
MODEL=${MODEL:-"qwen25"}
MODEL_PATH=${MODEL_PATH:-""}
LIMIT=${LIMIT:-100}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
SMOKE_ROOT=${SMOKE_ROOT:-"$EVAL_ROOT/vlmcache_runs/smoke_100"}
OUTPUT_ROOT=${OUTPUT_ROOT:-"$SMOKE_ROOT/$RUN_NAME"}
RUN_OUTPUT_ROOT=${RUN_OUTPUT_ROOT:-"$(dirname "$OUTPUT_ROOT")"}

# 数据路径：保留为环境变量，避免路径硬编码在代码里。
POPE_IMAGE_FOLDER=${POPE_IMAGE_FOLDER:-"$HOME/autodl-tmp/playground/data/eval/pope/val2014"}
POPE_QUESTION_FILE=${POPE_QUESTION_FILE:-"$HOME/autodl-tmp/playground/data/eval/pope/llava_pope_test.jsonl"}

FINEGYM_DATA_ROOT=${FINEGYM_DATA_ROOT:-"$EVAL_ROOT/fineGym"}
FINEGYM_IMAGE_ROOT=${FINEGYM_IMAGE_ROOT:-"$FINEGYM_DATA_ROOT/extracted_frames"}
FINEGYM_VAL_ELEMENT_FILE=${FINEGYM_VAL_ELEMENT_FILE:-"$FINEGYM_DATA_ROOT/gym99_val_element.txt"}

ANDROID_EVAL_FILE=${ANDROID_EVAL_FILE:-"/home/zyy/AndroidControl/android_control_test.json"}
ANDROID_IMAGE_ROOT=${ANDROID_IMAGE_ROOT:-"/home/zyy/AndroidControl/android_control_images1"}
ANDROID_EVAL_TYPE=${ANDROID_EVAL_TYPE:-"high"}

if [ -n "${SMOKE_INPUT_ROOT:-}" ]; then
    POPE_QUESTION_FILE="$SMOKE_INPUT_ROOT/pope/llava_pope_test_random_100.jsonl"
    FINEGYM_VAL_ELEMENT_FILE="$SMOKE_INPUT_ROOT/finegym/gym99_val_element_100.txt"
    FINEGYM_IMAGE_ROOT="$SMOKE_INPUT_ROOT/finegym/extracted_frames"
    ANDROID_IMAGE_ROOT="$SMOKE_INPUT_ROOT/android_control/images_100"
fi

DATASETS=${DATASETS:-"pope finegym android_control"}
METHODS=${METHODS:-"native vlmcache"}
VLM_CACHE_MODE=${VLM_CACHE_MODE:-"read_only"}
SIMILARITY_THRESHOLD=${SIMILARITY_THRESHOLD:-"0.5"}
QUERY_KEY_EXTRACTOR_TYPE=${QUERY_KEY_EXTRACTOR_TYPE:-"resnet18"}
POOLING_TYPE=${POOLING_TYPE:-"avg"}
MASK_WINDOWS_GRANULARITY_SIZE=${MASK_WINDOWS_GRANULARITY_SIZE:-"4"}
N_FRAMES=${N_FRAMES:-"5"}
USE_LIGHTWEIGHT_QUERY_KEY=${USE_LIGHTWEIGHT_QUERY_KEY:-"1"}
FLEXIBLE_ROUTE=${FLEXIBLE_ROUTE:-"0"}

mkdir -p "$OUTPUT_ROOT"/{pope,finegym,android_control}

has_dataset() {
    local target="$1"
    for dataset in $DATASETS; do
        if [ "$dataset" = "$target" ]; then
            return 0
        fi
    done
    return 1
}

output_stem() {
    local method="$1"
    local cache_mode="$2"

    if [ "$method" = "native" ]; then
        echo "native_read_only"
        return
    fi

    local stem="${method}_${cache_mode}"
    if [ "$cache_mode" = "read_load" ]; then
        if [ "$FLEXIBLE_ROUTE" = "1" ]; then
            stem="${stem}_flexible"
        fi
        stem="${stem}_threshold_${SIMILARITY_THRESHOLD}"
    fi
    if [ "$QUERY_KEY_EXTRACTOR_TYPE" != "resnet18" ]; then
        stem="${stem}_${QUERY_KEY_EXTRACTOR_TYPE}"
    fi
    if [ "$MASK_WINDOWS_GRANULARITY_SIZE" != "4" ]; then
        stem="${stem}_window_${MASK_WINDOWS_GRANULARITY_SIZE}"
    fi
    if [ "$POOLING_TYPE" != "avg" ]; then
        stem="${stem}_${POOLING_TYPE}"
    fi
    echo "$stem"
}

model_args=("--model" "$MODEL")
if [ -n "$MODEL_PATH" ]; then
    model_args+=("--model-path" "$MODEL_PATH")
fi

common_args=(
    "${model_args[@]}"
    "--run-name" "$RUN_NAME"
    "--output-root" "$RUN_OUTPUT_ROOT"
    "--limit" "$LIMIT"
    "--cuda-visible-devices" "$CUDA_VISIBLE_DEVICES"
    "--similarity-threshold" "$SIMILARITY_THRESHOLD"
    "--query-key-extractor-type" "$QUERY_KEY_EXTRACTOR_TYPE"
    "--pooling-type" "$POOLING_TYPE"
    "--mask-windows-granularity-size" "$MASK_WINDOWS_GRANULARITY_SIZE"
)

if [ -n "${CACHE_ROOT:-}" ]; then
    common_args+=("--cache-root" "$CACHE_ROOT")
fi

if [ "$USE_LIGHTWEIGHT_QUERY_KEY" = "0" ]; then
    common_args+=("--no-use-lightweight-query-key")
else
    common_args+=("--use-lightweight-query-key")
fi

if [ "$FLEXIBLE_ROUTE" = "1" ]; then
    common_args+=("--is-flexible-route")
fi

if [ "${DRY_RUN:-0}" = "1" ]; then
    common_args+=("--dry-run")
fi

if [ -n "${EXTRA_ARGS:-}" ]; then
    # shellcheck disable=SC2206
    extra_args=($EXTRA_ARGS)
    common_args+=("${extra_args[@]}")
fi

run_dataset_method() {
    local dataset="$1"
    local method="$2"
    local cache_mode="$3"
    local output_file="$4"
    shift 4

    echo "[$dataset] method=$method cache_mode=$cache_mode limit=$LIMIT"
    python "$EVAL_ROOT/run_inference.py" \
        --dataset "$dataset" \
        --method-type "$method" \
        --cache-mode "$cache_mode" \
        --answers-file "$output_file" \
        "${common_args[@]}" \
        "$@"
}

for METHOD in $METHODS; do
    if [ "$METHOD" = "native" ]; then
        CACHE_MODE="read_only"
    else
        CACHE_MODE="$VLM_CACHE_MODE"
    fi
    OUTPUT_STEM=$(output_stem "$METHOD" "$CACHE_MODE")

    if has_dataset pope; then
        run_dataset_method \
            pope \
            "$METHOD" \
            "$CACHE_MODE" \
            "$OUTPUT_ROOT/pope/${OUTPUT_STEM}.jsonl" \
            --image-root "$POPE_IMAGE_FOLDER" \
            --question-file "$POPE_QUESTION_FILE"
    fi

    if has_dataset finegym; then
        run_dataset_method \
            finegym \
            "$METHOD" \
            "$CACHE_MODE" \
            "$OUTPUT_ROOT/finegym/${OUTPUT_STEM}.json" \
            --image-root "$FINEGYM_IMAGE_ROOT" \
            --val-element-txt "$FINEGYM_VAL_ELEMENT_FILE" \
            --categories-txt "$FINEGYM_DATA_ROOT/gym99_categories.txt" \
            --set-categories-txt "$FINEGYM_DATA_ROOT/set_categories.txt" \
            --n-frames "$N_FRAMES"
    fi

    if has_dataset android_control; then
        run_dataset_method \
            android_control \
            "$METHOD" \
            "$CACHE_MODE" \
            "$OUTPUT_ROOT/android_control/${OUTPUT_STEM}.jsonl" \
            --eval-file "$ANDROID_EVAL_FILE" \
            --image-root "$ANDROID_IMAGE_ROOT" \
            --android-eval-type "$ANDROID_EVAL_TYPE"
    fi
done
