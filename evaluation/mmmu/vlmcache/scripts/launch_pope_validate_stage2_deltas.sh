#!/bin/bash

set -euo pipefail

export CONDA_PREFIX=${QWEN2_ENV_PREFIX:-/data/yinyuan/conda_env/qwen2}
export CONDA_DEFAULT_ENV=qwen2
export PATH="${CONDA_PREFIX}/bin:${PATH}"

REPO_ROOT=${REPO_ROOT:-/home/zyy/Qwen2.5-VL}
OUTPUT_ROOT=${OUTPUT_ROOT:-/data/yinyuan/output_finetune/inference_validation}
STAGE2_OUTPUT_GLOB=${STAGE2_OUTPUT_GLOB:-/data/yinyuan/output_finetune/qwen25-vlmcache-stage2-ve31-llm-last4-sft-llava-1epoch-gpu4567-b*ga*_*}
DELTA_STEPS=${DELTA_STEPS:-1952,3904,5856,7808,9760}
POPE_LABEL_FILE=${POPE_LABEL_FILE:-/home/zyy/autodl-tmp/playground/data/eval/pope/coco/coco_pope_random.json}
POPE_LIMIT=${POPE_LIMIT:-auto}
VALIDATION_GPUS=${VALIDATION_GPUS:-4,5,6,7}
POLL_SECONDS=${POLL_SECONDS:-300}
POST_DELTAS_WAIT_SECONDS=${POST_DELTAS_WAIT_SECONDS:-600}
RUN_NATIVE_REFERENCE=${RUN_NATIVE_REFERENCE:-True}
RUN_NAME_PREFIX=${RUN_NAME_PREFIX:-qwen25_stage2_ve31_llm_sft_pope_random_full}
DRY_RUN=${DRY_RUN:-False}
VALIDATE_AS_DELTAS_APPEAR=${VALIDATE_AS_DELTAS_APPEAR:-True}

if [[ "${POPE_LIMIT}" == "auto" ]]; then
    POPE_LIMIT=$(wc -l < "${POPE_LABEL_FILE}" | tr -d ' ')
fi

latest_stage2_dir() {
    find /data/yinyuan/output_finetune -maxdepth 1 -type d \
        -name "$(basename "${STAGE2_OUTPUT_GLOB}")" \
        -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-
}

if [[ -n "${STAGE2_OUTPUT_DIR:-}" ]]; then
    stage2_dir="${STAGE2_OUTPUT_DIR}"
else
    stage2_dir=""
    while [[ -z "${stage2_dir}" ]]; do
        stage2_dir=$(latest_stage2_dir)
        if [[ -z "${stage2_dir}" ]]; then
            echo "[pope-stage2] waiting for Stage2 output dir matching ${STAGE2_OUTPUT_GLOB}"
            sleep "${POLL_SECONDS}"
        fi
    done
fi

IFS=',' read -r -a steps <<< "${DELTA_STEPS}"
mkdir -p "${OUTPUT_ROOT}"
native_run_name="${RUN_NAME_PREFIX}_native_$(date +%Y%m%d_%H%M%S)"
native_result_file="${OUTPUT_ROOT}/${native_run_name}/pope/merged.jsonl"

cd "${REPO_ROOT}"

if [[ "${RUN_NATIVE_REFERENCE}" == "True" ]]; then
    native_command=(
        "${CONDA_PREFIX}/bin/python" evaluation/mmmu/vlmcache/scripts/parallel_pope_validate.py
        --python-executable "${CONDA_PREFIX}/bin/python" \
        --gpus "${VALIDATION_GPUS}" \
        --limit "${POPE_LIMIT}" \
        --label-file "${POPE_LABEL_FILE}" \
        --native-result-file /nonexistent/native_reference_not_available.jsonl \
        --output-root "${OUTPUT_ROOT}" \
        --run-name "${native_run_name}" \
        --model qwen25 \
        --method-type native \
        --cache-mode read_only
    )
    printf '[pope-stage2] native command:'
    printf ' %q' "${native_command[@]}"
    printf '\n'
    if [[ "${DRY_RUN}" != "True" ]]; then
        "${native_command[@]}"
    fi
else
    if [[ -z "${NATIVE_RESULT_FILE:-}" ]]; then
        echo "RUN_NATIVE_REFERENCE=False requires NATIVE_RESULT_FILE" >&2
        exit 1
    fi
    native_result_file="${NATIVE_RESULT_FILE}"
fi

run_delta_validation() {
    local delta_path="$1"
    delta_name=$(basename "${delta_path}" .pt)
    run_name="${RUN_NAME_PREFIX}_${delta_name}_$(date +%Y%m%d_%H%M%S)"
    validate_command=(
        "${CONDA_PREFIX}/bin/python" evaluation/mmmu/vlmcache/scripts/parallel_pope_validate.py
        --python-executable "${CONDA_PREFIX}/bin/python" \
        --gpus "${VALIDATION_GPUS}" \
        --limit "${POPE_LIMIT}" \
        --label-file "${POPE_LABEL_FILE}" \
        --native-result-file "${native_result_file}" \
        --output-root "${OUTPUT_ROOT}" \
        --run-name "${run_name}" \
        --model qwen25 \
        --method-type vlmcache \
        --cache-mode read_only \
        --mask-windows-granularity-size 4 \
        --vlmcache-halo-radius 0 \
        --vlmcache-visual-exchange \
        --vlmcache-visual-exchange-layers 31 \
        --vlmcache-visual-exchange-gate-init 0.1 \
        --vlmcache-visual-exchange-zero-init-output \
        --vlmcache-visual-exchange-init-source vit_same \
        --vlmcache-trainable-delta-path "${delta_path}"
    )
    printf '[pope-stage2] delta command:'
    printf ' %q' "${validate_command[@]}"
    printf '\n'
    if [[ "${DRY_RUN}" != "True" ]]; then
        "${validate_command[@]}"
    fi
}

delta_paths=()
for step in "${steps[@]}"; do
    printf -v padded_step "%06d" "${step}"
    delta_path="${stage2_dir}/trainable_delta_steps/step-${padded_step}.pt"
    while [[ ! -s "${delta_path}" ]]; do
        echo "[pope-stage2] waiting for ${delta_path}"
        sleep "${POLL_SECONDS}"
    done
    delta_paths+=("${delta_path}")
    if [[ "${VALIDATE_AS_DELTAS_APPEAR}" == "True" ]]; then
        if [[ "${POST_DELTAS_WAIT_SECONDS}" -gt 0 ]]; then
            echo "[pope-stage2] ${delta_path} found; sleep ${POST_DELTAS_WAIT_SECONDS}s before validation"
            sleep "${POST_DELTAS_WAIT_SECONDS}"
        fi
        run_delta_validation "${delta_path}"
    fi
done

if [[ "${VALIDATE_AS_DELTAS_APPEAR}" != "True" ]]; then
    if [[ "${POST_DELTAS_WAIT_SECONDS}" -gt 0 ]]; then
        echo "[pope-stage2] all deltas found; sleep ${POST_DELTAS_WAIT_SECONDS}s before validation"
        sleep "${POST_DELTAS_WAIT_SECONDS}"
    fi
    for delta_path in "${delta_paths[@]}"; do
        run_delta_validation "${delta_path}"
    done
fi
