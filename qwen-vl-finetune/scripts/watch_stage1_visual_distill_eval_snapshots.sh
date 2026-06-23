#!/usr/bin/env bash
set -euo pipefail

# 逐个等待 Stage1 后续快照，并自动跑 visual-token distill 验证。
# step-001952 已由 watch_stage1_visual_distill_eval.sh 覆盖；这里默认覆盖其余 0.2 epoch 快照。

STAGE1_OUT=${STAGE1_OUT:-/data/yinyuan/output_finetune/qwen25-vlmcache-stage1-ve31-visualdistill-llava-1epoch-gpu4567-b16ga1_20260617_174542}
SNAPSHOT_STEPS=${SNAPSHOT_STEPS:-003904,005856,007808,009760}
OUTPUT_ROOT=${OUTPUT_ROOT:-/data/yinyuan/output_finetune/stage1_visual_distill_eval}
PYTHON_BIN=${PYTHON_BIN:-/data/yinyuan/conda_env/qwen2/bin/python}
POLL_SECONDS=${POLL_SECONDS:-300}
CANDIDATE_GPUS=${CANDIDATE_GPUS:-0,1,2,3}
MIN_FREE_MB=${MIN_FREE_MB:-18000}
MAX_BATCHES=${MAX_BATCHES:-16}
BATCH_SIZE=${BATCH_SIZE:-1}
NUM_WORKERS=${NUM_WORKERS:-0}

mkdir -p "${OUTPUT_ROOT}"

choose_gpu() {
    nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits \
        | awk -F',' -v candidates="${CANDIDATE_GPUS}" -v min_free="${MIN_FREE_MB}" '
            BEGIN {
                split(candidates, ids, ",")
                for (i in ids) wanted[ids[i]] = 1
            }
            {
                gsub(/ /, "", $1); gsub(/ /, "", $2); gsub(/ /, "", $3)
                free = $3 - $2
                if (($1 in wanted) && free >= min_free) {
                    print $1
                    exit
                }
            }
        '
}

run_eval_for_step() {
    local step="$1"
    local snapshot_path="${STAGE1_OUT}/trainable_delta_steps/step-${step}.pt"
    local result_path="${OUTPUT_ROOT}/stage1_step-${step}_visual_distill.json"

    echo "[stage1-eval-all] waiting for ${snapshot_path}"
    while [ ! -f "${snapshot_path}" ]; do
        sleep "${POLL_SECONDS}"
    done

    if [ -f "${result_path}" ]; then
        echo "[stage1-eval-all] result already exists: ${result_path}"
        return 0
    fi

    local lock_dir="${result_path}.lock"
    if ! mkdir "${lock_dir}" 2>/dev/null; then
        echo "[stage1-eval-all] another process owns ${lock_dir}; skipping ${step}"
        return 0
    fi
    trap 'rm -rf "${lock_dir}"' RETURN

    local gpu_id=""
    while [ -z "${gpu_id}" ]; do
        gpu_id=$(choose_gpu || true)
        if [ -z "${gpu_id}" ]; then
            echo "[stage1-eval-all] no GPU among ${CANDIDATE_GPUS} has >= ${MIN_FREE_MB} MB free; retrying"
            sleep "${POLL_SECONDS}"
        fi
    done

    echo "[stage1-eval-all] evaluating step ${step} on GPU ${gpu_id}"
    CUDA_VISIBLE_DEVICES="${gpu_id}" \
    LOCAL_RANK=0 \
    WANDB_MODE=offline \
    PYTHONUNBUFFERED=1 \
    "${PYTHON_BIN}" tools/eval_stage1_visual_distill.py \
        --include-base \
        --delta-path "${snapshot_path}" \
        --output "${result_path}" \
        --max-batches "${MAX_BATCHES}" \
        --batch-size "${BATCH_SIZE}" \
        --num-workers "${NUM_WORKERS}"

    echo "[stage1-eval-all] wrote ${result_path}"
    rm -rf "${lock_dir}"
    trap - RETURN
}

cd "$(dirname "$0")/.."
IFS=',' read -ra STEPS <<< "${SNAPSHOT_STEPS}"
for step in "${STEPS[@]}"; do
    step="${step//[[:space:]]/}"
    [ -n "${step}" ] || continue
    run_eval_for_step "${step}"
done

echo "[stage1-eval-all] all configured Stage1 snapshots evaluated"
