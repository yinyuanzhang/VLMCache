#!/usr/bin/env bash
set -euo pipefail

# 等待 Stage1 首个快照，并自动跑一次 base vs snapshot 的 visual-token distill 验证。
# 这个验证只读训练产物，不参与训练，也不占用 4-7 号训练卡。

STAGE1_OUT=${STAGE1_OUT:-/data/yinyuan/output_finetune/qwen25-vlmcache-stage1-ve31-visualdistill-llava-1epoch-gpu4567-b16ga1_20260617_174542}
SNAPSHOT_STEP=${SNAPSHOT_STEP:-001952}
SNAPSHOT_PATH=${SNAPSHOT_PATH:-${STAGE1_OUT}/trainable_delta_steps/step-${SNAPSHOT_STEP}.pt}
OUTPUT_ROOT=${OUTPUT_ROOT:-/data/yinyuan/output_finetune/stage1_visual_distill_eval}
RESULT_PATH=${RESULT_PATH:-${OUTPUT_ROOT}/stage1_step-${SNAPSHOT_STEP}_visual_distill.json}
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

echo "[stage1-eval] waiting for ${SNAPSHOT_PATH}"
while [ ! -f "${SNAPSHOT_PATH}" ]; do
    sleep "${POLL_SECONDS}"
done

if [ -f "${RESULT_PATH}" ]; then
    echo "[stage1-eval] result already exists: ${RESULT_PATH}"
    exit 0
fi

GPU_ID=""
while [ -z "${GPU_ID}" ]; do
    GPU_ID=$(choose_gpu || true)
    if [ -z "${GPU_ID}" ]; then
        echo "[stage1-eval] no GPU among ${CANDIDATE_GPUS} has >= ${MIN_FREE_MB} MB free; retrying"
        sleep "${POLL_SECONDS}"
    fi
done

echo "[stage1-eval] using GPU ${GPU_ID}"
cd "$(dirname "$0")/.."

CUDA_VISIBLE_DEVICES="${GPU_ID}" \
LOCAL_RANK=0 \
WANDB_MODE=offline \
PYTHONUNBUFFERED=1 \
"${PYTHON_BIN}" tools/eval_stage1_visual_distill.py \
    --include-base \
    --delta-path "${SNAPSHOT_PATH}" \
    --output "${RESULT_PATH}" \
    --max-batches "${MAX_BATCHES}" \
    --batch-size "${BATCH_SIZE}" \
    --num-workers "${NUM_WORKERS}"

echo "[stage1-eval] wrote ${RESULT_PATH}"
