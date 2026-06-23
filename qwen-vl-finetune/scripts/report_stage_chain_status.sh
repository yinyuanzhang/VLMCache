#!/usr/bin/env bash
set -euo pipefail

# 汇总当前 Stage1 -> Stage2 -> POPE 链路状态。只读脚本，不会改动训练进程。

STAGE1_LOG=${STAGE1_LOG:-/data/yinyuan/output_finetune/logs/stage1_ve31_visualdistill_llava_1epoch_gpu4567_b16ga1_20260617_tmux.log}
STAGE1_OUT=${STAGE1_OUT:-/data/yinyuan/output_finetune/qwen25-vlmcache-stage1-ve31-visualdistill-llava-1epoch-gpu4567-b16ga1_20260617_174542}
STAGE1_SAVE_STEPS=${STAGE1_SAVE_STEPS:-1952,3904,5856,7808,9760}
EVAL_DIR=${EVAL_DIR:-/data/yinyuan/output_finetune/stage1_visual_distill_eval}
LOG_DIR=${LOG_DIR:-/data/yinyuan/output_finetune/logs}
WANDB_ROOT=${WANDB_ROOT:-/data/yinyuan/output_finetune/wandb}
REPORT_PYTHON=${REPORT_PYTHON:-python3}
WATCHER_LOGS=${WATCHER_LOGS:-${LOG_DIR}/stage1_visualdistill_eval_wait_20260617_tmux.log:${LOG_DIR}/stage1_visualdistill_eval_all_wait_20260617_tmux.log:${LOG_DIR}/stage2_ve31_llm_sft_llava_after_stage1_20260617_tmux.log:${LOG_DIR}/pope_validate_stage2_deltas_after_sft_20260617_tmux.log}

section() {
    printf '\n===== %s =====\n' "$1"
}

section "tmux"
tmux ls 2>/dev/null || true

section "stage1 progress"
if [[ -f "${STAGE1_LOG}" ]]; then
    tr '\r' '\n' < "${STAGE1_LOG}" | grep -oE '[0-9]+/[0-9]+(\s+\[[^]]+\])?' | tail -5 || true
else
    echo "missing ${STAGE1_LOG}"
fi

section "stage1 eta"
if [[ -f "${STAGE1_LOG}" ]]; then
    latest_progress=$(tr '\r' '\n' < "${STAGE1_LOG}" | grep -oE '[0-9]+/[0-9]+(\s+\[[^]]+\])?' | tail -1 || true)
    if [[ -n "${latest_progress}" ]]; then
        current_step=$(sed -E 's/^([0-9]+)\/([0-9]+).*/\1/' <<< "${latest_progress}")
        total_steps=$(sed -E 's/^([0-9]+)\/([0-9]+).*/\2/' <<< "${latest_progress}")
        seconds_per_step=$(sed -nE 's/.*,[[:space:]]*([0-9.]+)s\/it.*/\1/p' <<< "${latest_progress}")
        next_save_step=""
        IFS=',' read -ra save_steps <<< "${STAGE1_SAVE_STEPS}"
        for save_step in "${save_steps[@]}"; do
            save_step="${save_step//[[:space:]]/}"
            if [[ -n "${save_step}" && "${save_step}" =~ ^[0-9]+$ && "${save_step}" -gt "${current_step}" ]]; then
                next_save_step="${save_step}"
                break
            fi
        done
        echo "latest_progress=${latest_progress}"
        if [[ -n "${seconds_per_step}" ]]; then
            if [[ -n "${next_save_step}" ]]; then
                remaining_to_next=$((next_save_step - current_step))
                eta_next=$(awk -v steps="${remaining_to_next}" -v sec="${seconds_per_step}" 'BEGIN { t = int(steps * sec); printf("%02d:%02d:%02d", int(t / 3600), int((t % 3600) / 60), t % 60) }')
                echo "next_save_step=${next_save_step} remaining_steps=${remaining_to_next} eta_to_next=${eta_next}"
            else
                echo "next_save_step=none"
            fi
            remaining_total=$((total_steps - current_step))
            eta_total=$(awk -v steps="${remaining_total}" -v sec="${seconds_per_step}" 'BEGIN { t = int(steps * sec); printf("%02d:%02d:%02d", int(t / 3600), int((t % 3600) / 60), t % 60) }')
            echo "remaining_total_steps=${remaining_total} rough_eta_to_stage1_end=${eta_total}"
        else
            echo "seconds_per_step=unknown"
        fi
    else
        echo "no progress records"
    fi
fi

section "stage1 loss"
if [[ -f "${STAGE1_LOG}" ]]; then
    loss_records=$(
        tr '\r' '\n' < "${STAGE1_LOG}" \
            | grep "'loss'" \
            | sed -E "s/.*'loss': ([0-9.eE+-]+).*'grad_norm': ([0-9.eE+-]+).*'learning_rate': ([0-9.eE+-]+).*'epoch': ([0-9.eE+-]+).*/\1 \2 \3 \4/" || true
    )
    if [[ -z "${loss_records}" ]]; then
        echo "no loss records"
    else
        awk '
            {
                loss[NR]=$1; grad[NR]=$2; lr[NR]=$3; ep[NR]=$4; n=NR
            }
            END {
                if (n == 0) {
                    print "no loss records"
                    exit
                }
                for (idx = 1; idx <= 3; idx++) {
                    w = (idx == 1 ? 50 : (idx == 2 ? 100 : 200))
                    if (w > n) w = n
                    sl = 0; sg = 0
                    for (i = n - w + 1; i <= n; i++) {
                        sl += loss[i]; sg += grad[i]
                    }
                    printf("last_%d_loss_avg=%.6f last_%d_grad_avg=%.8f\n", w, sl / w, w, sg / w)
                }
                printf("count=%d latest_loss=%.6f latest_grad=%.8f latest_lr=%s latest_epoch=%s\n", n, loss[n], grad[n], lr[n], ep[n])
            }' <<< "${loss_records}"
    fi
fi

section "stage1 errors"
if [[ -f "${STAGE1_LOG}" ]]; then
    tr '\r' '\n' < "${STAGE1_LOG}" \
        | grep -E "(^|[^[:alpha:]])(nan|NaN|inf|Inf)([^[:alpha:]]|$)|Traceback|RuntimeError|CUDA out|[Ee]rror" \
        | tail -20 || true
fi

section "stage1 deltas"
if [[ -d "${STAGE1_OUT}" ]]; then
    find "${STAGE1_OUT}" -maxdepth 4 -type f \( -name 'step-*.pt' -o -name 'trainable_delta.pt' \) \
        -printf '%TY-%Tm-%Td %TH:%TM %s %p\n' | sort || true
else
    echo "missing ${STAGE1_OUT}"
fi

section "stage1 visual-distill eval"
if [[ -d "${EVAL_DIR}" ]]; then
    find "${EVAL_DIR}" -maxdepth 1 -type f -printf '%TY-%Tm-%Td %TH:%TM %s %p\n' | sort || true
    if command -v "${REPORT_PYTHON}" >/dev/null 2>&1; then
        EVAL_DIR="${EVAL_DIR}" "${REPORT_PYTHON}" - <<'PY'
import json
import os
from pathlib import Path

eval_dir = Path(os.environ["EVAL_DIR"])
json_files = sorted(eval_dir.glob("*.json"))
if not json_files:
    raise SystemExit

print("--- parsed metrics")
for path in json_files:
    try:
        payload = json.loads(path.read_text())
    except Exception as exc:
        print(f"{path.name}: failed_to_parse={exc}")
        continue
    results = payload.get("results", [])
    for result in results:
        print(
            "{file} label={label} weighted_loss={weighted} mean_loss={mean} "
            "fg_tokens={fg} mask_tokens={mask} batches={batches}".format(
                file=path.name,
                label=result.get("label"),
                weighted=result.get("foreground_token_weighted_loss"),
                mean=result.get("mean_loss_per_batch_all"),
                fg=result.get("foreground_tokens"),
                mask=result.get("mask_tokens"),
                batches=result.get("batches"),
            )
        )
PY
    else
        echo "skip parsed metrics: ${REPORT_PYTHON} not found"
    fi
else
    echo "missing ${EVAL_DIR}"
fi

section "watchers"
IFS=':' read -ra watcher_logs <<< "${WATCHER_LOGS}"
for f in "${watcher_logs[@]}"; do
    [[ -n "${f}" ]] || continue
    echo "--- ${f}"
    if [[ -f "${f}" ]]; then
        tail -5 "${f}"
    else
        echo "missing"
    fi
done

section "wandb"
if [[ -d "${WANDB_ROOT}" ]]; then
    find "${WANDB_ROOT}" -maxdepth 4 -type f \( -name '*.wandb' -o -name 'output.log' -o -name 'debug.log' \) \
        -printf '%TY-%Tm-%Td %TH:%TM %s %p\n' 2>/dev/null | sort | tail -10 || true
else
    echo "missing ${WANDB_ROOT}"
fi

section "disk"
df -h /data /data/yinyuan/output_finetune 2>/dev/null || df -h /data

section "gpu"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits
