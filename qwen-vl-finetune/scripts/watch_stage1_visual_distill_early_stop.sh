#!/usr/bin/env bash
set -euo pipefail

# 根据固定 visual-token distill 验证集的下降情况提前停止 Stage1。
# 训练 loss 受样本/前景 token 数影响较大，这里只用每个快照的 held-out eval loss 做判断。

STAGE1_TMUX=${STAGE1_TMUX:-}
STAGE1_OUT=${STAGE1_OUT:?Missing STAGE1_OUT}
EVAL_DIR=${EVAL_DIR:?Missing EVAL_DIR}
SNAPSHOT_STEPS=${SNAPSHOT_STEPS:-000976,001952,002928,003904,004880}
MIN_DELTA=${MIN_DELTA:-0.00005}
PATIENCE=${PATIENCE:-2}
POLL_SECONDS=${POLL_SECONDS:-300}
SUMMARY_PATH=${SUMMARY_PATH:-${STAGE1_OUT}/stage1_visual_distill_early_stop.json}

metric_for_step() {
    local step="$1"
    EVAL_DIR="${EVAL_DIR}" STEP="${step}" python - <<'PY'
import json
import os
from pathlib import Path

eval_dir = Path(os.environ["EVAL_DIR"])
step = os.environ["STEP"]
matches = sorted(eval_dir.glob(f"*step-{step}*_visual_distill.json"))
if not matches:
    raise SystemExit(1)

payload = json.loads(matches[-1].read_text())
results = payload.get("results", [])
delta_results = [r for r in results if r.get("delta_path")]
if not delta_results:
    raise SystemExit(1)
result = delta_results[-1]
metric = result.get("foreground_token_weighted_loss")
delta_path = result.get("delta_path")
if metric is None or not delta_path:
    raise SystemExit(1)
print(f"{metric}\t{delta_path}\t{matches[-1]}")
PY
}

write_summary() {
    local status="$1"
    local best_step="$2"
    local best_metric="$3"
    local best_delta="$4"
    local seen_json="$5"
    STATUS="${status}" BEST_STEP="${best_step}" BEST_METRIC="${best_metric}" \
    BEST_DELTA="${best_delta}" SEEN_JSON="${seen_json}" SUMMARY_PATH="${SUMMARY_PATH}" python - <<'PY'
import json
import os
from pathlib import Path

payload = {
    "status": os.environ["STATUS"],
    "best_step": os.environ["BEST_STEP"],
    "best_metric": float(os.environ["BEST_METRIC"]) if os.environ["BEST_METRIC"] else None,
    "best_delta": os.environ["BEST_DELTA"],
    "seen": json.loads(os.environ["SEEN_JSON"]),
}
path = Path(os.environ["SUMMARY_PATH"])
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
PY
}

mkdir -p "${EVAL_DIR}" "$(dirname "${SUMMARY_PATH}")"

best_metric=""
best_step=""
best_delta=""
bad_count=0
seen_json="[]"

IFS=',' read -ra steps <<< "${SNAPSHOT_STEPS}"
for step in "${steps[@]}"; do
    step="${step//[[:space:]]/}"
    [[ -n "${step}" ]] || continue
    echo "[stage1-early-stop] waiting eval metric for step ${step}"

    metric_line=""
    while [[ -z "${metric_line}" ]]; do
        metric_line=$(metric_for_step "${step}" 2>/dev/null || true)
        [[ -n "${metric_line}" ]] || sleep "${POLL_SECONDS}"
    done

    metric=$(cut -f1 <<< "${metric_line}")
    delta_path=$(cut -f2 <<< "${metric_line}")
    eval_path=$(cut -f3 <<< "${metric_line}")
    echo "[stage1-early-stop] step=${step} metric=${metric} delta=${delta_path}"

    seen_json=$(
        SEEN_JSON="${seen_json}" STEP="${step}" METRIC="${metric}" DELTA_PATH="${delta_path}" EVAL_PATH="${eval_path}" python - <<'PY'
import json
import os

seen = json.loads(os.environ["SEEN_JSON"])
seen.append({
    "step": os.environ["STEP"],
    "metric": float(os.environ["METRIC"]),
    "delta_path": os.environ["DELTA_PATH"],
    "eval_path": os.environ["EVAL_PATH"],
})
print(json.dumps(seen, ensure_ascii=False))
PY
    )

    if [[ -z "${best_metric}" ]]; then
        best_metric="${metric}"
        best_step="${step}"
        best_delta="${delta_path}"
        bad_count=0
    else
        improved=$(awk -v best="${best_metric}" -v cur="${metric}" -v min_delta="${MIN_DELTA}" 'BEGIN { print ((best - cur) > min_delta) ? "1" : "0" }')
        if [[ "${improved}" == "1" ]]; then
            best_metric="${metric}"
            best_step="${step}"
            best_delta="${delta_path}"
            bad_count=0
        else
            bad_count=$((bad_count + 1))
        fi
    fi

    write_summary "running" "${best_step}" "${best_metric}" "${best_delta}" "${seen_json}"
    echo "[stage1-early-stop] best_step=${best_step} best_metric=${best_metric} bad_count=${bad_count}/${PATIENCE}"

    if [[ "${bad_count}" -ge "${PATIENCE}" ]]; then
        echo "[stage1-early-stop] plateau detected; using best delta ${best_delta}"
        cp -f "${best_delta}" "${STAGE1_OUT}/trainable_delta.pt"
        write_summary "early_stopped" "${best_step}" "${best_metric}" "${best_delta}" "${seen_json}"
        if [[ -n "${STAGE1_TMUX}" ]]; then
            tmux kill-session -t "${STAGE1_TMUX}" 2>/dev/null || true
        fi
        exit 0
    fi
done

if [[ -n "${best_delta}" && ! -s "${STAGE1_OUT}/trainable_delta.pt" ]]; then
    cp -f "${best_delta}" "${STAGE1_OUT}/trainable_delta.pt"
fi
write_summary "completed_without_plateau" "${best_step}" "${best_metric}" "${best_delta}" "${seen_json}"
echo "[stage1-early-stop] completed all configured checkpoints"
