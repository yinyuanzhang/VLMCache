#!/bin/bash
set -euo pipefail

REPO_ROOT=${REPO_ROOT:-"$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"}
EVAL_ROOT="$REPO_ROOT/evaluation/mmmu"
if [ -z "${BEFORE_ROOT:-}" ] && [ -z "${AFTER_ROOT:-}" ]; then
    python "$EVAL_ROOT/vlmcache/scripts/validate_smoke_matrix.py" \
        --summary-file "$EVAL_ROOT/vlmcache_runs/smoke_100/validation_matrix_summary.json"
    exit 0
fi

BEFORE_ROOT=${BEFORE_ROOT:-"$EVAL_ROOT/vlmcache_runs/smoke_100/before"}
AFTER_ROOT=${AFTER_ROOT:-"$EVAL_ROOT/vlmcache_runs/smoke_100/after"}

DATASETS=${DATASETS:-"pope finegym android_control"}

for DATASET in $DATASETS; do
    for METHOD_FILE in native_read_only vlmcache_read_only; do
        if [ "$DATASET" = "finegym" ]; then
            EXT=json
        else
            EXT=jsonl
        fi
        echo "[Compare] dataset=$DATASET file=$METHOD_FILE.$EXT"
        python "$EVAL_ROOT/vlmcache/compare_outputs.py" \
            --before "$BEFORE_ROOT/$DATASET/$METHOD_FILE.$EXT" \
            --after "$AFTER_ROOT/$DATASET/$METHOD_FILE.$EXT" \
            --expected-count 100 \
            --summary-file "$AFTER_ROOT/$DATASET/${METHOD_FILE}_compare_summary.json"
    done
done
