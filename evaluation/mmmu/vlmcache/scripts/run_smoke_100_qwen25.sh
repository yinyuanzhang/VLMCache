#!/bin/bash
set -euo pipefail

# 兼容旧命令名。通用实现见 run_smoke_100.sh。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MODEL="${MODEL:-qwen25}"
exec "$SCRIPT_DIR/run_smoke_100.sh" "$@"
