#!/usr/bin/env bash
export OMP_NUM_THREADS=1
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SPLIT="${1:-dev}"
CKPT="${2:-}"

exec bash "${SCRIPT_DIR}/eval_speechre.sh" grpo CoNLL04 "${SPLIT}" "${CKPT}"
