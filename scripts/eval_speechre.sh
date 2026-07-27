#!/usr/bin/env bash
export OMP_NUM_THREADS=1
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage:
  bash scripts/eval_speechre.sh <sft|grpo> <CoNLL04|CSRTE|ESRTE> <dev|test> [checkpoint]

Examples:
  bash scripts/eval_speechre.sh sft CoNLL04 dev
  bash scripts/eval_speechre.sh grpo CoNLL04 test
  SFT_CKPT=/path/to/checkpoint bash scripts/eval_speechre.sh sft CSRTE dev
  GRPO_CKPT=/path/to/checkpoint bash scripts/eval_speechre.sh grpo ESRTE test

Useful environment overrides:
  BASE_MODEL, DATA_ROOT, OUTPUT_ROOT, RESULT_DIR, RESULT_PATH, CUDA_VISIBLE_DEVICES
  SFT_CKPT, GRPO_CKPT, EVAL_DATASET, MAX_NEW_TOKENS, MAX_BATCH_SIZE, WRITE_BATCH_SIZE
USAGE
}

if [[ $# -lt 3 || $# -gt 4 ]]; then
  usage
  exit 1
fi

MODE="$1"
DATASET="$2"
SPLIT="$3"
ARG_CKPT="${4:-}"

case "${MODE}" in
  sft|grpo) ;;
  *)
    echo "Invalid mode: ${MODE}. Expected sft or grpo." >&2
    exit 1
    ;;
esac

case "${DATASET}" in
  CoNLL04|CSRTE|ESRTE) ;;
  *)
    echo "Invalid dataset: ${DATASET}. Expected CoNLL04, CSRTE, or ESRTE." >&2
    exit 1
    ;;
esac

case "${SPLIT}" in
  dev|test) ;;
  *)
    echo "Invalid split: ${SPLIT}. Expected dev or test." >&2
    exit 1
    ;;
esac

BASE_MODEL="${BASE_MODEL:-/root/autodl-tmp/model/Qwen2-Audio-7B}"
DATA_ROOT="${DATA_ROOT:-/root/autodl-fs/data/SRTE_data}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/root/autodl-tmp/MWX-Swift/eval_results}"
PYTHON_BIN="${PYTHON_BIN:-python}"

CONLL04_SFT_CKPT="/root/autodl-tmp/MWX-Swift/output/CoNLL04/Qwen2-Audio-7B/v2-20260429-225818/checkpoint-450"
CONLL04_GRPO_CKPT="/root/autodl-tmp/MWX-Swift/output/CoNLL04/Qwen2-Audio-7B-grpo/v10-20260430-120054/checkpoint-250"

if [[ -n "${ARG_CKPT}" ]]; then
  ADAPTER_PATH="${ARG_CKPT}"
elif [[ "${MODE}" == "sft" ]]; then
  ADAPTER_PATH="${SFT_CKPT:-}"
  if [[ -z "${ADAPTER_PATH}" && "${DATASET}" == "CoNLL04" ]]; then
    ADAPTER_PATH="${CONLL04_SFT_CKPT}"
  fi
else
  ADAPTER_PATH="${GRPO_CKPT:-}"
  if [[ -z "${ADAPTER_PATH}" && "${DATASET}" == "CoNLL04" ]]; then
    ADAPTER_PATH="${CONLL04_GRPO_CKPT}"
  fi
fi

if [[ -z "${ADAPTER_PATH}" ]]; then
  if [[ "${MODE}" == "sft" ]]; then
    echo "Missing SFT checkpoint. Pass it as the 4th argument or set SFT_CKPT." >&2
  else
    echo "Missing GRPO checkpoint. Pass it as the 4th argument or set GRPO_CKPT." >&2
  fi
  exit 1
fi

EVAL_DATASET="${EVAL_DATASET:-${DATA_ROOT}/${DATASET}/${SPLIT}_with_relations.jsonl}"
if [[ ! -f "${EVAL_DATASET}" ]]; then
  echo "Evaluation dataset not found: ${EVAL_DATASET}" >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-1}"
WRITE_BATCH_SIZE="${WRITE_BATCH_SIZE:-1000}"
TORCH_DTYPE="${TORCH_DTYPE:-bfloat16}"

RUN_NAME="${RUN_NAME:-${DATASET}_${MODE}_${SPLIT}_$(date +%Y%m%d-%H%M%S)}"
RESULT_DIR="${RESULT_DIR:-${OUTPUT_ROOT}/${DATASET}/${MODE}}"
mkdir -p "${RESULT_DIR}"
RESULT_PATH="${RESULT_PATH:-${RESULT_DIR}/${RUN_NAME}.jsonl}"
METRICS_PATH="${METRICS_PATH:-${RESULT_PATH%.jsonl}.metrics.json}"

echo "[eval_speechre] mode=${MODE}"
echo "[eval_speechre] dataset=${DATASET}"
echo "[eval_speechre] split=${SPLIT}"
echo "[eval_speechre] base_model=${BASE_MODEL}"
echo "[eval_speechre] adapter=${ADAPTER_PATH}"
echo "[eval_speechre] eval_dataset=${EVAL_DATASET}"
echo "[eval_speechre] result_path=${RESULT_PATH}"

"${PYTHON_BIN}" -m swift.cli.infer \
  --model "${BASE_MODEL}" \
  --adapters "${ADAPTER_PATH}" \
  --val_dataset "${EVAL_DATASET}" \
  --result_path "${RESULT_PATH}" \
  --metric triple_f1 \
  --infer_backend transformers \
  --torch_dtype "${TORCH_DTYPE}" \
  --max_batch_size "${MAX_BATCH_SIZE}" \
  --write_batch_size "${WRITE_BATCH_SIZE}" \
  --max_new_tokens "${MAX_NEW_TOKENS}" \
  --temperature 0.0 \
  --top_k 1 \
  --stop_words "<|endoftext|>" \
  ${EXTRA_INFER_ARGS:-}

"${PYTHON_BIN}" scripts/eval_speechre_triple_f1.py \
  --result_path "${RESULT_PATH}" \
  --label_path "${EVAL_DATASET}" \
  --metrics_path "${METRICS_PATH}"

echo "[eval_speechre] metrics_path=${METRICS_PATH}"
