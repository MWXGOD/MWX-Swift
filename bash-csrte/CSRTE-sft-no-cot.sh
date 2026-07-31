#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_PATH="${SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")"
LOG_DIR="${SCRIPT_DIR}/logs"
LOG_PREFIX="no_cot"

# Direct invocation launches a detached worker; the worker executes the training command below.
if [[ "${CSRTE_SFT_WORKER:-0}" != "1" ]]; then
  mkdir -p "${LOG_DIR}"
  for ((index = 1; ; index++)); do
    LOG_FILE="${LOG_DIR}/${LOG_PREFIX}_$(printf '%03d' "${index}").log"
    if (set -o noclobber; : > "${LOG_FILE}") 2>/dev/null; then
      break
    fi
  done
  nohup env CSRTE_SFT_WORKER=1 bash "${SCRIPT_PATH}" > "${LOG_FILE}" 2>&1 < /dev/null &
  WORKER_PID=$!
  printf '%s\n' "${WORKER_PID}" > "${LOG_FILE%.log}.pid"
  echo "Started ${LOG_PREFIX}: PID=${WORKER_PID}, log=${LOG_FILE}"
  exit 0
fi

cd "${SCRIPT_DIR}/.."
export PATH="/home/muwenxuan/miniconda3/envs/sw311/bin:${PATH}"
export OMP_NUM_THREADS=1
set -Eeuo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1

python -m swift.cli.sft \
  --model /home/muwenxuan/model/Qwen2-Audio-7B \
  --output_dir /home/muwenxuan/MWX-Swift/output/CSRTE/Qwen2-Audio-7B-ablation/no_cot \
  --dataset /home/muwenxuan/data/SRTE_data/CSRTE/ablation/train_sft_no_cot.jsonl \
  --val_dataset /home/muwenxuan/data/SRTE_data/CSRTE/ablation/test_sft_no_cot.jsonl \
  --tuner_type lora \
  --torch_dtype bfloat16 \
  --num_train_epochs 10 \
  --per_device_train_batch_size 2 \
  --per_device_eval_batch_size 4 \
  --learning_rate 2e-4 \
  --lora_rank 8 \
  --lora_alpha 32 \
  --target_modules all-linear \
  --gradient_accumulation_steps 16 \
  --eval_strategy steps \
  --eval_steps 1000 \
  --save_strategy steps \
  --save_steps 1000 \
  --save_total_limit 10 \
  --predict_with_generate true \
  --max_new_tokens 512 \
  --eval_metric triple_f1 \
  --metric_for_best_model f1 \
  --greater_is_better true \
  --load_best_model_at_end true \
  --logging_steps 100 \
  --max_length 2048 \
  --warmup_ratio 0.03 \
  --temperature 0.0 \
  --top_k 1 \
  --stop_words "<|endoftext|>" \
  --dataloader_num_workers 4 \
  --model_author swift \
  --model_name swift-robot
