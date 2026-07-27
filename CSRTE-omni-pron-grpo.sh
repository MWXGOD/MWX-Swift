#!/bin/bash
export OMP_NUM_THREADS=1
set -Eeuo pipefail

export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1
export SWIFT_RESOURCE_TRIM_DEBUG=1

# ===== 路径配置 =====
# ADAPTER_PATH="/root/autodl-tmp/MWX-Swift/output/CSRTE/Qwen2-Audio-7B/v7-20260504-012044/checkpoint-376"
ADAPTER_PATH="/root/autodl-tmp/MWX-Swift/output/CSRTE/Qwen2.5-Omni-3B/v4-20260602-134919/checkpoint-4690"

BASE_OUTPUT_DIR="/root/autodl-tmp/MWX-Swift/output/CSRTE/Qwen2.5-Omni-3B-grpo/ablations/"
RUN_NAME="A_$(date +%Y%m%d_%H%M%S)"
RUN_DIR="${BASE_OUTPUT_DIR}/${RUN_NAME}"

mkdir -p "${RUN_DIR}"

LOG_FILE="${RUN_DIR}/terminal.log"

# ===== 保存所有终端输出到 terminal.log，同时屏幕正常显示 =====
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "=================================================="
echo "Start time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "Run dir: ${RUN_DIR}"
echo "Log file: ${LOG_FILE}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "Adapter path: ${ADAPTER_PATH}"
echo "=================================================="

set +e
python -m swift.cli.rlhf \
  --rlhf_type grpo \
  --model /root/autodl-tmp/model/Qwen2.5-Omni-3B \
  --adapters "${ADAPTER_PATH}" \
  --output_dir "${RUN_DIR}" \
  --external_plugins /root/autodl-tmp/MWX-Swift/grpo_plugins/speechre_reward_simple_4_pron.py \
    --dataset "/root/autodl-fs/data/SRTE_data/CSRTE/no_relations/train_grpo.jsonl" \
    --val_dataset "/root/autodl-fs/data/SRTE_data/CSRTE/no_relations/dev_grpo.jsonl" \
  --reward_funcs speechre_simple_pron_reward \
  --tuner_type lora \
  --torch_dtype bfloat16 \
  --num_train_epochs 5 \
  --per_device_train_batch_size 8 \
  --per_device_eval_batch_size 8 \
  --num_generations 4 \
  --num_generations_eval 1 \
  --gradient_accumulation_steps 16 \
  --learning_rate 5e-6 \
  --temperature 1 \
  --top_p 0.95 \
  --max_new_tokens 512 \
  --max_length 2048 \
  --beta 0.04 \
  --eval_strategy steps \
  --eval_steps 1000 \
  --save_strategy steps \
  --save_steps 500 \
  --save_total_limit 2 \
  --logging_steps 200 \
  --use_vllm true \
  --vllm_mode colocate \
  --vllm_gpu_memory_utilization 0.6 \
  --vllm_max_model_len 2304 \
  --vllm_mm_processor_cache_gb 0 \
  --sleep_level 0 \
  --add_version false \
  --log_completions true

EXIT_CODE=$?
set -e
echo "=================================================="
echo "End time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "Exit code: ${EXIT_CODE}"
echo "Output dir: ${RUN_DIR}"
echo "Log file: ${LOG_FILE}"
echo "=================================================="

exit ${EXIT_CODE}
