#!/bin/bash
export OMP_NUM_THREADS=1
set -Eeuo pipefail

export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1

# ===== 路径配置 =====
# ADAPTER_PATH="/home/muwenxuan/MWX-Swift/output/CSRTE/Qwen2-Audio-7B/v7-20260504-012044/checkpoint-376"
# 完整的adapter，所有数据训练到最好了
# ADAPTER_PATH="/home/muwenxuan/MWX-Swift/output/CSRTE/Qwen2-Audio-7B/v0-20260723-231352/checkpoint-3000"
# 残缺的adapter，所有数据仅训练两轮
ADAPTER_PATH="/home/muwenxuan/MWX-Swift/output/CSRTE/Qwen2-Audio-7B/v2-20260729-172242/checkpoint-938"


BASE_OUTPUT_DIR="/home/muwenxuan/MWX-Swift/output/CSRTE/Qwen2-Audio-7B-grpo/CoT/"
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
swift rlhf \
  --rlhf_type grpo \
  --model /home/muwenxuan/model/Qwen2-Audio-7B \
  --adapters "${ADAPTER_PATH}" \
  --ref_adapters "${ADAPTER_PATH}" \
  --output_dir "${RUN_DIR}" \
  --external_plugins /home/muwenxuan/MWX-Swift/grpo_plugins/speechre_reward_simple.py \
  --dataset /home/muwenxuan/data/SRTE/CSRTE/no_relations/train_grpo.jsonl \
  --reward_funcs speechre_simple_reward \
  --tuner_type lora \
  --torch_dtype bfloat16 \
  --num_train_epochs 1 \
  --per_device_train_batch_size 4 \
  --per_device_eval_batch_size 8 \
  --num_generations 4 \
  --gradient_accumulation_steps 16 \
  --dynamic_sample true \
  --max_resample_times 10 \
  --learning_rate 5e-6 \
  --temperature 1 \
  --top_p 0.95 \
  --max_new_tokens 512 \
  --max_length 2048 \
  --beta 0.04 \
  --eval_strategy no \
  --save_strategy steps \
  --save_steps 500 \
  --save_total_limit 20 \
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
