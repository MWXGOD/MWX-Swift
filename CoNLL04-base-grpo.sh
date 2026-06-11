#!/bin/bash

export CUDA_VISIBLE_DEVICES=0

ADAPTER_PATH="/home/muwenxuan/MWX-Swift/output/CoNLL04/Qwen2-Audio-7B/v3-20260504-004058/checkpoint-60"

swift rlhf \
  --rlhf_type grpo \
  --model /home/muwenxuan/model/Qwen2-Audio-7B \
  --adapters "${ADAPTER_PATH}" \
  --output_dir /home/muwenxuan/MWX-Swift/output/CoNLL04/Qwen2-Audio-7B-grpo \
  --external_plugins /home/muwenxuan/MWX-Swift/grpo_plugins/speechre_reward_simple.py \
  --dataset /home/muwenxuan/data/SRTE_data/CoNLL04/selection_v2/grpo/grpo_100.jsonl \
  --val_dataset /home/muwenxuan/data/SRTE_data/CoNLL04/dev_grpo.jsonl \
  --reward_funcs speechre_simple_reward \
  --tuner_type lora \
  --torch_dtype bfloat16 \
  --num_train_epochs 5 \
  --per_device_train_batch_size 3 \
  --per_device_eval_batch_size 8 \
  --num_generations 8 \
  --gradient_accumulation_steps 8 \
  --learning_rate 5e-6 \
  --temperature 1 \
  --top_p 0.95 \
  --max_new_tokens 128 \
  --max_length 2048 \
  --beta 0.04 \
  --eval_strategy steps \
  --eval_steps 200 \
  --save_strategy steps \
  --save_steps 200 \
  --save_total_limit 2 \
  --logging_steps 10 \
  --log_completions true
