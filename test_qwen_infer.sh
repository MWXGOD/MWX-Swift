export OMP_NUM_THREADS=1
python scripts/debug_qwen2_audio_grpo_rollout.py \
  --model /root/autodl-tmp/model/Qwen2-Audio-7B \
  --adapters "/root/autodl-tmp/MWX-Swift-old-2/output/CoNLL04/Qwen2-Audio-7B/v1-20260428-180541/checkpoint-580" \
  --dataset /root/autodl-fs/data/SRTE_data/CoNLL04/train_grpo.jsonl \
  --limit 4 \
  --max_tokens 128 \
  --temperature 0.0 \
  --top_p 1.0