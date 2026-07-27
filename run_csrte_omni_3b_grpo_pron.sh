#!/usr/bin/env bash
export OMP_NUM_THREADS=1

set -e

LOG_DIR="./output/logs"
BASE_NAME="csrte-omni-pron-grpo"
TRAIN_SCRIPT="CSRTE-omni-pron-grpo.sh"

mkdir -p "$LOG_DIR"

# 只统计 ./output/logs/ 下以 csrte-omni-pron-grpo 开头、以 .log 结尾的文件数量
count=$(find "$LOG_DIR" -maxdepth 1 -type f -name "${BASE_NAME}*.log" | wc -l)

if [ "$count" -eq 0 ]; then
    LOG_FILE="${LOG_DIR}/${BASE_NAME}.log"
else
    LOG_FILE="${LOG_DIR}/${BASE_NAME}-${count}.log"
fi

echo "Log file: $LOG_FILE"

nohup bash "$TRAIN_SCRIPT" > "$LOG_FILE" 2>&1 &

echo "Started training."
echo "PID: $!"
echo "Log: $LOG_FILE"
