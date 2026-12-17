#!/bin/bash
# 50-step repair so Phase C writes the end token again.
# Starts from the Phase C final weights. Does not start by itself.
set -u
export HF_HOME=/mnt/nvme/sdar_dloop/hf_cache
export HF_HUB_ENABLE_HF_TRANSFER=0
export PYTHONPATH=/mnt/nvme/sdar_probe/src
export PYTHONUNBUFFERED=1
export DLOOP_OPTIMIZER_STAGING=dest
export TOKENIZERS_PARALLELISM=false

MODEL=/mnt/nvme/sdar_probe/checkpoints/phase_c/final
OUT=/mnt/nvme/sdar_probe/checkpoints/stop
mkdir -p "$OUT"
exec python3 -u -m sdar_dloop.train \
  --schedule v3_stop \
  --model-name-or-path "$MODEL" \
  --dataset-name /mnt/nvme/sdar_dloop/results/finetune_train_inputs_v2.jsonl \
  --block-lengths 4 8 16 32 \
  --max-seq-len 512 \
  --effective-batch-size 64 \
  --micro-batch-size 8 \
  --stop-steps 50 \
  --phase-c-lr 1e-5 \
  --phase-c-fusion-lr 1e-4 \
  --warmup-ratio 0.05 \
  --save-every 25 \
  --log-every 10 \
  --output-dir "$OUT" \
  --seed 42
