#!/bin/bash
# Loop-only training on stock SDAR-1.7B-Chat-b32.
# Trains only input_fusion + k>=1-only LoRA (rank 32) on depths k=1,2 at block length 32.
# k=0 stays 100% frozen bit-for-bit identical to stock SDAR-1.7B-Chat-b32.
# Does not start by itself.
set -u
export HF_HOME=/mnt/nvme/sdar_dloop/hf_cache
export HF_HUB_ENABLE_HF_TRANSFER=0
export PYTHONPATH=/mnt/nvme/sdar_probe/src
export PYTHONUNBUFFERED=1
export DLOOP_OPTIMIZER_STAGING=dest
export TOKENIZERS_PARALLELISM=false

MODEL=/mnt/nvme/from_cloud/JetLM__SDAR-1.7B-Chat-b32
OUT=/mnt/nvme/sdar_probe/checkpoints/b32_loop_only
mkdir -p "$OUT"
exec python3 -u -m sdar_dloop.train \
  --schedule loop_only \
  --model-name-or-path "$MODEL" \
  --dataset-name /mnt/nvme/sdar_dloop/results/finetune_train_inputs_v2.jsonl \
  --block-lengths 32 \
  --block-length 32 \
  --max-seq-len 512 \
  --max-extra-loops 2 \
  --default-extra-loops 1 \
  --loop-lora-rank 32 \
  --loop-lora-alpha 32.0 \
  --effective-batch-size 64 \
  --micro-batch-size 8 \
  --loop-only-steps 400 \
  --loop-only-lr 1e-4 \
  --loop-only-fusion-lr 3e-4 \
  --warmup-ratio 0.05 \
  --save-every 200 \
  --log-every 10 \
  --output-dir "$OUT" \
  --seed 42
