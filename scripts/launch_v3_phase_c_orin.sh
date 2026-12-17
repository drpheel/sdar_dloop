#!/bin/bash
# Phase C on the Jetson Orin AGX. Paired k=0/k=1, decode-time mask, do-no-harm hinge.
set -u
export HF_HOME=/mnt/nvme/sdar_dloop/hf_cache
export HF_HUB_ENABLE_HF_TRANSFER=0
export PYTHONPATH=/mnt/nvme/sdar_probe/src
export PYTHONUNBUFFERED=1
export DLOOP_OPTIMIZER_STAGING=dest
export TOKENIZERS_PARALLELISM=false

CKPT=/mnt/nvme/sdar_probe/ckpt
TOK=/mnt/nvme/sdar_probe/tokenizer
for name in added_tokens.json chat_template.jinja merges.txt special_tokens_map.json \
    tokenization_qwen2.py tokenizer_config.json vocab.json; do
  ln -sfn "$TOK/$name" "$CKPT/$name"
done

OUT=/mnt/nvme/sdar_probe/checkpoints/phase_c
mkdir -p "$OUT"
exec python3 -u -m sdar_dloop.train \
  --schedule v3 \
  --model-name-or-path "$CKPT" \
  --dataset-name /mnt/nvme/sdar_dloop/results/finetune_train_inputs_v2.jsonl \
  --block-lengths 4 8 16 32 \
  --max-seq-len 512 \
  --effective-batch-size 64 \
  --micro-batch-size 8 \
  --phase-c-steps 400 \
  --phase-c-lr 1e-5 \
  --phase-c-fusion-lr 1e-4 \
  --warmup-ratio 0.05 \
  --save-every 100 \
  --log-every 10 \
  --output-dir "$OUT" \
  --seed 42
