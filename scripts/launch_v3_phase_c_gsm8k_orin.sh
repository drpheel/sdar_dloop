#!/bin/bash
# GSM8K test[:200] for the phase C checkpoint on the Jetson Orin AGX.
# Same harness as step 1: greedy, 256 new tokens, threshold 0.85, exact layer math.
set -u
export HF_HOME=/mnt/nvme/sdar_dloop/hf_cache
export HF_HUB_ENABLE_HF_TRANSFER=0
export PYTHONPATH=/mnt/nvme/sdar_probe/src
export PYTHONUNBUFFERED=1

OUT=/mnt/nvme/sdar_probe/results/v3_phase_c_gsm8k_tau085.json
mkdir -p /mnt/nvme/sdar_probe/results
MODEL=/mnt/nvme/sdar_probe/checkpoints/phase_c/final

COMMON=(
  python3 -u -m sdar_dloop.eval
  --model-dir "$MODEL"
  --tokenizer-dir "$MODEL"
  --task gsm8k
  --max-samples 200
  --block-lengths 4 8 16 32
  --thresholds 0.85
  --max-new-tokens 256
  --decode-batch-size 64
  --strategy dloop_dynamic
  --output-json "$OUT"
  --resume
)

"${COMMON[@]}" --extra-loops 0
"${COMMON[@]}" --extra-loops 1
"${COMMON[@]}" --extra-loops 1 --adaptive-loop --adaptive-accept-rule overwrite
"${COMMON[@]}" --extra-loops 1 --adaptive-loop --adaptive-accept-rule monotone
echo ALL_DONE
