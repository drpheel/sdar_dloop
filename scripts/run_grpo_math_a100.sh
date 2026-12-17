#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH=/workspace/sdar_dloop/src
export HF_HOME=/workspace/hf_cache
export HF_HUB_ENABLE_HF_TRANSFER=0
export PYTHONUNBUFFERED=1

BASE_CKPT=/workspace/checkpoints/sdar_1.7b_dloop_v2/checkpoint-phase-b
OUT_DIR=/workspace/checkpoints/morning_grpo_math_l123_r32
RES_DIR=/workspace/results
mkdir -p "${OUT_DIR}" "${RES_DIR}"

if [ ! -f "${RES_DIR}/morning_math500_full_b32_pass3_k0_tau085.json" ]; then
echo "=== [1/4] Baseline MATH-500 Pass@3 (k=0) on morning Phase B ==="
python3 -u -m sdar_dloop.eval \
  --model-dir "${BASE_CKPT}" \
  --task math500 \
  --max-samples 500 \
  --block-length 32 \
  --extra-loops 0 \
  --thresholds 0.85 \
  --max-new-tokens 256 \
  --strategy dloop_dynamic \
  --decode-batch-size 64 \
  --num-samples 3 \
  --temperature 1.0 \
  --seed 42 \
  --dtype bfloat16 \
  --output-json "${RES_DIR}/morning_math500_full_b32_pass3_k0_tau085.json"
fi

if [ ! -f "${RES_DIR}/morning_math500_full_b32_pass3_adaptive_k2_monotone_tau085.json" ]; then
echo "=== [2/4] Baseline MATH-500 Pass@3 (adaptive<=2 monotone) on morning Phase B ==="
python3 -u -m sdar_dloop.eval \
  --model-dir "${BASE_CKPT}" \
  --task math500 \
  --max-samples 500 \
  --block-length 32 \
  --extra-loops 2 \
  --thresholds 0.85 \
  --adaptive-loop \
  --adaptive-accept-rule monotone \
  --max-new-tokens 256 \
  --strategy dloop_dynamic \
  --decode-batch-size 64 \
  --num-samples 3 \
  --temperature 1.0 \
  --seed 42 \
  --dtype bfloat16 \
  --output-json "${RES_DIR}/morning_math500_full_b32_pass3_adaptive_k2_monotone_tau085.json"
fi

echo "=== [3/4] Loop-only GRPO on MATH train Levels 1-3 (zero GSM8K, 0 overlap with MATH-500) ==="
python3 -u -m sdar_dloop.grpo \
  --model-dir "${BASE_CKPT}" \
  --output-dir "${OUT_DIR}" \
  --train-dataset math \
  --math-levels 1,2,3 \
  --eval-tasks gsm8k,math500 \
  --block-length 32 \
  --max-new-tokens 256 \
  --extra-loops 2 \
  --confidence-threshold 0.85 \
  --adaptive-accept-rule monotone \
  --loop-lora-rank 32 \
  --loop-lora-alpha 32.0 \
  --steps 120 \
  --prompts-per-step 16 \
  --group-size 8 \
  --decode-batch-size 64 \
  --grpo-epochs 1 \
  --clip-eps 0.2 \
  --kl-beta 0.04 \
  --truncation-penalty 0.2 \
  --lr 5e-5 \
  --fusion-lr 1.5e-4 \
  --warmup-ratio 0.05 \
  --save-every 30 \
  --eval-every 30 \
  --eval-samples 200 \
  --seed 42

echo "=== [4/4] Final full-set Pass@3 evals (zero-shot OOD GSM8K 1319 + held-out MATH-500 500) ==="
python3 -u -m sdar_dloop.eval \
  --model-dir "${OUT_DIR}/final" \
  --task gsm8k \
  --max-samples 1319 \
  --block-length 32 \
  --extra-loops 2 \
  --thresholds 0.85 \
  --adaptive-loop \
  --adaptive-accept-rule monotone \
  --max-new-tokens 256 \
  --strategy dloop_dynamic \
  --decode-batch-size 64 \
  --num-samples 3 \
  --temperature 1.0 \
  --seed 42 \
  --dtype bfloat16 \
  --output-json "${RES_DIR}/morning_grpo_math_l123_r32_gsm8k_full_b32_pass3_adaptive_k2_monotone_tau085.json"

python3 -u -m sdar_dloop.eval \
  --model-dir "${OUT_DIR}/final" \
  --task math500 \
  --max-samples 500 \
  --block-length 32 \
  --extra-loops 2 \
  --thresholds 0.85 \
  --adaptive-loop \
  --adaptive-accept-rule monotone \
  --max-new-tokens 256 \
  --strategy dloop_dynamic \
  --decode-batch-size 64 \
  --num-samples 3 \
  --temperature 1.0 \
  --seed 42 \
  --dtype bfloat16 \
  --output-json "${RES_DIR}/morning_grpo_math_l123_r32_math500_full_b32_pass3_adaptive_k2_monotone_tau085.json"

echo "=== ALL DONE ==="
