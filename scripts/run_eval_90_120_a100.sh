#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=/workspace/sdar_dloop/src
export HF_HOME=/workspace/hf_cache
export HF_HUB_ENABLE_HF_TRANSFER=0
export PYTHONUNBUFFERED=1

PIP_CACHE_DIR=/workspace/.cache/pip pip install -q --upgrade-strategy only-if-needed "transformers>=4.45,<5" datasets safetensors accelerate tqdm

CKPT90=/workspace/checkpoints/morning_grpo_math_l123_r32/checkpoint-step-90
CKPT120=/workspace/checkpoints/morning_grpo_math_l123_r32/final
RES=/workspace/results

echo "=== [1/4] Step 90: Full GSM8K (1319) Pass@3 (adaptive<=2 monotone) ==="
python3 -u -m sdar_dloop.eval \
  --model-dir "${CKPT90}" --task gsm8k --max-samples 1319 \
  --block-length 32 --extra-loops 2 --thresholds 0.85 \
  --adaptive-loop --adaptive-accept-rule monotone \
  --max-new-tokens 256 --strategy dloop_dynamic --decode-batch-size 64 \
  --num-samples 3 --temperature 1.0 --seed 42 --dtype bfloat16 \
  --output-json "${RES}/morning_grpo_step90_gsm8k_full_b32_pass3_adaptive_k2_monotone_tau085.json"

echo "=== [2/4] Step 90: Full MATH-500 (500) Pass@3 (adaptive<=2 monotone) ==="
python3 -u -m sdar_dloop.eval \
  --model-dir "${CKPT90}" --task math500 --max-samples 500 \
  --block-length 32 --extra-loops 2 --thresholds 0.85 \
  --adaptive-loop --adaptive-accept-rule monotone \
  --max-new-tokens 256 --strategy dloop_dynamic --decode-batch-size 64 \
  --num-samples 3 --temperature 1.0 --seed 42 --dtype bfloat16 \
  --output-json "${RES}/morning_grpo_step90_math500_full_b32_pass3_adaptive_k2_monotone_tau085.json"

echo "=== [3/4] Step 90: Full GSM8K (1319) Greedy (adaptive<=2 monotone) ==="
python3 -u -m sdar_dloop.eval \
  --model-dir "${CKPT90}" --task gsm8k --max-samples 1319 \
  --block-length 32 --extra-loops 2 --thresholds 0.85 \
  --adaptive-loop --adaptive-accept-rule monotone \
  --max-new-tokens 256 --strategy dloop_dynamic --decode-batch-size 64 \
  --num-samples 1 --temperature 0.0 --seed 42 --dtype bfloat16 \
  --output-json "${RES}/morning_grpo_step90_gsm8k_full_b32_greedy_adaptive_k2_monotone_tau085.json"

echo "=== [4/4] Step 120: Full GSM8K (1319) Greedy (adaptive<=2 monotone) ==="
python3 -u -m sdar_dloop.eval \
  --model-dir "${CKPT120}" --task gsm8k --max-samples 1319 \
  --block-length 32 --extra-loops 2 --thresholds 0.85 \
  --adaptive-loop --adaptive-accept-rule monotone \
  --max-new-tokens 256 --strategy dloop_dynamic --decode-batch-size 64 \
  --num-samples 1 --temperature 0.0 --seed 42 --dtype bfloat16 \
  --output-json "${RES}/morning_grpo_step120_gsm8k_full_b32_greedy_adaptive_k2_monotone_tau085.json"

echo "=== Extract 23 MB loop-only adapter deltas for local/Orin ==="
python3 - << 'PYEOF'
from safetensors.torch import load_file, save_file
for tag, p in [
    ("step90", "/workspace/checkpoints/morning_grpo_math_l123_r32/checkpoint-step-90/model.safetensors"),
    ("step120", "/workspace/checkpoints/morning_grpo_math_l123_r32/final/model.safetensors"),
]:
    sd = load_file(p)
    delta = {k: v for k, v in sd.items() if ("input_fusion" in k or ".loop_lora_" in k)}
    out = f"/workspace/results/morning_grpo_math_l123_r32_{tag}_loop_adapter.safetensors"
    save_file(delta, out)
    print(f"Saved {tag}: {len(delta)} tensors -> {out}")
PYEOF

echo "=== EVAL_90_120_DONE ==="
