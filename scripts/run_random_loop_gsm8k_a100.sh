#!/usr/bin/env bash
# Compute-matched random-loop ablation on the Parcae-SDAR step-50 checkpoint.
# Same official GSM8K harness as the reported 76.12% run. Only the extra-pass
# start rule changes: Bernoulli(p) instead of the 0.90 confidence gate.
set -euo pipefail

export PYTHONPATH="${PYTHONPATH:-/workspace/sdar_dloop/src}"
export HF_HOME="${HF_HOME:-/workspace/hf_cache}"
export HF_HUB_ENABLE_HF_TRANSFER=0
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

MODEL_DIR="${MODEL_DIR:-ameyades/parcae-sdar-b32-gsm8k-step50}"
RES="${RES:-/workspace/results}"
TRIGGER_PROB="${TRIGGER_PROB:-0.4622}"
SEED="${SEED:-42}"
mkdir -p "${RES}" "${HF_HOME}"

PIP_CACHE_DIR="${PIP_CACHE_DIR:-/workspace/.cache/pip}" pip install -q --upgrade-strategy only-if-needed \
  "transformers==4.57.6" datasets accelerate safetensors tqdm sympy "antlr4-python3-runtime==4.11"

echo "=== Smoke: 4 GSM8K problems, random trigger ==="
# Do not pass --official-sdar-harness here: that flag forces all 1,319 problems.
python3 -u -m sdar_dloop.eval \
  --model-dir "${MODEL_DIR}" \
  --task gsm8k \
  --max-samples 4 \
  --block-length 32 \
  --denoising-steps 32 \
  --extra-loops 2 \
  --thresholds 0.9 \
  --adaptive-loop \
  --adaptive-accept-rule overwrite \
  --loop-trigger random \
  --loop-trigger-prob "${TRIGGER_PROB}" \
  --loop-trigger-seed "${SEED}" \
  --strategy low_confidence_dynamic \
  --max-new-tokens 256 \
  --num-samples 1 \
  --temperature 1.0 \
  --top-p 1.0 \
  --top-k 0 \
  --strict-boxed \
  --decode-batch-size 4 \
  --seed "${SEED}" \
  --dtype bfloat16 \
  --expected-backbone-sha256 fac1a29ca61415d3dcd9675d \
  --output-json "${RES}/smoke_random_loop_gsm8k_step50.json"

python3 - << PY
import json
from pathlib import Path
p = Path("${RES}/smoke_random_loop_gsm8k_step50.json")
s = json.loads(p.read_text())["summaries"][0]
assert s["num_examples"] == 4, s
assert s["loop_trigger"] == "random", s
assert s["confidence_threshold"] == 0.9, s
assert s["adaptive_loop"] is True, s
rate = float(s["loop_trigger_rate_pct"])
assert 0.0 < rate < 100.0, s
print(
    f"[smoke] trigger_rate={rate}% extra_loops/step={s['mean_extra_loops_per_step']} "
    f"backbone={s['backbone_probe64_sha256']}"
)
PY

echo "=== Full GSM8K 1319 x 3: random loop, p=${TRIGGER_PROB} ==="
python3 -u -m sdar_dloop.eval \
  --model-dir "${MODEL_DIR}" \
  --task gsm8k \
  --official-sdar-harness \
  --block-length 32 \
  --denoising-steps 32 \
  --extra-loops 2 \
  --adaptive-loop \
  --adaptive-accept-rule overwrite \
  --loop-trigger random \
  --loop-trigger-prob "${TRIGGER_PROB}" \
  --loop-trigger-seed "${SEED}" \
  --strategy low_confidence_dynamic \
  --decode-batch-size 32 \
  --seed "${SEED}" \
  --dtype bfloat16 \
  --expected-backbone-sha256 fac1a29ca61415d3dcd9675d \
  --output-json "${RES}/official_harness_grpo_b32_gsm8k_step50_random_loop_a100.json"

python3 - << PY
import json
from pathlib import Path
p = Path("${RES}/official_harness_grpo_b32_gsm8k_step50_random_loop_a100.json")
payload = json.loads(p.read_text())
s = payload["summaries"][0]
prov = payload["backbone_provenance"]
assert payload["num_examples"] == 1319, payload["num_examples"]
assert s["num_samples"] == 3, s
assert s["confidence_threshold"] == 0.9, s
assert s["loop_gate_threshold"] == 0.9, s
assert s["loop_trigger"] == "random", s
assert abs(float(s["loop_trigger_prob"]) - float("${TRIGGER_PROB}")) < 1e-9, s
assert s["remasking_strategy"] == "low_confidence_dynamic", s
assert s["block_length"] == 32, s
assert prov["backbone_probe64_sha256"] == "fac1a29ca61415d3dcd9675d", prov
assert prov["backbone_sha256"] == "5c0de8985f8251103586c1a1", prov
print(
    "[full] avg@3={avg} any@3={any_} trigger={trig}% extra/step={extra} "
    "latency={lat}s tokens={tok}".format(
        avg=s["avg_at_k_pct"],
        any_=s["pass_at_k_any_pct"],
        trig=s["loop_trigger_rate_pct"],
        extra=s["mean_extra_loops_per_step"],
        lat=s["mean_latency_s"],
        tok=s["mean_tokens"],
    )
)
print("[budget] reported confidence-trigger run: trigger=46.22% extra/step=0.8749 latency=0.537s")
print("[budget] judge this random run on extra loops and latency, not trigger rate alone")
PY

echo "=== RANDOM_LOOP_GSM8K_DONE ==="
