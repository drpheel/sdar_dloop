#!/usr/bin/env bash
# Official-harness GSM8K ablations on Parcae-SDAR step 50.
# ROLE=random  : compute-matched random extra-pass start, p=0.4622
# ROLE=always  : extra pass on every denoising step, k=2, trigger off
# ROLE=both    : random, then always, on one GPU so latency stays comparable
set -euo pipefail

export PYTHONPATH="${PYTHONPATH:-/workspace/sdar_dloop/src}"
export HF_HOME="${HF_HOME:-/workspace/hf_cache}"
export HF_HUB_ENABLE_HF_TRANSFER=0
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

ROLE="${ROLE:-both}"
MODEL_DIR="${MODEL_DIR:-ameyades/parcae-sdar-b32-gsm8k-step50}"
RES="${RES:-/workspace/results}"
TRIGGER_PROB="${TRIGGER_PROB:-0.4622}"
SEED="${SEED:-42}"
RESUME="${RESUME:-0}"
mkdir -p "${RES}" "${HF_HOME}"

already_valid() {
  local path="$1"
  local kind="$2"
  [[ -f "${path}" ]] || return 1
  python3 - "${path}" "${kind}" "${TRIGGER_PROB}" << 'PY'
import json, sys
path, kind, prob = sys.argv[1], sys.argv[2], float(sys.argv[3])
payload = json.loads(open(path).read())
s = payload["summaries"][0]
prov = payload["backbone_provenance"]
ok = (
    payload.get("num_examples") == 1319
    and s.get("num_samples") == 3
    and s.get("confidence_threshold") == 0.9
    and s.get("remasking_strategy") == "low_confidence_dynamic"
    and s.get("block_length") == 32
    and prov.get("backbone_probe64_sha256") == "fac1a29ca61415d3dcd9675d"
    and prov.get("backbone_sha256") == "5c0de8985f8251103586c1a1"
)
if kind == "random":
    ok = ok and s.get("adaptive_loop") is True and s.get("loop_trigger") == "random"
    ok = ok and abs(float(s.get("loop_trigger_prob")) - prob) < 1e-9
elif kind == "always":
    ok = ok and s.get("adaptive_loop") is False and s.get("num_extra_loops") == 2
    ok = ok and abs(float(s.get("mean_extra_loops_per_step")) - 2.0) < 1e-6
    ok = ok and abs(float(s.get("loop_trigger_rate_pct")) - 100.0) < 1e-6
print("valid" if ok else "invalid")
raise SystemExit(0 if ok else 1)
PY
}

PIP_CACHE_DIR="${PIP_CACHE_DIR:-/workspace/.cache/pip}" pip install -q --upgrade-strategy only-if-needed \
  "transformers==4.57.6" datasets accelerate safetensors tqdm sympy "antlr4-python3-runtime==4.11"

run_smoke_random() {
  echo "=== Smoke: random trigger ==="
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
s = json.loads(Path("${RES}/smoke_random_loop_gsm8k_step50.json").read_text())["summaries"][0]
assert s["num_examples"] == 4, s
assert s["adaptive_loop"] is True, s
assert s["loop_trigger"] == "random", s
assert s["confidence_threshold"] == 0.9, s
assert s["num_extra_loops"] == 2, s
rate = float(s["loop_trigger_rate_pct"])
assert 0.0 < rate < 100.0, s
print(f"[smoke random] trigger={rate}% extra/step={s['mean_extra_loops_per_step']}")
PY
}

run_smoke_always() {
  echo "=== Smoke: always loop k=2 ==="
  python3 -u -m sdar_dloop.eval \
    --model-dir "${MODEL_DIR}" \
    --task gsm8k \
    --max-samples 4 \
    --block-length 32 \
    --denoising-steps 32 \
    --extra-loops 2 \
    --thresholds 0.9 \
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
    --output-json "${RES}/smoke_always_loop_gsm8k_step50.json"

  python3 - << PY
import json
from pathlib import Path
s = json.loads(Path("${RES}/smoke_always_loop_gsm8k_step50.json").read_text())["summaries"][0]
assert s["num_examples"] == 4, s
assert s["adaptive_loop"] is False, s
assert s["num_extra_loops"] == 2, s
assert s["confidence_threshold"] == 0.9, s
assert abs(float(s["mean_extra_loops_per_step"]) - 2.0) < 1e-6, s
assert abs(float(s["loop_trigger_rate_pct"]) - 100.0) < 1e-6, s
assert abs(float(s["loop_cost_ratio"]) - 2.0) < 1e-3, s
print(f"[smoke always] trigger={s['loop_trigger_rate_pct']}% extra/step={s['mean_extra_loops_per_step']} cost={s['loop_cost_ratio']}")
PY
}

run_full_random() {
  if [[ "${RESUME}" == "1" ]] && already_valid "${RES}/official_harness_grpo_b32_gsm8k_step50_random_loop_a100.json" random; then
    echo "=== Skip random loop: valid JSON already present ==="
    return 0
  fi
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
    --resume \
    --output-json "${RES}/official_harness_grpo_b32_gsm8k_step50_random_loop_a100.json"

  python3 - << PY
import json
from pathlib import Path
payload = json.loads(Path("${RES}/official_harness_grpo_b32_gsm8k_step50_random_loop_a100.json").read_text())
s = payload["summaries"][0]
prov = payload["backbone_provenance"]
assert payload["num_examples"] == 1319, payload["num_examples"]
assert s["num_samples"] == 3, s
assert s["adaptive_loop"] is True, s
assert s["loop_trigger"] == "random", s
assert abs(float(s["loop_trigger_prob"]) - float("${TRIGGER_PROB}")) < 1e-9, s
assert s["confidence_threshold"] == 0.9, s
assert s["loop_gate_threshold"] == 0.9, s
assert s["num_extra_loops"] == 2, s
assert s["remasking_strategy"] == "low_confidence_dynamic", s
assert s["block_length"] == 32, s
assert prov["backbone_probe64_sha256"] == "fac1a29ca61415d3dcd9675d", prov
assert prov["backbone_sha256"] == "5c0de8985f8251103586c1a1", prov
print("[random] avg@3={avg} any@3={any_} trigger={trig}% extra/step={extra} latency={lat}s tokens={tok}".format(
    avg=s["avg_at_k_pct"], any_=s["pass_at_k_any_pct"], trig=s["loop_trigger_rate_pct"],
    extra=s["mean_extra_loops_per_step"], lat=s["mean_latency_s"], tok=s["mean_tokens"]))
print("[random] reported 0.90-trigger budget: trigger=46.22% extra/step=0.8749 latency=0.537s")
PY
}

run_full_always() {
  if [[ "${RESUME}" == "1" ]] && already_valid "${RES}/official_harness_grpo_b32_gsm8k_step50_always_loop_k2_a100.json" always; then
    echo "=== Skip always loop: valid JSON already present ==="
    return 0
  fi
  echo "=== Full GSM8K 1319 x 3: always loop, k=2 ==="
  python3 -u -m sdar_dloop.eval \
    --model-dir "${MODEL_DIR}" \
    --task gsm8k \
    --official-sdar-harness \
    --block-length 32 \
    --denoising-steps 32 \
    --extra-loops 2 \
    --strategy low_confidence_dynamic \
    --decode-batch-size 32 \
    --seed "${SEED}" \
    --dtype bfloat16 \
    --expected-backbone-sha256 fac1a29ca61415d3dcd9675d \
    --resume \
    --output-json "${RES}/official_harness_grpo_b32_gsm8k_step50_always_loop_k2_a100.json"

  python3 - << PY
import json
from pathlib import Path
payload = json.loads(Path("${RES}/official_harness_grpo_b32_gsm8k_step50_always_loop_k2_a100.json").read_text())
s = payload["summaries"][0]
prov = payload["backbone_provenance"]
assert payload["num_examples"] == 1319, payload["num_examples"]
assert s["num_samples"] == 3, s
assert s["adaptive_loop"] is False, s
assert s["num_extra_loops"] == 2, s
assert s["confidence_threshold"] == 0.9, s
assert s["remasking_strategy"] == "low_confidence_dynamic", s
assert s["block_length"] == 32, s
assert abs(float(s["mean_extra_loops_per_step"]) - 2.0) < 1e-6, s
assert abs(float(s["loop_trigger_rate_pct"]) - 100.0) < 1e-6, s
assert abs(float(s["loop_cost_ratio"]) - 2.0) < 1e-3, s
assert prov["backbone_probe64_sha256"] == "fac1a29ca61415d3dcd9675d", prov
assert prov["backbone_sha256"] == "5c0de8985f8251103586c1a1", prov
print("[always] avg@3={avg} any@3={any_} trigger={trig}% extra/step={extra} latency={lat}s tokens={tok}".format(
    avg=s["avg_at_k_pct"], any_=s["pass_at_k_any_pct"], trig=s["loop_trigger_rate_pct"],
    extra=s["mean_extra_loops_per_step"], lat=s["mean_latency_s"], tok=s["mean_tokens"]))
PY
}

case "${ROLE}" in
  random)
    run_smoke_random
    run_full_random
    ;;
  always)
    run_smoke_always
    run_full_always
    ;;
  both)
    run_smoke_random
    run_smoke_always
    run_full_random
    run_full_always
    ;;
  *)
    echo "ROLE must be random, always, or both; got ${ROLE}" >&2
    exit 1
    ;;
esac

echo "=== LOOP_ABLATIONS_GSM8K_DONE role=${ROLE} ==="
