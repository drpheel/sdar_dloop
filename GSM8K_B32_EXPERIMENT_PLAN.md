# SDAR-1.7B-Chat-b32 + dLoop: GSM8K Experimentation Plan

**Goal:** Show that adding a tiny, loop-only recurrent latent refinement adapter (**`0.68%` trainable parameters**, `100%` of the pretrained backbone frozen bit-for-bit) to **`JetLM/SDAR-1.7B-Chat-b32`** and training it with on-policy GRPO improves full-test **GSM8K `avg@3`** over the exact stock `k=0` baseline under an identical, reproducible block-diffusion harness — while triggering extra depth **only** on uncertain denoising steps.

---

## 1. Locked Target Backbone & Provenance

Every training and evaluation run enforces `--expected-backbone-sha256 fac1a29ca61415d3dcd9675d` at startup and re-verifies before every checkpoint save (`src/sdar_dloop/modeling_sdar_dloop.py`).

| Field | Locked Value |
|---|---|
| HuggingFace model | `JetLM/SDAR-1.7B-Chat-b32` (snapshot `2c83c05d84be90a01c72443b2123ebf0376f6fd4`) |
| `backbone_probe64_sha256` | **`fac1a29ca61415d3dcd9675d`** |
| `backbone_sha256` (full-tensor) | **`5c0de8985f8251103586c1a1`** |
| Architecture partition | 28 layers (`0..27`): Prelude `0..13` · Shared Loop `14..19` (6 layers) · Coda `20..27` |
| Forward parity vs official `modeling_sdar.py` (`k=0`, `fp32`) | Raw: `max_abs_diff = 0.0`, `top1_agree = 1.0` · Optimized + `StaticBlockKVCache`: `max_abs_diff = 2.29e-5`, `top1_agree = 1.0` |
| Guarantee at `k=0` | `LoopLoRAAdapter` and `ParcaeInputFusion` never execute at `k=0` → **0.0% degradation on `k=0` by construction** |

---

## 2. Locked Evaluation Harness (`--official-sdar-harness`)

All numbers in the blog post come from this exact harness (`src/sdar_dloop/eval.py`):

- **Dataset:** Full `openai/gsm8k` (`main`, `test` split, **`1,319` problems**).
- **Prompt template:** `<|im_start|>user\n{question}\nPlease reason step by step, and put your final answer within \boxed{}.<|im_end|>\n<|im_start|>assistant\n` (matches `Gen-Verse/dLLM-RL/sample/sdar_sample.py`).
- **Decoding:** `block_length = 32`, `denoising_steps = 32`, `remasking_strategy = low_confidence_dynamic`, `confidence_threshold = 0.90`, `max_new_tokens = 2000`, `temperature = 1.0`, `top_p = 1.0`, `top_k = 0`, `seed = 42`, `dtype = bfloat16`, `decode_batch_size = 32`, `--optimize-inference`.
- **Grading:** Strict last-`\boxed{}` extraction (`strict_boxed = True`), exact numeric + `dLLM-RL` `is_equiv` + 2s-timeout SymPy check.
- **Primary headline metric:** **`avg@3`** (`avg_at_k_pct` = mean accuracy across all `3 × 1,319 = 3,957` samples, matching `Gen-Verse/dLLM-RL/reward/reward.py`).
- **Secondary metrics (reported separately, never mixed):** `any@3` (`pass_at_k_any_pct`), `mean_tokens`, `tpf_raw`, `tpf_adj` (loop-cost-adjusted TPF), `loop_trigger_rate_pct`, `mean_extra_loops_per_step`, `mean_latency_s`.

---

## 3. Verified `k=0` Baseline (Recorded)

**Artifact:** `results/b32_gsm8k/official_harness_stock_b32_k0_gsm8k_a100.json`  
**Hardware:** `1× NVIDIA A100-SXM4-80GB` (RunPod `fguc07iilhnehf`, `21 min` wall time).

| Metric | Stock `SDAR-1.7B-Chat-b32` (`k=0`) |
|---|---:|
| **`avg@3` (`avg_at_k_pct`)** *(headline)* | **`71.90%`** (`2,845 / 3,957`) |
| Per-draw accuracies (`draw 1 / 2 / 3`) | `71.27%` / `72.86%` / `71.57%` |
| **`any@3` (`pass_at_k_any_pct`)** | **`86.73%`** (`1,144 / 1,319`) |
| Missing `\boxed{}` rate | `2.43%` (`96 / 3,957`) |
| Accuracy given `\boxed{}` present | `73.69%` (`2,845 / 3,861`) |
| Mean tokens (`p50 / p75 / p90 / p95 / p99 / max`) | `247.82` (`224 / 287 / 359 / 404 / 597 / 2000`) |
| Fraction `> 512` tokens / `> 768` tokens | `1.44%` / `0.78%` |
| Mean denoising steps (`p50 / p90 / p95`) | `98.77` (`92 / 150 / 172`) |
| `tpf_raw` / `tpf_adj` | `2.509` / `2.509` |
| Throughput / mean latency | `807.9 tok/s` / `0.307 s/sample` |

### Baseline Headroom Diagnosis (Why Loop-Only GRPO Has Clear Room to Win)
Per-problem hit distribution across the `1,319` test questions:
- **`3/3` correct:** `713` (`54.06%`)
- **`2/3` correct:** `275` (`20.85%`)
- **`1/3` correct:** `156` (`11.83%`)
- **`0/3` correct:** `175` (`13.27%`)

Key takeaways directly from the data:
1. **Huge `avg@3 → any@3` gap (`+14.83%`):** **`431` problems (`32.68%`)** are mixed-outcome (`1/3` or `2/3`). The frozen backbone already has the reasoning capacity to reach `86.73%`, but noisy intermediate `B=32` block commitments knock single-draw accuracy down to `71.90%`. That mixed-outcome band is the exact regime where GRPO gets strong non-zero group advantages and adaptive test-time looping helps most.
2. **Short solutions (`p95 = 404` tokens, only `1.44% > 512`):** Training rollouts at `--max-new-tokens 512` preserve `98.56%` of complete trajectories with zero truncation bias while keeping GRPO fast (~`1–1.5 hrs` on 1× A100).
3. **Note on external `T⋆` Table 2 (`78.31%`):** We verified our forward pass matches official `modeling_sdar.py` to `0.0` in `fp32` (`top1_agree = 1.0`), our prompt matches `dLLM-RL/sample/sdar_sample.py`, and our `prompt // 32` block-causal prefill matches both `JetAstra/SDAR/generate.py` and `JetEngine`. The `T⋆` paper (`arXiv:2601.11214`) does not print its exact sampling hyperparameters (`generation_config.json` uses `temp=0.6, top_k=20, top_p=0.95` vs `sdar_eval.yaml`'s `temp=1.0, top_k=0, top_p=1.0`). In our blog post, we report our exact verified **`71.90%` `avg@3` (`86.73%` `any@3`)** baseline under our open-sourced harness and compare all loop checkpoints strictly apples-to-apples against it.

---

## 4. Crystallized Improvement Plan

### Architecture Under Test (`loop_only` — `0.68%` Trainable)
- **Frozen (`99.32%`):** All `JetLM/SDAR-1.7B-Chat-b32` weights (`embed_tokens`, layers `0..27`, `norm`, `lm_head`).
- **Trainable (`0.68%`, `~11.67M` params, `~23.4 MB` bf16 adapter):**
  1. `ParcaeInputFusion` (`a`, `b`, `B` initialized to exact contractive `0.5 * H + 0.5 * E`) before each extra loop pass `j = 1..k`.
  2. `LoopLoRAAdapter` (`rank = 32`, `alpha = 32.0`, zero-initialized `B` matrix) on `q/k/v/o` and `gate/up/down` inside layers `14..19`, active **only** when `use_loop_lora=True` (`j >= 1`).

### Phase 1 — Primary Run: On-Policy Loop-Only GRPO on GSM8K Train (`Run 1`)
Train directly from stock `JetLM/SDAR-1.7B-Chat-b32` (no intermediate SFT, zero backbone drift):

| Hyperparameter | Value | Rationale |
|---|---|---|
| `--model-dir` | `JetLM/SDAR-1.7B-Chat-b32` | Clean stock `b32` backbone |
| `--expected-backbone-sha256` | `fac1a29ca61415d3dcd9675d` | Hard-locked provenance + freeze check on every save |
| `--train-dataset` | `gsm8k` (`7,473` train problems) | Clean in-domain signal, 0 overlap with `1,319` test |
| `--block-length` | `32` | Matches target `b32` model & eval harness |
| `--strategy` | `low_confidence_dynamic` | Exact train/eval parity |
| `--confidence-threshold` | `0.90` | Exact train/eval parity (`tau = 0.90`) |
| `--extra-loops` | `2` (`adaptive<=2`, `monotone`) | Triggers loops only on uncertain blocks; protects pass-0 confident slots |
| `--max-new-tokens` | `512` | Covers `98.56%` of baseline GSM8K solutions without clipping |
| `--loop-lora-rank` / `--loop-lora-alpha` | `32` / `32.0` | `11.67M` trainable params (`0.68%`) |
| `--prompts-per-step` × `--group-size` | `16 × 8 = 128` rollouts/step | Low-variance group-normalized advantages |
| `--clip-eps` / `--clip-eps-high` | `0.20` / `0.28` | DAPO Clip-Higher: encourages rare positive-advantage trajectory fixes |
| `--kl-beta` | `0.04` | Exact zero-variance forward `KL(p_new || p_ref)` against frozen `k=0` logits |
| `--truncation-penalty` | `0.20` | Discourages rambling past 512 tokens |
| `--lr` / `--fusion-lr` | `5e-5` / `1.5e-4` | Master fp32 weights + bf16 AMP |
| `--steps` | `150` (~`2,400` prompts, `19,200` rollouts) | ~`1–1.5 hrs` on 1× A100-80GB (`~$2.50–$3.50`) |
| `--save-every` / `--eval-every` | `50` / `50` (`200`-problem GSM8K `avg@3` val) | Checkpoint selection + early collapse detection |

**Go/No-Go Checkpoints During Training (at steps 50, 100, 150):**
- Healthy signs: `val avg@3` climbing above `71.9%`, `KL` stable (`0.02–0.25`), `loop_trigger_rate` non-degenerate (not `0%` and not `100%`), `mean_tokens` staying near `220–300` (no length explosion).
- Stop/adjust triggers:
  - If `KL > 0.5` or `val avg@3` drops `> 2%` below baseline → lower `lr` (`2e-5`) or raise `kl_beta` (`0.08`).
  - If `val avg@3` gains `< +1.0%` because `monotone` is too conservative (refusing too many loop updates) → run **Phase 2 Ablation A (`--adaptive-accept-rule overwrite`)** or lower gate threshold (`--loop-gate-threshold 0.95` so looping fires on more borderline blocks).

### Phase 2 — Full `1,319 × 3` Official-Harness Evaluation & Blog-Post Ablation Table
Take the best validation checkpoint (e.g. `checkpoint-step-100` or `final`) and run full `1,319 × 3` GSM8K evaluation (`--official-sdar-harness`, `--expected-backbone-sha256 fac1a29ca61415d3dcd9675d`):

| Row | Setting | Purpose in Blog Post |
|---|---|---|
| **1 (Done)** | Stock `b32`, `k=0` (`71.90%` `avg@3`, `86.73%` `any@3`, `TPF = 2.509`) | Exact frozen baseline |
| **2** | Stock `b32` + untrained init, `adaptive<=2 (monotone)` | Proves gain comes from GRPO training, not extra compute alone |
| **3 (Main)** | GRPO `loop_only`, `adaptive<=2 (monotone, g=0.90)` | Headline method: accuracy + `tpf_adj` + `loop_trigger_rate` |
| **4 (Optional)** | GRPO `loop_only`, `adaptive<=2 (monotone, g=0.95)` or `overwrite` | Inference-time compute-vs-accuracy dial (no retraining needed!) |
| **5 (Optional)** | GRPO `loop_only`, `k=0` sanity check | Empirically confirms bit-for-bit identical `71.90%` (`backbone_sha256` unchanged) |

### Phase 3 — Targeted Follow-Up Only If Needed (Ordered by Expected Impact)
If **Run 1** beats `71.90%` by `< +2.0%` `avg@3`:
1. **Ablation 2A — `overwrite` accept rule during GRPO:** In `monotone`, a loop step can only overwrite a slot if `cand_max > pass0_max`; when pass 0 is confidently wrong (`p=0.88` on a wrong digit) and pass 1 shifts mass toward the right digit (`p=0.80`), `monotone` blocks the correction. Training with `--adaptive-accept-rule overwrite` (kept safe by exact `kl_beta=0.04` against `k=0`) removes that ceiling.
2. **Ablation 2B — Higher loop trigger coverage during training (`gate = 0.95` or `k=2` always-on on hard blocks):** Currently looping only triggers when `n_above_0.9 < 1`, so steps with 1 confident token and 31 uncertain tokens skip the loop. Raising the loop gate lets GRPO optimize more intermediate tokens per trajectory.
3. **Ablation 2C — Longer schedule (`250–300` steps) or `kl_beta = 0.02`:** Only if `val avg@3` is still climbing steeply at step 150 with low `KL`.

---

## 5. Success Criteria & Cost Guardrails

- **Clear blog-post win:** Full GSM8K (`1,319 × 3`) `avg@3 >= 75.0%` (`>= +3.1%` over `71.90%`, `> 5σ` above sampling noise) with `backbone_probe64_sha256 == fac1a29ca61415d3dcd9675d`, `loop_only` (`0.68%` trainable), and reasonable `tpf_adj` / trigger rate.
- **Stretch win:** `avg@3 >= 77.0%` (`+5%`+) and `any@3 >= 90%`.
- **Budget on `fguc07iilhnehf` (`1× A100-SXM4-80GB`, `$2.19/hr`):**
  - Run 1 GRPO (`150` steps): ~`1.2–1.5 hrs` (`~$3.00`)
  - Full `1,319 × 3` evals (2–3 rows): ~`1.0 hr` (`~$2.20`)
  - Total planned spend for Phase 1 + Phase 2: **`~$5–$6`**.
- **Cleanup rule:** Download all result JSONs, `grpo_log.json`, and the final 23.4 MB loop adapter locally, verify files on local disk, then stop/terminate `fguc07iilhnehf` immediately.

---

## 6. Exact Launch Commands (RunPod `fguc07iilhnehf`)

### Run 1 — Loop-Only GRPO on GSM8K Train (`/workspace/run_b32_gsm8k_grpo_run1.sh`)
```bash
PYTHONPATH=/workspace/sdar_dloop/src HF_HOME=/workspace/hf_cache HF_HUB_ENABLE_HF_TRANSFER=0 PYTHONUNBUFFERED=1 \
python3 -u -m sdar_dloop.grpo \
  --model-dir JetLM/SDAR-1.7B-Chat-b32 \
  --expected-backbone-sha256 fac1a29ca61415d3dcd9675d \
  --output-dir /workspace/checkpoints/grpo_b32_gsm8k_run1 \
  --train-dataset gsm8k \
  --eval-tasks gsm8k \
  --block-length 32 \
  --strategy low_confidence_dynamic \
  --confidence-threshold 0.90 \
  --extra-loops 2 \
  --adaptive-accept-rule monotone \
  --max-new-tokens 512 \
  --loop-lora-rank 32 \
  --loop-lora-alpha 32.0 \
  --steps 150 \
  --prompts-per-step 16 \
  --group-size 8 \
  --decode-batch-size 64 \
  --clip-eps 0.20 \
  --clip-eps-high 0.28 \
  --kl-beta 0.04 \
  --truncation-penalty 0.20 \
  --lr 5e-5 \
  --fusion-lr 1.5e-4 \
  --save-every 50 \
  --eval-every 50 \
  --eval-samples 200 \
  --seed 42
```

### Phase 2 — Full `1,319 × 3` Official-Harness Evaluation
```bash
PYTHONPATH=/workspace/sdar_dloop/src HF_HOME=/workspace/hf_cache HF_HUB_ENABLE_HF_TRANSFER=0 PYTHONUNBUFFERED=1 \
python3 -u -m sdar_dloop.eval \
  --model-dir /workspace/checkpoints/grpo_b32_gsm8k_run1/final \
  --expected-backbone-sha256 fac1a29ca61415d3dcd9675d \
  --task gsm8k \
  --official-sdar-harness \
  --extra-loops 2 \
  --adaptive-loop \
  --adaptive-accept-rule monotone \
  --decode-batch-size 32 \
  --optimize-inference \
  --seed 42 \
  --dtype bfloat16 \
  --output-json /workspace/results/official_harness_grpo_b32_gsm8k_run1_final_a100.json
```

