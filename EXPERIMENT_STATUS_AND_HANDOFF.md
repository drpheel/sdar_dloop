# SDAR-1.7B-Chat-b32 + dLoop: Full Technical Background, Experiment Log & Session Handoff

**Last updated:** Monday Dec 14, 2026, ~10:56 PM PT  
**Workspace:** `/Users/adeshpande/Desktop/sdar_dloop` (local venv `.venv/bin/python`; system `python3` has `matplotlib`)  
**Goal:** Produce a rigorous, reproducible, statistically airtight technical blog post investigating whether **loop-only recurrent latent refinement (`0.68%` trainable params, 100% frozen `k=0` backbone)** trained via on-policy GRPO can recover large-block (`B=32`) reasoning accuracy in masked block-diffusion LMs — and honestly testing whether **looping itself** beats a parameter-matched **unlooped `k=0` LoRA** and transfers **out-of-distribution (OOD)** beyond GSM8K.

---

## 0. Deep Research Background & Why We Are Doing This

### 0.1 The Block-Diffusion Speed-vs-Reasoning Bottleneck (`SDAR`)
Autoregressive (AR) transformers emit 1 token per forward pass (`TPF = 1`). Masked block-diffusion LMs like **`JetLM/SDAR`** (*Synergy of Diffusion and AutoRegression*, `arXiv:2510.06303`, derived from Qwen3-1.7B) partition generation into blocks of size `B ∈ {4, 8, 16, 32, 64}`:
- Previously finished blocks use standard block-causal KV caching.
- Inside the active block of `B` tokens (initialized to `[MASK]`, token ID `151669`), every position attends bidirectionally to the block + causally to all previous blocks.
- Under `low_confidence_dynamic` decoding (`tau = 0.90`), any masked slot whose sampled token confidence reaches `>= 0.90` is committed immediately in parallel; if none reach `0.90`, the single highest-confidence slot is committed.

**The core problem:** Scaling `B` from `4 → 32` enables much higher within-block parallelism, **but reasoning accuracy drops sharply on smaller models (`1.7B`)** because the model must simultaneously resolve up to 32 interdependent masked tokens with weaker local conditioning.

### 0.2 Prior Literature & Published Baselines (`T⋆`, ACL 2026 `arXiv:2601.11214`)
Prior RL papers (`Gen-Verse/dLLM-RL` / **TraceRL** and **T⋆**, ACL 2026) recover `B=32` math accuracy using **full-parameter RL** (updating 100% of model weights on 8×H200 clusters with OpenR1-Math L3–5). Their published `SDAR-1.7B-Chat-b32` Table 2 numbers (`avg@3` over `3 × N` samples):

| Published `T⋆` Table 2 (`SDAR-1.7B-Chat-b32`, ACL 2026) | MATH-500 `avg@3` | GSM8K `avg@3` | AIME24 `avg@3` |
|---|---:|---:|---:|
| Base `SDAR-1.7B-Chat-b32` (`–`) | `54.20%` | `78.31%` | `2.22%` |
| `+ TraceRL` (full-model RL directly at `B=32`) | `54.10%` | `79.80%` | `3.33%` |
| `+ T⋆` (progressive `B=4→8→16→32` full-model RL, 8×H200) | `59.00%` | `82.00%` | `4.44%` |

*(Important harness transparency note — see Section 2.2: under our exact HuggingFace `JetAstra/SDAR` + `dLLM-RL/configs/sdar_eval.yaml` harness at `temp=1.0, top_p=1.0, top_k=0`, stock `SDAR-1.7B-Chat-b32` scores **`71.90%` `avg@3` (`86.73%` `any@3`, `TPF=2.509`)** on GSM8K despite `0.0` `fp32` logit diff against HuggingFace's official `modeling_sdar.py`. Because `T⋆` ran `JetEngine` without printing its exact sampling temperature/top_p/top_k — while `generation_config.json` defaults to `temp=0.6, top_k=20, top_p=0.95` — all our blog-post claims are strictly apples-to-apples against our own open-sourced `71.90%` baseline.)*

### 0.3 Our Architecture & Thesis: Loop-Only Recurrent Latent Refinement (`SDAR + dLoop`)
Inspired by **dLoop** (`arXiv:2611.26275`) and **Parcae** recurrent-depth transformers, instead of full-model RL we ask:
> **Can we freeze 100% of `JetLM/SDAR-1.7B-Chat-b32` (`k = 0` bit-for-bit untouched) and train only a tiny `0.68%` (`11.67M`-param, `~22 MB`) recurrent loop adapter on middle layers `14..19` with on-policy GRPO on a single A100 (~`$3–$4`), triggering extra latent depth *only* on uncertain `B=32` denoising steps?**

#### Exact Forward Mechanics (`src/sdar_dloop/modeling_sdar_dloop.py` & `src/sdar_dloop/generate.py`)
SDAR-1.7B has 28 decoder layers (`0..27`), partitioned into:
- **Prelude (`layers[0 : 14]`):** Runs once per denoising step; output saved as anchor `E = H_13`.
- **Shared Loop Block (`layers[14 : 20]`, 6 layers):** Runs once on pass 0 (`use_loop_lora=False`) to produce `H_0`.
- **Coda (`layers[20 : 28]` + `RMSNorm` + `lm_head`):** Projects hidden state to token logits.

On each denoising step of a `B=32` block under **confidence-gated adaptive looping (`adaptive<=2`)**:
1. **Pass 0 (`k = 0`):** `forward_pass0_with_states` runs Prelude → Loop (without LoRA) → Coda and scores all still-masked slots.
2. **Confidence Gate (`tau = 0.90`):** If **at least 1** masked slot already achieves confidence `>= 0.90` (~`54%` of all steps!), **no extra loops run** — the block commits immediately at `k = 0` with **zero extra FLOPs** and **zero weight change**.
3. **Recurrent Extra Passes (`j = 1 .. 2`, triggered only when zero slots hit `0.90`):**
   - `ParcaeInputFusion` blends the previous loop output `H` with the Prelude anchor `E`:
     $$I_\phi(H, E) = H \odot D + \delta \odot (E B^\top), \qquad \delta = \operatorname{softplus}(b), \quad D = \exp(-\delta \odot \exp(a))$$
     (contractive `0 < D < 1` so repeated passes cannot diverge).
   - `layers[14 : 20]` re-run on `I_\phi(H, E)` with **`use_loop_lora = True`**, activating 42 rank-32 `LoopLoRAAdapter` modules (`q/k/v/o` + `gate/up/down`, zero-initialized `lora_B`, `7.47M` params; total with `ParcaeInputFusion` = `11.67M` = **`0.68%`** of `2043.4M`).
   - **KV cache invariant (`store_kv=False` on all `j >= 1`):** Cached K/V for committed blocks always comes strictly from the clean `k=0` pass.
   - **Candidate update rule (`overwrite` vs `monotone`):**
     - `monotone`: keeps pass 0's prediction on a slot unless `max_prob(pass j) > max_prob(pass 0)` — protects confident pass-0 slots, *but* blocks fixes when pass 0 is confidently wrong.
     - `overwrite`: replaces pass 0's uncertain candidate predictions on still-masked slots with pass `j`'s refined distribution (still subject to the `tau=0.90` commit rule — previously committed tokens are **never** overwritten).
   - Early exit after `j = 1` if any slot now hits `>= 0.90`; otherwise runs `j = 2`.
4. **Commit:** `low_confidence_dynamic` (`tau = 0.90`) commits all still-masked slots `>= 0.90` (or the single highest-confidence slot if none reached `0.90`).

### 0.4 Why This Story Became Even More Interesting (The Engineering Twists)
Rather than a naive "we added loops and numbers went up" post, our rigorous debugging uncovered **four real technical lessons** that make the post genuinely valuable to ML engineers:
1. **Forensic provenance & metric discipline:** Early runs accidentally trained on `b4` (`JetLM/SDAR-1.7B-Chat`) and conflated `any@3` with `avg@3`. We implemented cryptographic backbone SHA256 locking (`compute_backbone_fingerprint` + `--expected-backbone-sha256`) and exact `fp32` logit verification against HuggingFace's `modeling_sdar.py`.
2. **A subtle mathematical bug in diffusion/adaptive-depth GRPO (`--per-rollout-norm`):** In adaptive-loop GRPO, **wrong rollouts (`A < 0`) are more uncertain and trigger 2–3× more loop tokens (`T_i`) than correct rollouts (`A > 0`)**. Standard per-token loss averaging weights rollout `i` by `A_i · T_i`, making the batch's effective advantage **systematically negative on every step** — causing `monotone` (Run 1) to dodge updates by suppressing confidence and causing `overwrite` (Run 2) to catastrophically collapse (`KL → 2.75`, `acc → 17%`). Fixing this with **per-rollout `1 / T_i` normalization over traced-only group advantages** + **near-anchor Parcae init (`0.05H + 0.95E`)** turned catastrophic collapse into a clean **`+4.22%` `avg@3` (`z = 5.22`)** win on full GSM8K in just 50 steps.
3. **Adversarial weight audit (`Parcae D = 0.0500`):** Inspecting the saved adapter weights revealed that `ParcaeInputFusion` barely moved (`D = 0.05000 ± 0.0002`, `delta = 0.95001`, `max|B-I| = 0.00115`) while the 42 `LoopLoRAAdapter` modules did virtually all the learning (`sum ||B||_F = 0.85`). That means pass `j = 1` still receives `95%` Prelude anchor `E` and only `5%` recurrent feedback `H`.
4. **The two decisive controls running right now:** Before writing the blog post, we refused to hand-wave that away and launched:
   - **Check B (Zero-shot OOD `MATH-500`, `500 × 3`):** Does GSM8K-trained loop GRPO generalize out-of-distribution to competition math, or did it just benchmaxx GSM8K?
   - **Unlooped `k = 0` LoRA GRPO Control (`50` identical GSM8K steps on the exact same 42 rank-32 LoRAs on layers `14..19`, `1.00×` latency vs `1.75×`):** Does recurrent looping actually beat a plain unlooped LoRA at equal parameter budget, or was most of the `+4.22%` simply coming from the LoRA weights? **Either answer makes a killer, honest technical blog post.**

---

## 1. Locked Target Backbone & Guardrails (Never Violate)

Every training and evaluation run MUST pass `--expected-backbone-sha256 fac1a29ca61415d3dcd9675d`:

| Property | Locked Value |
|---|---|
| HuggingFace model | `JetLM/SDAR-1.7B-Chat-b32` (snapshot `2c83c05d84be90a01c72443b2123ebf0376f6fd4`) |
| `backbone_probe64_sha256` | **`fac1a29ca61415d3dcd9675d`** |
| `backbone_sha256` (full-tensor) | **`5c0de8985f8251103586c1a1`** |
| `fp32` logit diff vs HF `modeling_sdar.py` (`k=0`) | Raw: **`max_abs_diff = 0.0`**, `top1_agree = 1.0` · Optimized + `StaticBlockKVCache`: `max_abs_diff = 2.29e-5`, `top1_agree = 1.0` |
| Trainable params (`phase="loop_only"`) | `87` tensors = `11.67M / 2043.4M` (`0.68%`: `4.20M` Parcae + `7.47M` LoRA) |
| Trainable params (`phase="lora_only"`, `--unlooped-lora`) | `84` tensors = `7.47M / 2043.4M` (`0.37%`: exact same 42 rank-32 LoRAs on layers `14..19`) |
| **Forbidden legacy folders on `/workspace/checkpoints/`** | `sdar_1.7b_dloop_v2`, `morning_grpo_math_l123_r32`, `sdar_1.7b_dloop_b32_v2`, `sdar_1.7b_dloop_400*` (wrong `b4` or SFT'd backbones — NEVER use) |

---

## 2. Official Evaluation Harness & Parity Checks

### 2.1 Locked `--official-sdar-harness` (`src/sdar_dloop/eval.py`)
- `block_length = 32`, `denoising_steps = 32`, `remasking_strategy = low_confidence_dynamic`, `confidence_threshold = 0.90`, `max_new_tokens = 2000`, `temperature = 1.0`, `top_p = 1.0`, `top_k = 0`, `num_samples = 3`, `strict_boxed = True`, `seed = 42`, `dtype = bfloat16`, `decode_batch_size = 32`, `--optimize-inference`.
- Prompt template (identical to `Gen-Verse/dLLM-RL/sample/sdar_sample.py`):
  `<|im_start|>user\n{question}\nPlease reason step by step, and put your final answer within \boxed{}.<|im_end|>\n<|im_start|>assistant\n`
- **Primary metric:** **`avg@3`** (`avg_at_k_pct`). Secondary metrics (`any@3`, `maj@3`, `mean_tokens`, `tpf_raw`, `tpf_adj`, `mean_latency_s`) always reported separately.
- **SymPy hang fix:** 2-second `SIGALRM` timeout (`_sympy_time_limit`) + 256-char guard in `is_math_correct` (`src/sdar_dloop/eval.py`) — prevents infinite CPU hangs on pathological `\boxed{}` expressions (e.g. `10**100000000` returns in `2.00s`).

### 2.2 Decoder Sanity Checks Already Completed
On 32 GSM8K problems (`k=0`, `B=32`, `tau=0.9`, `temp=0.0`):
- `Batch=32` (`prompt // 32` block-causal, matching `JetAstra/SDAR/generate.py` & `JetEngine`): `65.62%` (`TPF = 2.450`), exact token-for-token parity with solo on left-padded rows (`pad=64/96`), diverging only on late bf16 tie-breaks.
- `Solo=1` (`prompt // 32` block-causal): `71.88%` (`TPF = 2.607`).
- Causal prompt prefill + prompt-aligned `B=32` blocks: `59.38%` (`TPF = 2.148`, `-12.5%` worse — confirmed `prompt // 32` block-causal is strictly correct).

---

## 3. Complete Chronological Experiment Log (On Frozen `fac1a29ca61415d3dcd9675d`)

### 3.1 Stock `k=0` GSM8K Baseline (`1,319 × 3`) — **DONE**
- **Artifact:** `results/b32_gsm8k/official_harness_stock_b32_k0_gsm8k_a100.json`
- **`avg@3`:** **`71.90%`** (`2,845 / 3,957`; draws `71.27% / 72.86% / 71.57%`) · **`any@3`:** **`86.73%`** (`1,144 / 1,319`) · **`maj@3`:** **`77.94%`**
- **Hit distribution:** `3/3: 713`, `2/3: 275`, `1/3: 156`, `0/3: 175` → **`431` problems (`32.68%`) mixed-outcome** (`+14.83%` gap between `avg@3` and `any@3`).
- **Tokens & speed:** `mean = 247.8` (`p50=224`, `p95=404`, only `1.44% > 512`), `no_box = 2.43%`, `trunc = 0.68%`, `TPF = 2.509`, `0.307 s/sample`, `807.9 tok/s`.
- **On `val-200` (`[0:200]`):** `avg@3 = 74.67%`, `any@3 = 91.00%`, `maj@3 = 78.00%`, `mean_tok = 253.2`.
- **On untouched `[200:1319]` (`1,119` probs):** `avg@3 = 71.40%`, `any@3 = 85.97%`, `maj@3 = 77.93%`.

### 3.2 GRPO Run 1 (`monotone`, default Parcae `0.5H+0.5E`, old per-token weighting) — **STOPPED AT STEP 121**
- **Config:** `lr=5e-5`, `fusion_lr=1.5e-4`, `kl_beta=0.04`, `grpo_epochs=1`, `clip=0.20/0.28`, `monotone`, non-strict GSM8K reward.
- **Outcome:** `val-200 avg@3` regressed from `74.67%` (`k=0`) → **`73.50%`** (step 50) → **`72.67%`** (step 100); `traced_tokens` collapsed 60% (`2,087 → 852`) as the adapter dodged net-negative `pg_loss` (`+0.04` to `+0.07` every step) by staying lower confidence than pass 0; `KL` stayed stuck at `~0.22` nats.
- **Log:** `results/b32_gsm8k/grpo_b32_gsm8k_run1_log.json`, chart `results/b32_gsm8k/grpo_run1_curves.png`.

### 3.3 Step-0 Diagnostic Sweep (200 GSM8K probs, 1 draw, `seed=42`, `max_new_tokens=512`)
Proved why untrained `0.5H+0.5E` started in a deep hole and why near-anchor `0.05H+0.95E` fixed it:

| Setting | `strict_boxed` | `loose` | `no_box` | Loop trig |
|---|---:|---:|---:|---:|
| `stock k=0` (baseline) | **`74.50%`** | `75.50%` | `3.50%` | `0.0%` |
| `step-0` Parcae `0.5H + 0.5E` (`monotone`) | `72.50%` | `74.00%` | `5.00%` | `45.3%` |
| `step-0` Parcae `0.5H + 0.5E` (`overwrite`) | **`63.50%`** (`-11.0%` shock!) | `66.50%` | `6.00%` | `49.6%` |
| `step-0` near-anchor `0.05H + 0.95E` (`overwrite`) | **`73.00%`** (`+9.5%` recovery!) | `74.00%` | `4.00%` | `41.3%` |
| `ckpt-100` Run 1 (`monotone` / `overwrite`) | `76.00%` / `66.00%` | `77.5%` / `67.0%` | `3.5%` / `4.0%` | `43.2%` / `50.4%` |

### 3.4 GRPO Run 2 (`overwrite`, `0.05H+0.95E`, `strict_boxed`, OLD per-token weighting, `lr=8e-5`, 2 epochs) — **COLLAPSED**
- **Outcome:** Started at `KL = 0.0259` (10× lower than Run 1!), *but* without `--per-rollout-norm` the negative loop-count bias plus aggressive `lr=8e-5` / 2 epochs drove `KL`: `0.026 → 0.17 → 0.48 → 1.13 → 2.75` and train `acc`: `75% → 46% (step 18) → 23% (step 25, val-200 = 17.0%)`, crashing at step 28 when logits drifted into unused vocab IDs (`> 151669` → `TypeError: NoneType` in `tokenizer.decode`).
- **Log:** `results/b32_gsm8k/grpo_b32_gsm8k_run2_log.json` (pod folder deleted to free 3.9 GB disk space).

### 3.5 GRPO Run 3 (Steps 1–25) & Run 3b (Steps 26–75) (`--per-rollout-norm` + `0.05H+0.95E` + `overwrite` + `strict_boxed` + watchdog) — **MAJOR WIN**
- **Mathematical fix in `src/sdar_dloop/grpo.py`:**
  1. Standardize group advantages **strictly over rollouts with `T_i > 0`** (eliminates orphan negative rollouts when correct rollouts triggered 0 loops).
  2. Weight each token in rollout `i` by `1 / (N_active · T_i)` so every active rollout contributes equal weight `A_i / N_active` regardless of how many loops it triggered → `sum(w · A) == 0.0000` identically at `ratio = 1`.
  3. Safe `_safe_decode` + conservative optimizer (`lr=2e-5 → 1.5e-5`, `fusion_lr=1e-4 → 7.5e-5`, `kl_beta=0.04`, `grpo_epochs=1`) + collapse watchdog (`--max-kl-abort 0.60/0.45`, `--min-acc-abort 40/60`).
- **Training stability:** `pg_loss` hovered at **`±0.001`** (exact zero bias), `KL` rose smoothly from `0.028 → 0.111` (step 25) → `0.11–0.14` (step 50–75), zero crashes during training.
  - Run 3 (`steps 1..25`, `seed=42`, `lr=2e-5`): `val-200 avg@3 = 79.50%` (`+4.83%`), saved to `/workspace/checkpoints/grpo_b32_gsm8k_run3/final` **AND downloaded locally** (`checkpoints/grpo_b32_gsm8k_run3_step25/`).
  - Run 3b (`steps 26..75`, `seed=142`, `lr=1.5e-5`): step 50 (`checkpoint-step-25`) `val-200 = 74.50%` (saved to `/workspace/checkpoints/grpo_b32_gsm8k_run3b/checkpoint-step-25`); step 75 `val-200 = 78.00%` (its `final/model.safetensors` hit the 100 GB volume quota `os error 122` and wasn't written).
- **Logs:** `results/b32_gsm8k/grpo_b32_gsm8k_run3_log.json`, `results/b32_gsm8k/grpo_b32_gsm8k_run3b_log.json`, chart `results/b32_gsm8k/grpo_run3_curves.png`.

### 3.6 Full `1,319 × 3` Official-Harness GSM8K Eval & Adversarial Audit — **DONE**
All three JSONs saved locally under `results/b32_gsm8k/`, headline chart at `results/b32_gsm8k/b32_gsm8k_headline_results.png`:

| Model / Checkpoint (`fac1a29ca61415d3dcd9675d`) | Full **`avg@3`** | **Δ vs `k=0`** | **`any@3`** | **`maj@3`** | **Untouched `[200:]` `avg@3`** | **`acc \| boxed`** | **Mean tok** | **Latency / `tpf_adj`** |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Stock `b32` `k=0`** | **`71.90%`** | — | `86.73%` | `77.94%` | `71.40%` | `73.69%` | `247.8` | `0.307s` / `2.509` |
| **Looped GRPO Step 25 (`adaptive<=2`)** | **`74.70%`** | **`+2.80%`** | `86.88%` | `79.23%` | `74.17%` | `75.97%` | `217.1` | `0.549s` / `1.526` |
| **Looped GRPO Step 50 (`adaptive<=2`)** | **`76.12%`** | **`+4.22%`** | **`88.25%`** | **`80.36%`** | **`76.02%` (`+4.62%`)** | **`77.41%`** | **`212.8`** | `0.537s` / `1.520` |

- **Paired significance (Step 50 vs `k=0`, `n=1,319`):** `+4.22% ± 0.81%`, **`z = 5.22`**, `95% CI = [+2.63%, +5.81%]`, `10,000/10,000` bootstrap resamples `> 0` (`p < 1e-6`), `320` problems improved vs `211` degraded, `3/3` solved jumped `713 → 819` (`+106`), `0/3` failed dropped `175 → 155`.
- **Audit checks passed:** `0 / 1,319` GSM8K train-test question overlap; stronger gain on untouched `[200:1319]` (`+4.62%`) than `val-200` (`+2.00%`); `+3.72%` gain strictly on properly boxed, non-truncated solutions; strictly on the compute/latency Pareto frontier (`0.31s → 71.9%`, `0.54s → 76.1%`, `0.92s maj@3 → 77.9%`, `1.61s maj@3 → 80.4%`).
- **Remaining vulnerabilities addressed by the live job:** (1) `Parcae D` stayed at `0.0500` (so we need the unlooped `k=0` LoRA control), and (2) no OOD benchmark yet (so we need zero-shot `MATH-500`).

---

## 4. Currently Running Jobs on RunPod (2 Active A100 Pods, Both With Auto-Stop Watchdogs)

### Pod A — `fguc07iilhnehf` (`sdar-dloop-official-k0`, Check B OOD MATH-500 + Unlooped `k=0` LoRA Control)
- **Pod ID:** `fguc07iilhnehf`, `1× NVIDIA A100-SXM4-80GB`, `SECURE`, `US-MD-1`, **`$2.19/hr`**
- **Direct SSH:** `ssh root@154.54.102.37 -p 15045` (key `~/.ssh/id_ed25519`)
- **Network volume:** `zu0433rmhp` (`100 GB`, `US-MD-1`, mounted at `/workspace`; **`~18.5 GB` free** after deleting abandoned `grpo_b32_gsm8k_run1` + collapsed `run2`)
- **Script / log / status:** `/workspace/run_check_b_and_k0_lora_control.sh` · `/workspace/results/check_b_and_k0_lora.log` · `/workspace/results/check_b_and_k0_lora.status`
- **Stage 1 already completed (`11:10 PM PT`):** Stock `b32` `k=0` OOD `MATH-500` (`500 × 3`) = **`avg@3 = 49.93%`** (`49.2 / 51.2 / 49.4`), **`any@3 = 65.00%`** (`325/500`), `mean_tok = 628.2`, `TPF = 3.408` → `/workspace/results/official_harness_stock_b32_k0_math500_a100.json`.
- **Remaining stages on `fguc07iilhnehf` (auto-stops on completion/abort/crash):**
  - `[2/5]` *(running)* OOD `MATH-500` (`500 × 3`) — **Looped GRPO Step 50** → `/workspace/results/official_harness_grpo_b32_loop_step50_math500_a100.json`
  - `[3a/5]` & `[3b/5]` **Unlooped `k=0` LoRA Control** steps `1..25` (`seed=42`, `lr=2e-5`) & `26..50` (`seed=142`, `lr=1.5e-5`) → `/workspace/checkpoints/grpo_b32_k0_lora_s50/final`
  - `[4/5]` Full `GSM8K` (`1,319 × 3`) — **Unlooped `k=0` LoRA Step 50** → `/workspace/results/official_harness_grpo_b32_k0_lora_step50_gsm8k_a100.json`
  - `[5/5]` OOD `MATH-500` (`500 × 3`) — **Unlooped `k=0` LoRA Step 50** → `/workspace/results/official_harness_grpo_b32_k0_lora_step50_math500_a100.json`

### Pod B — `a7bcods332vrcs` (`sdar-dloop-step75-eval`, Looped GRPO Step 75 Recovery + Full Evals)
- **Pod ID:** `a7bcods332vrcs`, `1× NVIDIA A100-SXM4-80GB`, `SECURE`, `US-MD-1`, **`$2.19/hr`** (created `11:24 PM PT`, mounted to shared `zu0433rmhp` at `/workspace`)
- **Script / log / status:** `/workspace/run_b32_gsm8k_step75_and_evals.sh` · `/workspace/results/step75_and_evals.log` · `/workspace/results/step75_and_evals.status`
- **3-stage pipeline (ETA `~1:05 AM PT`, `~$3.50`, auto-stops on completion/abort/crash):**
  - `[1/3]` Train +25 steps (`51..75`) from Step 50 (`/workspace/checkpoints/grpo_b32_gsm8k_run3b/checkpoint-step-25`, `--seed 242`, `--lr 1.0e-5`, `--fusion-lr 5.0e-5`, `--per-rollout-norm`, `--strict-boxed`, `--max-kl-abort 0.45`, `--min-acc-abort 60.0`) → `/workspace/checkpoints/grpo_b32_gsm8k_step75/final` + extracts `22 MB` `loop_adapter_step75.safetensors`
  - `[2/3]` Full `GSM8K` (`1,319 × 3`) — **Looped GRPO Step 75** → `/workspace/results/official_harness_grpo_b32_gsm8k_step75_a100.json`
  - `[3/3]` OOD `MATH-500` (`500 × 3`) — **Looped GRPO Step 75** → `/workspace/results/official_harness_grpo_b32_loop_step75_math500_a100.json`

---

## 5. Codebase Changes Made & Verified (Synced to Pod)

- `src/sdar_dloop/configuration_sdar_dloop.py`: added `apply_lora_on_pass0: bool = False`.
- `src/sdar_dloop/modeling_sdar_dloop.py`: added `backbone_probe64_sha256`, `verify_expected_backbone_sha256`, `phase="lora_only"`, `forward_from_anchor_pass0`, and `apply_lora_on_pass0` support.
- `src/sdar_dloop/generate.py`: added `trace_pass0: bool = False` in `dloop_block_diffusion_generate_batch`.
- `src/sdar_dloop/eval.py`: added `--expected-backbone-sha256`, `--draw-schedule`, explicit `avg_at_k_pct` / `pass_at_k_any_pct`, and 2s `SIGALRM` SymPy timeout (`_sympy_time_limit`).
- `src/sdar_dloop/grpo.py`: added `--expected-backbone-sha256`, `--strategy`, `--clip-eps-high`, `--fusion-init-d/delta`, `--strict-boxed`, `--per-rollout-norm`, `--unlooped-lora`, `_safe_decode`, and collapse watchdog (`--max-kl-abort`, `--min-acc-abort`, `--watchdog-window`).
- `tests/test_sdar_dloop.py`: **40 unit tests** including `test_backbone_fingerprint_invariant_to_loop_adapters_and_sensitive_to_backbone`, `test_grpo_asymmetric_clip_eps_high`, `test_is_math_correct_sympy_timeout_guard`, `test_overwrite_replay_exact_logp_parity_and_near_anchor_init`, and `test_unlooped_k0_lora_replay_parity_and_gradients`.

---

## 6. Exact Next Steps & How to Interpret Results (Next Session)

1. **Check RunPod state:** Call `get-pod` (`fguc07iilhnehf`) and `get-balance`. Pod should be `EXITED` automatically.
2. **Retrieve the 4 new JSONs + `grpo_b32_k0_lora_s{25,50}/grpo_log.json` into `results/b32_gsm8k/`:**
   - If `fguc07iilhnehf` is `EXITED` and host GPU is busy, ask the user for go to spin up a temporary `$0.06/hr` `cpu3c` (`2 vCPU`, `python:3.11-slim`, `US-MD-1`) mounted to `zu0433rmhp` at `/workspace`, pull the JSONs via `exec-pod` (`write_to_file: true`), and immediately `delete-pod` the CPU pod.
   - Check `/workspace/results/check_b_and_k0_lora.status` and `/workspace/results/check_b_and_k0_lora.log`.
3. **Build the final 3-way blog-post matrix** (`Stock b32 k=0` vs `Unlooped k=0 LoRA Step 50` vs `Looped GRPO Step 50 (adaptive<=2)`):
   - Report **GSM8K (`1,319 × 3`)** and **Zero-shot OOD MATH-500 (`500 × 3`)**: `avg@3`, `any@3`, `maj@3`, `mean_tokens`, `mean_latency_s`, `tpf_adj`, plus paired bootstrap CIs (`z`-score & `p`-value).
4. **How to frame the blog post based on the 3-way outcome:**
   - **If Looped Step 50 beats `k=0` LoRA on GSM8K and/or OOD MATH-500:** Headline is *"Confidence-gated recurrent depth (`0.68%` params) outperforms parameter-matched `k=0` LoRA while keeping `k=0` bit-for-bit untouched."*
   - **If `k=0` LoRA matches/beats Looped Step 50 on GSM8K at `1.00×` latency:** Headline is *"We got `+4.22%` on GSM8K with 0.68% loop-only GRPO — then we inspected `Parcae D = 0.05` and ran the unlooped LoRA control most papers skip"* (highlighting when conditional `k=0` preservation / OOD stability justifies the `1.75×` latency tax vs when plain LoRA wins).
   - **On OOD MATH-500:** Check whether Looped Step 50 gains, holds flat (no catastrophic forgetting because `k=0` is frozen on confident steps!), or regresses relative to Stock `k=0` and Unlooped `k=0` LoRA.
5. **Cleanup:** Optionally pull the tiny `22 MB` Step-50 loop adapter and `15 MB` `k=0` LoRA adapter locally, then confirm with the user whether to `delete-pod` `fguc07iilhnehf` (and whether to keep or delete `zu0433rmhp`).
