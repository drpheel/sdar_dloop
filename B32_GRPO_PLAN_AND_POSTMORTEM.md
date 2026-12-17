# `JetLM/SDAR-1.7B-Chat-b32` Loop-Only GRPO Plan & Failure Postmortem

> **Purpose:** Single source of truth for switching our `SDAR + dLoop` loop-only GRPO pipeline cleanly onto **`JetLM/SDAR-1.7B-Chat-b32`**, plus a complete postmortem of every past training failure, evaluation mismatch, and agent hallucination/misread — paired with hard code & process guardrails so none of them can recur.

---

## Part 1 — Postmortem: Every Way Training, Evaluation, or Reporting Went Wrong

### 1. Silent Backbone Mismatch (`b4` trained & evaluated, compared to `b32` published numbers)
- **What went wrong:** Our `morning_grpo_math_l123_r32` adapter was trained on `/workspace/checkpoints/sdar_1.7b_dloop_v2/checkpoint-phase-b`, whose backbone came from **`JetLM/SDAR-1.7B-Chat` (`b4`)** — NOT **`JetLM/SDAR-1.7B-Chat-b32`**. Because `morning_grpo_math_l123_r32/config.json` recorded `"block_length": 32`, I assumed we were on `SDAR-1.7B-Chat-b32` and compared our numbers directly against published `SDAR-1.7B-Chat-b32` baselines.
- **Forensic proof (64-row safetensors probe SHA256 on `/workspace`):**
  | Checkpoint | Snapshot / Dir | 64-row Probe SHA256 | True Backbone Origin |
  |---|---|---|
  | `JetLM/SDAR-1.7B-Chat` (`b4`) | `14fcc4b796f0` | `47aff869455aa2ba59fe03b5` | Stock JetLM `b4` |
  | **`JetLM/SDAR-1.7B-Chat-b32`** | **`2c83c05d84be`** | **`fac1a29ca61415d3dcd9675d`** | **Stock JetLM `b32` (full-tensor `backbone_sha256 = 5c0de8985f8251103586c1a1`)** |
  | `sdar_1.7b_dloop_v2/checkpoint-phase-b` | `checkpoint-phase-b` | `5fdd6a0f9e1baa8884918d44` | Full-SFT'd `b4` (NOT `b32`) |
  | `morning_grpo_math_l123_r32/final` | `final` | `5fdd6a0f9e1baa8884918d44` | Frozen onto old `b4` SFT |
  | `sdar_1.7b_dloop_b32_v2/checkpoint-phase-a` | `checkpoint-phase-a` | `b5ebdc4751e74784cedaed2a` | Mutated `b32` loop layers (NOT frozen stock `b32`) |
  | `sdar_1.7b_dloop_b32_v2/final` | `final` | `87dc8eec76193566f3cd032d` | Full-SFT'd `b32` (backbone drifted) |
- **Hard guardrails (NEVER AGAIN):**
  1. `SDARDLoopForCausalLM.from_sdar_pretrained` now automatically computes and stamps `base_model_name_or_path` and `backbone_sha256` (`compute_backbone_fingerprint`, invariant to loop LoRA / Parcae weights) onto `model.config`.
  2. `eval.py` prints `[eval] Backbone provenance: ...` on startup and writes `backbone_provenance` + `backbone_sha256` into every summary and JSON output.
  3. **Hard assertion before any `b32` training or eval:** verify `backbone_sha256 == "5c0de8985f8251103586c1a1"` (stock `JetLM/SDAR-1.7B-Chat-b32`, commit `2c83c05d84be`).
  4. **Mandatory `k=0` reproduction gate** before spending `$1` on training (see Part 3, Step 1).

---

### 2. Metric Hallucination / Misread (`any-of-3` vs `avg@3` in `Gen-Verse/dLLM-RL` & `T⋆`)
- **What went wrong:** The ACL 2026 `T⋆` paper (`arXiv:2601.11214`) says *"report the Pass@3 accuracy"* in Section 3.1. I took that prose literally as `any-of-3` (`any(correct)` across 3 draws) instead of reading the actual `Gen-Verse/dLLM-RL/reward/reward.py` code.
- **Exact code & mathematical proof:**
  - `Gen-Verse/dLLM-RL/reward/reward.py` concatenates all `3 × N` responses and computes `acc = sum(correctness_list) / len(correctness_list)` — which is **`avg@3`** (mean single-sample accuracy across 3 draws), **NOT `any-of-3`**.
  - `T⋆` Table 2 decimals confirm this: on AIME24 (`N=30`), scores like `4.44%` (`4/90`), `2.22%` (`2/90`), `5.56%` (`5/90`) are exact multiples of `1/90` (impossible for `any-of-3` out of 30); on MATH-500 (`N=500`), scores like `62.53%` (`938/1500`) and `68.67%` (`1030/1500`) are exact multiples of `1/1500` (impossible for `any-of-3` out of 500).
- **Double harm caused:**
  1. Falsely claimed our `80.52% / 81.12%` (`any-of-3`) beat published `SDAR-1.7B-Chat-b32` (`78.31%` `avg@3`) and `TraceRL` (`79.80%` `avg@3`) on GSM8K — an unfair apples-to-oranges comparison.
  2. Falsely treated `GRPO final` on MATH-500 as a `−3.0%` regression (`50.4% → 47.4%` `any-of-3`) when on the **actual `dLLM-RL` metric (`avg@3`)** it had **improved** (`33.13% → 34.33%`, `+1.20%`) while cutting tokens `−20.9%`!
- **Hard guardrails (NEVER AGAIN):**
  1. `eval.py` now writes BOTH explicit keys in every summary:
     - `avg_at_k_pct` — exact `Gen-Verse/dLLM-RL` / `T⋆` Table 2 headline metric (`mean_sample_accuracy_pct`)
     - `pass_at_k_any_pct` — exact `any-of-k` metric (`accuracy_pct`)
  2. Never compare `pass_at_k_any_pct` against any external paper's `avg@k` table. Every comparison table MUST label the metric column explicitly (`avg@3` vs `any@3`).
  3. Always read the upstream evaluation script (`reward.py` / `eval.py`) directly rather than trusting paper prose about metric definitions.

---

### 3. External Baseline Misreads (SDAR `B=4` vs `B=32`, Static vs Dynamic Decoding)
- **What went wrong:**
  - Cited `T⋆` Table 2 as "static decoding" before checking `T⋆` Table 1 (`SDAR-1.7B-b32`: `TPF = 3.74`), which proves `T⋆` used **dynamic decoding (`low_confidence_dynamic`, `tau = 0.90`)** during eval (static 1-token/step would have `TPF = 1.00`).
  - Verified directly from the SDAR paper (`arXiv:2510.06303` Table 2): JetLM only tabulated `B=4` greedy (`63.2%` MATH-500, `80.1%` GSM8K); `B=32` appeared only in Figure 3 curves. Exact `SDAR-1.7B-Chat-b32` numeric baselines come from `T⋆` Table 2 (`avg@3`, `low_confidence_dynamic`):
    - **`SDAR-1.7B-Chat-b32` (base):** `54.20%` MATH-500 / `78.31%` GSM8K / `2.22%` AIME24
    - **`+ TraceRL` (full-model RL):** `54.10%` MATH-500 / `79.80%` GSM8K / `3.33%` AIME24
    - **`+ T⋆` (progressive full-model RL, 8×H200):** `59.00%` MATH-500 / `82.00%` GSM8K / `4.44%` AIME24
- **Hard guardrail:** Never state a paper's decoding mode or benchmark number from memory; always quote the exact table/line from a live read in the session.

---

### 4. Backbone Drift During SFT (`v2` & `b32_v2` Mutated Frozen Weights)
- **What went wrong:** Both full-model SFT (`sdar_1.7b_dloop_v2`, `sdar_1.7b_dloop_b32_v2/final`) and Phase-A SFT (`b32_v2/checkpoint-phase-a`, which unfroze layers 14–19) altered the base weights (confirmed by changed `backbone_sha256`), risking catastrophic forgetting of JetLM's 4B-token `B=32` SFT.
- **Hard guardrail:** Skip backbone/Phase-A SFT completely. Load **stock `JetLM/SDAR-1.7B-Chat-b32`** directly and train ONLY `set_trainable_phase("loop_only")` (`87` tensors = `11.67M / 2043.4M` = `0.68%`: `ParcaeInputFusion` + `k>=1`-only rank-32 `LoopLoRAAdapter` on layers 14–19). Assert `backbone_sha256` is identical before and after training, guaranteeing `k=0` stays bit-for-bit identical to stock `b32`.

---

### 5. Over-Trusting Noisy 200-Problem Validation Spikes
- **What went wrong:** On `morning_grpo_math_l123_r32`, step 90 hit `82.5%` on a 200-problem GSM8K `any@3` slice, which looked like a massive jump — on full `1,319` GSM8K it was `77.63%`, losing to step 120 (`78.70%`).
- **Hard guardrail:**
  - Use **`avg_at_k_pct`** (600 graded draws on 200 problems, ~3× lower variance than `any@3`) for in-training progress monitoring.
  - Never pick a winning checkpoint or claim a benchmark result from a 200-problem slice — always evaluate candidate checkpoints on the **full** test sets (`500` MATH-500, `1,319` GSM8K).

---

### 6. Train–Test Rollout Mismatch (`dloop_dynamic` / `tau=0.85` / `256` tok / L1–3 vs Official Harness)
- **What went wrong:** `src/sdar_dloop/grpo.py` currently hardcodes `remasking_strategy="dloop_dynamic"`, and our prior GRPO run trained at `tau=0.85`, `max_new_tokens=256`, Levels 1–3 only. Under the official harness (`low_confidence_dynamic`, `tau=0.90`, `max_new_tokens=2000`, Levels 1–5):
  - `256`-token truncation penalized valid multi-step derivations on harder problems.
  - Levels 4–5 were completely OOD (`avg@3` dropped `−1.6%` on L4 and `−1.0%` on L5 while rising `+7.0% / +4.8% / +1.9%` on L1–3).
  - `dloop_dynamic` (8-token frontier window) differed from `low_confidence_dynamic` (full 32-token block).
- **Hard guardrail:** Expose `--strategy` in `grpo.py` and match the official harness during GRPO rollouts (`--strategy low_confidence_dynamic`, `--confidence-threshold 0.90`), increase `--max-new-tokens` to `512` (or `768`), and train on `MATH-lighteval` train **Levels 1–4** (verified 0 overlap with `MATH-500` and 0 GSM8K problems).

---

### 7. RL & Diffusion-Specific Training Pitfalls (Avoided by Design)
- **Raw entropy bonus (`-α·H`):** Avoid. In block diffusion, higher token entropy lowers peak confidence (`max p < 0.90`), which **reduces TPF, increases adaptive loop trigger rate, slows decoding, hurts `avg@3`**, and risks entropy explosion / rambling outputs. Use **Clip-Higher** (`clip_eps_high = 0.28`, `clip_eps_low = 0.20`) instead if exploration is needed.
- **Unmatched accept rule (`monotone` vs `overwrite`):** A loop adapter trained under `monotone` (where `cand_max <= cur_best_max` updates are ignored) receives zero gradient on refused slots, so running it under `overwrite` at eval time injects uncalibrated tokens. Always evaluate with the same accept rule used during training (`monotone`).
- **Level 5 waste on 1.7B:** If base `avg@3` on Level 5 is very low (`<15%`), `G=4` or `G=8` produces mostly `0/G` zero-variance groups (wasted compute). Check per-level `k=0` accuracy from our `b32` reproduction gate FIRST before deciding whether to include Level 5 or cap it at `<=10%`.
- **Multi-depth sampling (`1× GRPO + 2× k=0`):** Great for boosting `any@3` (`pass_at_k_any_pct`), but **lowers `avg@3`** whenever `k=0` is weaker than `GRPO`. Use pure `GRPO` (`adaptive<=2, monotone`) for `avg@3` benchmarks.

---

### 8. Operational & Tooling Traps
- **`pkill -f` self-kill:** Never run `pkill -f foo` inside `ssh ... "pkill -f foo"` or `sh -c "pkill -f foo"` — the shell matches its own command line and kills itself with exit code `143`/`255`. Always use bracket syntax `pkill -f "[f]oo"` or exact PIDs.
- **`exec-pod` 25s timeout & orphaned processes:** Never run full model loads or multi-second jobs inline in `exec-pod` — if `exec-pod` times out at 25s, child `python3 -` processes can keep running and thrash CPU/NFS. Always detach long commands with `nohup ... > /path/log 2>&1 < /dev/null &` and poll logs.
- **RunPod billing hygiene:** Always call `list-pods` first (avoid spinning up a second pod when one is already running!), state live catalog pricing before any `create-pod`, and terminate/stop pods promptly when done.

---

## Part 2 — What We Reuse vs Rebuild for `JetLM/SDAR-1.7B-Chat-b32`

### Reusable 100% Verbatim
- `src/sdar_dloop/modeling_sdar_dloop.py`: Prelude (`0..13`) / Loop (`14..19`) / Coda (`20..27`), `ParcaeInputFusion` (`0.5H + 0.5E`), `LoopLoRAAdapter` (`k>=1`-only, exact zero init), lossless inference optimization (fused QKV + Gate/Up, masked-only `lm_head`, active-row skip), and `compute_backbone_fingerprint`.
- `src/sdar_dloop/generate.py`: Batched `dloop_block_diffusion_generate_batch`, `low_confidence_dynamic`, `adaptive<=2` confidence-gated looping (`monotone`), trace recording for exact on-policy GRPO replay.
- `src/sdar_dloop/grpo.py`: `replay_group_grpo_step`, `set_trainable_phase("loop_only")`, KL penalty, 0-overlap `MATH-lighteval` loader *(needs 1 small update: expose `--strategy`, `--clip-eps-high`, and log `backbone_sha256` + `avg_at_k_pct`)*.
- `src/sdar_dloop/eval.py`: Exact `Gen-Verse/dLLM-RL` `math_utils.py` equivalence rules, `--official-sdar-harness`, `--draw-schedule`, explicit `avg_at_k_pct` / `pass_at_k_any_pct`, and `backbone_provenance`.
- `tests/test_sdar_dloop.py`: 36/36 unit tests passing.

### Rebuilt Fresh (Cannot Transplant)
- **Only the 23.4 MB loop adapter weights** (`ParcaeInputFusion` + `LoopLoRAAdapter` on layers 14–19), because the old `b4` adapter lives in the hidden-state basis of `5fdd6a0f9e1baa8884918d44` rather than stock `b32` (`5c0de8985f8251103586c1a1`).

---

## Part 3 — Step-by-Step Execution Plan on `JetLM/SDAR-1.7B-Chat-b32`

### Step 1 — Unfakeable `k=0` Reproduction Gate *(Currently Running on `fguc07iilhnehf`)*
- **Command:** `--model-dir JetLM/SDAR-1.7B-Chat-b32 --official-sdar-harness --extra-loops 0 --optimize-inference --seed 42`
- **Verified provenance:** `base_model_name_or_path = "JetLM/SDAR-1.7B-Chat-b32"`, `backbone_sha256 = "5c0de8985f8251103586c1a1"`.
- **Pass criteria before spending `$1` on training:**
  - **MATH-500 (`500`) `avg_at_k_pct` (`avg@3`):** reproduces **`~54.2%`** (±1.5% sampling noise).
  - **GSM8K (`1,319`) `avg_at_k_pct` (`avg@3`):** reproduces **`~78.3%`** (±1.0% sampling noise).
  - **Inspect per-level MATH-500 `avg@3`** (L1–L5) and token-length distribution (`p90`, `p95`, `% > 512`, `% > 768`) directly from the saved JSON to set exact `--math-levels` and `--max-new-tokens` for Step 2.

### Step 2 — Small `grpo.py` Pre-Flight Updates (Local + Unit Tested)
Before launching `b32` GRPO:
1. Expose `--strategy` (choices `["low_confidence_dynamic", "dloop_dynamic", "low_confidence_static"]`, default `"low_confidence_dynamic"`) and wire it into both rollout generation and periodic validation in `src/sdar_dloop/grpo.py`.
2. Expose asymmetric Clip-Higher `--clip-eps-high` (default `0.28`, with `--clip-eps` `0.20` for lower bound).
3. Log `backbone_provenance` (`backbone_sha256`) at startup and stamp it into `grpo_log.json` and every saved checkpoint's `config.json`; assert `backbone_sha256` is unchanged after optimizer steps (`k=0` bit-for-bit frozen).
4. Print both `avg@3` and `any@3` in periodic validation logs.
5. Run `.venv/bin/pytest -q tests/test_sdar_dloop.py` and verify 100% green before syncing to RunPod.

### Step 3 — Loop-Only GRPO on Frozen Stock `JetLM/SDAR-1.7B-Chat-b32`
- **Init:** `--model-dir JetLM/SDAR-1.7B-Chat-b32` directly (NO intermediate SFT!), `--loop-lora-rank 32 --loop-lora-alpha 32.0`, `loop_only` (`11.67M / 2043.4M` = `0.68%` trainable).
- **Rollouts (matched to official harness):** `--block-length 32 --strategy low_confidence_dynamic --confidence-threshold 0.90 --adaptive-accept-rule monotone --max-extra-loops 2 --temperature 1.0`.
- **Dataset & horizon (tuned from Step 1 per-level gate numbers):**
  - `MATH-lighteval` train **Levels 1–4** (or 1–5 if Step 1 shows L5 `avg@3 >= 20%`), verified 0 overlap with `MATH-500` and 0 GSM8K problems (keeps GSM8K 100% zero-shot OOD!).
  - `--max-new-tokens 512` (or `768` if Step 1 shows >15% of correct L3–4 solutions exceed 512 tokens).
- **Optimization:** `G = 8` rollouts/prompt, `batch = 16` prompts/step, `kl_beta = 0.04`, Clip-Higher (`0.20 / 0.28`), no raw entropy bonus, `120–150` steps, saving loop-only adapters every 30 steps.
- **Estimated compute:** ~`$12–$20` on 1× `NVIDIA A100-SXM4-80GB` (`$2.19/hr`).

### Step 4 — Full-Benchmark Official-Harness Evaluation & Sign-Off
Evaluate the best checkpoint(s) on **both full test sets** (`500` MATH-500 + `1,319` GSM8K) with `--official-sdar-harness` (`B=32`, `low_confidence_dynamic`, `tau=0.90`, `max_new_tokens=2000`, `samples=3`, `strict_boxed=True`):
- [ ] `backbone_sha256 == "5c0de8985f8251103586c1a1"` verified in every JSON.
- [ ] `k=0` sanity check matches Step 1 (`~54.2%` MATH-500 / `~78.3%` GSM8K `avg@3`).
- [ ] Head-to-head table reports **`avg_at_k_pct` (`avg@3`)** as the primary apples-to-apples metric against:
  - Stock `SDAR-1.7B-Chat-b32` (`54.20%` MATH-500 / `78.31%` GSM8K)
  - `+ TraceRL` full-model RL (`54.10%` / `79.80%`)
  - `+ T⋆` progressive full-model RL (`59.00%` / `82.00%`)
- [ ] Report `pass_at_k_any_pct` (`any@3`), `mean_tokens`, `tpf_raw`, `tpf_adj`, and per-level MATH-500 breakdown (`L1–L5`) separately with zero metric mixing.
- [ ] Download all JSONs & final loop adapter locally and terminate/stop the RunPod pod immediately after verifying artifacts on local disk.
