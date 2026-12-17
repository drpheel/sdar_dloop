# SDAR-1.7B-Chat + dLoop v2 — Training, Context, Evaluation & Artifact Index

**Date:** December 7–8, 2026  
**Base Model:** `JetLM/SDAR-1.7B-Chat` (Qwen3-derived block-diffusion LM, 28 layers, hidden size 2048, vocab 151,936, mask token `151669`)  
**Method:** dLoop (`arXiv:2611.26275`) Prelude–Loop–Coda recurrent latent refinement + Parcae contractive input fusion  
**Hardware:** Runpod Secure Cloud `NVIDIA A100-SXM4-80GB` (`US-MD-1`, $2.19/hr) with persistent network volume `zu0433rmhp` (`sdar-dloop-vol`, 100 GB)

---

## 1. Architecture & Why v2 Was Needed

### Architecture
- **Prelude:** layers `0..13` (14 layers), run once per forward pass.
- **Shared Loop Block:** layers `14..19` (6 layers), run once on pass `0` and repeated `k` extra times (`k ∈ {0, 1, 2, 3}` in training; `k ∈ {0, 1, 2, 3, 4}` in eval).
- **Coda:** layers `20..27` (8 layers) + final RMSNorm + `lm_head`, run once after the loop.
- **Parcae Input Fusion:** between loop passes, blends the current recurrent state \(H\) with the Prelude anchor \(E\):
  \[
  I_\phi(H, E) = H D + \delta \odot (E B), \quad \delta = \log(1 + e^b), \quad D = \operatorname{Diag}(\exp(-\delta \odot e^a))
  \]
  Initialized at \(I_\phi(H, E) = 0.5 H + 0.5 E\) (\(\rho_{\text{spec}}(D) = 0.5\)).
- **Adjusted throughput formula:** each extra loop adds 6 of 28 layers, so \(\text{loop\_cost\_ratio} = 1 + \frac{6k}{28}\) and \(\text{TPF}_{\text{adj}} = \frac{\text{TPF}_{\text{raw}}}{1 + 6k/28}\).

### Why v1 (400-step) Underperformed
1. **Unmoved fusion weights:** v1 trained all parameters at a single low learning rate (`2e-5`) without a separate `--fusion-lr`, and `k=0` microbatches never touch `input_fusion`. After 400 steps, `rho_spec_D` only moved from `0.5004` to `0.5007`.
2. **Data formatting mismatch & truncated CoT:** raw `Zigeng/dParallel_Dream_Distill_Data` answers averaged ~143 tokens (vs. stock SDAR's ~199 tokens on GSM8K) and only ~27% of math rows used `\boxed{}` formatting. v1 dropped native `B=4, k=0` GSM8K accuracy from stock `67.5%` down to `61.0%`.
3. **Under-trained step budget:** v1 ran 400 steps (25,600 example looks).

---

## 2. Training Data Mixture (v2)

Built on the Runpod volume at `/workspace/results/finetune_train_inputs_v2.jsonl` (119.6 MB, **128,030 usable rows**, 0 dropped):

| Source | Rows | Details |
|---|---:|---|
| Cleaned `Zigeng/dParallel_Dream_Distill_Data` (`train[:-256]`) | 122,178 | 104,908 math rows + 17,270 code rows. Excluded `train[-256:]` so held-out val loss (`train[-128:]`) stays strictly disjoint. |
| Self-distilled stock `JetLM/SDAR-1.7B-Chat` on `openai/gsm8k` (`train`) | 5,852 | Generated over all 7,473 unique GSM8K train problems (disjoint from GSM8K `test[:200]`) using batched greedy decode (`k=0`, `B=4`, `tau=0.85`, `0.19 s/example` on A100). Only verified correct answers (`accept=1.0`, 5,852/7,473 = 78.3%) were mixed in (~4.6% of total). |
| **Total v2 training set** | **128,030** | **0** math/GSM8K rows missing `\boxed{}` after cleaning. |

**Dream cleaner breakdown (`finetune_train_inputs_v2_manifest.json`):**
- `27,907` math rows already boxed
- `72,587` math rows tail-rewritten to end in `\boxed{...}`
- `4,414` math rows fallback-appended with `\boxed{...}`
- `17,270` code rows left unchanged (no boxed prompt added)
- All math prompts unified to end with: `Please reason step by step, and put your final answer within \boxed{}.`

*(Note: `data.py` was updated to parse local `.jsonl` files line-by-line via `json.loads` because HuggingFace `load_dataset("json")` rejected mixed schemas where GSM8K rows carry `source_index` / `gsm8k_index` and Dream rows do not.)*

---

## 3. Two-Phase Training Recipe & Run Details (v2)

### Schedule (`--schedule v2`)
- **Phase A — Translator Warmup (300 steps):**
  - **Trainable:** `input_fusion` (`lr=1e-3`, weight decay `0.0`) + loop layers `14..19` (`lr=5e-5`, weight decay `0.01` on matrices, `0.0` on norms/biases). Prelude (`0..13`), Coda (`20..27`), embeddings, and `lm_head` **frozen**.
  - **Depths:** `k ∈ {1, 2, 3}` (3 microbatches of 16 → effective batch size `48`, 14,400 example looks).
  - **Warmup / Schedule:** 5% linear warmup + cosine decay to 0.
- **Phase B — Full Unfrozen Fine-Tune (1,600 steps):**
  - **Trainable:** full model (`lr=1.5e-5` on backbone + loop layers, `lr=2e-4` on `input_fusion`).
  - **State carry:** AdamW moments (`exp_avg`, `exp_avg_sq`) carried from Phase A to Phase B by parameter identity; fresh cosine schedule for the 1,600-step horizon.
  - **Depths:** `k ∈ {0, 1, 2, 3}` (4 microbatches of 16 → effective batch size `64`, 102,400 example looks).
- **Total budget:** 1,900 optimizer steps = **116,800 example looks** (<1 pass over the 128,030-row dataset, no repetition).
- **Shared settings:** `--block-lengths 4 8 16 32`, `--max-seq-len 512`, `--micro-batch-size 16`, `--bf16`, `--master-fp32`, `--gradient-checkpointing`, AdamW `betas=(0.9, 0.95)`, `eps=1e-8`, `--save-every 400`, rolling full-state `checkpoint-resume` + phase-end checkpoints with optimizer/scheduler state.

### Training Speed Optimization: Windowed Length Grouping
- `LengthGroupedBatchSampler` (`src/sdar_dloop/train.py`) shuffles the dataset, sorts inside windows of 64 batches (`1,024` rows), forms microbatches of 16, and shuffles the resulting batches.
- **Effect:** reduced mean longest sequence per microbatch from ~366 tokens (random) to **259 tokens** without changing the learning signal on real tokens (padding past a sequence's own block has label `-100` and is masked out) and without skipping long scratchwork rows.
- **Measured A100 pace:** Phase A ran at **~4.4 s/step** (22m 03s total); Phase B ran at **~7.4 s/step** (3h 17m 52s total). Total wall time from successful launch (`2026-12-07T07:28:11Z`) to completion + auto-stop (`2026-12-07T11:14:44Z`): **3h 46m 33s** (~$8.30 at $2.19/hr, down from the pre-grouping ~6h / ~$13 estimate).

### Exact Launch Command Used
```sh
python3 -u -m sdar_dloop.train \
  --schedule v2 \
  --dataset-name /workspace/results/finetune_train_inputs_v2.jsonl \
  --model-name-or-path JetLM/SDAR-1.7B-Chat \
  --loop-start 14 --loop-end 20 --max-extra-loops 3 \
  --block-lengths 4 8 16 32 --max-seq-len 512 \
  --effective-batch-size 64 --micro-batch-size 16 \
  --bf16 --master-fp32 --gradient-checkpointing \
  --log-every 10 --save-every 400 \
  --output-dir /workspace/checkpoints/sdar_1.7b_dloop_v2
```

### Training Trajectory (`results/v2_a100/training_log.json`)

| Global Step | Phase | Phase Step | Loss | `loss_k0` | `loss_k1` | `loss_k2` | `loss_k3` | `loss_b4` | `loss_b16` | `loss_b32` | `rho_spec_D` | Elapsed |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | A | 10 / 300 | 1.6817 | — | 1.7799 | 1.6669 | 1.5982 | 1.0278 | 2.0108 | 2.2870 | 0.50176 | 0m 45s |
| 100 | A | 100 / 300 | 0.7858 | — | 0.7837 | 0.8097 | 0.7639 | 0.4622 | 0.8562 | 1.1848 | 0.51851 | 7m 04s |
| 200 | A | 200 / 300 | 0.7096 | — | 0.7479 | 0.7098 | 0.6711 | 0.3888 | 0.7958 | 1.0847 | 0.52332 | 14m 44s |
| 300 | A | 300 / 300 | 0.6450 | — | 0.6782 | 0.6582 | 0.5986 | 0.3717 | 0.7914 | 0.9344 | 0.52307 | 22m 04s |
| 310 | B | 10 / 1600 | 0.6629 | 0.6795 | 0.6744 | 0.6756 | 0.6222 | 0.3781 | 0.7699 | 0.9942 | 0.52307 | 24m 17s |
| 700 | B | 400 / 1600 | 0.5192 | 0.6259 | 0.4738 | 0.4463 | 0.5307 | 0.2567 | 0.5840 | 0.7962 | 0.52305 | 1h 11m 57s |
| 1100 | B | 800 / 1600 | 0.4912 | 0.5218 | 0.4584 | 0.4531 | 0.5314 | 0.2729 | 0.5932 | 0.7083 | 0.52669 | 2h 01m 34s |
| 1500 | B | 1200 / 1600 | 0.4119 | 0.4362 | 0.4158 | 0.4005 | 0.3952 | 0.2326 | 0.5155 | 0.5778 | 0.52754 | 2h 51m 03s |
| 1900 | B | 1600 / 1600 | 0.4687 | 0.5455 | 0.4540 | 0.4200 | 0.4553 | 0.2198 | 0.4758 | 0.7633 | 0.52742 | 3h 40m 53s |

---

## 4. Evaluation Harness & Inference Speedup

### Matrix Evaluated
Matches the Orin baseline & handoff contract:
- **Task:** `openai/gsm8k` (`test[:200]`), temperature `0.0` (greedy), `max_new_tokens=256`, `remasking_strategy=dloop_dynamic`, `confidence_threshold=0.85`
- **Grid:** `block_lengths ∈ {4, 8, 16, 32}` × `extra_loops ∈ {0, 1, 2, 3, 4}` (20 generation settings = 4,000 answers per checkpoint)
- **Held-out validation loss:** exact masked-token cross-entropy on `Zigeng/dParallel_Dream_Distill_Data` (`train[-128:]`) across all 20 `(B, k)` cells with identical deterministic masks per `B`.

### Fast Batched Eval Optimization
Serial evaluation on the A100 ran at ~36.7 tokens/sec (~3.0 s/answer, projected ~7h / ~$15 for both checkpoints). Mid-run (after Phase A had saved 13/20 settings), the decoder was upgraded and resumed via `--resume`:
1. **`StaticBlockKVCache`** (`src/sdar_dloop/modeling_sdar_dloop.py`): pre-allocated KV tensors updated in place, removing per-step `torch.cat` copies across all 28 layers.
2. **Precomputed RoPE + GPU-resident counters + Flash SDPA** (`src/sdar_dloop/generate.py`).
3. **Remainder-aligned, length-sorted batching** (`decode_batch_size=64` in `src/sdar_dloop/eval.py`): groups prompts by `prompt_len % block_length` so left-padding is always a whole number of blocks (masked from real queries with unshifted position IDs).
- **Parity check (`Phase A, B=4, k=0`):** serial `51.0%` (`102/200`, `111.36` tok, `54.49` steps, `13.06` flips) vs. batched `52.0%` (`104/200`, `111.50` tok, `54.47` steps, `13.05` flips); `float32` unit test `test_batched_decode_matches_single_row` passes bit-for-bit identically.
- **Throughput & cost:** Phase B peaked at **710.8 tokens/sec** (`0.254 s/answer` at `B=4, k=0`) and finished all 20 settings + val loss in **47m 45s**. Total billed cost for pod `hrvvmrq05m9z6g` (including serial Phase A portion + fast resumed completion of Phase A & full Phase B): **$4.44** across 2h 01m.

---

## 5. Full Evaluation Results

### 5.1 Parcae Input Fusion Diagnostics

| Model | `rho_spec_D` | `min_D` | `mean_D` | `mean_delta` |
|---|---:|---:|---:|---:|
| Stock `SDAR-1.7B-Chat` (init) | 0.50039 | 0.50039 | 0.50039 | 0.49967 |
| v1 400-step (Orin) | 0.50069 | 0.49914 | 0.49985 | 0.50011 |
| **v2 Phase A (step 300)** | **0.52307** | **0.47585** | **0.49838** | **0.49979** |
| **v2 Phase B (step 1900)** | **0.52742** | **0.46464** | **0.49506** | **0.50124** |

### 5.2 GSM8K Accuracy Comparison (200 test examples, `tau = 0.85`)

| B | k | Stock | v1 400-step | v2 Phase A | v2 Phase B |
|---|---|---:|---:|---:|---:|
| 4 | 0 | 67.5% (135) | 61.0% (122) | 51.0% (102) | **70.5% (141)** |
| 4 | 1 | — | 61.0% (122) | 19.5% (39) | 67.0% (134) |
| 4 | 2 | — | 65.0% (130) | 0.0% (0) | 63.0% (126) |
| 4 | 3 | — | 66.0% (132) | 0.5% (1) | 65.5% (131) |
| 4 | 4 | — | 62.0% (124) | 3.5% (7) | 64.5% (129) |
| 8 | 0 | 53.0% (106) | 57.5% (115) | 51.5% (103) | **67.5% (135)** |
| 8 | 1 | — | 55.5% (111) | 4.5% (9) | 65.5% (131) |
| 8 | 2 | — | 59.0% (118) | 1.0% (2) | 67.0% (134) |
| 8 | 3 | — | 55.5% (111) | 0.5% (1) | 67.0% (134) |
| 8 | 4 | — | 52.5% (105) | 2.0% (4) | 65.5% (131) |
| 16 | 0 | 49.0% (98) | 58.5% (117) | 40.5% (81) | 62.0% (124) |
| 16 | 1 | — | 60.5% (121) | 0.0% (0) | 67.0% (134) |
| 16 | 2 | — | 56.0% (112) | 0.5% (1) | **69.0% (138)** |
| 16 | 3 | — | 48.0% (96) | 1.5% (3) | 63.5% (127) |
| 16 | 4 | — | 51.0% (102) | 3.5% (7) | 63.5% (127) |
| 32 | 0 | 50.0% (100) | 58.0% (116) | 37.0% (74) | **68.5% (137)** |
| 32 | 1 | — | 54.5% (109) | 1.0% (2) | 65.5% (131) |
| 32 | 2 | — | 49.5% (99) | 0.0% (0) | **68.5% (137)** |
| 32 | 3 | — | 51.0% (102) | 0.0% (0) | 65.5% (131) |
| 32 | 4 | — | 47.0% (94) | 0.0% (0) | 60.0% (120) |

### 5.3 Full v2 Phase B Metrics (`tau = 0.85`)

| B | k | Acc (%) | Correct | Mean Tok | Steps | Flips | `TPF_raw` | `TPF_adj` | `TPF_all_adj` | Long-Traj Acc (>32) | A100 tok/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0 | **70.5** | 141/200 | 180.5 | 85.1 | 19.6 | 2.122 | 2.122 | 1.389 | 70.05% | 710.8 |
| 4 | 1 | 67.0 | 134/200 | 181.1 | 83.7 | 17.9 | 2.164 | 1.782 | 1.235 | 66.83% | 626.6 |
| 4 | 2 | 63.0 | 126/200 | 182.6 | 85.6 | 18.4 | 2.133 | 1.493 | 1.089 | 62.81% | 541.9 |
| 4 | 3 | 65.5 | 131/200 | 182.0 | 86.9 | 18.9 | 2.093 | 1.274 | 0.968 | 65.33% | 482.0 |
| 4 | 4 | 64.5 | 129/200 | 182.9 | 87.4 | 19.2 | 2.093 | 1.127 | 0.880 | 64.14% | 433.9 |
| 8 | 0 | **67.5** | 135/200 | 181.7 | 73.9 | 60.8 | 2.459 | 2.459 | 1.882 | 65.43% | 502.8 |
| 8 | 1 | 65.5 | 131/200 | 182.5 | 72.2 | 54.4 | 2.528 | 2.082 | 1.653 | 63.30% | 430.0 |
| 8 | 2 | 67.0 | 134/200 | 181.5 | 72.7 | 53.5 | 2.496 | 1.747 | 1.435 | 65.43% | 364.3 |
| 8 | 3 | 67.0 | 134/200 | 178.9 | 73.5 | 53.5 | 2.436 | 1.483 | 1.251 | 65.08% | 321.0 |
| 8 | 4 | 65.5 | 131/200 | 180.1 | 74.4 | 54.3 | 2.420 | 1.303 | 1.121 | 63.49% | 285.3 |
| 16 | 0 | 62.0 | 124/200 | 181.7 | 70.6 | 176.2 | 2.572 | 2.572 | 2.218 | 60.11% | 343.3 |
| 16 | 1 | 67.0 | 134/200 | 179.8 | 68.0 | 152.9 | 2.643 | 2.177 | 1.917 | 64.71% | 287.5 |
| 16 | 2 | **69.0** | 138/200 | 175.9 | 67.7 | 144.5 | 2.597 | 1.818 | 1.633 | 66.84% | 242.8 |
| 16 | 3 | 63.5 | 127/200 | 176.0 | 68.6 | 141.7 | 2.565 | 1.561 | 1.423 | 61.17% | 208.5 |
| 16 | 4 | 63.5 | 127/200 | 178.3 | 70.7 | 144.7 | 2.520 | 1.357 | 1.251 | 61.38% | 185.9 |
| 32 | 0 | **68.5** | 137/200 | 180.1 | 67.4 | 359.1 | 2.672 | **2.672** | 2.467 | 66.67% | 230.3 |
| 32 | 1 | 65.5 | 131/200 | 178.1 | 64.5 | 329.2 | 2.761 | 2.274 | 2.124 | 62.84% | 194.4 |
| 32 | 2 | **68.5** | 137/200 | 174.6 | 66.4 | 323.1 | 2.628 | 1.840 | 1.740 | 66.30% | 157.4 |
| 32 | 3 | 65.5 | 131/200 | 175.3 | 67.0 | 321.0 | 2.616 | 1.593 | 1.517 | 62.84% | 134.3 |
| 32 | 4 | 60.0 | 120/200 | 177.8 | 69.4 | 328.1 | 2.562 | 1.380 | 1.323 | 57.53% | 119.4 |

### 5.4 Phase B vs. Stock Baseline (`k = 0`)

| B | Stock Acc | Phase B Acc | Delta | Stock Steps | Phase B Steps | Stock Flips | Phase B Flips | Stock `TPF_adj` | Phase B `TPF_adj` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 67.5% | **70.5%** | +3.0 | 101.6 | 85.1 | 26.1 | 19.6 | 1.959 | **2.122** |
| 8 | 53.0% | **67.5%** | +14.5 | 95.9 | 73.9 | 92.4 | 60.8 | 2.100 | **2.459** |
| 16 | 49.0% | **62.0%** | +13.0 | 96.3 | 70.6 | 266.8 | 176.2 | 2.085 | **2.572** |
| 32 | 50.0% | **68.5%** | +18.5 | 110.7 | 67.4 | 629.0 | 359.1 | 1.967 | **2.672** |

### 5.5 Held-Out Masked Cross-Entropy Validation Loss (`train[-128:]`, lower is better)

| B | k | Stock | v1 400-step | v2 Phase A | v2 Phase B |
|---|---|---:|---:|---:|---:|
| 4 | 0 | 1.43356 | 0.31130 | 0.42371 | **0.25652** |
| 4 | 1 | — | 0.30656 | 0.39648 | **0.25054** |
| 4 | 2 | — | 0.31675 | 0.40167 | **0.25399** |
| 4 | 3 | — | 0.32950 | 0.40931 | **0.25869** |
| 4 | 4 | — | 0.34238 | 0.41760 | **0.26279** |
| 8 | 0 | 2.29839 | 0.50767 | 0.65748 | **0.42808** |
| 8 | 1 | — | 0.49010 | 0.60025 | **0.40199** |
| 8 | 2 | — | 0.49950 | 0.60454 | **0.40222** |
| 8 | 3 | — | 0.51790 | 0.61543 | **0.40879** |
| 8 | 4 | — | 0.53814 | 0.62808 | **0.41713** |
| 16 | 0 | 2.62774 | 0.75660 | 0.93833 | **0.62542** |
| 16 | 1 | — | 0.71383 | 0.82995 | **0.56944** |
| 16 | 2 | — | 0.71627 | 0.81841 | **0.55662** |
| 16 | 3 | — | 0.73050 | 0.82277 | **0.55614** |
| 16 | 4 | — | 0.74711 | 0.83382 | **0.56118** |
| 32 | 0 | 2.86083 | 0.92425 | 1.19533 | **0.79255** |
| 32 | 1 | — | 0.87256 | 1.06533 | **0.72529** |
| 32 | 2 | — | 0.87260 | 1.04577 | **0.71239** |
| 32 | 3 | — | 0.88592 | 1.04793 | **0.71295** |
| 32 | 4 | — | 0.90569 | 1.05952 | **0.72138** |

### 5.6 Handoff Success Criteria Scorecard (v2 Phase B)

| Criterion | Status | Summary |
|---|---|---|
| 1a. Val loss `L(B, k=1) < L(B, k=0)` | **PASS (4/4)** | Lower at every block length `B ∈ {4, 8, 16, 32}`. |
| 1b. Val loss `L(B, k=2) <= L(B, k=1)` | **PARTIAL (2/4)** | Passes at `B=16` (`0.557 < 0.569`, and `k=3` drops further to `0.556`) and `B=32` (`0.712 < 0.725`). Slightly higher at `B=4` (`0.254 vs 0.251`) and flat at `B=8` (`0.40222 vs 0.40199`). |
| 2. Contractive `D` (`rho_spec(D) ∈ (0, 1)`) & unseen `k=4` stability | **PASS** | `rho_spec_D = 0.52742`; `k=4` GSM8K holds `64.5 / 65.5 / 63.5 / 60.0%` with zero collapse. |
| 3. GSM8K accuracy, steps, flips & long-trajectory accuracy | **PASS** | Beats stock `k=0` on accuracy, denoising steps, and flips at every `B`. Extra loops deliver the clearest win at `B=16`: accuracy rises `62.0% → 67.0% (k=1) → 69.0% (k=2)`, steps drop `70.6 → 67.7`, flips drop `176.2 → 144.5`, long-traj accuracy rises `60.1% → 66.8%`. |
| 4. Accuracy vs. `TPF_adj` Pareto frontier | **PASS (overall); mixed on `k>0`** | Phase B `B=4 k=0` (`70.5%`, `TPF_adj=2.122`) and `B=32 k=0` (`68.5%`, `TPF_adj=2.672`) both strictly dominate stock `B=4 k=0` (`67.5%`, `TPF_adj=1.959`). Extra loops improve accuracy at `B=16` (`69.0%` at `k=2`), while `k=0` sits highest on the adjusted-TPF frontier. |

---

## 6. Why Phase A Collapsed on Generation (and Why Phase B Fixed It)

- **Frozen readout mismatch:** Phase A trained only `input_fusion` and middle layers `14..19` on `k ∈ {1, 2, 3}`, leaving the Prelude (`0..13`), Coda (`20..27`), and `lm_head` frozen and never training on `k=0`.
- **Teacher-forced vs. free generation:** During masked-token validation, most tokens in the sequence are already visible, so Phase A's updated middle layers lowered validation loss cleanly across `k=0 → k=1`. During free GSM8K generation from an all-mask block at threshold `0.85`, the looped hidden states shifted outside the distribution the frozen Coda and `lm_head` expected.
- **Immediate EOS collapse:** At `k ≥ 1`, the frozen readout's highest-confidence prediction became the end-of-sequence token (`<|im_end|>`), causing Phase A to emit only **1.0–9.5 tokens** on average and stop immediately (`0–4.5%` accuracy at `k ≥ 1`, except `19.5%` at `B=4, k=1`). Even at `k=0`, editing the shared loop layers degraded accuracy from `67.5%` to `51.0%`.
- **Phase B recovery:** Unfreezing the entire model and training jointly on `k ∈ {0, 1, 2, 3}` aligned the Coda and `lm_head` with the looped representations, restoring ~175–183-token CoT solutions and pushing accuracy to `62.0–70.5%` across the matrix.

---

## 7. Artifact & Log Locations

### Runpod Persistent Network Volume
- **Volume ID:** `zu0433rmhp`
- **Volume Name:** `sdar-dloop-vol` (100 GB, Data Center `US-MD-1`, mounted at `/workspace` on pods in `US-MD-1`)
- **Note:** The volume is persistent and independent of pods. Mount it at `/workspace` on any new `US-MD-1` GPU or CPU pod to access the weights, datasets, or logs.

| Artifact on Volume `zu0433rmhp` (`/workspace/...`) | Description |
|---|---|
| `/workspace/checkpoints/sdar_1.7b_dloop_v2/train.log` | Full v2 Phase A + Phase B training stdout/stderr log |
| `/workspace/checkpoints/sdar_1.7b_dloop_v2/training_log.json` | Structured per-10-step training metrics (losses by `k` and `B`, LRs, grad norm, `rho_spec_D`) |
| `/workspace/checkpoints/sdar_1.7b_dloop_v2/final/` | Final Phase B model weights, tokenizer, `trainer_state.json`, `training_log.json` (no optimizer) |
| `/workspace/checkpoints/sdar_1.7b_dloop_v2/checkpoint-phase-a/` | Phase A end checkpoint (step 300, weights + optimizer) |
| `/workspace/checkpoints/sdar_1.7b_dloop_v2/checkpoint-phase-b/` | Phase B end checkpoint (step 1900, weights + optimizer) |
| `/workspace/checkpoints/sdar_1.7b_dloop_v2/checkpoint-resume/` | Rolling full AdamW + scheduler resume checkpoint |
| `/workspace/checkpoints/sdar_1.7b_dloop_v2/checkpoint-b-{400,800,1200}/` | Phase B intermediate weights-only snapshots |
| `/workspace/results/dloop_v2_eval_driver.log` | Full Phase A + Phase B eval stdout/stderr log (including fast-batch resume) |
| `/workspace/results/dloop_v2_phase_a_tau085.json` | Full Phase A GSM8K (200 examples × 20 settings) + val loss JSON |
| `/workspace/results/dloop_v2_phase_b_tau085.json` | Full Phase B GSM8K (200 examples × 20 settings) + val loss JSON |
| `/workspace/results/finetune_train_inputs_v2.jsonl` | 128,030-row v2 training mixture |
| `/workspace/results/finetune_train_inputs_v2_manifest.json` | Cleaning & mix counts manifest |
| `/workspace/results/a100_selfdistill/fast.jsonl` | Raw 7,473 stock GSM8K-train generations (`5,852` correct) |
| `/workspace/sdar_dloop/scripts/launch_v2.sh` | Training launch + auto-stop wrapper |
| `/workspace/sdar_dloop/scripts/launch_v2_eval_fast.sh` | Batched resumable eval + auto-stop wrapper |
| `/workspace/sdar_dloop/scripts/stop_pod.py` | Self-stop GraphQL helper |
| `/workspace/hf_cache/` | Cached `JetLM/SDAR-1.7B-Chat`, `openai/gsm8k`, `Zigeng/dParallel_Dream_Distill_Data` |

### Runpod Pod History (for Reference)
- `uh7e8kl76834s3` (`sdar-dloop-selfdistill`, `EXITED`): A100 used for GSM8K self-distillation and v2 Phase A+B training.
- `hrvvmrq05m9z6g` (`sdar-dloop-eval-v2`, `EXITED`): A100 used for Phase A and Phase B evals ($4.44 total billed; auto-stopped on completion).
- Temporary CPU reader pods (`vky3viezjbb6oc`, `fag7azcs29xs83`) were terminated immediately after pulling logs/JSONs.

### Local Mac Copies (`/Users/adeshpande/Desktop/sdar_dloop/`)
- `results/v2_a100/train.log`
- `results/v2_a100/training_log.json`
- `results/v2_a100/final/trainer_state.json`
- `results/v2_a100/dloop_v2_eval_driver.log`
- `results/v2_a100/dloop_v2_phase_a_tau085.json`
- `results/v2_a100/dloop_v2_phase_b_tau085.json`
- Earlier baselines for comparison: `results/baseline_sdar_1.7b.json` (stock), `results/dloop_400_orin.json` (v1 400-step)
