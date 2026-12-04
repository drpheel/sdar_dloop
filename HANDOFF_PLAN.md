# SDAR-1.7B-Chat + dLoop (`arXiv:2611.26275`) — Checkpoint & Execution Handoff Guide

This document checkpoints all completed implementation work, infrastructure state, cost-saving hardware topology, exact commands, and success criteria so any coding agent (e.g., Grok or Gemini Neon) can resume immediately and complete the GPU training + multi-block-size benchmark run cleanly.

---

## 1. Current Checkpoint Status (What Is Already Done)

### Codebase (`100%` Implemented & Verified Locally)
All source modules and tests live in `/Users/adeshpande/Desktop/sdar_dloop` and pass **`11/11` pytest tests** (`.venv/bin/pytest -q`) with **zero linter errors**:

- `pyproject.toml`: Package metadata and CLI entrypoints (`sdar-dloop-train`, `sdar-dloop-generate`, `sdar-dloop-eval`).
- `src/sdar_dloop/configuration_sdar_dloop.py`:
  - `SDARDLoopConfig` matching `JetLM/SDAR-1.7B-Chat` (`28` layers, `hidden_size=2048`, `intermediate_size=6144`, `16` Q heads / `8` KV heads, `head_dim=128`, `vocab_size=151936`, `mask_token_id=151669`).
  - Prelude-Loop-Coda split: `loop_start=14` (Prelude `0..13`), `loop_end=20` (6-layer shared Loop Block `14..19`), Coda `20..27`, `max_extra_loops=3` (\(k \in \{0, 1, 2, 3\}\)).
- `src/sdar_dloop/modeling_sdar_dloop.py`:
  - `ParcaeInputFusion`: Exact contractive Prelude-anchored input fusion
    \[I_\phi(H, E) = H D + \delta \odot (E B), \quad \delta = \operatorname{softplus}(b) > 0, \quad D = \operatorname{Diag}(\exp[-\delta \odot \exp(a)]) \in (0, 1)^d\]
    initialized to exact \(0.5 H + 0.5 E\) (`a_i = ln(2 ln 2)`, `b_i = ln(e^0.5 - 1)`, `B = I_d`). `B` carries `_is_parcae_proj = True` so Hugging Face `PreTrainedModel._init_weights` preserves `I_d` instead of overwriting with Gaussian noise.
  - **Exact Training-vs-Inference Alignment**: Finalized/clean blocks always commit pass-0 KV (`store_kv=True` forces `k=0`). During dual-stream `[x_clean, x_noisy]` training (`dual_stream_seq_len=L`), clean tokens run pass `0` only while extra loops `j = 1..k` refine the noisy stream against pass-0 clean KV + pass-`j` noisy KV — verified bit-for-bit identical (`atol=1e-5`) to cached block-diffusion inference across `k = 0..4`.
  - **CUDA Mixed-Precision Readiness**: `SDARRMSNorm`, `apply_rotary_pos_emb`, `SDARAttention`, and `ParcaeInputFusion` explicitly preserve activation/KV dtypes when `master_fp32=True` is combined with `torch.amp.autocast("cuda", dtype=torch.bfloat16)` and gradient checkpointing.
- `src/sdar_dloop/data.py`:
  - Loads `Zigeng/dParallel_Dream_Distill_Data` (`122,434` math + code trajectories, 41 MB), applies `SDAR-1.7B-Chat`'s Qwen3 chat template preserving exact prompt boundaries (`labels = -100` on prompt), and applies per-block masking \(t_b \sim U(0.05, 1.0)\) on response blocks for arbitrary diffusion block lengths \(B \in \{4, 8, 16, 32\}\).
- `src/sdar_dloop/train.py`:
  - Full-parameter Multi-Depth + Multi-Block SFT (`effective_batch_size=64`, `micro_batch_size=16`, `grad_accum_steps=4`).
  - Supports `--block-lengths 4 8 16 32`: pairs `k_depth = micro_idx % 4` with `b_len = block_lengths[(global_step + k_depth) % 4]` in a **4x4 Latin square** so every optimizer update averages across all 4 depths \(k \in \{0, 1, 2, 3\}\) AND all 4 diffusion block sizes \(B \in \{4, 8, 16, 32\}\).
  - Defaults `--dataset-split "train[:-256]"` so `train[-128:]` stays strictly unseen for validation loss checks.
- `src/sdar_dloop/generate.py`:
  - Confidence-aware looped block-diffusion decoding (`dloop_dynamic`) with expanding candidate frontier window \(W_t \subseteq U_t\) when `block_length > 8` (`B = 16, 32`), confidence threshold \(C_t(i) \ge \tau\), minimum-progress fallback \(m_t = \lceil |U_t| / s_t \rceil\), and candidate top-1 flip counting.
- `src/sdar_dloop/eval.py`:
  - Supports `--block-lengths 4 8 16 32`, `--extra-loops 0 1 2 3 4`, `--thresholds 0.85 0.75`, `--eval-val-loss` (held-out masked token CE on identical masks from `train[-128:]`), and incremental JSON saving after every `(B, tau, k)` run.

> **Important Constraint**: Do **NOT** edit `/Users/adeshpande/.cursor/plans/dloop_for_sdar-1.7b-chat_b62efb0e.plan.md` (user requested leaving that plan file untouched).

---

## 2. Live Infrastructure & Available Hardware

### A. Local Edge GPU (`$0.00/hr` — Use to Save Cloud GPU Spend!)
- **SSH Target**: `ameyades@ubuntu.local` (passwordless SSH `ssh -o BatchMode=yes ameyades@ubuntu.local` is already working from this Mac).
- **Hardware**: **NVIDIA Jetson AGX Orin 64GB** (`59 GiB` free unified RAM, Ampere SM 8.7 with native `bfloat16` + CUDA).
- **Fast Storage**: `/mnt/nvme` has **`551 GB` free** NVMe space — store repo, HF cache (`/mnt/nvme/sdar_dloop/hf_cache`), and checkpoints here (NOT on `/`, which only has 28 GB free).
- **Pre-installed Python Environment (`/usr/bin/python3`, Python 3.10)**:
  - `torch 2.5.0a0+872d972e41.nv24.08` (`torch.cuda.is_available() == True`, device `Orin`)
  - `transformers 4.57.6`, `datasets 2.16.1`, `accelerate 1.14.0`, `safetensors 0.8.0`, `sympy 1.13.1`, `tqdm 4.70.0`
- **CRITICAL JETSON RULE**: **NEVER** run `pip install torch` or `pip install -e .` *without* `--no-deps` on `ameyades@ubuntu.local`! Doing so would overwrite NVIDIA's custom JetPack CUDA `torch` wheel with a CPU-only PyPI wheel. Always install our package with:
  ```bash
  python3 -m pip install --user --no-deps -e .
  ```

### B. Runpod Cloud State (`user-runpod` MCP)
- **Account Balance**: `$120.58` (`PREPAID`).
- **Network Volume ALREADY Created (Mount This — Do NOT Create a Second Volume!)**:
  - **ID**: `zu0433rmhp`
  - **Name**: `sdar-dloop-vol`
  - **Data Center**: `US-MD-1` (Secure Cloud)
  - **Size / Type**: `100 GB` `STANDARD` (`~$0.0096/hr` / `~$7.00/month` until deleted)
- **GPU Pod Currently Running**: **NONE (`$0.00/hr`)**.
  - Last catalog read showed `NVIDIA A100-SXM4-80GB` at **`$2.19/hr`** Secure Cloud with `MEDIUM` availability in `US-MD-1` (`cudaVersions: ["13.2"]`), matching official template `runpod-torch-v280` (`runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`).
- **Out-of-Scope Existing Resource (NEVER TOUCH)**:
  - Pod `carla_sim` (`id: "s392hahecptbvr"`, `EXITED` in `US-MO-2`) was NOT created in this project. Never start, stop, modify, or terminate it.
- **Confirmed Post-Run Policy**:
  - **Stop** the training Pod (`pod-action` `{"action": "stop"}`) immediately after pulling checkpoints/results; **keep** Network Volume `zu0433rmhp`.

---

## 3. Step-by-Step Execution Plan for the Resuming Agent

### Mandatory Runpod MCP Hygiene (First Step in a New Session)
Before calling any Runpod tool in a new chat:
1. Call `GetDynamicTools` for namespace `user-runpod` (and `cursor` for `AwaitShell` / `TodoWrite`).
2. Call `read-guide` with `{"id": "runpod-mcp"}` and `{"id": "runpod-pod-deploy"}`.
3. Call `describe-tool` with `{"name": "create-pod"}`.
4. Call `list-gpu-types` with `{"include": ["AVAILABILITY"], "product": ["POD"], "cloud": "SECURE", "minCudaVersion": "12.8", "count": 1}` and verify `NVIDIA A100-SXM4-80GB` (or fallback `NVIDIA A100 80GB PCIe` / `NVIDIA H100 80GB HBM3` / `NVIDIA L40S`) has stock in **`US-MD-1`** (where volume `zu0433rmhp` lives).

---

### Step 1 — Free CUDA Pre-Flight & Stock Baseline Offload on Jetson AGX Orin (`$0.00/hr`)
Run this **first** (before starting Runpod `$2.19/hr` billing) to verify CUDA execution on real Ampere hardware and offload the entire stock `JetLM/SDAR-1.7B-Chat` baseline across `B in {4, 8, 16, 32}` for free:

1. **Sync repo & run CUDA `bfloat16` + `master_fp32` smoke test on Jetson Orin AGX**:
   ```bash
   ssh -o BatchMode=yes ameyades@ubuntu.local 'mkdir -p /mnt/nvme/sdar_dloop/hf_cache /mnt/nvme/sdar_dloop/results /mnt/nvme/sdar_dloop/checkpoints'
   rsync -az --exclude '.venv' --exclude '.git' --exclude '__pycache__' --exclude '.pytest_cache' --exclude '*.egg-info' --exclude 'checkpoints' /Users/adeshpande/Desktop/sdar_dloop/ ameyades@ubuntu.local:/mnt/nvme/sdar_dloop/
   ssh -o BatchMode=yes ameyades@ubuntu.local 'cd /mnt/nvme/sdar_dloop && python3 -m pip install --user --no-deps -e . && PYTHONPATH=/mnt/nvme/sdar_dloop/src python3 -m pytest -q'
   ```
   Also run a quick 5-second `cuda` AMP forward/backward + `dloop_block_diffusion_generate` one-liner on `ameyades@ubuntu.local` to confirm `enable_gqa=True` and `autocast("cuda", dtype=torch.bfloat16)` pass on CUDA.

2. **Start stock `JetLM/SDAR-1.7B-Chat` (`k=0`) multi-block baseline in background on Jetson Orin AGX**:
   ```bash
   ssh -o BatchMode=yes ameyades@ubuntu.local 'nohup env HF_HOME=/mnt/nvme/sdar_dloop/hf_cache PYTHONPATH=/mnt/nvme/sdar_dloop/src python3 -u -m sdar_dloop.eval \
     --model-dir JetLM/SDAR-1.7B-Chat \
     --task gsm8k \
     --max-samples 200 \
     --block-lengths 4 8 16 32 \
     --extra-loops 0 \
     --thresholds 0.85 0.75 \
     --eval-val-loss \
     --output-json /mnt/nvme/sdar_dloop/results/baseline_sdar_1.7b.json \
     > /mnt/nvme/sdar_dloop/results/baseline_eval.log 2>&1 < /dev/null &'
   ```
   *(Verify with `ps aux` / `head -n 20 /mnt/nvme/sdar_dloop/results/baseline_eval.log` that it started cleanly; it will finish completely free while Runpod trains!)*

---

### Step 2 — Provision Runpod `NVIDIA A100-SXM4-80GB` Pod in `US-MD-1` (`$2.19/hr`)
1. Confirm `NVIDIA A100-SXM4-80GB` has stock in `US-MD-1` from `list-gpu-types` (`$2.19/hr`) and `list-public-templates` confirms `runpod-torch-v280` (`runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`).
2. Call `create-pod` (`user-runpod`) with **both** SSH keys (`ameyades-runpod-emc` + local Mac `~/.ssh/id_ed25519.pub`) so local Mac `ssh -i ~/.ssh/id_ed25519` connects directly:
   ```json
   {
     "body": {
       "name": "sdar-dloop-train",
       "cloud": "SECURE",
       "dataCenterIds": ["US-MD-1"],
       "templateId": "runpod-torch-v280",
       "image": "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404",
       "gpu": {
         "id": "NVIDIA A100-SXM4-80GB",
         "count": 1,
         "minCudaVersion": "12.8"
       },
       "disk": 40,
       "mounts": {
         "network": [
           {
             "volumeId": "zu0433rmhp",
             "path": "/workspace"
           }
         ]
       },
       "ports": ["22/tcp"],
       "startSsh": true,
       "startJupyter": false,
       "env": {
         "HF_HOME": "/workspace/hf_cache",
         "PUBLIC_KEY": "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIPjZrwMneUwXSTuRQKOf57Bz/zBB00kxucfWkr27fDk8 ameyades-runpod-emc\nssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIGhQYkGo8Ln7KLqfeI8Hqn9zDOmtPcQtjO1npMHc4b5J ameyades94@gmail.com"
       }
     }
   }
   ```
3. Poll `get-pod` (using `AwaitShell` with 20–30s waits between reads — never `sleep` in shell) until `status == "RUNNING"` and `ssh.direct` (`ssh root@<PUBLIC_IP> -p <SSH_PORT>`) is populated.

---

### Step 3 — Run 400-Step Multi-Depth + Multi-Block SFT on Runpod A100 (~38 min, `~$1.40`)
1. **Sync repo & install lightweight Python deps on the A100 Pod**:
   ```bash
   rsync -az -e "ssh -i ~/.ssh/id_ed25519 -p <SSH_PORT> -o StrictHostKeyChecking=accept-new" \
     --exclude '.venv' --exclude '.git' --exclude '__pycache__' --exclude '.pytest_cache' --exclude 'checkpoints' \
     /Users/adeshpande/Desktop/sdar_dloop/ root@<PUBLIC_IP>:/workspace/sdar_dloop/

   ssh -i ~/.ssh/id_ed25519 -p <SSH_PORT> root@<PUBLIC_IP> '
     mkdir -p /workspace/hf_cache /workspace/checkpoints /workspace/results &&
     cd /workspace/sdar_dloop &&
     pip install -q "transformers>=4.51.0,<5.0.0" "datasets>=2.19.0" accelerate safetensors sympy tqdm &&
     pip install -q --no-deps -e .
   '
   ```
2. **Launch Multi-Depth (`k in {0, 1, 2, 3}`) + Multi-Block (`B in {4, 8, 16, 32}`) SFT**:
   ```bash
   ssh -i ~/.ssh/id_ed25519 -p <SSH_PORT> root@<PUBLIC_IP> '
     export HF_HOME=/workspace/hf_cache
     cd /workspace/sdar_dloop
     nohup python -u -m sdar_dloop.train \
       --model-name-or-path JetLM/SDAR-1.7B-Chat \
       --dataset-name Zigeng/dParallel_Dream_Distill_Data \
       --dataset-split "train[:-256]" \
       --loop-start 14 \
       --loop-end 20 \
       --max-extra-loops 3 \
       --default-extra-loops 1 \
       --block-lengths 4 8 16 32 \
       --max-seq-len 512 \
       --effective-batch-size 64 \
       --micro-batch-size 16 \
       --max-steps 400 \
       --lr 2e-5 \
       --weight-decay 0.01 \
       --warmup-ratio 0.05 \
       --bf16 \
       --master-fp32 \
       --gradient-checkpointing \
       --log-every 10 \
       --save-every 200 \
       --output-dir /workspace/checkpoints/sdar_1.7b_dloop_400 \
       > /workspace/results/train_400.log 2>&1 < /dev/null &
   '
   ```
   *(Note: If you ever fall back to a 48 GB GPU like L40S/A40 due to stock, change `--micro-batch-size 16` to `--micro-batch-size 8` — `grad_accum_steps = 64 // 8 = 8` is still a multiple of 4 depths!)*
3. Monitor `/workspace/results/train_400.log` and `/workspace/checkpoints/sdar_1.7b_dloop_400/training_log.json` periodically until `[train] Saving final checkpoint to /workspace/checkpoints/sdar_1.7b_dloop_400/final...` finishes.

---

### Step 4 — Evaluate Trained Checkpoint Across `B in {4, 8, 16, 32}` & `k in {0, 1, 2, 3, 4}`, Pull Artifacts, & Stop A100 Pod!

You have two ways to split evaluation depending on whether Jetson Orin AGX has finished its baseline run:

#### Recommended Hybrid Split (~15–18 min on A100 = `~$0.60`, Total Runpod Cost `~$2.00`):
1. **On Runpod A100**: Run intrinsic held-out `--eval-val-loss` across all `B in {4, 8, 16, 32}` \(\times\) `k in {0, 1, 2, 3, 4}` (`~25s`), PLUS generative GSM8K (`--max-samples 200`) across `B in {4, 8, 16, 32}` and `k in {0, 1, 2, 3, 4}` at `tau = 0.85` (~15 min total on A100's 2 TB/s HBM2e!):
   ```bash
   ssh -i ~/.ssh/id_ed25519 -p <SSH_PORT> root@<PUBLIC_IP> '
     export HF_HOME=/workspace/hf_cache
     cd /workspace/sdar_dloop
     python -u -m sdar_dloop.eval \
       --model-dir /workspace/checkpoints/sdar_1.7b_dloop_400/final \
       --task gsm8k \
       --max-samples 200 \
       --block-lengths 4 8 16 32 \
       --extra-loops 0 1 2 3 4 \
       --thresholds 0.85 \
       --eval-val-loss \
       --output-json /workspace/results/dloop_400_tau085_all_blocks.json
   '
   ```
2. **Simultaneously (or right after stopping the A100 Pod for `$0/hr`!)**, if you want extra threshold sweeps (`--thresholds 0.75`) or edge-GPU latency benchmarks on Jetson AGX Orin:
   - Pull `/workspace/checkpoints/sdar_1.7b_dloop_400/training_log.json` and `/workspace/results/*.json` to `/Users/adeshpande/Desktop/sdar_dloop/results/`.
   - Optionally sync `/workspace/checkpoints/sdar_1.7b_dloop_400/final/` (3.4 GB) to `ameyades@ubuntu.local:/mnt/nvme/sdar_dloop/checkpoints/sdar_1.7b_dloop_400_final/` so Jetson Orin AGX can run `--thresholds 0.75` Pareto sweeps or MATH-500 at **`$0.00/hr`** after the A100 Pod is stopped!
3. **IMMEDIATELY STOP THE RUNPOD A100 POD** once A100 jobs are pulled:
   - Call `pod-action` (`user-runpod`) with `{"id": "<POD_ID>", "body": {"action": "stop"}}`.
   - **Mandatory verification**: Call `get-pod` (`{"id": "<POD_ID>"}`) and confirm `status == "EXITED"` so `$2.19/hr` GPU compute billing has definitively ended!
   - Confirm Network Volume `zu0433rmhp` (`sdar-dloop-vol`) remains intact (`~$7.00/month`).
4. Pull `/mnt/nvme/sdar_dloop/results/baseline_sdar_1.7b.json` (and any additional Orin eval JSONs) back to `/Users/adeshpande/Desktop/sdar_dloop/results/` on the Mac.

---

## 4. What Counts as "Success" (Report Against All 4 Checks)

When summarizing the final experimental results for the user, evaluate against these four concrete checks across **all four diffusion block lengths `B in {4, 8, 16, 32}`**:

1. **Intrinsic Multi-Depth Denoising Gain (`val_loss` across `B in {4, 8, 16, 32}`)**:
   - On identical held-out masked blocks (`Zigeng/dParallel_Dream_Distill_Data` `train[-128:]`), check whether \(\mathcal{L}_{\text{val}}(B, k=1) < \mathcal{L}_{\text{val}}(B, k=0)\) and \(\mathcal{L}_{\text{val}}(B, k=2) \le \mathcal{L}_{\text{val}}(B, k=1)\) for each \(B \in \{4, 8, 16, 32\}\).
2. **Contractive Stability & Unseen Depth Extrapolation (`k = 4`)**:
   - Verify \(\rho_{\text{spec}}(D) = \max_i D_{ii} \in (0, 1)\) in `fusion_diagnostics` / `training_log.json`, and verify unseen inference depth \(k = 4\) (never trained) does **not** collapse in GSM8K accuracy across \(B \in \{4, 8, 16, 32\}\).
3. **Accuracy Lift & Reduced Candidate Flips (`k = 1, 2` vs. `k = 0` & Stock Baseline)**:
   - Compare GSM8K-CoT `accuracy_pct`, `mean_flips`, `mean_denoising_steps`, and `long_trajectory_acc_pct` for \(k \in \{1, 2\}\) vs. \(k = 0\) (and vs. stock `JetLM/SDAR-1.7B-Chat` `k = 0`) at each block size \(B \in \{4, 8, 16, 32\}\). Expect the accuracy gap over stock `SDAR-1.7B-Chat` (`B=4`-trained) and `k=0` to grow at wider diffusion blocks (`B = 8, 16, 32`).
4. **Accuracy vs. `TPF_adj` Pareto Scaling Across `B in {4, 8, 16, 32}`**:
   - Report `tpf_raw`, `tpf_adj = tpf_raw / (1 + 6k / 28)`, `tokens_per_sec`, and `accuracy_pct` across `B = 4, 8, 16, 32`:
     - At `B = 4` (`TPF_raw <= 4`): `k = 1` improves accuracy over `k = 0` while maintaining `TPF_adj > 1.0`.
     - At `B = 8, 16, 32`: larger diffusion blocks unlock higher `TPF_adj`, while recurrent loops `k = 1, 2` preserve multi-token coordination accuracy that `k = 0` loses under wide parallel commitment.
