# SDAR + dLoop

Post-training for [SDAR](https://arxiv.org/abs/2510.06303) block diffusion: freeze `JetLM/SDAR-1.7B-Chat-b32` and train a small loop adapter with on-policy GRPO. The adapter is a rank-32 LoRA on layers 14–19. It runs only on an extra latent pass, and only when a block-denoising step is uncertain. The pass-0 backbone stays frozen.

Parcae’s mix gate is initialized near the frozen model, `0.05` of the loop state plus `0.95` of the anchor. It does not move during training (`D` stays `0.050`). A 50/50 mix at step 0 costs about 11 GSM8K points. The learned weights are the loop LoRA.

Backbone probe64 SHA256 `fac1a29ca61415d3dcd9675d`. Full backbone SHA256 `5c0de8985f8251103586c1a1`.

## Takeaway

Freezing the backbone and training a small LoRA only on uncertain recurrent steps is a post-training option, and it does not behave like the same LoRA applied on the ordinary pass.

Under the loop’s learning rate (`2e-5`, then `1.5e-5`) and KL weight (`0.04`), that unlooped LoRA never leaves the frozen model. GSM8K stays at 70.66% against the frozen 71.90%, while the loop reaches 76.12%. Raising the unlooped learning rate to `2e-4` and cutting the KL weight to `0.005` does train it, to 73.19%, still behind the loop. That run is also the one whose longest answers hit the 2,000-token eval cap. Training capped generation at 512 tokens, and the stop penalty almost never fired.

## GSM8K, block 32

Official harness for every number below: block 32, 32 denoising steps, `low_confidence_dynamic`, threshold 0.90, 2,000 new tokens, temperature 1.0, top-p 1.0, top-k 0, 3 samples, strict `\boxed{}`, seed 42. The headline is avg@3 on all 1,319 GSM8K test problems. Train and test questions overlap on 0 of 1,319. The training loop only sees the first 200 test problems as a check; the gain on the other 1,119 is larger than the gain on those 200.

| Model | GSM8K avg@3 | any@3 | MATH-500 avg@3 |
|---|---:|---:|---:|
| Frozen k=0 | 71.90% | 86.73% | 49.93% |
| Unlooped LoRA, same optimizer as the loop, step 50 | 70.66% | 86.20% | 48.67% |
| Unlooped LoRA, learning rate `2e-4`, KL weight `0.005`, step 50 | 73.19% | 86.96% | — |
| Looped GRPO, step 25 | 74.70% | 86.88% | — |
| Looped GRPO, step 50 | **76.12%** | **88.25%** | **49.73%** |
| Looped GRPO, step 75 | 76.24% | 87.64% | 48.40% |

Step 50 is the checkpoint to report. Step 75 is tied with it on GSM8K avg@3 (paired difference +0.13 points, z = 0.19). McNemar on the loop versus the trained unlooped LoRA: any@3 is a tie (77 vs 60 disagreements, exact p = 0.17). The loop wins problems solved on at least 2 of 3 draws (118 vs 85, p = 0.024) and problems solved on all 3 draws (203 vs 137, p = 0.00041).

JSON for each row is in `results/b32_gsm8k/`. Weights are not in git. They are on Hugging Face under `ameyades/`:

- [loop step 25](https://huggingface.co/ameyades/sdar-dloop-b32-gsm8k-loop-step25)
- [loop step 50](https://huggingface.co/ameyades/sdar-dloop-b32-gsm8k-loop-step50)
- [loop step 75](https://huggingface.co/ameyades/sdar-dloop-b32-gsm8k-loop-step75)
- [unlooped, matched optimizer](https://huggingface.co/ameyades/sdar-dloop-b32-gsm8k-unlooped-matched-step50)
- [unlooped, higher learning rate, step 25](https://huggingface.co/ameyades/sdar-dloop-b32-gsm8k-unlooped-tuned-step25)
- [unlooped, higher learning rate, step 50](https://huggingface.co/ameyades/sdar-dloop-b32-gsm8k-unlooped-tuned-step50)

`checkpoint-step-25` inside the step-50 repo is step 25 of the second training stage, which is global step 50.

## Layout

- `src/sdar_dloop/` — model, block-diffusion generation, GRPO (`grpo.py`), eval
- `tests/test_sdar_dloop.py` — backbone hash, GRPO replay, unlooped LoRA gradient
- `results/b32_gsm8k/` — official-harness JSON and training logs for the table above
- `GSM8K_B32_EXPERIMENT_PLAN.md`, `B32_GRPO_PLAN_AND_POSTMORTEM.md`, `EXPERIMENT_STATUS_AND_HANDOFF.md` — how the runs were set up

Local checkpoints, the raw volume dump, and `*.safetensors` are gitignored.
