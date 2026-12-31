# Parcae-SDAR

A looping block-diffusion model, that only loops when the model is unsure.

## What this experiment is

[SDAR](https://arxiv.org/abs/2510.06303) writes text in blocks. Inside a block it fills many tokens at once, then keeps the ones it is confident about and rewrites the rest. [dLoop](https://arxiv.org/abs/2611.26275) asks a different question: when a step is uncertain, can a short stretch of layers run again, in latent space, before the model commits?

We wanted to try that idea on `JetLM/SDAR-1.7B-Chat-b32` without retraining the whole network. The backbone stays frozen. A rank-32 LoRA on the middle six layers (14 through 19) is allowed to revise a step, and only when that step's confidence falls below 0.90. Parcae is the mix that starts this second look. It begins as almost a copy of what the frozen model already believed: 0.05 of the loop state and 0.95 of the anchor from the layers below. That near-copy matters. A 50/50 mix, before any training, costs about 11 GSM8K points. During training the Parcae gate stays put (`D` remains 0.050). The LoRA and the input fusion learn.

The interesting part is the split. Most of the model never changes. Depth is spent only on the uncertain denoising steps, and the second pass starts from a place the original model already trusted.

Backbone probe64 SHA256 `fac1a29ca61415d3dcd9675d`. Full backbone SHA256 `5c0de8985f8251103586c1a1`.

## Methods

The network is split the way dLoop splits it. Layers 0–13 are the prelude. They run once and produce an anchor. Layers 14–19 are the shared loop, six layers with a LoRA on every attention and MLP projection (42 modules, about 7.5 million parameters). Layers 20–27 are the coda. They run after the loop and are frozen. Extra passes do not write into the cached keys and values, so the cache stays on the original pass.

An extra pass happens only when a block position is still under the 0.90 confidence threshold, and at most two extra passes are available. Parcae blends the loop hidden state with the prelude anchor at the start of that pass, using the near-copy initialization above.

Training is on-policy GRPO on the GSM8K training split (7,473 problems). Each step samples 16 problems and 8 completions each. The reward is 1 for a correct `\boxed{}` answer, with a 0.2 penalty if the completion never stops. Advantages are normalized per completion, so a wrong answer that happens to trigger more loop steps cannot dominate the update. The loop run uses a learning rate of `2e-5` for the first 25 steps and `1.5e-5` for the next 25, with a KL weight of `0.04`. The reported checkpoint is step 50.

Two controls use the same 42 LoRA modules on the ordinary pass, with no extra loop. One uses the loop's learning rate and KL weight. The other raises the learning rate to `2e-4` and lowers the KL weight to `0.005`, which is what it takes for that ordinary-pass LoRA to move.

## Performance

Every number below uses one harness. Block length 32, 32 denoising steps, `low_confidence_dynamic` remasking, confidence threshold 0.90, up to 2,000 new tokens, temperature 1.0, top-p 1.0, top-k 0, three samples, strict `\boxed{}` grading, seed 42. The headline is avg@3: the mean accuracy across all three samples on all 1,319 GSM8K test problems. The training questions and the test questions overlap on none of those 1,319. Training only peeks at the first 200 test problems as a check. The gain on the other 1,119 is larger than the gain on those 200 (+4.6 points versus +2.0).

| Model | GSM8K avg@3 | any@3 | Mean tokens | Latency |
|---|---:|---:|---:|---:|
| Frozen model | 71.90% | 86.73% | 247.8 | 0.31 s |
| Ordinary-pass LoRA, loop's optimizer, step 50 | 70.66% | 86.20% | 246.9 | 0.34 s |
| Ordinary-pass LoRA, higher learning rate, step 50 | 73.19% | 86.96% | 261.3 | 0.69 s |
| Parcae-SDAR, step 25 | 74.70% | 86.88% | 217.1 | 0.55 s |
| Parcae-SDAR, step 50 | **76.12%** | **88.25%** | **212.8** | **0.54 s** |
| Parcae-SDAR, step 75 | 76.24% | 87.64% | 202.3 | 0.53 s |
| Step 50, random loop, p=0.4622 | 73.49% | 87.49% | 226.8 | 0.63 s |
| Step 50, always loop, k=2 | 74.65% | 86.58% | 200.9 | 0.45 s |

Step 50 is the checkpoint to cite. Step 75 lands in the same place: the paired GSM8K difference is +0.13 points (z = 0.19). At step 50 the loop fires on 46% of denoising steps, about 0.88 extra passes per step. Raw tokens per forward move from 2.51 on the frozen model to 2.19. Counting the extra forwards, tokens per model call are 1.52.

The last two rows use the same step-50 weights and the same harness. Remasking stays at 0.90. Only the extra-pass start rule changes. The random run starts an extra pass with probability 0.4622, the trigger rate of the reported step-50 run. It fired on 46.19% of denoising steps and averaged 0.66 extra passes per step, below the 0.88 of the 0.90 trigger, because a randomly chosen step often stopped after one extra pass. The always-loop run turns the trigger off and takes two extra passes on every step. Draws for the random run were 72.71%, 75.06%, and 72.71%. Draws for the always-loop run were 74.53%, 74.07%, and 75.36%. Those two latency figures come from two different A100 pods, so they are not a same-machine comparison with the 0.54 s step-50 time.

McNemar's test pairs the step-50 loop with the trained ordinary-pass LoRA (73.19%) on the same 1,319 problems, and keeps only the problems where they disagree. Solving a problem at least once is a tie: 77 disagreements go to the loop and 60 to the ordinary-pass LoRA (exact p = 0.17). The loop pulls ahead when the bar is consistency. At least two of three draws correct: 118 versus 85 (p = 0.024). All three draws correct: 203 versus 137 (p = 0.00041).

The GSM8K gain did not generalize to MATH-500. At the step-50 checkpoint the loop scores 49.73% avg@3 there, level with the frozen model's 49.93%.

JSON for each GSM8K row is in `results/b32_gsm8k/`. The weights are on Hugging Face:

- [Parcae-SDAR, step 25](https://huggingface.co/ameyades/parcae-sdar-b32-gsm8k-step25)
- [Parcae-SDAR, step 50](https://huggingface.co/ameyades/parcae-sdar-b32-gsm8k-step50)
- [Parcae-SDAR, step 75](https://huggingface.co/ameyades/parcae-sdar-b32-gsm8k-step75)
- [ordinary-pass LoRA, loop's optimizer](https://huggingface.co/ameyades/sdar-dloop-b32-gsm8k-unlooped-matched-step50)
- [ordinary-pass LoRA, higher learning rate, step 25](https://huggingface.co/ameyades/sdar-dloop-b32-gsm8k-unlooped-tuned-step25)
- [ordinary-pass LoRA, higher learning rate, step 50](https://huggingface.co/ameyades/sdar-dloop-b32-gsm8k-unlooped-tuned-step50)

The folder `checkpoint-step-25` in the step-50 repo is step 25 of the second training stage, which is global step 50.

## Potential advantages and tradeoffs

The loop spends fewer tokens. Mean length falls from 248 to 213, and both the middle and the tail of the length distribution get shorter. The model is buying accuracy with selective depth: a second look on the steps it is unsure about, and a shorter finished answer.

That second look costs wall-clock time. Latency goes from 0.31 seconds to 0.54 seconds per sample, because each triggered step is another forward through the top of the network.

The ordinary-pass LoRA shows the other side of editing the only pass. With the loop's optimizer it stays on the frozen model. With a larger step size it reaches 73.19%, and its longest answers run into the 2,000-token cap. The loop keeps the original pass, including the decision to stop, and puts the new capacity on the uncertain steps.

## Key takeaways

A Parcae loop is a potentially viable way to fine-tune a block-diffusion model. The backbone stays frozen, and a small LoRA learns only on a second latent pass that runs when a denoising step is uncertain.

On GSM8K, that is worth 4.2 points of avg@3 at step 50, from 71.90% to 76.12%, with the same harness as the frozen model. The same LoRA on the ordinary pass, with the loop's learning rate and KL weight, stays next to the frozen model at 70.66%. Raising that ordinary-pass learning rate to `2e-4` and cutting the KL weight to `0.005` lets the LoRA train, and it reaches 73.19%. Parcae-SDAR at 76.12% is still ahead of that trained control. McNemar's test on those two models finds a tie on solving a problem at least once, and a real lead for Parcae-SDAR on solving it in two or three of the three draws. The LoRA and the input fusion learn. The loop is the mechanism that applies it, and only on the uncertain steps.

Parcae-SDAR also answers in fewer tokens, 248 down to 213. The cost is latency, 0.31 seconds to 0.54 seconds, because the extra pass is another forward. The GSM8K gain did not carry over to MATH-500, where step 50 stays level with the frozen model at about 50% avg@3.

The same step-50 weights score 73.49% avg@3 when the extra pass starts at random, and 74.65% when every denoising step takes two extra passes. Both stay below the 76.12% of the 0.90 trigger. The random run matched the 46% trigger rate and spent fewer extra passes, 0.66 per step against 0.88.

## Next steps

The step-50 weights have now been scored with a random extra-pass start and with the trigger turned off at a cap of two passes. Both scored below the 0.90 trigger. The random run matched the trigger rate and spent fewer extra passes than the reported run, so a closer compute match would raise that random probability until extra passes per step sit near 0.88. The pass count is still only partly tested: a cap of one extra pass, and a cap above two, have not been run.

The GSM8K gain also stopped at the edge of the training distribution. A next training run should mix in harder problems, including MATH, and give the stop penalty a horizon long enough that the model practices ending an answer past 512 tokens. The step-50 checkpoint is the right place to start from.

On the inference side, the open question is how to keep the second look and pay less for it. The loop already skips confident steps. Fusing those extra passes, triggering them less often, or caching more of the frozen pass would be how the 0.54 second latency moves back toward the frozen model's 0.31 seconds.

## Run a model

Parcae-SDAR is not a stock Hugging Face `generate()` model. Decoding is block diffusion, and the loop turns on inside this repository. The checkpoints on Hugging Face are the weights. This package is the engine. A single sample needs a GPU with about 8 GB of memory. bfloat16 is the dtype used in the reported runs.

The commands below are Parcae-SDAR step 50, with the same decoding choices as the GSM8K harness: block 32, the uncertainty trigger, at most two extra passes, threshold 0.90, and `low_confidence_dynamic`. Temperature 0 writes one greedy answer. Temperature 1.0 is what the three reported samples used. For an ordinary-pass LoRA checkpoint, drop `--adaptive-loop` and set `--num-extra-loops 0`. The checkpoint config already applies that LoRA on the first pass.

### Locally

Install PyTorch for your CUDA version from [pytorch.org](https://pytorch.org/get-started/locally/), then:

```bash
git clone https://github.com/drpheel/sdar_dloop.git
cd sdar_dloop
pip install -e .

python -m sdar_dloop.generate \
  --model-dir ameyades/parcae-sdar-b32-gsm8k-step50 \
  --num-extra-loops 2 \
  --adaptive-loop \
  --block-length 32 \
  --denoising-steps 32 \
  --confidence-threshold 0.90 \
  --strategy low_confidence_dynamic \
  --max-new-tokens 512 \
  --temperature 0 \
  --device cuda
```

The first run downloads the checkpoint from Hugging Face. A login is only needed if the download is rate limited: `huggingface-cli login`. CPU works for a short prompt if you pass `--device cpu --dtype float32`. It is slow.

### Docker, on any GPU machine

The image contains the engine, not the weights. Build it once, then run it wherever Docker can see a GPU. That includes a local machine, RunPod, Lambda, Vast, or another cloud VM. The host needs [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) so `--gpus all` reaches the card.

```bash
docker build -t parcae-sdar .

docker run --gpus all parcae-sdar \
  --model-dir ameyades/parcae-sdar-b32-gsm8k-step50 \
  --num-extra-loops 2 \
  --adaptive-loop \
  --block-length 32 \
  --denoising-steps 32 \
  --confidence-threshold 0.90 \
  --strategy low_confidence_dynamic \
  --max-new-tokens 512 \
  --temperature 0 \
  --device cuda
```

Swap the `--model-dir` value for any other checkpoint in the table. Add `--prompt "..."` to ask a different question.

## Code

- `src/sdar_dloop/` — model, block-diffusion generation, GRPO (`grpo.py`), and eval
- `tests/test_sdar_dloop.py` — backbone hash, GRPO replay, and the ordinary-pass LoRA gradient
- `results/b32_gsm8k/` — harness JSON and training logs for the table above

Local checkpoints and `*.safetensors` are gitignored.
