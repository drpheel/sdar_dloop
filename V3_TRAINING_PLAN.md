# V3 training plan

Step 1 is a decode-only change. It has been measured on the Jetson Orin AGX against the Phase B checkpoint (fusion gate 0.527). The scores are in `results/v3_step1_gsm8k_tau085.json`. Steps 2–4 are a short extra training phase on that same checkpoint. They do not repeat the 1,900-step v2 run. Compare step 1 against the Orin no-extra-look column below, not against the A100 table: the Orin has no flash attention, and its no-extra-look scores are already 140, 128, 123, and 132 rather than 141, 135, 124, and 137.

## Why an extra look is not strictly better today

On 200 GSM8K problems the extra look helps only in the middle block size, and even there it still breaks answers it used to get right.

| Block | No extra look | One extra look, every step | Only when the first look is unsure |
| --- | --- | --- | --- |
| 4 | 141 | 134 (+12 / −19) | 132 (+9 / −18) |
| 8 | 135 | 131 (+15 / −19) | 123 (+13 / −25) |
| 16 | 124 | 134 (+21 / −11) | 136 (+21 / −9) |
| 32 | 137 | 131 (+22 / −28) | 140 (+21 / −18) |

The gains and losses are counted on the same 200 problems. A plus is an answer the extra look repairs. A minus is an answer it breaks. At every block size the extra look breaks some previously correct answers. That is why the score is not strictly higher.

Two causes showed up in the logs and in the four-question Orin probe:

1. When a step is unsure, the second look replaces the guess for every blank in the chunk, including blanks the first look was already sure about, and including blanks where the second look is less sure than the first.
2. Training never shows the first look and the second look the same blank. The model is trained to fill a randomly scattered mask. It is never told to leave a correct first guess alone.

## Step 1 — keep a second look only when it is surer

No new training. On a triggered step:

- Keep any blank whose first-look confidence is already at or above 0.85.
- On the remaining blanks, take the second look’s word only when its confidence is strictly higher than the first look’s.
- If the second look is not surer, keep the first look.

The decision to run the second look at all stays the current rule: run it when the first look cannot fill the commit quota at 0.85.

The Orin eval is in `results/v3_step1_gsm8k_tau085.json`. Same 200 GSM8K test problems, greedy, 256 new tokens, threshold 0.85. A plus is an answer repaired versus the Orin no-extra-look run. A minus is an answer that run got right and the second look got wrong.

| Block | No extra look | Old rule: always take the second look | Keep the second look only if it is surer |
| --- | --- | --- | --- |
| 4 | 140 | 132 (+8 / −16) | 137 (+9 / −12) |
| 8 | 128 | 123 (+18 / −23) | 126 (+14 / −16) |
| 16 | 123 | 134 (+23 / −12) | 132 (+17 / −8) |
| 32 | 132 | 134 (+24 / −22) | 136 (+23 / −19) |

Step 1 is not strictly better. At block sizes 4 and 8 the new rule still breaks more answers than it repairs. It does less damage than the old rule there (137 vs 132, and 126 vs 123) and it is the best of the three at block size 32 (136). At block size 16 it is still well above no extra look (132 vs 123) but a bit below the old rule (134), because it gave back 6 repairs while also avoiding 4 breaks. A more confident wrong word can still replace a less confident right one. That is what steps 2–4 train against.

The pass log shows the rule did what it says. Across every block size the new rule took a less-sure word 0 times. The old rule did that 4,275, 6,939, 12,158, and 23,137 times. The new rule refused the second look on 4,389, 6,835, 12,181, and 22,831 blanks. Accepted blanks gained only about 0.06 to 0.08 confidence on average, and most of those accepts kept the same word: at block size 4 only 855 of 5,665 accepts changed the word. The “leave a blank alone if the first look is already at 0.85” clause almost never fired (0 such blanks at block sizes 4 and 8, 50 at 16, 452 at 32), because the second look only runs when the first look has not already filled its commit quota at 0.85. The second look ran on about 26% to 29% of steps.

Each second look also records, per problem and in the setting summary, how many blanks were already sure and left alone, how many were reconsidered, how many were accepted because the second look was strictly surer, how many were refused because it was not, how many were taken even though confidence fell (the old overwrite rule only), how many accepted blanks actually changed word, and the average confidence gain on accepted blanks. The keep-if-surer rule is behaving only if the “taken even though confidence fell” count is zero.

Two speedups are exact and are used for the scored run: the output layer is applied only to blanks, and finished rows in a batch are skipped. Packing the attention and MLP projections into single matrix multiplies, and the CUDA RMSNorm kernel, are the same math on paper but not the same rounding in bf16. On a 4-answer check (two questions, overwrite and keep-if-surer, 48 new tokens, block size 16) that packed path changed 1 of the 4 answers. The scored eval therefore stays on the reference layer math. Mixed-length batches of 64 are exact: a local test checks that a batch of different prompt lengths matches one-at-a-time generation.

## Step 2 — punish a second look that gets worse

Add a phase C on the Phase B checkpoint. Each optimizer step runs the same masked example twice, at k=0 and k=1, and keeps both gold-token log probabilities on the masked positions.

Loss on those positions:

`CE(k=1) + mean(relu(log p_gold(k=0) − log p_gold(k=1)))`

The first term still teaches the second look to name the right word. The second term is zero when the second look is at least as sure of the right word as the first look, and positive when it gets worse. There is no incentive to change a first look that was already right.

Weight each masked position by how unsure the first look was: `1 − p_max(k=0)`, normalized so the weights in the batch sum to one. Blanks the first look already had near 1.0 then barely move the gradient.

Run k=0 and k=1 on the same tokens. Do not assign them to different microbatches the way v2 does.

## Step 3 — rewrite only the blanks

During the extra loop, positions that are already filled in the current block keep the hidden state from the first pass. The loop still reads them as context. It does not recompute their representations. Finished earlier blocks stay as they are today: their keys and values are the first-pass cache and are not updated.

This matches the probe result that filled and blank positions inside one block move by about the same amount. Training step 2 and the decode rule in step 1 both use this forward.

## Step 4 — practice on the mask pattern used at test time

Replace the scattered `t ~ U(0.05, 1)` corruption for phase C with the pattern decode actually sees:

- Earlier response blocks are fully visible.
- The current block shows a committed prefix and a fully masked tail. The prefix length is drawn uniformly from 0 up to the block length, so the model sees an empty tail and a nearly finished tail.
- Block length is still sampled from 4, 8, 16, and 32.

Keep the v2 prompt text and the boxed-answer instruction. Start phase C from the chat Phase B checkpoint. If the in-progress block-32 run beats that checkpoint on this same 200-problem harness, start from that checkpoint instead. Do not start a fresh Phase A. The fusion gate is already trained (0.527 on the chat run).

## Phase C schedule

| | |
| --- | --- |
| Steps | 400 |
| Effective batch | 64 (4 microbatches of 16) |
| Looks per step | the same 16 sequences at k=0 and k=1, so 128 forwards |
| Backbone learning rate | 1e-5 |
| Loop learning rate | 1e-5 |
| Fusion learning rate | 1e-4 |
| Warmup | 5% of the 400 steps, then cosine |
| Optimizer | AdamW carried over from Phase B, betas (0.9, 0.95), weight decay 0.01 on matrices, 0 on the fusion gate |
| Sequence length | 512 |
| Precision | bf16 activations, fp32 master weights, gradient checkpointing |
| Save | every 100 steps, plus `final` |

400 steps is about a quarter of Phase B. On the A100 that was roughly 50 minutes. This run is on the Orin instead, because a step there is about 40 seconds and 400 steps is about 5 hours. The microbatch is 8 rather than 16 so the step fits in the shared 61 GB. The optimizer starts fresh from the Phase B weights. The Adam moments from the A100 run were not copied. Checkpoints land in `/mnt/nvme/sdar_probe/checkpoints/phase_c` every 100 steps. Stop early if the paired gold-logprob gap `log p(k=1) − log p(k=0)` on the held-out 128 rows is no longer rising and GSM8K at block 16 has not improved for two checkpoints.

## What to measure after phase C

Same 200-problem harness as v2 and as the step 1 Orin run. Report, for block sizes 4, 8, 16, and 32:

- no extra look
- one extra look on every step
- second look only when unsure, with the keep-if-surer rule

The run is a success only if each of those is at least as high as the Phase B number in the table above, and at least one block size is strictly higher. Also report how many previously correct answers the new rule breaks. Strictly better means that count goes to zero, or the repairs exceed the breaks at every block size. Higher average accuracy with a new set of broken problems is not the goal.

## Phase C result on the Orin

The 400-step run finished and was scored on the same 200 problems (`results/v3_phase_c_gsm8k_tau085.json`). It is not a success. Every answer ran to the 256-token cap. This morning the same checkpoint stopped around 180 tokens. Right answers out of 200:

| Block | No extra look | One extra look, every step | Always take the unsure second look | Keep it only if surer |
| --- | --- | --- | --- | --- |
| 4 | 136 (was 140) | 136 | 139 (was 132) | 136 (was 137) |
| 8 | 127 (was 128) | 130 | 122 (was 123) | 124 (was 126) |
| 16 | 121 (was 123) | 122 | 121 (was 134) | 123 (was 132) |
| 32 | 110 (was 132) | 128 | 116 (was 134) | 119 (was 136) |

Against this morning's no-extra-look answers, training repaired 19 and broke 23 at block 4, and repaired 18 and broke 40 at block 32. The keep-if-surer rule still took a less-sure word 0 times. That rule did not recover the answers the training lost.
