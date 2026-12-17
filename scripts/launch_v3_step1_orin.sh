#!/bin/bash
# GSM8K test[:200] for v3 step 1 on the Jetson Orin AGX.
# Compares k=0, adaptive overwrite, and adaptive monotone on the Phase B checkpoint.
set -u
export HF_HOME=/mnt/nvme/sdar_dloop/hf_cache
export HF_HUB_ENABLE_HF_TRANSFER=0
export PYTHONPATH=/mnt/nvme/sdar_probe/src
export PYTHONUNBUFFERED=1

OUT=/mnt/nvme/sdar_probe/results/v3_step1_gsm8k_tau085.json
mkdir -p /mnt/nvme/sdar_probe/results

python3 - << 'PY'
import torch
from transformers import AutoTokenizer
from sdar_dloop.modeling_sdar_dloop import SDARDLoopForCausalLM
from sdar_dloop.generate import dloop_block_diffusion_generate

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
device = torch.device("cuda")
tok = AutoTokenizer.from_pretrained("/mnt/nvme/sdar_probe/tokenizer", trust_remote_code=True)
model = SDARDLoopForCausalLM.from_sdar_pretrained(
    "/mnt/nvme/sdar_probe/ckpt", torch_dtype=torch.bfloat16
).to(device).eval()
questions = [
    "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?",
    "Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?",
]
prompts = []
for question in questions:
    text = question + "\nPlease reason step by step, and put your final answer within \\boxed{}."
    chat = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
    prompts.append(tok(chat, return_tensors="pt", add_special_tokens=False)["input_ids"])

def run_all():
    outs = []
    for ids in prompts:
        for rule in ("overwrite", "monotone"):
            res = dloop_block_diffusion_generate(
                model, ids.to(device), num_extra_loops=1, max_new_tokens=48,
                block_length=16, confidence_threshold=0.85, adaptive_loop=True,
                adaptive_accept_rule=rule,
            )
            outs.append(tuple(res.generated_ids))
    return outs

ref = run_all()
model.optimize_for_inference()
opt = run_all()
n_diff = sum(a != b for a, b in zip(ref, opt))
print(f"PARITY diffs={n_diff}/{len(ref)}", flush=True)
open("/tmp/v3_use_opt", "w").write("0" if n_diff else "1")
PY

OPT_FLAG=""
if [ "$(cat /tmp/v3_use_opt)" = "1" ]; then
  OPT_FLAG="--optimize-inference"
  echo "USING_LOSSLESS_OPT"
else
  echo "OPT_CHANGED_TOKENS using exact path"
fi

COMMON=(
  python3 -u -m sdar_dloop.eval
  --model-dir /mnt/nvme/sdar_probe/ckpt
  --tokenizer-dir /mnt/nvme/sdar_probe/tokenizer
  --task gsm8k
  --max-samples 200
  --block-lengths 4 8 16 32
  --thresholds 0.85
  --max-new-tokens 256
  --decode-batch-size 64
  --strategy dloop_dynamic
  --output-json "$OUT"
  --resume
)
if [ -n "$OPT_FLAG" ]; then
  COMMON+=("$OPT_FLAG")
fi

"${COMMON[@]}" --extra-loops 0
"${COMMON[@]}" --extra-loops 1 --adaptive-loop --adaptive-accept-rule overwrite
"${COMMON[@]}" --extra-loops 1 --adaptive-loop --adaptive-accept-rule monotone
echo ALL_DONE
