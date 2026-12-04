"""Benchmark evaluation harness (GSM8K-CoT & MATH-500) reporting Accuracy and Adjusted TPF."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import sympy
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer, GenerationConfig

from .data import BlockDiffusionCollator, SDARBlockDiffusionDataset
from .generate import dloop_block_diffusion_generate
from .modeling_sdar_dloop import SDARDLoopForCausalLM


def extract_last_boxed(text: str) -> Optional[str]:
    """Extract the content of the last `\\boxed{...}` span, handling nested braces."""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        idx_fbox = text.rfind("\\fbox{")
        if idx_fbox < 0:
            return None
        start = idx_fbox + len("\\fbox{")
    else:
        start = idx + len("\\boxed{")

    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
        pos += 1
    if depth == 0:
        return text[start : pos - 1].strip()
    return None


def extract_gsm8k_gold(answer_field: str) -> str:
    if "####" in answer_field:
        return answer_field.split("####")[-1].strip().replace(",", "")
    return answer_field.strip().replace(",", "")


_NUM_RE = re.compile(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?")


def _to_float(val: str) -> Optional[float]:
    cleaned = val.strip().replace(",", "").replace("$", "").replace("%", "").strip()
    cleaned = re.sub(r"\\text\{[^}]*\}", "", cleaned).strip()
    if "/" in cleaned and not cleaned.startswith("\\"):
        parts = cleaned.split("/")
        if len(parts) == 2:
            try:
                denom = float(parts[1])
                return float(parts[0]) / denom if denom != 0 else None
            except ValueError:
                pass
    m_frac = re.fullmatch(r"\\d?frac\{([+-]?\d+(?:\.\d+)?)\}\{([+-]?\d+(?:\.\d+)?)\}", cleaned)
    if m_frac:
        denom = float(m_frac.group(2))
        return float(m_frac.group(1)) / denom if denom != 0 else None
    try:
        return float(cleaned)
    except ValueError:
        m = _NUM_RE.search(cleaned)
        if m:
            tok = m.group(0).replace(",", "")
            if "/" in tok:
                a, b = tok.split("/", 1)
                return float(a) / float(b) if float(b) != 0 else None
            return float(tok)
        return None


def extract_gsm8k_pred(generated_text: str) -> Optional[str]:
    # Strip <think>...</think> if present before searching fallback numbers
    visible = generated_text.split("</think>")[-1] if "</think>" in generated_text else generated_text
    boxed = extract_last_boxed(visible)
    if boxed is not None:
        return boxed
    if "####" in visible:
        after = visible.split("####")[-1].strip()
        m = _NUM_RE.search(after)
        if m:
            return m.group(0)
    m_ans = re.findall(r"(?:answer is|equals|=)\s*\$?([-+]?\d+(?:,\d{3})*(?:\.\d+)?)", visible, flags=re.IGNORECASE)
    if m_ans:
        return m_ans[-1]
    nums = _NUM_RE.findall(visible)
    return nums[-1] if nums else None


def is_gsm8k_correct(pred_raw: Optional[str], gold_raw: str) -> bool:
    if pred_raw is None:
        return False
    p_val = _to_float(pred_raw)
    g_val = _to_float(gold_raw)
    if p_val is not None and g_val is not None:
        return abs(p_val - g_val) <= 1e-5
    return pred_raw.strip().replace(",", "") == gold_raw.strip().replace(",", "")


def normalize_math_str(expr: str) -> str:
    s = expr.strip()
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = s.replace("$", "").replace("\\%", "").replace("%", "")
    s = re.sub(r"\s+", "", s)
    return s


def is_math_correct(pred_raw: Optional[str], gold_raw: str) -> bool:
    if pred_raw is None:
        return False
    pn = normalize_math_str(pred_raw)
    gn = normalize_math_str(gold_raw)
    if pn == gn:
        return True
    pf = _to_float(pred_raw)
    gf = _to_float(gold_raw)
    if pf is not None and gf is not None and abs(pf - gf) <= 1e-5:
        return True
    try:
        diff = sympy.simplify(sympy.sympify(pn) - sympy.sympify(gn))
        if diff == 0:
            return True
    except Exception:
        pass
    return False


def evaluate_single_setting(
    model: SDARDLoopForCausalLM,
    tokenizer: Any,
    examples: List[Dict[str, str]],
    task: str,
    num_extra_loops: int,
    confidence_threshold: float,
    max_new_tokens: int = 256,
    block_length: Optional[int] = None,
    denoising_steps: Optional[int] = None,
    remasking_strategy: str = "dloop_dynamic",
    stop_ids: Optional[List[int]] = None,
) -> Dict[str, Any]:
    device = next(model.parameters()).device
    correct = 0
    total_tokens = 0
    total_denoise_steps = 0
    total_kv_commits = 0
    total_flips = 0
    total_latency = 0.0
    long_traj_count = 0
    long_traj_correct = 0
    per_example: List[Dict[str, Any]] = []

    eff_blk = int(block_length if block_length is not None else model.config.block_length)
    desc = f"{task} | B={eff_blk} | k={num_extra_loops} | tau={confidence_threshold}"
    for idx, ex in enumerate(tqdm(examples, desc=desc, dynamic_ncols=True)):
        prompt_content = (
            f"{ex['question']}\nPlease reason step by step, and put your final answer within \\boxed{{}}."
        )
        chat_str = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt_content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        input_ids = tokenizer(chat_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)

        res = dloop_block_diffusion_generate(
            model=model,
            input_ids=input_ids,
            num_extra_loops=num_extra_loops,
            max_new_tokens=max_new_tokens,
            block_length=block_length,
            denoising_steps=denoising_steps,
            confidence_threshold=confidence_threshold,
            remasking_strategy=remasking_strategy,
            temperature=0.0,
            stopping_token_ids=stop_ids,
        )
        gen_text = tokenizer.decode(res.generated_ids, skip_special_tokens=True)

        if task == "gsm8k":
            pred = extract_gsm8k_pred(gen_text)
            ok = is_gsm8k_correct(pred, ex["gold"])
        else:
            visible = gen_text.split("</think>")[-1] if "</think>" in gen_text else gen_text
            pred = extract_last_boxed(visible) or extract_gsm8k_pred(visible)
            ok = is_math_correct(pred, ex["gold"])

        correct += int(ok)
        total_tokens += res.num_generated_tokens
        total_denoise_steps += res.denoising_steps
        total_kv_commits += res.kv_commit_passes
        total_flips += res.Candidate_flips
        total_latency += res.elapsed_s

        if res.denoising_steps > 32:
            long_traj_count += 1
            long_traj_correct += int(ok)

        per_example.append(
            {
                "idx": idx,
                "gold": ex["gold"],
                "pred": pred,
                "correct": ok,
                "tokens": res.num_generated_tokens,
                "denoising_steps": res.denoising_steps,
                "flips": res.Candidate_flips,
                "elapsed_s": round(res.elapsed_s, 4),
            }
        )

    n = max(1, len(examples))
    loop_ratio = 1.0 + (model.config.num_loop_layers * num_extra_loops) / float(model.config.num_hidden_layers)
    tpf_raw = total_tokens / float(max(1, total_denoise_steps))
    tpf_adj = tpf_raw / loop_ratio
    equiv_all = total_denoise_steps * loop_ratio + total_kv_commits
    tpf_all_calls_adj = total_tokens / float(max(1.0, equiv_all))

    summary = {
        "task": task,
        "num_examples": len(examples),
        "num_extra_loops": num_extra_loops,
        "confidence_threshold": confidence_threshold,
        "remasking_strategy": remasking_strategy,
        "block_length": int(block_length if block_length is not None else model.config.block_length),
        "accuracy_pct": round(100.0 * correct / n, 2),
        "correct": correct,
        "mean_tokens": round(total_tokens / n, 2),
        "mean_denoising_steps": round(total_denoise_steps / n, 2),
        "mean_flips": round(total_flips / n, 2),
        "loop_cost_ratio": round(loop_ratio, 4),
        "tpf_raw": round(tpf_raw, 3),
        "tpf_adj": round(tpf_adj, 3),
        "tpf_all_calls_adj": round(tpf_all_calls_adj, 3),
        "mean_latency_s": round(total_latency / n, 3),
        "tokens_per_sec": round(total_tokens / max(1e-6, total_latency), 2),
        "long_trajectories_gt32": long_traj_count,
        "long_trajectory_acc_pct": round(100.0 * long_traj_correct / max(1, long_traj_count), 2)
        if long_traj_count > 0
        else None,
    }
    print(f"[eval] {json.dumps(summary)}")
    return {"summary": summary, "examples": per_example}


def load_benchmark_examples(task: str, max_samples: Optional[int] = None) -> List[Dict[str, str]]:
    if task == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        rows = [{"question": r["question"].strip(), "gold": extract_gsm8k_gold(r["answer"])} for r in ds]
    elif task == "math500":
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        rows = [{"question": r["problem"].strip(), "gold": str(r["answer"]).strip()} for r in ds]
    else:
        raise ValueError(f"Unsupported task: {task}")
    if max_samples is not None and max_samples < len(rows):
        rows = rows[:max_samples]
    return rows


@torch.no_grad()
def evaluate_multi_depth_val_loss(
    model: SDARDLoopForCausalLM,
    tokenizer: Any,
    block_lengths: List[int],
    extra_loops: List[int],
    val_dataset_name: str = "Zigeng/dParallel_Dream_Distill_Data",
    val_split: str = "train[-128:]",
    max_seq_len: int = 512,
    batch_size: int = 8,
    seed: int = 1234,
) -> List[Dict[str, Any]]:
    """Evaluate exact masked-token cross-entropy across `(block_length, k)` on identical held-out masks."""
    model.eval()
    device = next(model.parameters()).device
    val_ds = SDARBlockDiffusionDataset.from_hf_dataset(
        tokenizer=tokenizer,
        dataset_name=val_dataset_name,
        split=val_split,
        max_seq_len=max_seq_len,
        seed=seed,
    )
    eos_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if eos_id is None or eos_id < 0:
        eos_id = tokenizer.eos_token_id or 151645
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 151643

    loss_sum_fn = torch.nn.CrossEntropyLoss(ignore_index=-100, reduction="sum")
    results: List[Dict[str, Any]] = []

    for b_len in block_lengths:
        # Pre-build deterministic corrupted batches once per block_length so all k see identical masks
        collator = BlockDiffusionCollator(
            block_length=b_len,
            mask_token_id=model.config.mask_token_id,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
            max_seq_len=max_seq_len,
            seed=seed + b_len,
        )
        batches = []
        for start in range(0, len(val_ds), batch_size):
            feats = [val_ds[i] for i in range(start, min(len(val_ds), start + batch_size))]
            batches.append(collator(feats))

        for k in extra_loops:
            total_nll = 0.0
            total_masked_tokens = 0
            for batch in batches:
                labels = batch["labels"].to(device)
                n_tok = int((labels != -100).sum().item())
                if n_tok == 0:
                    continue
                out = model(
                    input_ids=batch["input_ids"].to(device),
                    position_ids=batch["position_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    noisy_attention_mask=batch["noisy_attention_mask"].to(device),
                    use_cache=False,
                    store_kv=False,
                    num_extra_loops=k,
                    dual_stream_seq_len=int(batch["dual_stream_seq_len"]),
                )
                nll = loss_sum_fn(out.logits.float().view(-1, model.config.vocab_size), labels.view(-1))
                total_nll += float(nll.item())
                total_masked_tokens += n_tok

            val_ce = total_nll / max(1, total_masked_tokens)
            rec = {
                "block_length": b_len,
                "num_extra_loops": k,
                "val_masked_ce": round(val_ce, 5),
                "masked_tokens": total_masked_tokens,
            }
            print(f"[val_loss] {json.dumps(rec)}")
            results.append(rec)
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate SDAR + dLoop Accuracy and Adjusted TPF")
    p.add_argument("--model-dir", type=str, required=True)
    p.add_argument("--task", type=str, default="gsm8k", choices=["gsm8k", "math500"])
    p.add_argument("--max-samples", type=int, default=200)
    p.add_argument("--extra-loops", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--thresholds", type=float, nargs="+", default=[0.85])
    p.add_argument("--strategy", type=str, default="dloop_dynamic", choices=["dloop_dynamic", "low_confidence_dynamic", "low_confidence_static", "sequential"])
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--block-length", type=int, default=None)
    p.add_argument("--block-lengths", type=int, nargs="+", default=None)
    p.add_argument("--denoising-steps", type=int, default=None)
    p.add_argument("--eval-val-loss", action="store_true", help="Also evaluate held-out multi-depth masked CE across block_lengths x extra_loops")
    p.add_argument("--skip-generation", action="store_true", help="Only evaluate held-out val loss without running benchmark generation")
    p.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--output-json", type=str, default="eval_results.json")
    p.add_argument("--device", type=str, default=None)
    args = p.parse_args()

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    torch_dtype = dtype_map[args.dtype] if device.type == "cuda" else torch.float32

    print(f"[eval] Loading model from {args.model_dir} on {device} ({torch_dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    model = SDARDLoopForCausalLM.from_sdar_pretrained(
        args.model_dir,
        block_length=args.block_length,
        torch_dtype=torch_dtype,
    ).to(device)

    if args.block_lengths is not None:
        block_lengths = list(args.block_lengths)
    elif args.block_length is not None:
        block_lengths = [int(args.block_length)]
    else:
        block_lengths = [int(model.config.block_length)]

    stop_ids: List[int] = [151645, 151643]
    try:
        gen_cfg = GenerationConfig.from_pretrained(args.model_dir)
        if isinstance(gen_cfg.eos_token_id, int):
            stop_ids = [gen_cfg.eos_token_id]
        elif isinstance(gen_cfg.eos_token_id, Iterable):
            stop_ids = list(gen_cfg.eos_token_id)
    except Exception:
        pass

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    val_loss_results: List[Dict[str, Any]] = []
    if args.eval_val_loss:
        val_loss_results = evaluate_multi_depth_val_loss(
            model=model,
            tokenizer=tokenizer,
            block_lengths=block_lengths,
            extra_loops=list(args.extra_loops),
        )

    all_runs: List[Dict[str, Any]] = []
    examples: List[Dict[str, str]] = []
    if not args.skip_generation:
        examples = load_benchmark_examples(args.task, max_samples=args.max_samples)
        for b_len in block_lengths:
            for tau in args.thresholds:
                for k in args.extra_loops:
                    run_out = evaluate_single_setting(
                        model=model,
                        tokenizer=tokenizer,
                        examples=examples,
                        task=args.task,
                        num_extra_loops=k,
                        confidence_threshold=tau,
                        max_new_tokens=args.max_new_tokens,
                        block_length=b_len,
                        denoising_steps=args.denoising_steps,
                        remasking_strategy=args.strategy,
                        stop_ids=stop_ids,
                    )
                    all_runs.append(run_out)
                    # Save incremental checkpoint of evaluation results after every setting
                    partial_payload = {
                        "model_dir": args.model_dir,
                        "task": args.task,
                        "num_examples": len(examples),
                        "block_lengths": block_lengths,
                        "fusion_diagnostics": model.model.input_fusion.diagnostics(),
                        "elapsed_total_s": round(time.time() - t_start, 2),
                        "val_loss": val_loss_results,
                        "summaries": [r["summary"] for r in all_runs],
                        "runs": all_runs,
                    }
                    with open(out_path, "w", encoding="utf-8") as f:
                        json.dump(partial_payload, f, indent=2)

    payload = {
        "model_dir": args.model_dir,
        "task": args.task,
        "num_examples": len(examples),
        "block_lengths": block_lengths,
        "fusion_diagnostics": model.model.input_fusion.diagnostics(),
        "elapsed_total_s": round(time.time() - t_start, 2),
        "val_loss": val_loss_results,
        "summaries": [r["summary"] for r in all_runs],
        "runs": all_runs,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[eval] Saved evaluation results to {out_path}")


if __name__ == "__main__":
    main()
