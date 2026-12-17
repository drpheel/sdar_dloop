"""Generate stock SDAR solutions for GSM8K train and mix the correct ones in.

This process is meant to be launched with nohup and then left alone. It ignores
SIGHUP, writes every generation as soon as it finishes, and rebuilds the mixed
training file on a schedule and on exit. GSM8K ``train`` is disjoint from the
``test`` split used by ``sdar_dloop.eval``.
"""

from __future__ import annotations

import argparse
import json
import signal
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, GenerationConfig

from sdar_dloop.data import EVAL_PROMPT_SENTENCE, ensure_boxed_answer
from sdar_dloop.eval import extract_gsm8k_gold, extract_gsm8k_pred, is_gsm8k_correct
from sdar_dloop.generate import dloop_block_diffusion_generate, dloop_greedy_same_length_batch
from sdar_dloop.modeling_sdar_dloop import SDARDLoopForCausalLM

_STOP = False


def _request_stop(signum: int, _frame: Any) -> None:
    global _STOP
    _STOP = True
    print(f"[selfdistill] received signal {signum}; finishing the current example and mixing", flush=True)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_status(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_mix(cleaned_jsonl: Path, raw_jsonl: Path, mix_jsonl: Path) -> int:
    """Stream the cleaned Dream rows, then append correct self-distilled GSM8K rows."""
    mix_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp = mix_jsonl.with_suffix(mix_jsonl.suffix + ".tmp")
    kept = 0
    with tmp.open("w", encoding="utf-8") as dst:
        if cleaned_jsonl.is_file():
            with cleaned_jsonl.open(encoding="utf-8") as src:
                for line in src:
                    if line.strip():
                        dst.write(line if line.endswith("\n") else line + "\n")
        seen: Set[int] = set()
        for row in _read_jsonl(raw_jsonl):
            if not row.get("correct"):
                continue
            index = int(row["gsm8k_index"])
            if index in seen:
                continue
            seen.add(index)
            kept += 1
            dst.write(json.dumps(row["train_row"], ensure_ascii=False) + "\n")
    tmp.replace(mix_jsonl)
    return kept


def main() -> None:
    parser = argparse.ArgumentParser(description="Headless GSM8K-train self-distillation with stock SDAR")
    parser.add_argument("--model-dir", type=str, default="JetLM/SDAR-1.7B-Chat")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-attempts", type=int, default=3000)
    parser.add_argument("--block-length", type=int, default=4)
    parser.add_argument("--num-extra-loops", type=int, default=0)
    parser.add_argument("--confidence-threshold", type=float, default=0.85)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--mix-every", type=int, default=250)
    parser.add_argument(
        "--cleaned-jsonl",
        type=Path,
        default=Path("/mnt/nvme/sdar_dloop/results/finetune_train_inputs_cleaned.jsonl"),
    )
    parser.add_argument(
        "--raw-jsonl",
        type=Path,
        default=Path("/mnt/nvme/sdar_dloop/results/gsm8k_train_selfdistill.jsonl"),
    )
    parser.add_argument(
        "--mix-jsonl",
        type=Path,
        default=Path("/mnt/nvme/sdar_dloop/results/finetune_train_inputs_v2.jsonl"),
    )
    parser.add_argument(
        "--status-json",
        type=Path,
        default=Path("/mnt/nvme/sdar_dloop/results/gsm8k_train_selfdistill_status.json"),
    )
    args = parser.parse_args()

    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, _request_stop)
    signal.signal(signal.SIGINT, _request_stop)

    existing = _read_jsonl(args.raw_jsonl)
    done: Set[int] = {int(row["gsm8k_index"]) for row in existing}
    correct = sum(1 for row in existing if row.get("correct"))
    print(
        f"[selfdistill] resume attempts={len(done)} correct={correct} "
        f"range={args.start_index}:{args.max_attempts}",
        flush=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    model = SDARDLoopForCausalLM.from_sdar_pretrained(args.model_dir, torch_dtype=torch_dtype).to(device)
    model.eval()

    stop_ids = [151645, 151643]
    try:
        gen_cfg = GenerationConfig.from_pretrained(args.model_dir)
        if isinstance(gen_cfg.eos_token_id, int):
            stop_ids = [gen_cfg.eos_token_id]
        elif gen_cfg.eos_token_id is not None:
            stop_ids = [int(tok) for tok in gen_cfg.eos_token_id]
    except Exception:
        pass

    dataset = load_dataset("openai/gsm8k", "main", split="train")
    if args.max_attempts > len(dataset):
        raise ValueError(f"max-attempts {args.max_attempts} exceeds GSM8K train size {len(dataset)}")

    args.raw_jsonl.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    attempted_this_run = 0
    since_mix = 0

    def status(state: str) -> None:
        elapsed = max(1e-6, time.time() - started)
        rate = attempted_this_run / elapsed if attempted_this_run else 0.0
        span = max(0, args.max_attempts - args.start_index)
        remaining = max(0, span - sum(1 for idx in done if args.start_index <= idx < args.max_attempts))
        eta_h = (remaining / rate / 3600.0) if rate else None
        _write_status(
            args.status_json,
            {
                "state": state,
                "model_dir": args.model_dir,
                "split": f"openai/gsm8k main train[{args.start_index}:{args.max_attempts}]",
                "disjoint_from": "openai/gsm8k main test (eval uses test[:200])",
                "prompt_sentence": EVAL_PROMPT_SENTENCE,
                "block_length": args.block_length,
                "num_extra_loops": args.num_extra_loops,
                "confidence_threshold": args.confidence_threshold,
                "attempts_done": len(done),
                "max_attempts": args.max_attempts,
                "correct": correct,
                "seconds_per_example": round(1.0 / rate, 2) if rate else None,
                "eta_hours": round(eta_h, 2) if eta_h is not None else None,
                "raw_jsonl": str(args.raw_jsonl),
                "mix_jsonl": str(args.mix_jsonl),
                "cleaned_jsonl": str(args.cleaned_jsonl),
            },
        )

    status("running")
    raw_handle = args.raw_jsonl.open("a", encoding="utf-8")

    def record_result(index: int, gold: str, prompt: str, result: Any) -> None:
        nonlocal correct, attempted_this_run, since_mix
        text = tokenizer.decode(result.generated_ids, skip_special_tokens=True)
        pred = extract_gsm8k_pred(text)
        ok = is_gsm8k_correct(pred, gold)
        boxed_text, _box_action = ensure_boxed_answer(text, pred if ok else None)
        train_row = {
            "source_index": 10_000_000 + index,
            "gsm8k_index": index,
            "question": prompt,
            "llm_response": boxed_text,
            "gt_answer": gold,
            "llm_answer": pred,
            "accept": 1.0 if ok else 0.0,
            "origin": "sdar_stock_gsm8k_train",
        }
        record = {
            "gsm8k_index": index,
            "gold": gold,
            "pred": pred,
            "correct": ok,
            "tokens": result.num_generated_tokens,
            "denoising_steps": result.denoising_steps,
            "train_row": train_row,
        }
        raw_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        raw_handle.flush()
        done.add(index)
        attempted_this_run += 1
        since_mix += 1
        correct += int(ok)
        if attempted_this_run % 10 == 0 or attempted_this_run == 1:
            print(
                f"[selfdistill] {len(done)}/{args.max_attempts} correct={correct} "
                f"last_idx={index} ok={ok} tokens={result.num_generated_tokens} "
                f"batch={args.batch_size}",
                flush=True,
            )
            status("running")
        if since_mix >= args.mix_every:
            kept_now = write_mix(args.cleaned_jsonl, args.raw_jsonl, args.mix_jsonl)
            since_mix = 0
            print(f"[selfdistill] mixed correct self-distill rows={kept_now}", flush=True)

    try:
        if args.batch_size > 1:
            if args.block_length > 8 or args.num_extra_loops != 0:
                raise ValueError("batched generation is the k=0, block_length<=8 greedy decode")
            grouped: Dict[int, List[Any]] = defaultdict(list)
            for index in range(args.start_index, args.max_attempts):
                if index in done:
                    continue
                row = dataset[int(index)]
                question = row["question"].strip()
                gold = extract_gsm8k_gold(row["answer"])
                prompt = f"{question}\n{EVAL_PROMPT_SENTENCE}"
                chat = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                ids = tokenizer(chat, add_special_tokens=False)["input_ids"]
                grouped[len(ids)].append((index, gold, prompt, ids))
            for _length, group in sorted(grouped.items(), key=lambda item: len(item[1]), reverse=True):
                if _STOP:
                    break
                for start in range(0, len(group), args.batch_size):
                    if _STOP:
                        break
                    chunk = group[start : start + args.batch_size]
                    batch_ids = torch.tensor([item[3] for item in chunk], dtype=torch.long, device=device)
                    results = dloop_greedy_same_length_batch(
                        model,
                        batch_ids,
                        max_new_tokens=args.max_new_tokens,
                        block_length=args.block_length,
                        confidence_threshold=args.confidence_threshold,
                        stopping_token_ids=stop_ids,
                    )
                    for (index, gold, prompt, _ids), result in zip(chunk, results):
                        record_result(index, gold, prompt, result)
        else:
            for index in range(args.start_index, args.max_attempts):
                if _STOP:
                    break
                if index in done:
                    continue
                row = dataset[index]
                question = row["question"].strip()
                gold = extract_gsm8k_gold(row["answer"])
                prompt = f"{question}\n{EVAL_PROMPT_SENTENCE}"
                chat = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                input_ids = tokenizer(chat, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
                result = dloop_block_diffusion_generate(
                    model,
                    input_ids,
                    num_extra_loops=args.num_extra_loops,
                    max_new_tokens=args.max_new_tokens,
                    block_length=args.block_length,
                    confidence_threshold=args.confidence_threshold,
                    remasking_strategy="dloop_dynamic",
                    temperature=0.0,
                    stopping_token_ids=stop_ids,
                )
                record_result(index, gold, prompt, result)
    finally:
        raw_handle.close()
        kept = write_mix(args.cleaned_jsonl, args.raw_jsonl, args.mix_jsonl)
        state = "finished" if len(done) >= args.max_attempts and not _STOP else "stopped"
        status(state)
        print(f"[selfdistill] {state} attempts={len(done)} correct={correct} mixed={kept}", flush=True)


if __name__ == "__main__":
    main()
