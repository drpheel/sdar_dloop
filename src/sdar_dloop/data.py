"""Dataset loading and block-diffusion masking pipeline for SDAR + dLoop Multi-Depth SFT."""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from datasets import Dataset, load_dataset
from torch.utils.data import Dataset as TorchDataset

from .modeling_sdar_dloop import build_dual_stream_block_diffusion_mask

# The GSM8K eval harness appends this exact sentence. Training questions are rewritten to it.
EVAL_PROMPT_SENTENCE = "Please reason step by step, and put your final answer within \\boxed{}."

_LEGACY_INSTRUCTION_RE = re.compile(
    r"(?i)\s*let['\u2019]s think step by step, and put your final answer within \\boxed\{\}\.?\s*$"
)
_ANSWER_TAIL_RE = re.compile(
    r"(?is)(?:the\s+)?(?:final\s+)?answer(?:\s+is)?\s*:\s*([^\n]+?)\s*$"
)


def is_math_example(example: Dict[str, Any]) -> bool:
    """Math distillation rows carry a ground-truth answer. Code rows leave it empty."""
    gold = example.get("gt_answer")
    return gold is not None and str(gold).strip() != ""


def canonicalize_math_question(question: str) -> str:
    """Drop the legacy instruction tail and append the single eval sentence."""
    body = _LEGACY_INSTRUCTION_RE.sub("", question).strip()
    if body.split("\n")[-1].strip() == EVAL_PROMPT_SENTENCE:
        return body
    return f"{body}\n{EVAL_PROMPT_SENTENCE}"


def ensure_boxed_answer(response: str, fallback_answer: Optional[str] = None) -> Tuple[str, str]:
    """Make a math response contain ``\\boxed{...}``.

    Returns ``(response, action)`` where action is ``already_boxed``, ``rewritten_tail``,
    ``appended_fallback``, or ``unchanged``. A trailing ``The answer is: 42`` becomes
    ``\\boxed{42}``. Responses that already contain ``\\boxed`` are left alone.
    """
    if "\\boxed{" in response:
        return response, "already_boxed"
    match = _ANSWER_TAIL_RE.search(response)
    if match:
        answer = match.group(1).strip().rstrip(".").strip()
        if answer and "\\boxed{" not in answer:
            rewritten = response[: match.start()].rstrip() + f"\n\\boxed{{{answer}}}"
            return rewritten, "rewritten_tail"
    if fallback_answer is not None and str(fallback_answer).strip():
        answer = str(fallback_answer).strip()
        return response.rstrip() + f"\n\\boxed{{{answer}}}", "appended_fallback"
    return response, "unchanged"


def clean_finetune_example(example: Dict[str, Any]) -> Tuple[Dict[str, Any], str]:
    """Rewrite one distillation row onto the eval prompt and a boxed answer.

    Code rows are copied through. Math rows get one instruction sentence and a
    ``\\boxed`` answer so the response obeys the instruction it was paired with.
    """
    cleaned = dict(example)
    if not is_math_example(example):
        cleaned["origin"] = example.get("origin") or "dream_code"
        return cleaned, "code"
    cleaned["question"] = canonicalize_math_question(str(example.get("question") or ""))
    response, action = ensure_boxed_answer(
        str(example.get("llm_response") or ""),
        example.get("llm_answer"),
    )
    cleaned["llm_response"] = response
    cleaned["origin"] = example.get("origin") or "dream_math_cleaned"
    return cleaned, action


def extract_prompt_and_response(example: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    """Extract `(question, response)` text pair from dParallel / d3LLM / GSM8K / SFT records."""
    # Filter rejected trajectories when an `accept` or `is_correct` flag is present
    if "accept" in example and example["accept"] is not None:
        if float(example["accept"]) <= 0.0:
            return None
    if "is_correct" in example and example["is_correct"] is not None:
        if not bool(example["is_correct"]):
            return None

    question = (
        example.get("question")
        or example.get("prompt")
        or example.get("instruction")
        or example.get("problem")
    )
    response = (
        example.get("llm_response")
        or example.get("generated_text")
        or example.get("response")
        or example.get("solution")
        or example.get("answer")
        or example.get("output")
    )

    if question is None and "messages" in example and isinstance(example["messages"], list):
        msgs = example["messages"]
        user_msgs = [m["content"] for m in msgs if m.get("role") == "user"]
        asst_msgs = [m["content"] for m in msgs if m.get("role") == "assistant"]
        if user_msgs and asst_msgs:
            question, response = user_msgs[0], asst_msgs[-1]

    if not question or not response:
        return None
    return str(question).strip(), str(response).strip()


def tokenize_chat_pair(
    tokenizer: Any,
    question: str,
    response: str,
    max_seq_len: int = 512,
    strip_empty_think: bool = False,
) -> Optional[Dict[str, List[int]]]:
    """Tokenize `(question, response)` with SDAR's Qwen chat template preserving exact prompt boundary."""
    user_messages = [{"role": "user", "content": question}]
    full_messages = [
        {"role": "user", "content": question},
        {"role": "assistant", "content": response},
    ]

    prompt_text = tokenizer.apply_chat_template(
        user_messages, tokenize=False, add_generation_prompt=True
    )
    full_text = tokenizer.apply_chat_template(
        full_messages, tokenize=False, add_generation_prompt=False
    )

    if full_text.startswith(prompt_text):
        assistant_suffix = full_text[len(prompt_text) :]
    else:
        assistant_suffix = response + (tokenizer.eos_token or "")

    if strip_empty_think:
        for empty_think in ("<think>\n\n</think>\n\n", "<think>\n</think>\n\n"):
            if assistant_suffix.startswith(empty_think):
                assistant_suffix = assistant_suffix[len(empty_think) :]
                break

    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    response_ids = tokenizer.encode(assistant_suffix, add_special_tokens=False)

    if len(prompt_ids) >= max_seq_len - 4 or len(response_ids) == 0:
        return None

    avail_resp = max_seq_len - len(prompt_ids)
    response_ids = response_ids[:avail_resp]
    input_ids = prompt_ids + response_ids
    return {
        "input_ids": input_ids,
        "prompt_len": len(prompt_ids),
    }


class SDARBlockDiffusionDataset(TorchDataset):
    """Pre-tokenized SFT dataset for SDAR + dLoop Multi-Depth SFT."""

    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
    ):
        self.records = list(records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.records[idx]

    @classmethod
    def from_hf_dataset(
        cls,
        tokenizer: Any,
        dataset_name: str = "Zigeng/dParallel_Dream_Distill_Data",
        split: str = "train",
        subset: Optional[str] = None,
        max_seq_len: int = 512,
        max_samples: Optional[int] = None,
        strip_empty_think: bool = False,
        seed: int = 42,
    ) -> "SDARBlockDiffusionDataset":
        """Load and tokenize an instruction dataset from Hugging Face or a local JSONL file.

        A ``dataset_name`` ending in ``.jsonl`` is read in full. The file is already the
        training mixture, so ``split`` is not applied to it.
        """
        jsonl_path = Path(dataset_name)
        if jsonl_path.suffix == ".jsonl":
            if not jsonl_path.is_file():
                raise FileNotFoundError(f"Local training JSONL not found: {jsonl_path}")
            # Dream rows and stock GSM8K rows do not share every column. The datasets
            # JSON loader rejects that, so read the lines directly.
            raw_rows: List[Dict[str, Any]] = []
            with jsonl_path.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        raw_rows.append(json.loads(line))
            if max_samples is not None and max_samples < len(raw_rows):
                rng = random.Random(seed)
                rng.shuffle(raw_rows)
                raw_rows = raw_rows[:max_samples]
            row_iter: Sequence[Dict[str, Any]] = raw_rows
        else:
            raw_ds: Dataset = (
                load_dataset(dataset_name, subset, split=split)
                if subset is not None
                else load_dataset(dataset_name, split=split)
            )
            if max_samples is not None and max_samples < len(raw_ds):
                raw_ds = raw_ds.shuffle(seed=seed).select(range(max_samples))
            row_iter = raw_ds

        tokenized: List[Dict[str, Any]] = []
        for row in row_iter:
            pair = extract_prompt_and_response(row)
            if pair is None:
                continue
            item = tokenize_chat_pair(
                tokenizer=tokenizer,
                question=pair[0],
                response=pair[1],
                max_seq_len=max_seq_len,
                strip_empty_think=strip_empty_think,
            )
            if item is not None:
                tokenized.append(item)

        if not tokenized:
            raise RuntimeError(f"No valid training examples extracted from {dataset_name} ({split})")
        return cls(tokenized)


def corrupt_response_blocks(
    clean_ids: Sequence[int],
    prompt_len: int,
    padded_len: int,
    block_length: int,
    mask_token_id: int,
    pad_token_id: int,
    eos_fill_token_id: int,
    rng: Optional[random.Random] = None,
) -> Tuple[List[int], List[int], List[int]]:
    """Construct `(x_clean, x_noisy, labels)` of length `padded_len` (divisible by `block_length`).

    - Prompt positions `[0 : prompt_len)` are never masked and have `labels = -100`.
    - Active response blocks (up to the end of the block containing the last response token, filled
      with `eos_fill_token_id` so the final block matches block-diffusion EOS termination) receive
      independent per-block masking probabilities `t_b ~ U(0.05, 1.0)`.
    - Guarantees at least one masked response token (`labels != -100`) per example.
    - Any blocks strictly past the response's final block are filled with `pad_token_id` and `labels = -100`.
    """
    r = rng if rng is not None else random
    seq_len = len(clean_ids)
    # Round active response end up to block boundary so the model learns intra-block EOS padding
    resp_block_end = min(
        padded_len,
        ((seq_len + block_length - 1) // block_length) * block_length,
    )

    x_clean = list(clean_ids)
    if len(x_clean) < resp_block_end:
        x_clean.extend([eos_fill_token_id] * (resp_block_end - len(x_clean)))
    if len(x_clean) < padded_len:
        x_clean.extend([pad_token_id] * (padded_len - len(x_clean)))

    x_noisy = list(x_clean)
    labels = [-100] * padded_len

    num_Masked = 0
    first_resp_block = prompt_len // block_length
    num_resp_blocks = resp_block_end // block_length

    for blk_idx in range(first_resp_block, num_resp_blocks):
        t_b = r.uniform(0.05, 1.0)
        start = max(prompt_len, blk_idx * block_length)
        end = min(resp_block_end, (blk_idx + 1) * block_length)
        for pos in range(start, end):
            if r.random() < t_b:
                x_noisy[pos] = mask_token_id
                labels[pos] = x_clean[pos]
                num_Masked += 1

    if num_Masked == 0 and resp_block_end > prompt_len:
        chosen = r.randrange(prompt_len, resp_block_end)
        x_noisy[chosen] = mask_token_id
        labels[chosen] = x_clean[chosen]

    return x_clean, x_noisy, labels


def corrupt_decode_visible_prefix(
    clean_ids: Sequence[int],
    prompt_len: int,
    padded_len: int,
    block_length: int,
    mask_token_id: int,
    pad_token_id: int,
    eos_fill_token_id: int,
    rng: Optional[random.Random] = None,
) -> Tuple[List[int], List[int], List[int], List[bool]]:
    """Mask the pattern decode sees: visible earlier blocks, then one current block.

    One response block is the current block. Everything before it stays visible.
    Inside the current block a committed prefix stays visible and the tail is
    fully masked. The prefix length is drawn from ``0`` up to, but not including,
    the number of active positions, so the tail always has at least one blank.
    Tokens after the current block are padding, not the rest of the answer.
    The freeze flags mark the committed prefix inside the current block.
    """
    r = rng if rng is not None else random
    seq_len = len(clean_ids)
    if seq_len <= prompt_len:
        raise ValueError("decode mask needs at least one response token")
    first_block = prompt_len // block_length
    last_block = (seq_len - 1) // block_length
    if last_block < first_block:
        last_block = first_block
    current = r.randrange(first_block, last_block + 1)
    cut = min(padded_len, (current + 1) * block_length)

    x_clean = list(clean_ids[:cut])
    if len(x_clean) < cut:
        x_clean.extend([eos_fill_token_id] * (cut - len(x_clean)))
    if len(x_clean) < padded_len:
        x_clean.extend([pad_token_id] * (padded_len - len(x_clean)))

    x_noisy = list(x_clean)
    labels = [-100] * padded_len
    freeze = [False] * padded_len

    start = max(prompt_len, current * block_length)
    end = cut
    n_active = end - start
    if n_active < 1:
        start = prompt_len
        end = min(padded_len, start + 1)
        n_active = end - start
    prefix = r.randrange(0, n_active)
    for offset, pos in enumerate(range(start, end)):
        if offset < prefix:
            freeze[pos] = True
        else:
            x_noisy[pos] = mask_token_id
            labels[pos] = x_clean[pos]
    return x_clean, x_noisy, labels, freeze


def crop_to_keep_ending(
    ids: Sequence[int],
    prompt_len: int,
    max_seq_len: int,
    block_length: int,
) -> Tuple[List[int], int]:
    """Keep the true last token inside ``max_seq_len``.

    A long row keeps a block-aligned prompt prefix and the end of the answer,
    so the end token is not cut off the way a left-to-right trim would cut it.
    """
    seq = list(ids)
    if len(seq) <= max_seq_len:
        kept_prompt = min(prompt_len, max(0, len(seq) - 1))
        return seq, kept_prompt
    prompt_keep = min(prompt_len, max_seq_len // 4)
    prompt_keep = (prompt_keep // block_length) * block_length
    tail = max_seq_len - prompt_keep
    window = seq[:prompt_keep] + seq[-tail:]
    return window, min(prompt_keep, max(0, len(window) - 1))


def corrupt_ending_block(
    clean_ids: Sequence[int],
    prompt_len: int,
    padded_len: int,
    block_length: int,
    mask_token_id: int,
    pad_token_id: int,
    eos_fill_token_id: int,
    rng: Optional[random.Random] = None,
    max_tail: int = 4,
) -> Tuple[List[int], List[int], List[int], List[bool]]:
    """Mask a short tail of the final block. The true last token is always a label.

    Tokens after the real ending are batch padding only. Nothing is stuffed in
    place of the ending, and the last token is never left out of the loss.
    ``eos_fill_token_id`` and ``rng`` are accepted so this matches the other
    mask helpers; this pattern does not use them.
    """
    del eos_fill_token_id, rng
    seq_len = len(clean_ids)
    if seq_len < 1:
        raise ValueError("ending mask needs at least one token")
    x_clean = list(clean_ids) + [pad_token_id] * (padded_len - seq_len)
    x_noisy = list(x_clean)
    labels = [-100] * padded_len
    freeze = [False] * padded_len

    last = seq_len - 1
    block_start = (last // block_length) * block_length
    start = max(prompt_len, block_start)
    if start > last:
        start = last
    positions = list(range(start, last + 1))
    tail = min(max_tail, len(positions))
    labeled = positions[-tail:]
    for pos in labeled:
        x_noisy[pos] = mask_token_id
        labels[pos] = x_clean[pos]
    for pos in positions[: len(positions) - tail]:
        freeze[pos] = True
    return x_clean, x_noisy, labels, freeze


@dataclass
class BlockDiffusionCollator:
    """Collate pre-tokenized examples into dual-stream `[x_clean, x_noisy]` batches."""

    block_length: int = 4
    mask_token_id: int = 151669
    pad_token_id: int = 151643
    eos_token_id: int = 151645
    max_seq_len: int = 512
    seed: Optional[int] = None
    mask_pattern: str = "scattered"

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed) if self.seed is not None else None

    def __call__(self, features: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        stop_pattern = self.mask_pattern == "stop"
        prepared: List[Tuple[List[int], int]] = []
        for f in features:
            if stop_pattern:
                prepared.append(
                    crop_to_keep_ending(
                        f["input_ids"],
                        int(f["prompt_len"]),
                        self.max_seq_len,
                        self.block_length,
                    )
                )
            else:
                prepared.append((list(f["input_ids"]), int(f["prompt_len"])))
        raw_max = min(self.max_seq_len, max(len(ids) for ids, _ in prepared))
        padded_len = ((raw_max + self.block_length - 1) // self.block_length) * self.block_length

        clean_batch: List[List[int]] = []
        noisy_batch: List[List[int]] = []
        label_batch: List[List[int]] = []
        freeze_batch: List[List[bool]] = []
        decode_pattern = self.mask_pattern == "decode"

        for ids_full, prompt_full in prepared:
            ids = ids_full[:padded_len]
            prompt_len = min(prompt_full, len(ids) - 1)
            mask_args = dict(
                clean_ids=ids,
                prompt_len=prompt_len,
                padded_len=padded_len,
                block_length=self.block_length,
                mask_token_id=self.mask_token_id,
                pad_token_id=self.pad_token_id,
                eos_fill_token_id=self.eos_token_id,
                rng=self._rng,
            )
            if stop_pattern:
                xc, xn, lbl, freeze = corrupt_ending_block(**mask_args)
            elif decode_pattern:
                xc, xn, lbl, freeze = corrupt_decode_visible_prefix(**mask_args)
            else:
                xc, xn, lbl = corrupt_response_blocks(**mask_args)
                freeze = [False] * padded_len
            clean_batch.append(xc)
            noisy_batch.append(xn)
            label_batch.append(lbl)
            freeze_batch.append(freeze)

        x_clean_t = torch.tensor(clean_batch, dtype=torch.long)
        x_noisy_t = torch.tensor(noisy_batch, dtype=torch.long)
        labels_t = torch.tensor(label_batch, dtype=torch.long)

        input_ids = torch.cat([x_clean_t, x_noisy_t], dim=1)  # [B, 2*L]
        pos = torch.arange(padded_len, dtype=torch.long)
        position_ids = torch.cat([pos, pos], dim=0).unsqueeze(0).expand(len(features), -1)

        full_mask, noisy_mask = build_dual_stream_block_diffusion_mask(
            seq_len=padded_len,
            block_length=self.block_length,
            device=torch.device("cpu"),
        )

        return {
            "input_ids": input_ids,
            "position_ids": position_ids,
            "attention_mask": full_mask,
            "noisy_attention_mask": noisy_mask,
            "labels": labels_t,
            "dual_stream_seq_len": padded_len,
            "freeze_positions": torch.tensor(freeze_batch, dtype=torch.bool) if decode_pattern else None,
        }
