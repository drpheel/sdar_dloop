"""Dataset loading and block-diffusion masking pipeline for SDAR + dLoop Multi-Depth SFT."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from datasets import Dataset, load_dataset
from torch.utils.data import Dataset as TorchDataset

from .modeling_sdar_dloop import build_dual_stream_block_diffusion_mask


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
        """Load and tokenize an instruction/distillation dataset from Hugging Face."""
        raw_ds: Dataset = (
            load_dataset(dataset_name, subset, split=split)
            if subset is not None
            else load_dataset(dataset_name, split=split)
        )
        if max_samples is not None and max_samples < len(raw_ds):
            raw_ds = raw_ds.shuffle(seed=seed).select(range(max_samples))

        tokenized: List[Dict[str, Any]] = []
        for row in raw_ds:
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


@dataclass
class BlockDiffusionCollator:
    """Collate pre-tokenized examples into dual-stream `[x_clean, x_noisy]` batches."""

    block_length: int = 4
    mask_token_id: int = 151669
    pad_token_id: int = 151643
    eos_token_id: int = 151645
    max_seq_len: int = 512
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed) if self.seed is not None else None

    def __call__(self, features: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        raw_max = min(self.max_seq_len, max(len(f["input_ids"]) for f in features))
        padded_len = ((raw_max + self.block_length - 1) // self.block_length) * self.block_length

        clean_batch: List[List[int]] = []
        noisy_batch: List[List[int]] = []
        label_batch: List[List[int]] = []

        for f in features:
            ids = f["input_ids"][:padded_len]
            prompt_len = min(int(f["prompt_len"]), len(ids) - 1)
            xc, xn, lbl = corrupt_response_blocks(
                clean_ids=ids,
                prompt_len=prompt_len,
                padded_len=padded_len,
                block_length=self.block_length,
                mask_token_id=self.mask_token_id,
                pad_token_id=self.pad_token_id,
                eos_fill_token_id=self.eos_token_id,
                rng=self._rng,
            )
            clean_batch.append(xc)
            noisy_batch.append(xn)
            label_batch.append(lbl)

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
        }
