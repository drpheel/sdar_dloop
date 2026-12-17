"""Loop-only GRPO (outcome-reward RL) for SDAR + dLoop block-diffusion refinement.

Samples groups of chunk-32 rollouts using the real adaptive looped decoder, grades
each rollout on final GSM8K accuracy (and clean stopping), and updates ONLY the
loop-exclusive parameters (`input_fusion` + `k >= 1`-only LoRA) by replaying the
recorded loop-committed denoising steps with PPO clipping and exact KL to `k = 0`.

Pass 0 (`k = 0`) never executes `input_fusion` or `loop_lora_*`, so `k = 0` remains
100% frozen bit-for-bit identical to the starting checkpoint.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from datasets import load_dataset
from torch.optim import AdamW
from tqdm import tqdm
from transformers import AutoTokenizer, GenerationConfig, get_cosine_schedule_with_warmup

from .eval import (
    evaluate_single_setting,
    extract_gsm8k_gold,
    extract_gsm8k_pred,
    extract_last_boxed,
    is_gsm8k_correct,
    is_math_correct,
    load_benchmark_examples,
)
from .generate import GenerationResult, dloop_block_diffusion_generate_batch
from .modeling_sdar_dloop import (
    RowSubsetKVCache,
    SDARDLoopForCausalLM,
    StaticBlockKVCache,
    build_block_causal_mask,
    compute_backbone_fingerprint,
    verify_expected_backbone_sha256,
)
from .train import build_optimizer, save_checkpoint


def _safe_decode(tokenizer: Any, token_ids: Sequence[int]) -> str:
    """Decode token IDs safely even if a rollout emits unused vocab IDs that map to None."""
    try:
        return tokenizer.decode(token_ids, skip_special_tokens=True)
    except TypeError:
        vocab_limit = len(tokenizer)
        clean_ids = [int(t) for t in token_ids if 0 <= int(t) < vocab_limit]
        try:
            return tokenizer.decode(clean_ids, skip_special_tokens=True)
        except TypeError:
            pieces: List[str] = []
            for t in clean_ids:
                try:
                    pieces.append(tokenizer.decode([t], skip_special_tokens=True))
                except Exception:
                    continue
            return "".join(pieces)


def format_math_prompt(tokenizer: Any, question: str) -> str:
    """Format a math question identically to `eval.evaluate_single_setting`."""
    prompt_content = (
        f"{question}\nPlease reason step by step, and put your final answer within \\boxed{{}}."
    )
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt_content}],
        tokenize=False,
        add_generation_prompt=True,
    )


def format_gsm8k_prompt(tokenizer: Any, question: str) -> str:
    return format_math_prompt(tokenizer, question)


def load_gsm8k_train_examples(max_samples: Optional[int] = None, seed: int = 42) -> List[Dict[str, str]]:
    """Load GSM8K training problems (shuffled deterministically)."""
    ds = load_dataset("openai/gsm8k", "main", split="train")
    rows = [
        {"question": r["question"].strip(), "gold": extract_gsm8k_gold(r["answer"]), "task": "gsm8k"}
        for r in ds
    ]
    rng = random.Random(seed)
    rng.shuffle(rows)
    if max_samples is not None and max_samples < len(rows):
        rows = rows[:max_samples]
    return rows


def load_math_train_examples(
    levels: Sequence[int] = (1, 2, 3),
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> List[Dict[str, str]]:
    """Load competition MATH train split (`DigitalLearningGmbH/MATH-lighteval`), strictly disjoint from MATH-500."""
    ds = load_dataset("DigitalLearningGmbH/MATH-lighteval", split="train")
    allowed_levels = {f"Level {int(lv)}" for lv in levels} if levels else None
    try:
        m500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
        excluded = {str(r["problem"]).strip() for r in m500}
    except Exception:
        excluded = set()

    rows: List[Dict[str, str]] = []
    for r in ds:
        prob = str(r["problem"]).strip()
        if prob in excluded:
            continue
        if allowed_levels is not None and str(r.get("level", "")).strip() not in allowed_levels:
            continue
        gold = extract_last_boxed(str(r["solution"]))
        if not gold:
            continue
        rows.append({"question": prob, "gold": gold.strip(), "task": "math500"})

    rng = random.Random(seed)
    rng.shuffle(rows)
    if max_samples is not None and max_samples < len(rows):
        rows = rows[:max_samples]
    return rows


def load_grpo_train_examples(
    dataset_mode: str = "math",
    math_levels: Sequence[int] = (1, 2, 3),
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> List[Dict[str, str]]:
    mode = dataset_mode.lower().strip()
    if mode == "math":
        return load_math_train_examples(levels=math_levels, max_samples=max_samples, seed=seed)
    if mode == "gsm8k":
        return load_gsm8k_train_examples(max_samples=max_samples, seed=seed)
    if mode == "mix":
        math_rows = load_math_train_examples(levels=math_levels, max_samples=None, seed=seed)
        gsm_rows = load_gsm8k_train_examples(max_samples=None, seed=seed + 1)
        n = min(len(math_rows), len(gsm_rows))
        rows: List[Dict[str, str]] = []
        for i in range(n):
            rows.append(math_rows[i])
            rows.append(gsm_rows[i])
        if max_samples is not None and max_samples < len(rows):
            rows = rows[:max_samples]
        return rows
    raise ValueError(f"Unsupported train_dataset: {dataset_mode}")


def grade_rollout_text(gen_text: str, gold: str, task: str = "gsm8k") -> Tuple[Optional[str], bool]:
    if task == "math500":
        pred = extract_last_boxed(gen_text)
        return pred, is_math_correct(pred, gold)
    pred = extract_gsm8k_pred(gen_text)
    return pred, is_gsm8k_correct(pred, gold)


def compute_rollout_reward(
    pred: Optional[str],
    gold: str,
    stopped_by_eos: bool,
    *,
    task: str = "gsm8k",
    truncation_penalty: float = 0.2,
) -> Tuple[float, bool]:
    """Outcome reward: +1.0 if correct, minus a small penalty when hitting the token cap."""
    ok = is_math_correct(pred, gold) if task == "math500" else is_gsm8k_correct(pred, gold)
    reward = (1.0 if ok else 0.0) - (0.0 if stopped_by_eos else float(truncation_penalty))
    return reward, ok


def group_advantages(rewards: Sequence[float], eps: float = 1e-6) -> List[float]:
    """GRPO group-normalized advantages. Returns all zeros when the group has no variance."""
    n = len(rewards)
    if n == 0:
        return []
    mean_r = sum(rewards) / float(n)
    var_r = sum((r - mean_r) ** 2 for r in rewards) / float(n)
    std_r = math.sqrt(var_r)
    if std_r < eps:
        return [0.0] * n
    return [(r - mean_r) / (std_r + eps) for r in rewards]


def replay_rollout_grpo_step(
    model: SDARDLoopForCausalLM,
    full_ids: torch.LongTensor,
    trace: Sequence[Dict[str, Any]],
    *,
    advantage: float,
    block_length: int,
    kl_beta: float = 0.04,
    clip_eps: float = 0.2,
    clip_eps_high: Optional[float] = None,
    loss_scale: float = 1.0,
    use_bf16_amp: bool = True,
    backward: bool = True,
) -> Dict[str, float]:
    """Replay loop-committed steps of one rollout via exact KV-cached block decoding.

    Pass 0 (`k = 0`) and prefix KV prefills run under ``torch.no_grad()`` because no
    pass-0 parameter is trainable under ``loop_only``. Gradients flow only through
    ``forward_extra_loop_step`` (`input_fusion` + `loop_lora_*`) into the committed
    tokens' logits.
    """
    if not trace or abs(advantage) < 1e-12:
        return {
            "tokens": 0.0,
            "pg_loss_sum": 0.0,
            "kl_sum": 0.0,
            "max_logp_diff": 0.0,
            "clipped": 0.0,
        }

    device = next(model.parameters()).device
    blk_len = int(block_length)
    by_block: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for item in trace:
        by_block[int(item["block_start"])].append(item)
    sorted_blocks = sorted(by_block.keys())
    max_b_end = sorted_blocks[-1] + blk_len

    ids_1d = full_ids.to(device=device, dtype=torch.long).view(-1)
    if ids_1d.shape[0] < max_b_end:
        pad_id = int(model.config.mask_token_id)
        pad_tail = torch.full((max_b_end - ids_1d.shape[0],), pad_id, dtype=torch.long, device=device)
        ids_1d = torch.cat([ids_1d, pad_tail], dim=0)
    ids_2d = ids_1d[:max_b_end].unsqueeze(0)

    position_ids = torch.arange(max_b_end, device=device, dtype=torch.long).unsqueeze(0)
    cos_all, sin_all = model.model.rotary_emb(model.model.embed_tokens.weight[:1], position_ids)

    head_dim = getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)
    kv_dtype = torch.bfloat16 if (use_bf16_amp and device.type == "cuda") else model.model.embed_tokens.weight.dtype
    past_key_values = StaticBlockKVCache(
        num_layers=model.config.num_hidden_layers,
        batch_size=1,
        num_kv_heads=model.config.num_key_value_heads,
        max_seq_len=max_b_end,
        head_dim=head_dim,
        dtype=kv_dtype,
        device=device,
    )

    kv_filled = 0
    total_tokens = 0.0
    pg_loss_sum = 0.0
    kl_sum = 0.0
    max_logp_diff = 0.0
    clipped_count = 0.0

    def _prefill_to(target_start: int) -> None:
        nonlocal kv_filled
        if target_start <= kv_filled:
            return
        with torch.no_grad():
            amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (use_bf16_amp and device.type == "cuda") else _nullcontext()
            with amp_ctx:
                if kv_filled == 0:
                    mask = build_block_causal_mask(target_start, blk_len, device=device)
                    model(
                        input_ids=ids_2d[:, :target_start],
                        attention_mask=mask,
                        position_ids=position_ids[:, :target_start],
                        position_embeddings=(cos_all[:, :target_start], sin_all[:, :target_start]),
                        past_key_values=past_key_values,
                        use_cache=True,
                        store_kv=True,
                        num_extra_loops=0,
                        return_logits=False,
                    )
                    kv_filled = target_start
                else:
                    while kv_filled < target_start:
                        b0 = kv_filled
                        b1 = b0 + blk_len
                        model(
                            input_ids=ids_2d[:, b0:b1],
                            attention_mask=None,
                            position_ids=position_ids[:, b0:b1],
                            position_embeddings=(cos_all[:, b0:b1], sin_all[:, b0:b1]),
                            past_key_values=past_key_values,
                            use_cache=True,
                            store_kv=True,
                            num_extra_loops=0,
                            return_logits=False,
                        )
                        kv_filled = b1

    for b_start in sorted_blocks:
        block_steps = [s for s in by_block[b_start] if s["positions"]]
        if not block_steps:
            continue
        _prefill_to(b_start)
        b_end = b_start + blk_len
        n_steps = len(block_steps)
        cur_pos = position_ids[:, b_start:b_end].expand(n_steps, -1)
        cur_pos_emb = (
            cos_all[:, b_start:b_end].expand(n_steps, -1, -1),
            sin_all[:, b_start:b_end].expand(n_steps, -1, -1),
        )
        cur_mask = None if b_start > 0 else build_block_causal_mask(blk_len, blk_len, device=device)
        step_kv = RowSubsetKVCache(
            past_key_values,
            torch.zeros(n_steps, dtype=torch.long, device=device),
            allow_store=False,
        )

        block_x = torch.tensor([s["block_tokens"] for s in block_steps], dtype=torch.long, device=device)
        max_k = max(int(k) for s in block_steps for k in s["win_k"])

        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if (use_bf16_amp and device.type == "cuda")
            else _nullcontext()
        )
        with torch.no_grad():
            with amp_ctx:
                normed_0, h_loop_0, anchor_e = model.model.forward_pass0_with_states(
                    input_ids=block_x,
                    attention_mask=cur_mask,
                    position_ids=cur_pos,
                    position_embeddings=cur_pos_emb,
                    past_key_values=step_kv,
                )

        with amp_ctx:
            cur_h = h_loop_0
            normed_by_k: Dict[int, torch.Tensor] = {}
            for j in range(1, max_k + 1):
                normed_j, cur_h = model.model.forward_extra_loop_step(
                    cur_h,
                    anchor_e,
                    position_embeddings=cur_pos_emb,
                    attention_mask=cur_mask,
                    past_key_values=step_kv,
                    num_steps=1,
                )
                normed_by_k[j] = normed_j

            # Gather hidden states for every committed token across all M steps in this block
            h_new_list: List[torch.Tensor] = []
            h_ref_list: List[torch.Tensor] = []
            tok_list: List[int] = []
            old_lp_list: List[float] = []
            for s_idx, step in enumerate(block_steps):
                for p, tok, k, olp in zip(step["positions"], step["tokens"], step["win_k"], step["old_logp"]):
                    h_new_list.append(normed_by_k[int(k)][s_idx, int(p)])
                    h_ref_list.append(normed_0[s_idx, int(p)])
                    tok_list.append(int(tok))
                    old_lp_list.append(float(olp))

            h_new = torch.stack(h_new_list, dim=0)
            h_ref = torch.stack(h_ref_list, dim=0)

            logits_new = model.lm_head(h_new).float()
            with torch.no_grad():
                logits_ref = model.lm_head(h_ref).float()
                logp_ref = F.log_softmax(logits_ref, dim=-1)

        logp_new = F.log_softmax(logits_new, dim=-1)
        tok_t = torch.tensor(tok_list, dtype=torch.long, device=device)
        old_lp_t = torch.tensor(old_lp_list, dtype=torch.float32, device=device)

        eps_hi = clip_eps if clip_eps_high is None else float(clip_eps_high)
        new_lp = logp_new.gather(1, tok_t[:, None]).squeeze(1)
        log_ratio = (new_lp - old_lp_t).clamp(-10.0, 10.0)
        ratio = torch.exp(log_ratio)
        surr1 = ratio * advantage
        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + eps_hi) * advantage
        pg_vec = -torch.minimum(surr1, surr2)

        # Exact zero-variance forward KL(p_new || p_ref) against frozen k=0 logits
        p_new = logp_new.exp()
        kl_vec = (p_new * (logp_new - logp_ref)).sum(dim=-1).clamp(min=0.0)

        block_loss = (pg_vec + kl_beta * kl_vec).sum() * loss_scale
        if backward and block_loss.requires_grad:
            block_loss.backward()

        total_tokens += float(len(tok_list))
        pg_loss_sum += float(pg_vec.detach().sum().item())
        kl_sum += float(kl_vec.detach().sum().item())
        diff = float((new_lp.detach() - old_lp_t).abs().max().item())
        if diff > max_logp_diff:
            max_logp_diff = diff
        r_det = ratio.detach()
        clipped_count += float(((r_det < 1.0 - clip_eps) | (r_det > 1.0 + eps_hi)).sum().item())

    return {
        "tokens": total_tokens,
        "pg_loss_sum": pg_loss_sum,
        "kl_sum": kl_sum,
        "max_logp_diff": max_logp_diff,
        "clipped": clipped_count,
    }


def replay_group_grpo_step(
    model: SDARDLoopForCausalLM,
    rollouts: Sequence[GenerationResult],
    advantages: Sequence[float],
    *,
    block_length: int,
    kl_beta: float,
    clip_eps: float,
    clip_eps_high: Optional[float] = None,
    loss_scale: float,
    use_bf16_amp: bool,
    backward: bool = True,
    max_replay_batch: int = 32,
    per_rollout_norm: bool = False,
    unlooped_lora: bool = False,
) -> Dict[str, float]:
    """Group-batched KV-cached GRPO replay for rollouts sharing one prompt.

    All rollouts in a GRPO group share the exact same prompt length and block boundaries,
    so we prefill one ``StaticBlockKVCache(batch_size=G_active)`` and replay all traced
    steps across the group at each ``b_start`` in vectorized batches via ``RowSubsetKVCache``.
    When ``per_rollout_norm=True``, each token in rollout ``i`` is weighted by ``1 / T_i``
    so unequal loop-trigger counts cannot bias group advantages toward negative rollouts.
    """
    items = [
        (res, float(adv))
        for res, adv in zip(rollouts, advantages)
        if abs(float(adv)) > 1e-12 and res.trace
    ]
    if not items:
        return {"tokens": 0.0, "pg_loss_sum": 0.0, "kl_sum": 0.0, "max_logp_diff": 0.0, "clipped": 0.0}

    device = next(model.parameters()).device
    blk_len = int(block_length)
    g_bsz = len(items)

    row_traced_counts: List[int] = [
        max(1, sum(len(s["positions"]) for s in (res.trace or [])))
        for res, _adv in items
    ]

    by_block: Dict[int, List[Tuple[int, Dict[str, Any]]]] = defaultdict(list)
    for g_row, (res, _adv) in enumerate(items):
        for step in res.trace or []:
            if step["positions"]:
                by_block[int(step["block_start"])].append((g_row, step))
    if not by_block:
        return {"tokens": 0.0, "pg_loss_sum": 0.0, "kl_sum": 0.0, "max_logp_diff": 0.0, "clipped": 0.0}

    sorted_blocks = sorted(by_block.keys())
    max_b_end = sorted_blocks[-1] + blk_len
    pad_id = int(model.config.mask_token_id)

    ids_2d = torch.full((g_bsz, max_b_end), pad_id, dtype=torch.long, device=device)
    for g_row, (res, _adv) in enumerate(items):
        seq = res.full_ids.to(device=device, dtype=torch.long).view(-1)
        n_copy = min(int(seq.shape[0]), max_b_end)
        ids_2d[g_row, :n_copy] = seq[:n_copy]

    position_ids = torch.arange(max_b_end, device=device, dtype=torch.long).unsqueeze(0)
    cos_all, sin_all = model.model.rotary_emb(model.model.embed_tokens.weight[:1], position_ids)

    head_dim = getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)
    kv_dtype = torch.bfloat16 if (use_bf16_amp and device.type == "cuda") else model.model.embed_tokens.weight.dtype
    past_key_values = StaticBlockKVCache(
        num_layers=model.config.num_hidden_layers,
        batch_size=g_bsz,
        num_kv_heads=model.config.num_key_value_heads,
        max_seq_len=max_b_end,
        head_dim=head_dim,
        dtype=kv_dtype,
        device=device,
    )

    kv_filled = 0
    total_tokens = 0.0
    pg_loss_sum = 0.0
    kl_sum = 0.0
    max_logp_diff = 0.0
    clipped_count = 0.0

    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (use_bf16_amp and device.type == "cuda")
        else _nullcontext()
    )

    def _prefill_to(target_start: int) -> None:
        nonlocal kv_filled
        if target_start <= kv_filled:
            return
        with torch.no_grad():
            with amp_ctx:
                if kv_filled == 0:
                    mask = build_block_causal_mask(target_start, blk_len, device=device)
                    model(
                        input_ids=ids_2d[:, :target_start],
                        attention_mask=mask,
                        position_ids=position_ids[:, :target_start].expand(g_bsz, -1),
                        position_embeddings=(
                            cos_all[:, :target_start].expand(g_bsz, -1, -1),
                            sin_all[:, :target_start].expand(g_bsz, -1, -1),
                        ),
                        past_key_values=past_key_values,
                        use_cache=True,
                        store_kv=True,
                        num_extra_loops=0,
                        return_logits=False,
                    )
                    kv_filled = target_start
                else:
                    while kv_filled < target_start:
                        b0 = kv_filled
                        b1 = b0 + blk_len
                        model(
                            input_ids=ids_2d[:, b0:b1],
                            attention_mask=None,
                            position_ids=position_ids[:, b0:b1].expand(g_bsz, -1),
                            position_embeddings=(
                                cos_all[:, b0:b1].expand(g_bsz, -1, -1),
                                sin_all[:, b0:b1].expand(g_bsz, -1, -1),
                            ),
                            past_key_values=past_key_values,
                            use_cache=True,
                            store_kv=True,
                            num_extra_loops=0,
                            return_logits=False,
                        )
                        kv_filled = b1

    chunk_cap = max(1, int(max_replay_batch))
    for b_start in sorted_blocks:
        entries = by_block[b_start]
        if not entries:
            continue
        _prefill_to(b_start)
        b_end = b_start + blk_len
        cur_mask = None if b_start > 0 else build_block_causal_mask(blk_len, blk_len, device=device)

        for start_i in range(0, len(entries), chunk_cap):
            sub = entries[start_i : start_i + chunk_cap]
            n_sub = len(sub)
            row_idx = torch.tensor([g_row for g_row, _ in sub], dtype=torch.long, device=device)
            cur_pos = position_ids[:, b_start:b_end].expand(n_sub, -1)
            cur_pos_emb = (
                cos_all[:, b_start:b_end].expand(n_sub, -1, -1),
                sin_all[:, b_start:b_end].expand(n_sub, -1, -1),
            )
            step_kv = RowSubsetKVCache(past_key_values, row_idx, allow_store=False)
            block_x = torch.tensor([s["block_tokens"] for _, s in sub], dtype=torch.long, device=device)
            max_k = max(int(k) for _, s in sub for k in s["win_k"])

            with torch.no_grad():
                with amp_ctx:
                    normed_0, h_loop_0, anchor_e = model.model.forward_pass0_with_states(
                        input_ids=block_x,
                        attention_mask=cur_mask,
                        position_ids=cur_pos,
                        position_embeddings=cur_pos_emb,
                        past_key_values=step_kv,
                        use_loop_lora=False,
                    )

            with amp_ctx:
                normed_by_k: Dict[int, torch.Tensor] = {}
                if unlooped_lora:
                    normed_by_k[0] = model.model.forward_from_anchor_pass0(
                        anchor_e,
                        position_embeddings=cur_pos_emb,
                        attention_mask=cur_mask,
                        past_key_values=step_kv,
                        use_loop_lora=True,
                    )
                else:
                    cur_h = h_loop_0
                    for j in range(1, max_k + 1):
                        normed_j, cur_h = model.model.forward_extra_loop_step(
                            cur_h,
                            anchor_e,
                            position_embeddings=cur_pos_emb,
                            attention_mask=cur_mask,
                            past_key_values=step_kv,
                            num_steps=1,
                        )
                        normed_by_k[j] = normed_j

                h_new_list: List[torch.Tensor] = []
                h_ref_list: List[torch.Tensor] = []
                tok_list: List[int] = []
                old_lp_list: List[float] = []
                adv_list: List[float] = []
                weight_list: List[float] = []
                for s_idx, (g_row, step) in enumerate(sub):
                    row_adv = items[g_row][1]
                    tok_w = (1.0 / float(row_traced_counts[g_row])) if per_rollout_norm else 1.0
                    for p, tok, k, olp in zip(step["positions"], step["tokens"], step["win_k"], step["old_logp"]):
                        h_new_list.append(normed_by_k[int(k)][s_idx, int(p)])
                        h_ref_list.append(normed_0[s_idx, int(p)])
                        tok_list.append(int(tok))
                        old_lp_list.append(float(olp))
                        adv_list.append(row_adv)
                        weight_list.append(tok_w)

                h_new = torch.stack(h_new_list, dim=0)
                h_ref = torch.stack(h_ref_list, dim=0)

                logits_new = model.lm_head(h_new).float()
                with torch.no_grad():
                    logits_ref = model.lm_head(h_ref).float()
                    logp_ref = F.log_softmax(logits_ref, dim=-1)

            logp_new = F.log_softmax(logits_new, dim=-1)
            tok_t = torch.tensor(tok_list, dtype=torch.long, device=device)
            old_lp_t = torch.tensor(old_lp_list, dtype=torch.float32, device=device)
            adv_t = torch.tensor(adv_list, dtype=torch.float32, device=device)
            w_t = torch.tensor(weight_list, dtype=torch.float32, device=device)

            eps_hi = clip_eps if clip_eps_high is None else float(clip_eps_high)
            new_lp = logp_new.gather(1, tok_t[:, None]).squeeze(1)
            log_ratio = (new_lp - old_lp_t).clamp(-10.0, 10.0)
            ratio = torch.exp(log_ratio)
            surr1 = ratio * adv_t
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + eps_hi) * adv_t
            pg_vec = -torch.minimum(surr1, surr2)

            p_new = logp_new.exp()
            kl_vec = (p_new * (logp_new - logp_ref)).sum(dim=-1).clamp(min=0.0)

            chunk_loss = ((pg_vec + kl_beta * kl_vec) * w_t).sum() * loss_scale
            if backward and chunk_loss.requires_grad:
                chunk_loss.backward()

            total_tokens += float(len(tok_list))
            pg_loss_sum += float((pg_vec.detach() * w_t).sum().item())
            kl_sum += float((kl_vec.detach() * w_t).sum().item())
            diff = float((new_lp.detach() - old_lp_t).abs().max().item())
            if diff > max_logp_diff:
                max_logp_diff = diff
            r_det = ratio.detach()
            clipped_count += float(((r_det < 1.0 - clip_eps) | (r_det > 1.0 + eps_hi)).sum().item())

    return {
        "tokens": total_tokens,
        "pg_loss_sum": pg_loss_sum,
        "kl_sum": kl_sum,
        "max_logp_diff": max_logp_diff,
        "clipped": clipped_count,
    }


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False


def run_grpo(args: argparse.Namespace) -> Dict[str, Any]:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    use_bf16_amp = args.bf16 and device.type == "cuda"
    master_dtype = torch.float32 if args.master_fp32 else (torch.bfloat16 if device.type == "cuda" else torch.float32)

    tok_src = args.tokenizer_dir or args.model_dir
    print(f"[grpo] Loading tokenizer from {tok_src} and model from {args.model_dir} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True)

    unlooped_lora = bool(getattr(args, "unlooped_lora", False))
    lora_rank_override = args.loop_lora_rank if args.loop_lora_rank > 0 else None
    lora_alpha_override = args.loop_lora_alpha if lora_rank_override else None
    model = SDARDLoopForCausalLM.from_sdar_pretrained(
        args.model_dir,
        block_length=args.block_length,
        max_extra_loops=0 if unlooped_lora else max(2, args.extra_loops),
        default_extra_loops=0 if unlooped_lora else 1,
        loop_lora_rank=lora_rank_override,
        loop_lora_alpha=lora_alpha_override,
        apply_lora_on_pass0=True if unlooped_lora else None,
        torch_dtype=master_dtype,
    ).to(device)
    model.eval()
    init_d = getattr(args, "fusion_init_d", None)
    init_delta = getattr(args, "fusion_init_delta", None)
    if init_d is not None or init_delta is not None:
        d_val = 0.5 if init_d is None else float(init_d)
        delta_val = 0.5 if init_delta is None else float(init_delta)
        if not (0.0 < d_val < 1.0) or delta_val <= 0.0:
            raise ValueError(f"Expected 0 < fusion_init_d < 1 and fusion_init_delta > 0, got d={d_val}, delta={delta_val}")
        with torch.no_grad():
            model.model.input_fusion.b.fill_(math.log(math.expm1(delta_val)))
            model.model.input_fusion.a.fill_(math.log(-math.log(d_val) / delta_val))
        print(
            f"[grpo] Applied custom Parcae fusion init (d={d_val}, delta={delta_val}) -> "
            f"{model.model.input_fusion.diagnostics()}",
            flush=True,
        )
    backbone_provenance = compute_backbone_fingerprint(model)
    backbone_provenance["model_dir"] = args.model_dir
    print(f"[grpo] Backbone provenance: {json.dumps(backbone_provenance)}", flush=True)
    verify_expected_backbone_sha256(backbone_provenance, getattr(args, "expected_backbone_sha256", None))
    initial_backbone_sha256 = str(backbone_provenance["backbone_sha256"])

    stop_ids: List[int] = [151645, 151643]
    for src in (args.model_dir, tok_src):
        try:
            gen_cfg = GenerationConfig.from_pretrained(src)
            if isinstance(gen_cfg.eos_token_id, int):
                stop_ids = [gen_cfg.eos_token_id]
                break
            if gen_cfg.eos_token_id is not None:
                stop_ids = list(gen_cfg.eos_token_id)
                break
        except Exception:
            continue

    phase_name = "lora_only" if unlooped_lora else "loop_only"
    trainable_tensors = model.set_trainable_phase(phase_name)
    if use_bf16_amp and args.master_fp32:
        n_cast = 0
        for p in model.parameters():
            if not p.requires_grad and p.ndim >= 2:
                p.data = p.data.to(torch.bfloat16)
                n_cast += 1
        print(
            f"[grpo] Cast {n_cast} frozen 2D parameter tensors to bfloat16 "
            f"(keeping 1D norms + {trainable_tensors} trainable {phase_name} tensors in fp32)."
        )
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable_elems = sum(p.numel() for p in trainable_params)
    n_total_elems = sum(p.numel() for p in model.parameters())
    print(
        f"[grpo] {phase_name} trainable: {trainable_tensors} tensors "
        f"({n_trainable_elems / 1e6:.2f}M / {n_total_elems / 1e6:.1f}M params), "
        f"lora_rank={model.config.loop_lora_rank}, apply_lora_on_pass0={model.config.apply_lora_on_pass0}, "
        f"fusion_init={model.model.input_fusion.diagnostics()}"
    )

    optimizer = build_optimizer(
        model,
        lr=args.lr,
        fusion_lr=args.fusion_lr,
        loop_lr=args.lr,
        weight_decay=args.weight_decay,
    )
    warmup_steps = int(math.ceil(args.steps * args.warmup_ratio))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=max(1, args.steps),
    )

    math_levels = [int(x.strip()) for x in str(args.math_levels).split(",") if x.strip()]
    train_examples = load_grpo_train_examples(
        dataset_mode=args.train_dataset,
        math_levels=math_levels,
        max_samples=args.max_train_samples,
        seed=args.seed,
    )
    print(
        f"[grpo] Loaded {len(train_examples)} training problems "
        f"(train_dataset={args.train_dataset}, math_levels={math_levels})."
    )

    eval_tasks = [t.strip() for t in str(args.eval_tasks).split(",") if t.strip()]
    val_sets: Dict[str, List[Dict[str, str]]] = {}
    if args.eval_every > 0 and args.eval_samples > 0:
        for task_name in eval_tasks:
            val_sets[task_name] = load_benchmark_examples(task_name, max_samples=args.eval_samples)
            print(f"[grpo] Loaded {len(val_sets[task_name])} {task_name} test problems for periodic Pass@3 checks.")

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    history: List[Dict[str, Any]] = []
    eval_history: List[Dict[str, Any]] = []

    t0 = time.time()
    cursor = 0
    epoch = 0

    for step in range(1, args.steps + 1):
        step_t0 = time.time()
        batch_problems: List[Dict[str, str]] = []
        for _ in range(args.prompts_per_step):
            if cursor >= len(train_examples):
                cursor = 0
                epoch += 1
                rng = random.Random(args.seed + epoch)
                rng.shuffle(train_examples)
            batch_problems.append(train_examples[cursor])
            cursor += 1

        # Prepare prompts replicated group_size times
        prompt_tensors: List[torch.Tensor] = []
        for ex in batch_problems:
            text = format_gsm8k_prompt(tokenizer, ex["question"])
            ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"].squeeze(0)
            for _ in range(args.group_size):
                prompt_tensors.append(ids)

        # 1. Batched rollout generation under autocast bf16 (matches eval speed)
        rollouts: List[GenerationResult] = []
        model.eval()
        amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16_amp else _nullcontext()
        with torch.no_grad():
            with amp_ctx:
                for start in range(0, len(prompt_tensors), args.decode_batch_size):
                    chunk = [p.to(device) for p in prompt_tensors[start : start + args.decode_batch_size]]
                    rollouts.extend(
                        dloop_block_diffusion_generate_batch(
                            model=model,
                            prompt_ids=chunk,
                            num_extra_loops=0 if unlooped_lora else args.extra_loops,
                            max_new_tokens=args.max_new_tokens,
                            block_length=args.block_length,
                            confidence_threshold=args.confidence_threshold,
                            remasking_strategy=args.strategy,
                            stopping_token_ids=stop_ids,
                            adaptive_loop=not unlooped_lora,
                            loop_gate_threshold=args.confidence_threshold,
                            adaptive_accept_rule=args.adaptive_accept_rule,
                            temperature=1.0,
                            top_k=0,
                            top_p=1.0,
                            record_trace=True,
                            trace_pass0=unlooped_lora,
                        )
                    )
        rollout_s = time.time() - step_t0

        # 2. Grade each group and compute group-normalized advantages
        advantages: List[float] = []
        rewards_all: List[float] = []
        correct_count = 0
        pass_groups = 0
        active_groups = 0
        stopped_count = 0
        total_gen_tokens = 0

        use_strict_boxed = bool(getattr(args, "strict_boxed", True))
        use_per_rollout_norm = bool(getattr(args, "per_rollout_norm", True))
        for g_idx, ex in enumerate(batch_problems):
            grp = rollouts[g_idx * args.group_size : (g_idx + 1) * args.group_size]
            grp_rewards: List[float] = []
            grp_ok: List[bool] = []
            grp_traced_counts: List[int] = []
            for res in grp:
                gen_text = _safe_decode(tokenizer, res.generated_ids)
                ex_task = ex.get("task", "gsm8k")
                visible = gen_text.split("</think>")[-1] if "</think>" in gen_text else gen_text
                if ex_task == "math500" or use_strict_boxed:
                    pred = extract_last_boxed(visible)
                else:
                    pred = extract_gsm8k_pred(gen_text)
                if ex_task == "gsm8k" and use_strict_boxed:
                    ok = is_gsm8k_correct(pred, ex["gold"]) or is_math_correct(pred, ex["gold"])
                    rew = (1.0 if ok else 0.0) - (0.0 if res.stopped_by_eos else args.truncation_penalty)
                else:
                    rew, ok = compute_rollout_reward(
                        pred,
                        ex["gold"],
                        res.stopped_by_eos,
                        task=ex_task,
                        truncation_penalty=args.truncation_penalty,
                    )
                grp_rewards.append(rew)
                grp_ok.append(ok)
                grp_traced_counts.append(sum(len(s["positions"]) for s in (res.trace or [])))
                correct_count += int(ok)
                stopped_count += int(res.stopped_by_eos)
                total_gen_tokens += res.num_generated_tokens
            if any(grp_ok):
                pass_groups += 1
            if use_per_rollout_norm:
                # Standardize advantages strictly over rollouts that actually triggered loops
                # so groups with untraced positive rollouts cannot leave orphan negative gradients.
                traced_idx = [j for j, tc in enumerate(grp_traced_counts) if tc > 0]
                grp_adv = [0.0] * len(grp)
                if len(traced_idx) >= 2:
                    sub_adv = group_advantages([grp_rewards[j] for j in traced_idx])
                    for k_sub, j in enumerate(traced_idx):
                        grp_adv[j] = sub_adv[k_sub]
            else:
                grp_adv = group_advantages(grp_rewards)
            if any(abs(a) > 0.0 for a in grp_adv):
                active_groups += 1
            rewards_all.extend(grp_rewards)
            advantages.extend(grp_adv)

        # Count active rollouts and total loop-committed tokens across rollouts with non-zero advantage
        active_indices = [
            i for i, (res, adv) in enumerate(zip(rollouts, advantages))
            if abs(adv) > 1e-12 and res.trace
        ]
        total_traced_tokens = sum(
            sum(len(s["positions"]) for s in (rollouts[i].trace or []))
            for i in active_indices
        )

        # 3. GRPO trace replay & optimizer update
        upd_t0 = time.time()
        pg_sum = 0.0
        kl_sum = 0.0
        max_lp_diff = 0.0
        clipped_sum = 0.0
        grad_norm = 0.0
        norm_denom = float(len(active_indices)) if use_per_rollout_norm else float(total_traced_tokens)

        if total_traced_tokens > 0 and norm_denom > 0.0:
            loss_scale = 1.0 / norm_denom
            for _grpo_ep in range(args.grpo_epochs):
                optimizer.zero_grad(set_to_none=True)
                ep_pg = 0.0
                ep_kl = 0.0
                ep_clip = 0.0
                for g_idx in range(len(batch_problems)):
                    g_start = g_idx * args.group_size
                    g_end = (g_idx + 1) * args.group_size
                    stats = replay_group_grpo_step(
                        model,
                        rollouts[g_start:g_end],
                        advantages[g_start:g_end],
                        block_length=args.block_length,
                        kl_beta=args.kl_beta,
                        clip_eps=args.clip_eps,
                        clip_eps_high=args.clip_eps_high,
                        loss_scale=loss_scale,
                        use_bf16_amp=use_bf16_amp,
                        backward=True,
                        per_rollout_norm=use_per_rollout_norm,
                        unlooped_lora=unlooped_lora,
                    )
                    ep_pg += stats["pg_loss_sum"]
                    ep_kl += stats["kl_sum"]
                    ep_clip += stats["clipped"]
                    if stats["max_logp_diff"] > max_lp_diff:
                        max_lp_diff = stats["max_logp_diff"]
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm).item())
                optimizer.step()
                pg_sum = ep_pg
                kl_sum = ep_kl
                clipped_sum = ep_clip
            scheduler.step()
        else:
            scheduler.step()

        update_s = time.time() - upd_t0
        n_roll = max(1, len(rollouts))
        log_denom = max(1.0, norm_denom)
        rec = {
            "step": step,
            "mean_reward": round(sum(rewards_all) / n_roll, 4),
            "sample_acc_pct": round(100.0 * correct_count / n_roll, 2),
            "group_pass_pct": round(100.0 * pass_groups / max(1, len(batch_problems)), 2),
            "active_groups": active_groups,
            "active_rollouts": len(active_indices),
            "stopped_pct": round(100.0 * stopped_count / n_roll, 2),
            "mean_tokens": round(total_gen_tokens / n_roll, 2),
            "traced_tokens": total_traced_tokens,
            "pg_loss": round(pg_sum / log_denom, 5),
            "kl": round(kl_sum / log_denom, 5),
            "clip_frac": round(clipped_sum / max(1, total_traced_tokens), 4),
            "max_logp_diff": round(max_lp_diff, 5),
            "grad_norm": round(grad_norm, 4),
            "lr": float(scheduler.get_last_lr()[0]),
            "rho_spec_D": round(model.model.input_fusion.diagnostics()["rho_spec_D"], 5),
            "rollout_s": round(rollout_s, 1),
            "update_s": round(update_s, 1),
            "elapsed_s": round(time.time() - t0, 1),
        }
        history.append(rec)
        print(
            f"[grpo] step {step:3d}/{args.steps} | acc={rec['sample_acc_pct']:5.1f}% "
            f"pass@{args.group_size}={rec['group_pass_pct']:5.1f}% stop={rec['stopped_pct']:5.1f}% "
            f"tok={rec['mean_tokens']:5.1f} | active_g={active_groups}/{len(batch_problems)} "
            f"traced={total_traced_tokens} | pg={rec['pg_loss']:+.4f} kl={rec['kl']:.4f} "
            f"gnorm={rec['grad_norm']:.2f} rhoD={rec['rho_spec_D']:.4f} | "
            f"roll={rollout_s:.1f}s upd={update_s:.1f}s",
            flush=True,
        )

        (output_root / "grpo_log.json").write_text(
            json.dumps(
                {
                    "backbone_provenance": backbone_provenance,
                    "strategy": args.strategy,
                    "adaptive_accept_rule": args.adaptive_accept_rule,
                    "per_rollout_norm": use_per_rollout_norm,
                    "strict_boxed": use_strict_boxed,
                    "confidence_threshold": args.confidence_threshold,
                    "max_new_tokens": args.max_new_tokens,
                    "clip_eps": args.clip_eps,
                    "clip_eps_high": args.clip_eps_high,
                    "history": history,
                    "eval_history": eval_history,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # Built-in collapse watchdog: abort early instead of burning GPU hours on a diverged policy
        wd_win = max(1, int(getattr(args, "watchdog_window", 3)))
        max_kl_abort = getattr(args, "max_kl_abort", 0.60)
        min_acc_abort = getattr(args, "min_acc_abort", 40.0)
        if len(history) >= wd_win:
            recent = history[-wd_win:]
            avg_recent_kl = sum(x["kl"] for x in recent) / wd_win
            avg_recent_acc = sum(x["sample_acc_pct"] for x in recent) / wd_win
            if max_kl_abort is not None and avg_recent_kl > float(max_kl_abort):
                print(
                    f"[grpo] WATCHDOG ABORT at step {step}: rolling-{wd_win} KL={avg_recent_kl:.4f} > {max_kl_abort}.",
                    flush=True,
                )
                sys.exit(42)
            if min_acc_abort is not None and avg_recent_acc < float(min_acc_abort):
                print(
                    f"[grpo] WATCHDOG ABORT at step {step}: rolling-{wd_win} acc={avg_recent_acc:.2f}% < {min_acc_abort}%.",
                    flush=True,
                )
                sys.exit(42)

        if args.save_every > 0 and step % args.save_every == 0 and step < args.steps:
            verify_expected_backbone_sha256(compute_backbone_fingerprint(model), initial_backbone_sha256)
            save_checkpoint(
                model,
                tokenizer,
                output_root / f"checkpoint-step-{step}",
                step,
                history,
            )

        if val_sets and args.eval_every > 0 and step % args.eval_every == 0:
            for task_name, task_examples in val_sets.items():
                print(
                    f"[grpo] Running {len(task_examples)}-problem {task_name} avg@3 / any@3 validation at step {step}...",
                    flush=True,
                )
                with torch.no_grad():
                    with amp_ctx:
                        ev = evaluate_single_setting(
                            model=model,
                            tokenizer=tokenizer,
                            examples=task_examples,
                            task=task_name,
                            num_extra_loops=0 if unlooped_lora else args.extra_loops,
                            confidence_threshold=args.confidence_threshold,
                            max_new_tokens=args.max_new_tokens,
                            block_length=args.block_length,
                            remasking_strategy=args.strategy,
                            stop_ids=stop_ids,
                            decode_batch_size=args.decode_batch_size,
                            adaptive_loop=not unlooped_lora,
                            loop_gate_threshold=args.confidence_threshold,
                            adaptive_accept_rule=args.adaptive_accept_rule,
                            num_samples=3,
                            temperature=1.0,
                            top_k=0,
                            top_p=1.0,
                            strict_boxed=(args.strategy != "dloop_dynamic"),
                        )
                ev_sum = dict(ev["summary"])
                ev_sum["grpo_step"] = step
                ev_sum["task"] = task_name
                print(
                    f"[grpo] val {task_name} @ step {step}: avg@3={ev_sum['avg_at_k_pct']:.2f}% "
                    f"(any@3={ev_sum['pass_at_k_any_pct']:.2f}%, mean_tok={ev_sum['mean_tokens']:.1f}, "
                    f"backbone={ev_sum['backbone_sha256']})",
                    flush=True,
                )
                eval_history.append(ev_sum)
            (output_root / "grpo_log.json").write_text(
                json.dumps(
                    {
                        "backbone_provenance": backbone_provenance,
                        "strategy": args.strategy,
                        "confidence_threshold": args.confidence_threshold,
                        "max_new_tokens": args.max_new_tokens,
                        "clip_eps": args.clip_eps,
                        "clip_eps_high": args.clip_eps_high,
                        "history": history,
                        "eval_history": eval_history,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

    verify_expected_backbone_sha256(compute_backbone_fingerprint(model), initial_backbone_sha256)
    final_dir = output_root / "final"
    print(f"[grpo] Saving final checkpoint to {final_dir} (backbone_sha256={initial_backbone_sha256} verified frozen)...", flush=True)
    save_checkpoint(model, tokenizer, final_dir, args.steps, history)
    return {
        "final_checkpoint": str(final_dir),
        "backbone_provenance": backbone_provenance,
        "history": history,
        "eval_history": eval_history,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Loop-only GRPO for SDAR + dLoop")
    p.add_argument("--model-dir", type=str, required=True)
    p.add_argument("--tokenizer-dir", type=str, default=None)
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--expected-backbone-sha256", type=str, default=None, help="Fail fast unless loaded model matches this backbone_sha256 or backbone_probe64_sha256.")
    p.add_argument("--block-length", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--extra-loops", type=int, default=2)
    p.add_argument("--unlooped-lora", action="store_true", help="Control ablation: apply the same layer 14-19 LoRA on pass 0 (k=0, zero extra loops, zero Parcae fusion).")
    p.add_argument("--strategy", type=str, default="low_confidence_dynamic", choices=["low_confidence_dynamic", "dloop_dynamic", "low_confidence_static"])
    p.add_argument("--confidence-threshold", type=float, default=0.90)
    p.add_argument("--adaptive-accept-rule", type=str, default="monotone", choices=["monotone", "overwrite"])
    p.add_argument("--fusion-init-d", type=float, default=None, help="Optional initial Parcae h-gate D in (0, 1) (e.g. 0.05 for near-anchor init; default keeps 0.5).")
    p.add_argument("--fusion-init-delta", type=float, default=None, help="Optional initial Parcae anchor-gate delta > 0 (e.g. 0.95 for near-anchor init; default keeps 0.5).")
    p.add_argument("--strict-boxed", action=argparse.BooleanOptionalAction, default=True, help="Require \\boxed{} answer extraction in GSM8K train rollout rewards to match official eval.")
    p.add_argument("--per-rollout-norm", action=argparse.BooleanOptionalAction, default=True, help="Normalize GRPO loss equally per active traced rollout (1 / T_i) so high-uncertainty wrong rollouts cannot create net-negative bias.")
    p.add_argument("--max-kl-abort", type=float, default=0.60, help="Watchdog: abort cleanly (exit 42) if rolling KL exceeds this threshold.")
    p.add_argument("--min-acc-abort", type=float, default=40.0, help="Watchdog: abort cleanly (exit 42) if rolling train accuracy (%) falls below this threshold.")
    p.add_argument("--watchdog-window", type=int, default=3, help="Rolling step window for collapse watchdog checks.")
    p.add_argument("--loop-lora-rank", type=int, default=32)
    p.add_argument("--loop-lora-alpha", type=float, default=32.0)

    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--prompts-per-step", type=int, default=16)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--decode-batch-size", type=int, default=64)
    p.add_argument("--grpo-epochs", type=int, default=1)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--clip-eps-high", type=float, default=None, help="Optional asymmetric upper PPO clip bound (DAPO Clip-Higher, e.g. 0.28). Defaults to --clip-eps.")
    p.add_argument("--kl-beta", type=float, default=0.04)
    p.add_argument("--truncation-penalty", type=float, default=0.2)

    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--fusion-lr", type=float, default=1.5e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--master-fp32", action=argparse.BooleanOptionalAction, default=True)

    p.add_argument("--train-dataset", type=str, default="math", choices=["math", "gsm8k", "mix"])
    p.add_argument("--math-levels", type=str, default="1,2,3")
    p.add_argument("--eval-tasks", type=str, default="gsm8k,math500")
    p.add_argument("--max-train-samples", type=int, default=None)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--eval-samples", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default=None)
    return p


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    run_grpo(args)


if __name__ == "__main__":
    main()
