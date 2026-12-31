"""Confidence-aware looped block-diffusion decoding for SDAR + dLoop."""

from __future__ import annotations

import argparse
import contextlib
import math
import random
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, GenerationConfig
from transformers.cache_utils import DynamicCache

from .modeling_sdar_dloop import RowSubsetKVCache, SDARDLoopForCausalLM, StaticBlockKVCache

LOOP_TRIGGER_CONFIDENCE = "confidence"
LOOP_TRIGGER_RANDOM = "random"
_LOOP_TRIGGERS = (LOOP_TRIGGER_CONFIDENCE, LOOP_TRIGGER_RANDOM)


def validate_loop_trigger(
    loop_trigger: str,
    loop_trigger_prob: float,
    *,
    adaptive_loop: bool,
    num_extra_loops: int,
) -> str:
    """Normalize the extra-pass start rule. Remasking still uses `confidence_threshold`."""
    trigger = str(loop_trigger)
    if trigger not in _LOOP_TRIGGERS:
        raise ValueError(f"loop_trigger must be 'confidence' or 'random', got {loop_trigger!r}")
    if trigger == LOOP_TRIGGER_RANDOM:
        if not adaptive_loop or int(num_extra_loops) <= 0:
            raise ValueError("random loop trigger requires adaptive_loop=True and num_extra_loops > 0")
        if not (0.0 <= float(loop_trigger_prob) <= 1.0):
            raise ValueError(f"loop_trigger_prob must be in [0, 1], got {loop_trigger_prob}")
    return trigger


def loop_trigger_row_seed(prompt_ids: torch.Tensor, base_seed: int) -> int:
    """Stable per-prompt seed so batched decode does not change which steps loop."""
    h = (int(base_seed) + 0x9E3779B9) & 0xFFFFFFFF
    for tok in prompt_ids.detach().to("cpu").view(-1).tolist():
        h = (h * 1664525 + int(tok) + 1013904223) & 0xFFFFFFFF
    return int(h)


def random_loop_should_trigger(row_seed: int, denoise_ord: int, prob: float) -> bool:
    """Bernoulli start decision for one denoising step. Independent of token sampling.

    `denoise_ord` is the row's own step count so far. Absolute block index would
    change under batched left-padding, and eval can decode a leftover row alone.
    """
    mixed = (int(row_seed) ^ ((int(denoise_ord) + 1) * 0x85EBCA6B)) & 0xFFFFFFFF
    return random.Random(mixed).random() < float(prob)


@dataclass
class GenerationResult:
    """Detailed output and efficiency accounting for one generated sequence."""

    full_ids: torch.LongTensor
    generated_ids: List[int]
    num_generated_tokens: int
    denoising_steps: int
    kv_commit_passes: int
    prefill_passes: int
    num_extra_loops: int
    loop_cost_ratio: float
    tpf_raw: float
    tpf_adj: float
    tpf_all_calls_adj: float
    elapsed_s: float
    stopped_by_eos: bool
    Candidate_flips: int
    extra_loop_passes: int = 0
    extra_coda_passes: int = 0
    loop_triggered_steps: int = 0
    # Blank-looks on triggered second looks. A blank counted on two passes counts twice.
    slots_protected: int = 0
    slots_reconsidered: int = 0
    slots_accepted: int = 0
    slots_refused: int = 0
    slots_taken_lower: int = 0
    slots_changed: int = 0
    accept_conf_gain: float = 0.0
    trace: Optional[List[Dict[str, Any]]] = None


def _sample_or_greedy(
    logits: torch.Tensor,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(predicted_tokens, commit_confidence, distribution_confidence)`.

    `distribution_confidence` is dLoop Eq. `C_t(i) = max_y p_theta(x_i = y | x_t, k)`.
    When `temperature <= 0`, the token is the argmax and both confidences are that max.
    When sampling, the written token is a draw and `commit_confidence` is that draw's
    probability, which is what the commit threshold already uses. The keep-if-surer
    rule compares `distribution_confidence`, so a lucky draw cannot beat a surer pass.
    """
    probs_raw = F.softmax(logits, dim=-1, dtype=torch.float32)
    max_conf, greedy_tok = torch.max(probs_raw, dim=-1)

    if temperature <= 0.0:
        return greedy_tok, max_conf, max_conf

    scaled = logits.float() / temperature
    if top_k > 0:
        vals, _ = torch.topk(scaled, min(top_k, scaled.shape[-1]))
        scaled = torch.where(scaled < vals[..., -1, None], torch.full_like(scaled, float("-inf")), scaled)
    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
        cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        remove = cum_probs > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        scatter_mask = torch.scatter(torch.zeros_like(scaled, dtype=torch.bool), -1, sorted_idx, remove)
        scaled = scaled.masked_fill(scatter_mask, float("-inf"))

    sampled_probs = F.softmax(scaled, dim=-1)
    flat_tok = torch.multinomial(sampled_probs.view(-1, sampled_probs.shape[-1]), num_samples=1)
    tok = flat_tok.view(*logits.shape[:-1])
    tok_conf = torch.gather(probs_raw, -1, tok.unsqueeze(-1)).squeeze(-1)
    return tok, tok_conf, max_conf


def _predict_masked_positions(
    lm_head: torch.nn.Module,
    normed_hidden: torch.Tensor,
    active_mask: torch.Tensor,
    *,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    chunk_size: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project only active/uncommitted positions through ``lm_head`` and score them.

    Returns `(tokens, commit_confidence, distribution_confidence)`. Exact equivalent of
    running ``lm_head`` + ``_sample_or_greedy`` over the whole block, while skipping
    already-committed slots and keeping fp32 softmax scratch bounded.
    """
    bsz, blk_len = active_mask.shape
    device = normed_hidden.device
    pred_tok = torch.zeros((bsz, blk_len), dtype=torch.long, device=device)
    pred_conf = torch.zeros((bsz, blk_len), dtype=torch.float32, device=device)
    pred_max = torch.zeros((bsz, blk_len), dtype=torch.float32, device=device)
    h_sel = normed_hidden[active_mask]
    n_sel = int(h_sel.shape[0])
    if n_sel == 0:
        return pred_tok, pred_conf, pred_max

    if temperature <= 0.0:
        tok_chunks: List[torch.Tensor] = []
        conf_chunks: List[torch.Tensor] = []
        for start in range(0, n_sel, chunk_size):
            logits_chunk = lm_head(h_sel[start : start + chunk_size])
            probs_chunk = F.softmax(logits_chunk, dim=-1, dtype=torch.float32)
            c_chunk, t_chunk = torch.max(probs_chunk, dim=-1)
            tok_chunks.append(t_chunk)
            conf_chunks.append(c_chunk)
        tok_sel = tok_chunks[0] if len(tok_chunks) == 1 else torch.cat(tok_chunks, dim=0)
        conf_sel = conf_chunks[0] if len(conf_chunks) == 1 else torch.cat(conf_chunks, dim=0)
        max_sel = conf_sel
    else:
        logits_sel = lm_head(h_sel)
        tok_sel, conf_sel, max_sel = _sample_or_greedy(
            logits_sel,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )

    pred_tok[active_mask] = tok_sel
    pred_conf[active_mask] = conf_sel
    pred_max[active_mask] = max_sel
    return pred_tok, pred_conf, pred_max


def _second_look_tally(
    old_conf: torch.Tensor,
    new_conf: torch.Tensor,
    old_tok: torch.Tensor,
    new_tok: torch.Tensor,
    active: torch.Tensor,
    sure: torch.Tensor,
    rule: str,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-row counts of how a second look treated each still-blank slot.

    Returns sums over the block: protected, reconsidered, accepted, refused,
    taken_lower, token_changed, and the confidence gain on accepted slots.
    """
    unsure = active & ~sure
    rose = unsure & (new_conf > old_conf)
    if rule == "monotone":
        taken = rose
        protected = active & sure
        refused = unsure & ~rose
        taken_lower = torch.zeros_like(active)
    else:
        taken = active
        protected = torch.zeros_like(active)
        refused = torch.zeros_like(active)
        taken_lower = active & (new_conf < old_conf)
    changed = taken & (new_tok != old_tok)
    gain = torch.where(rose, new_conf - old_conf, torch.zeros_like(new_conf))
    return (
        protected.sum(dim=-1),
        unsure.sum(dim=-1),
        rose.sum(dim=-1),
        refused.sum(dim=-1),
        taken_lower.sum(dim=-1),
        changed.sum(dim=-1),
        gain.sum(dim=-1),
    )


def select_commit_positions(
    mask_index_1d: torch.Tensor,
    confidence_1d: torch.Tensor,
    remaining_steps: int,
    confidence_threshold: float = 0.85,
    strategy: str = "dloop_dynamic",
    window_span: Optional[int] = None,
    min_candidates_in_window: int = 4,
) -> torch.Tensor:
    """Select uncommitted positions within the active block to commit at this denoising step.

    Implements dLoop Section 'Decode' (expanding frontier window `W_t` + threshold `C_t(i) >= tau`
    + minimum-progress guarantee `m_t = ceil(|U_t| / s_t)`), plus SDAR's static baseline.
    """
    uncommitted_idx = mask_index_1d.nonzero(as_tuple=True)[0]
    num_uncommitted = int(uncommitted_idx.numel())
    transfer = torch.zeros_like(mask_index_1d, dtype=torch.bool)
    if num_uncommitted == 0:
        return transfer

    s_t = max(1, int(remaining_steps))
    min_commit = max(1, math.ceil(num_uncommitted / s_t))

    # Build candidate frontier W_t <= U_t (when block_length is small, e.g. 4, W_t == U_t)
    if window_span is not None and window_span < mask_index_1d.numel():
        left = int(uncommitted_idx[0].item())
        right = left + window_span
        in_span = uncommitted_idx[uncommitted_idx < right]
        if in_span.numel() < min(min_candidates_in_window, num_uncommitted):
            cand_idx = uncommitted_idx[: min(min_candidates_in_window, num_uncommitted)]
        else:
            cand_idx = in_span
    else:
        cand_idx = uncommitted_idx

    min_commit = min(min_commit, int(cand_idx.numel()))
    cand_conf = confidence_1d[cand_idx]

    if strategy == "sequential":
        chosen = cand_idx[:min_commit]
        transfer[chosen] = True
        return transfer

    if strategy == "low_confidence_static":
        _, top_rel = torch.topk(cand_conf, k=min_commit)
        transfer[cand_idx[top_rel]] = True
        return transfer

    if strategy in ("dloop_dynamic", "low_confidence_dynamic"):
        above = cand_conf >= confidence_threshold
        if int(above.sum().item()) >= min_commit:
            transfer[cand_idx[above]] = True
        else:
            _, top_rel = torch.topk(cand_conf, k=min_commit)
            transfer[cand_idx[top_rel]] = True
        return transfer

    raise ValueError(f"Unknown commitment strategy: {strategy}")


def commit_block_positions(
    confidence: torch.Tensor,
    uncommitted: torch.Tensor,
    remaining_steps: Union[int, torch.Tensor],
    confidence_threshold: float,
) -> torch.Tensor:
    """Commit a whole block on GPU. Same rule as ``select_commit_positions`` for blocks of length <= 8.

    ``confidence`` and ``uncommitted`` have shape ``[batch, block]``. The frontier window used for
    blocks longer than 8 is not applied here.
    """
    if confidence.ndim != 2 or uncommitted.shape != confidence.shape:
        raise ValueError("confidence and uncommitted must share shape [batch, block]")
    remaining = (
        remaining_steps.clamp(min=1)
        if isinstance(remaining_steps, torch.Tensor)
        else max(1, int(remaining_steps))
    )
    scores = confidence.masked_fill(~uncommitted, float("-inf"))
    n_uncommitted = uncommitted.sum(dim=-1)
    n_above = ((confidence >= confidence_threshold) & uncommitted).sum(dim=-1)
    min_commit = torch.div(n_uncommitted + remaining - 1, remaining, rounding_mode="floor")
    min_commit = torch.minimum(min_commit, n_uncommitted)
    use_threshold = n_above >= min_commit
    threshold_commit = (confidence >= confidence_threshold) & uncommitted
    _, top_idx = torch.topk(scores, k=scores.shape[-1], dim=-1)
    rank = torch.arange(scores.shape[-1], device=scores.device).view(1, -1).expand_as(scores)
    take = rank < min_commit.unsqueeze(-1)
    top_commit = torch.zeros_like(uncommitted)
    top_commit.scatter_(1, top_idx, take)
    top_commit = top_commit & uncommitted
    return torch.where(use_threshold.unsqueeze(-1), threshold_commit, top_commit)


def _frontier_candidates_and_min_commit(
    uncommitted: torch.Tensor,
    remaining_steps: Union[int, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(candidates, min_commit)` for `dloop_dynamic` (including the `B > 8` frontier window)."""
    block_length = int(uncommitted.shape[-1])
    remaining = (
        remaining_steps.clamp(min=1)
        if isinstance(remaining_steps, torch.Tensor)
        else max(1, int(remaining_steps))
    )
    num_u = uncommitted.sum(dim=-1)
    if block_length <= 8:
        candidates = uncommitted
        min_commit = torch.div(num_u + remaining - 1, remaining, rounding_mode="floor")
        min_commit = torch.minimum(min_commit, num_u)
        return candidates, min_commit

    idx = torch.arange(block_length, device=uncommitted.device).view(1, -1)
    # span = max(8, ceil(8 + (1 - |U|/B) * (B - 8))), in integer arithmetic so the ceil matches Python.
    numer = block_length * 8 + (block_length - num_u) * (block_length - 8)
    span = torch.div(numer + block_length - 1, block_length, rounding_mode="floor").clamp(min=8)
    first = torch.where(uncommitted, idx.expand_as(uncommitted), torch.full_like(idx, block_length)).min(dim=-1).values
    in_span = uncommitted & (idx < (first + span).unsqueeze(-1))
    need = torch.minimum(num_u, torch.full_like(num_u, min(8, block_length)))
    rank = uncommitted.to(torch.long).cumsum(dim=-1)
    prefix = uncommitted & (rank <= need.unsqueeze(-1))
    candidates = torch.where((in_span.sum(dim=-1) < need).unsqueeze(-1), prefix, in_span)

    min_commit = torch.div(num_u + remaining - 1, remaining, rounding_mode="floor")
    min_commit = torch.minimum(min_commit, candidates.sum(dim=-1))
    return candidates, min_commit


def commit_frontier_positions(
    confidence: torch.Tensor,
    uncommitted: torch.Tensor,
    remaining_steps: Union[int, torch.Tensor],
    confidence_threshold: float,
) -> torch.Tensor:
    """Batched ``select_commit_positions`` for ``dloop_dynamic``, including the B>8 frontier window."""
    if confidence.ndim != 2 or uncommitted.shape != confidence.shape:
        raise ValueError("confidence and uncommitted must share shape [batch, block]")
    if confidence.shape[-1] <= 8:
        return commit_block_positions(confidence, uncommitted, remaining_steps, confidence_threshold)

    block_length = int(confidence.shape[-1])
    candidates, min_commit = _frontier_candidates_and_min_commit(uncommitted, remaining_steps)
    n_above = ((confidence >= confidence_threshold) & candidates).sum(dim=-1)
    use_threshold = n_above >= min_commit
    threshold_commit = (confidence >= confidence_threshold) & candidates
    scores = confidence.masked_fill(~candidates, float("-inf"))
    _, top_idx = torch.topk(scores, k=block_length, dim=-1)
    order = torch.arange(block_length, device=confidence.device).view(1, -1).expand_as(scores)
    take = order < min_commit.unsqueeze(-1)
    top_commit = torch.zeros_like(uncommitted)
    top_commit.scatter_(1, top_idx, take)
    top_commit = top_commit & candidates
    return torch.where(use_threshold.unsqueeze(-1), threshold_commit, top_commit)


def _flash_sdpa_context() -> Iterator[None]:
    """Prefer the flash kernel shipped inside PyTorch. The separate flash_attn package is not required."""
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except ImportError:
        return contextlib.nullcontext()
    return sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])


@torch.no_grad()
def dloop_greedy_same_length_batch(
    model: SDARDLoopForCausalLM,
    input_ids: torch.LongTensor,
    *,
    max_new_tokens: int = 256,
    block_length: int = 4,
    confidence_threshold: float = 0.85,
    mask_token_id: Optional[int] = None,
    stopping_token_ids: Optional[Sequence[int]] = None,
) -> List[GenerationResult]:
    """Greedy block-diffusion for several prompts that share one length.

    The active block attends to every token up to itself, which is exactly the block-causal
    mask, so those forwards pass no mask and PyTorch can use its flash kernel. Commit stays
    on GPU. ``k = 0`` and temperature 0, matching the stock GSM8K scratchwork decode.
    """
    model.eval()
    if input_ids.ndim != 2:
        raise ValueError(f"expected [batch, prompt], got {tuple(input_ids.shape)}")
    if block_length > 8:
        raise ValueError("batched greedy decode is for block_length <= 8, where the frontier window is the whole block")
    device = input_ids.device
    bsz, prompt_length = int(input_ids.shape[0]), int(input_ids.shape[1])
    blk_len = int(block_length)
    mask_id = int(mask_token_id if mask_token_id is not None else model.config.mask_token_id)
    stop_set = set(stopping_token_ids) if stopping_token_ids is not None else {151645, 151643}

    num_blocks = (prompt_length + max_new_tokens + blk_len - 1) // blk_len
    total_length = num_blocks * blk_len
    block_ids = torch.arange(num_blocks, device=device)
    block_tril = block_ids[:, None] >= block_ids[None, :]
    full_mask = (
        block_tril.repeat_interleave(blk_len, dim=0)
        .repeat_interleave(blk_len, dim=1)
        .view(1, 1, total_length, total_length)
    )
    position_ids = torch.arange(total_length, device=device).view(1, -1).expand(bsz, -1)
    x = torch.full((bsz, total_length), mask_id, dtype=torch.long, device=device)
    x[:, :prompt_length] = input_ids
    past_key_values = DynamicCache()
    prefill_blocks = prompt_length // blk_len
    prefill_length = prefill_blocks * blk_len

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    if prefill_length > 0:
        model(
            input_ids=x[:, :prefill_length],
            attention_mask=full_mask[:, :, :prefill_length, :prefill_length],
            position_ids=position_ids[:, :prefill_length],
            past_key_values=past_key_values,
            use_cache=True,
            store_kv=True,
            num_extra_loops=0,
        )

    alive = [True] * bsz
    denoise_steps = [0] * bsz
    generated_end = [prompt_length + max_new_tokens] * bsz
    stopped = [False] * bsz

    for blk_idx in range(prefill_blocks, num_blocks):
        if not any(alive):
            break
        b_start = blk_idx * blk_len
        b_end = (blk_idx + 1) * blk_len
        cur_x = x[:, b_start:b_end].clone()
        cur_pos = position_ids[:, b_start:b_end]
        initial_masks = int((cur_x[0] == mask_id).sum().item()) if bsz else 0
        max_steps = max(1, min(blk_len, initial_masks))
        for step_idx in range(max_steps):
            uncommitted = cur_x == mask_id
            alive_t = torch.tensor(alive, dtype=torch.bool, device=device)
            active = uncommitted & alive_t.unsqueeze(1)
            if not bool(active.any()):
                break
            with _flash_sdpa_context():
                out = model(
                    input_ids=cur_x,
                    attention_mask=None,
                    position_ids=cur_pos,
                    past_key_values=past_key_values,
                    use_cache=True,
                    store_kv=False,
                    num_extra_loops=0,
                )
            pred_tok, pred_conf, _pred_max = _sample_or_greedy(out.logits, temperature=0.0)
            transfer = commit_block_positions(
                pred_conf,
                active,
                remaining_steps=max_steps - step_idx,
                confidence_threshold=confidence_threshold,
            )
            cur_x = torch.where(transfer, pred_tok, cur_x)
            for row in range(bsz):
                if alive[row]:
                    denoise_steps[row] += 1
        x[:, b_start:b_end] = cur_x

        gen_start = max(prompt_length, b_start)
        gen_end = min(prompt_length + max_new_tokens, b_end)
        block_tokens = x[:, gen_start:gen_end].tolist()
        for row, tokens in enumerate(block_tokens):
            if not alive[row]:
                continue
            hit_eos = False
            for offset, tok_id in enumerate(tokens):
                if tok_id in stop_set:
                    generated_end[row] = gen_start + offset + 1
                    stopped[row] = True
                    alive[row] = False
                    hit_eos = True
                    break
            if not hit_eos and gen_end >= prompt_length + max_new_tokens:
                generated_end[row] = prompt_length + max_new_tokens
                alive[row] = False
        if not any(alive):
            break
        if gen_end >= prompt_length + max_new_tokens:
            break
        with _flash_sdpa_context():
            model(
                input_ids=cur_x,
                attention_mask=None,
                position_ids=cur_pos,
                past_key_values=past_key_values,
                use_cache=True,
                store_kv=True,
                num_extra_loops=0,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    results: List[GenerationResult] = []
    per_row = elapsed / max(1, bsz)
    for row in range(bsz):
        gen_ids = [tok for tok in x[row, prompt_length : generated_end[row]].tolist() if tok != mask_id]
        results.append(
            GenerationResult(
                full_ids=x[row, : generated_end[row]].detach(),
                generated_ids=gen_ids,
                num_generated_tokens=len(gen_ids),
                denoising_steps=denoise_steps[row],
                kv_commit_passes=0,
                prefill_passes=1 if prefill_length > 0 else 0,
                num_extra_loops=0,
                loop_cost_ratio=1.0,
                tpf_raw=len(gen_ids) / max(1, denoise_steps[row]),
                tpf_adj=len(gen_ids) / max(1, denoise_steps[row]),
                tpf_all_calls_adj=len(gen_ids) / max(1, denoise_steps[row]),
                elapsed_s=per_row,
                stopped_by_eos=stopped[row],
                Candidate_flips=0,
            )
        )
    return results


@torch.no_grad()
def dloop_block_diffusion_generate(
    model: SDARDLoopForCausalLM,
    input_ids: torch.LongTensor,
    *,
    num_extra_loops: int = 1,
    max_new_tokens: int = 256,
    block_length: Optional[int] = None,
    denoising_steps: Optional[int] = None,
    confidence_threshold: float = 0.85,
    remasking_strategy: str = "dloop_dynamic",
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    mask_token_id: Optional[int] = None,
    stopping_token_ids: Optional[Sequence[int]] = None,
    adaptive_loop: bool = False,
    loop_gate_threshold: Optional[float] = None,
    adaptive_accept_rule: str = "overwrite",
    loop_trigger: str = LOOP_TRIGGER_CONFIDENCE,
    loop_trigger_prob: float = 1.0,
    loop_trigger_seed: int = 42,
) -> GenerationResult:
    """Generate tokens using SDAR block-causal KV caching and dLoop recurrent latent refinement."""
    if adaptive_accept_rule not in ("overwrite", "monotone"):
        raise ValueError(f"adaptive_accept_rule must be 'overwrite' or 'monotone', got {adaptive_accept_rule!r}")
    loop_trigger = validate_loop_trigger(
        loop_trigger,
        loop_trigger_prob,
        adaptive_loop=adaptive_loop,
        num_extra_loops=num_extra_loops,
    )
    model.eval()
    device = input_ids.device
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    if input_ids.shape[0] != 1:
        raise ValueError(f"dloop_block_diffusion_generate expects batch_size=1, got {input_ids.shape[0]}")

    blk_len = int(block_length if block_length is not None else model.config.block_length)
    steps_per_block = int(denoising_steps if denoising_steps is not None else blk_len)
    mask_id = int(mask_token_id if mask_token_id is not None else model.config.mask_token_id)
    stop_set = set(stopping_token_ids) if stopping_token_ids is not None else {151645, 151643}

    prompt_length = int(input_ids.shape[1])
    num_blocks = (prompt_length + max_new_tokens + blk_len - 1) // blk_len
    total_length = num_blocks * blk_len

    block_tril = torch.tril(torch.ones((num_blocks, num_blocks), dtype=torch.bool, device=device))
    block_attn_mask = (
        block_tril.repeat_interleave(blk_len, dim=0)
        .repeat_interleave(blk_len, dim=1)
        .unsqueeze(0)
        .unsqueeze(0)
    )  # [1, 1, total_len, total_len]
    position_ids = torch.arange(total_length, device=device, dtype=torch.long).unsqueeze(0)

    x = torch.full((1, total_length), mask_id, dtype=torch.long, device=device)
    x[:, :prompt_length] = input_ids

    head_dim = getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)
    kv_dtype = (
        torch.get_autocast_dtype("cuda")
        if (device.type == "cuda" and torch.is_autocast_enabled("cuda"))
        else model.model.embed_tokens.weight.dtype
    )
    past_key_values = StaticBlockKVCache(
        num_layers=model.config.num_hidden_layers,
        batch_size=1,
        num_kv_heads=model.config.num_key_value_heads,
        max_seq_len=total_length,
        head_dim=head_dim,
        dtype=kv_dtype,
        device=device,
    )
    prefill_blocks = prompt_length // blk_len
    prefill_length = prefill_blocks * blk_len

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    cos_all, sin_all = model.model.rotary_emb(model.model.embed_tokens.weight[:1], position_ids)

    prefill_passes = 0
    kv_commit_passes = 0
    denoise_steps = 0
    extra_loop_passes = 0
    extra_coda_passes = 0
    loop_triggered_steps = 0
    slots_protected = 0
    slots_reconsidered = 0
    slots_accepted = 0
    slots_refused = 0
    slots_taken_lower = 0
    slots_changed = 0
    accept_conf_gain = 0.0
    gate_tau = float(confidence_threshold if loop_gate_threshold is None else loop_gate_threshold)
    trigger_seed = loop_trigger_row_seed(input_ids[0], loop_trigger_seed)
    flips_gpu = torch.zeros((), dtype=torch.long, device=device)

    if prefill_length > 0:
        model(
            input_ids=x[:, :prefill_length],
            attention_mask=block_attn_mask[:, :, :prefill_length, :prefill_length],
            position_ids=position_ids[:, :prefill_length],
            position_embeddings=(cos_all[:, :prefill_length], sin_all[:, :prefill_length]),
            past_key_values=past_key_values,
            use_cache=True,
            store_kv=True,
            num_extra_loops=0,
            return_logits=False,
        )
        prefill_passes += 1

    stopped_by_eos = False
    generated_end = prompt_length
    use_gpu_commit = remasking_strategy == "dloop_dynamic"

    for blk_idx in range(prefill_blocks, num_blocks):
        b_start = blk_idx * blk_len
        b_end = (blk_idx + 1) * blk_len
        cur_x = x[:, b_start:b_end].clone()
        # When b_start > 0, kv_len > q_len and all past + intra-block keys are visible, so None matches block_attn_mask and enables Flash SDPA.
        cur_mask = None if b_start > 0 else block_attn_mask[:, :, b_start:b_end, :b_end]
        cur_pos = position_ids[:, b_start:b_end]
        cur_pos_emb = (cos_all[:, b_start:b_end], sin_all[:, b_start:b_end])

        initial_masks = blk_len if b_start >= prompt_length else int((cur_x == mask_id).sum().item())
        max_steps_this_blk = max(1, min(steps_per_block, initial_masks))
        prev_top1: Optional[torch.Tensor] = None
        prev_uncommitted: Optional[torch.Tensor] = None

        for step_idx in range(max_steps_this_blk):
            mask_index_2d = cur_x == mask_id
            if step_idx > 0 and not bool(mask_index_2d.any()):
                break
            if step_idx == 0 and initial_masks == 0:
                break

            with _flash_sdpa_context() if cur_mask is None else contextlib.nullcontext():
                if adaptive_loop and num_extra_loops > 0:
                    normed_0, h_loop, anchor_e = model.model.forward_pass0_with_states(
                        input_ids=cur_x,
                        attention_mask=cur_mask,
                        position_ids=cur_pos,
                        position_embeddings=cur_pos_emb,
                        past_key_values=past_key_values,
                    )
                    pred_tok, pred_conf, pred_max = _predict_masked_positions(
                        model.lm_head,
                        normed_0,
                        mask_index_2d,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                    )
                    candidates, min_commit = _frontier_candidates_and_min_commit(
                        mask_index_2d,
                        remaining_steps=max_steps_this_blk - step_idx,
                    )
                    n_above = ((pred_conf >= gate_tau) & candidates).sum(dim=-1)
                    if loop_trigger == LOOP_TRIGGER_RANDOM:
                        should_loop = random_loop_should_trigger(
                            trigger_seed, denoise_steps, loop_trigger_prob
                        )
                    else:
                        should_loop = bool((n_above < min_commit).item())
                    if should_loop:
                        loop_triggered_steps += 1
                        pass0_confident = pred_max >= confidence_threshold
                        cur_h = h_loop
                        for _ in range(num_extra_loops):
                            normed_j, cur_h = model.model.forward_extra_loop_step(
                                cur_h,
                                anchor_e,
                                position_embeddings=cur_pos_emb,
                                attention_mask=cur_mask,
                                past_key_values=past_key_values,
                                num_steps=1,
                            )
                            extra_loop_passes += 1
                            extra_coda_passes += 1
                            if adaptive_accept_rule == "monotone":
                                head_mask = mask_index_2d & (~pass0_confident)
                                cand_tok, cand_conf, cand_max = _predict_masked_positions(
                                    model.lm_head,
                                    normed_j,
                                    head_mask,
                                    temperature=temperature,
                                    top_k=top_k,
                                    top_p=top_p,
                                )
                                tally = _second_look_tally(
                                    pred_max, cand_max, pred_tok, cand_tok,
                                    mask_index_2d, pass0_confident, "monotone",
                                )
                                accept = head_mask & (cand_max > pred_max)
                                pred_tok = torch.where(accept, cand_tok, pred_tok)
                                pred_conf = torch.where(accept, cand_conf, pred_conf)
                                pred_max = torch.where(accept, cand_max, pred_max)
                            else:
                                old_tok, old_conf = pred_tok, pred_conf
                                pred_tok, pred_conf, pred_max = _predict_masked_positions(
                                    model.lm_head,
                                    normed_j,
                                    mask_index_2d,
                                    temperature=temperature,
                                    top_k=top_k,
                                    top_p=top_p,
                                )
                                tally = _second_look_tally(
                                    old_conf, pred_conf, old_tok, pred_tok,
                                    mask_index_2d, pass0_confident, "overwrite",
                                )
                            slots_protected += int(tally[0].sum().item())
                            slots_reconsidered += int(tally[1].sum().item())
                            slots_accepted += int(tally[2].sum().item())
                            slots_refused += int(tally[3].sum().item())
                            slots_taken_lower += int(tally[4].sum().item())
                            slots_changed += int(tally[5].sum().item())
                            accept_conf_gain += float(tally[6].sum().item())
                            n_above = ((pred_conf >= gate_tau) & candidates).sum(dim=-1)
                            if bool((n_above >= min_commit).item()):
                                break
                else:
                    out = model.model(
                        input_ids=cur_x,
                        attention_mask=cur_mask,
                        position_ids=cur_pos,
                        position_embeddings=cur_pos_emb,
                        past_key_values=past_key_values,
                        use_cache=True,
                        store_kv=False,
                        num_extra_loops=num_extra_loops,
                    )
                    pred_tok, pred_conf, _pred_max = _predict_masked_positions(
                        model.lm_head,
                        out.last_hidden_state,
                        mask_index_2d,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                    )
                    extra_loop_passes += num_extra_loops
                    extra_coda_passes += num_extra_loops
                    if num_extra_loops > 0:
                        loop_triggered_steps += 1
            denoise_steps += 1

            # Count top-1 candidate flips on slots remaining uncommitted across consecutive steps
            if prev_top1 is not None and prev_uncommitted is not None:
                still_masked = mask_index_2d & prev_uncommitted
                flips_gpu += ((pred_tok != prev_top1) & still_masked).sum()
            prev_top1 = pred_tok
            prev_uncommitted = mask_index_2d

            if use_gpu_commit:
                transfer_2d = commit_frontier_positions(
                    pred_conf,
                    mask_index_2d,
                    remaining_steps=max_steps_this_blk - step_idx,
                    confidence_threshold=confidence_threshold,
                )
                cur_x = torch.where(transfer_2d, pred_tok, cur_x)
            else:
                mask_index = mask_index_2d[0]
                dyn_span: Optional[int] = None
                if remasking_strategy == "dloop_dynamic" and blk_len > 8:
                    num_u = int(mask_index.sum().item())
                    committed_frac = max(0.0, 1.0 - (num_u / float(blk_len)))
                    dyn_span = max(8, math.ceil(8.0 + committed_frac * (blk_len - 8.0)))

                transfer = select_commit_positions(
                    mask_index_1d=mask_index,
                    confidence_1d=pred_conf[0],
                    remaining_steps=max_steps_this_blk - step_idx,
                    confidence_threshold=confidence_threshold,
                    strategy=remasking_strategy,
                    window_span=dyn_span,
                    min_candidates_in_window=min(8, blk_len),
                )
                cur_x[0, transfer] = pred_tok[0, transfer]

        x[:, b_start:b_end] = cur_x

        # Check stopping condition within newly generated portion of this block
        gen_slice_start = max(prompt_length, b_start)
        gen_slice_end = min(prompt_length + max_new_tokens, b_end)
        block_tokens = x[0, gen_slice_start:gen_slice_end].tolist()

        eos_offset = None
        for idx_in_slice, tok_id in enumerate(block_tokens):
            if tok_id in stop_set:
                eos_offset = idx_in_slice
                break

        if eos_offset is not None:
            generated_end = gen_slice_start + eos_offset + 1
            stopped_by_eos = True
            break

        generated_end = gen_slice_end
        if generated_end >= prompt_length + max_new_tokens:
            break

        # Commit finalized clean block KV (pass-0, k=0) before advancing to next block
        with _flash_sdpa_context() if cur_mask is None else contextlib.nullcontext():
            model(
                input_ids=cur_x,
                attention_mask=cur_mask,
                position_ids=cur_pos,
                position_embeddings=cur_pos_emb,
                past_key_values=past_key_values,
                use_cache=True,
                store_kv=True,
                num_extra_loops=0,
                return_logits=False,
            )
        kv_commit_passes += 1

    candidate_flips = int(flips_gpu.item())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_s = time.perf_counter() - t0

    gen_ids = x[0, prompt_length:generated_end].tolist()
    # Filter any residual mask tokens if max_new_tokens cut inside a block
    gen_ids = [t for t in gen_ids if t != mask_id]
    n_tok = len(gen_ids)

    loop_layers = model.config.num_loop_layers
    coda_layers = model.config.num_hidden_layers - model.config.loop_end
    total_layers = model.config.num_hidden_layers
    denom_denoise = max(1, denoise_steps)
    equiv_denoise = denoise_steps + (
        loop_layers * extra_loop_passes + coda_layers * extra_coda_passes
    ) / float(total_layers)
    loop_cost_ratio = equiv_denoise / float(denom_denoise)

    tpf_raw = n_tok / float(denom_denoise)
    tpf_adj = n_tok / max(1.0, equiv_denoise)
    equiv_all_calls = equiv_denoise + kv_commit_passes
    tpf_all_calls_adj = n_tok / max(1.0, equiv_all_calls)

    return GenerationResult(
        full_ids=x[:, :generated_end],
        generated_ids=gen_ids,
        num_generated_tokens=n_tok,
        denoising_steps=denoise_steps,
        kv_commit_passes=kv_commit_passes,
        prefill_passes=prefill_passes,
        num_extra_loops=num_extra_loops,
        loop_cost_ratio=loop_cost_ratio,
        tpf_raw=tpf_raw,
        tpf_adj=tpf_adj,
        tpf_all_calls_adj=tpf_all_calls_adj,
        elapsed_s=elapsed_s,
        stopped_by_eos=stopped_by_eos,
        Candidate_flips=candidate_flips,
        extra_loop_passes=extra_loop_passes,
        extra_coda_passes=extra_coda_passes,
        loop_triggered_steps=loop_triggered_steps,
        slots_protected=slots_protected,
        slots_reconsidered=slots_reconsidered,
        slots_accepted=slots_accepted,
        slots_refused=slots_refused,
        slots_taken_lower=slots_taken_lower,
        slots_changed=slots_changed,
        accept_conf_gain=accept_conf_gain,
    )


def _row_result(
    model: SDARDLoopForCausalLM,
    full_ids: torch.Tensor,
    generated_ids: List[int],
    denoising_steps: int,
    kv_commit_passes: int,
    prefill_passes: int,
    num_extra_loops: int,
    elapsed_s: float,
    stopped_by_eos: bool,
    candidate_flips: int,
    extra_loop_passes: Optional[int] = None,
    extra_coda_passes: int = 0,
    loop_triggered_steps: int = 0,
    slots_protected: int = 0,
    slots_reconsidered: int = 0,
    slots_accepted: int = 0,
    slots_refused: int = 0,
    slots_taken_lower: int = 0,
    slots_changed: int = 0,
    accept_conf_gain: float = 0.0,
) -> GenerationResult:
    gen_ids = [tok for tok in generated_ids if tok != int(model.config.mask_token_id)]
    n_tok = len(gen_ids)
    actual_extra_loops = (
        denoising_steps * num_extra_loops if extra_loop_passes is None else int(extra_loop_passes)
    )
    coda_layers = model.config.num_hidden_layers - model.config.loop_end
    denom_denoise = max(1, denoising_steps)
    equiv_denoise = denoising_steps + (
        model.config.num_loop_layers * actual_extra_loops + coda_layers * int(extra_coda_passes)
    ) / float(model.config.num_hidden_layers)
    loop_cost_ratio = equiv_denoise / float(denom_denoise)
    tpf_raw = n_tok / float(denom_denoise)
    equiv_all_calls = equiv_denoise + kv_commit_passes
    return GenerationResult(
        full_ids=full_ids,
        generated_ids=gen_ids,
        num_generated_tokens=n_tok,
        denoising_steps=denoising_steps,
        kv_commit_passes=kv_commit_passes,
        prefill_passes=prefill_passes,
        num_extra_loops=num_extra_loops,
        loop_cost_ratio=loop_cost_ratio,
        tpf_raw=tpf_raw,
        tpf_adj=n_tok / max(1.0, equiv_denoise),
        tpf_all_calls_adj=n_tok / max(1.0, equiv_all_calls),
        elapsed_s=elapsed_s,
        stopped_by_eos=stopped_by_eos,
        Candidate_flips=candidate_flips,
        extra_loop_passes=actual_extra_loops,
        extra_coda_passes=int(extra_coda_passes),
        loop_triggered_steps=int(loop_triggered_steps),
        slots_protected=int(slots_protected),
        slots_reconsidered=int(slots_reconsidered),
        slots_accepted=int(slots_accepted),
        slots_refused=int(slots_refused),
        slots_taken_lower=int(slots_taken_lower),
        slots_changed=int(slots_changed),
        accept_conf_gain=float(accept_conf_gain),
    )


def _block_visible_mask(
    q_start: int,
    q_end: int,
    kv_end: int,
    pad: torch.Tensor,
    block_length: int,
) -> torch.Tensor:
    """Block-causal visibility with left-pad keys hidden. True means the query may attend."""
    device = pad.device
    query = torch.arange(q_start, q_end, device=device)
    key = torch.arange(kv_end, device=device)
    block_ok = (query // block_length)[:, None] >= (key // block_length)[None, :]
    # Pad queries still need one visible key so softmax stays finite. Real queries never see those pad keys.
    query_is_pad = query[None, :] < pad[:, None]
    key_is_real = key[None, :] >= pad[:, None]
    allow = query_is_pad[:, :, None] | key_is_real[:, None, :]
    return (block_ok[None, None, :, :] & allow[:, None, :, :]).contiguous()


@torch.inference_mode()
def dloop_block_diffusion_generate_batch(
    model: SDARDLoopForCausalLM,
    prompt_ids: Sequence[torch.Tensor],
    *,
    num_extra_loops: int = 0,
    max_new_tokens: int = 256,
    block_length: int,
    denoising_steps: Optional[int] = None,
    confidence_threshold: float = 0.85,
    remasking_strategy: str = "dloop_dynamic",
    mask_token_id: Optional[int] = None,
    stopping_token_ids: Optional[Sequence[int]] = None,
    adaptive_loop: bool = False,
    loop_gate_threshold: Optional[float] = None,
    adaptive_accept_rule: str = "overwrite",
    loop_trigger: str = LOOP_TRIGGER_CONFIDENCE,
    loop_trigger_prob: float = 1.0,
    loop_trigger_seed: int = 42,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    record_trace: bool = False,
    trace_pass0: bool = False,
) -> List[GenerationResult]:
    """Same decode as ``dloop_block_diffusion_generate`` for several prompts at once.

    Prompts of arbitrary lengths are aligned by whole blocks (`pad_r = (max_prefill_blocks - len_r // B) * B`),
    those pad keys are masked, position ids stay unpadded, and per-row `remaining_steps` tracks each row's
    initial mask count in the first response block. That keeps every row's committed tokens, step count,
    and flip count aligned with a solo run without splitting into tiny `len % B` buckets.
    """
    if adaptive_accept_rule not in ("overwrite", "monotone"):
        raise ValueError(f"adaptive_accept_rule must be 'overwrite' or 'monotone', got {adaptive_accept_rule!r}")
    loop_trigger = validate_loop_trigger(
        loop_trigger,
        loop_trigger_prob,
        adaptive_loop=adaptive_loop,
        num_extra_loops=num_extra_loops,
    )
    if remasking_strategy not in ("dloop_dynamic", "low_confidence_dynamic", "low_confidence_static"):
        raise ValueError(
            "dloop_block_diffusion_generate_batch supports 'dloop_dynamic', "
            f"'low_confidence_dynamic', and 'low_confidence_static', got {remasking_strategy!r}"
        )
    model.eval()
    if len(prompt_ids) == 0:
        return []
    device = next(model.parameters()).device
    prompts = [row.to(device=device, dtype=torch.long).view(-1) for row in prompt_ids]
    blk_len = int(block_length)
    lengths = [int(row.shape[0]) for row in prompts]

    bsz = len(prompts)
    steps_per_block = int(denoising_steps if denoising_steps is not None else blk_len)
    mask_id = int(mask_token_id if mask_token_id is not None else model.config.mask_token_id)
    stop_set = set(stopping_token_ids) if stopping_token_ids is not None else {151645, 151643}

    row_prefill_blocks = [length // blk_len for length in lengths]
    prefill_blocks = max(row_prefill_blocks)
    prefill_length = prefill_blocks * blk_len
    pad_list = [(prefill_blocks - pb) * blk_len for pb in row_prefill_blocks]
    pad = torch.tensor(pad_list, dtype=torch.long, device=device)
    prompt_end_row = [pad_list[row] + lengths[row] for row in range(bsz)]

    num_blocks = max(
        (pad_list[row] // blk_len) + (lengths[row] + max_new_tokens + blk_len - 1) // blk_len
        for row in range(bsz)
    )
    total_length = num_blocks * blk_len
    index = torch.arange(total_length, device=device).view(1, -1)
    position_ids = (index - pad.unsqueeze(1)).clamp(min=0)
    x = torch.full((bsz, total_length), mask_id, dtype=torch.long, device=device)
    for row, ids in enumerate(prompts):
        x[row, pad_list[row] : pad_list[row] + ids.shape[0]] = ids

    head_dim = getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)
    kv_dtype = (
        torch.get_autocast_dtype("cuda")
        if (device.type == "cuda" and torch.is_autocast_enabled("cuda"))
        else model.model.embed_tokens.weight.dtype
    )
    past_key_values = StaticBlockKVCache(
        num_layers=model.config.num_hidden_layers,
        batch_size=bsz,
        num_kv_heads=model.config.num_key_value_heads,
        max_seq_len=total_length,
        head_dim=head_dim,
        dtype=kv_dtype,
        device=device,
    )
    has_left_pad = any(p != 0 for p in pad_list)
    full_visible_mask = _block_visible_mask(0, total_length, total_length, pad, blk_len)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()

    cos_all, sin_all = model.model.rotary_emb(model.model.embed_tokens.weight[:1], position_ids)

    row_prefill = [1 if pb > 0 else 0 for pb in row_prefill_blocks]
    if prefill_length > 0:
        model(
            input_ids=x[:, :prefill_length],
            attention_mask=full_visible_mask[:, :, :prefill_length, :prefill_length],
            position_ids=position_ids[:, :prefill_length],
            position_embeddings=(cos_all[:, :prefill_length], sin_all[:, :prefill_length]),
            past_key_values=past_key_values,
            use_cache=True,
            store_kv=True,
            num_extra_loops=0,
            return_logits=False,
        )

    alive = [True] * bsz
    alive_t = torch.ones(bsz, dtype=torch.bool, device=device)
    steps_gpu = torch.zeros(bsz, dtype=torch.long, device=device)
    flips_gpu = torch.zeros(bsz, dtype=torch.long, device=device)
    extra_loops_gpu = torch.zeros(bsz, dtype=torch.long, device=device)
    extra_coda_gpu = torch.zeros(bsz, dtype=torch.long, device=device)
    triggered_gpu = torch.zeros(bsz, dtype=torch.long, device=device)
    protected_gpu = torch.zeros(bsz, dtype=torch.long, device=device)
    reconsidered_gpu = torch.zeros(bsz, dtype=torch.long, device=device)
    accepted_gpu = torch.zeros(bsz, dtype=torch.long, device=device)
    refused_gpu = torch.zeros(bsz, dtype=torch.long, device=device)
    taken_lower_gpu = torch.zeros(bsz, dtype=torch.long, device=device)
    changed_gpu = torch.zeros(bsz, dtype=torch.long, device=device)
    gain_gpu = torch.zeros(bsz, dtype=torch.float32, device=device)
    gate_tau = float(confidence_threshold if loop_gate_threshold is None else loop_gate_threshold)
    trigger_seeds = [loop_trigger_row_seed(row, loop_trigger_seed) for row in prompts]
    kv_commits = [0] * bsz
    generated_end = list(prompt_end_row)
    stopped = [False] * bsz
    traces: Optional[List[List[Dict[str, Any]]]] = [[] for _ in range(bsz)] if record_trace else None

    for blk_idx in range(prefill_blocks, num_blocks):
        if not any(alive):
            break
        b_start = blk_idx * blk_len
        b_end = (blk_idx + 1) * blk_len
        cur_x = x[:, b_start:b_end].clone()
        cur_pos = position_ids[:, b_start:b_end]
        cur_pos_emb = (cos_all[:, b_start:b_end], sin_all[:, b_start:b_end])
        cur_mask = (
            None
            if (not has_left_pad and b_start > 0)
            else full_visible_mask[:, :, b_start:b_end, :b_end]
        )
        initial_masks_row = [
            blk_len if b_start >= prompt_end_row[r] else max(0, b_end - prompt_end_row[r])
            for r in range(bsz)
        ]
        max_steps_row = torch.tensor(
            [max(1, min(steps_per_block, m)) for m in initial_masks_row],
            dtype=torch.long,
            device=device,
        )
        max_steps = int(max_steps_row.max().item())
        prev_top1: Optional[torch.Tensor] = None
        prev_uncommitted: Optional[torch.Tensor] = None

        for step_idx in range(max_steps):
            uncommitted = cur_x == mask_id
            active = uncommitted & alive_t.unsqueeze(1)
            if not bool(active.any()):
                break
            rem_all = (max_steps_row - step_idx).clamp(min=1)
            active_rows = active.any(dim=-1)
            active_idx = active_rows.nonzero(as_tuple=False).squeeze(-1)
            n_act = int(active_idx.numel())
            if n_act == bsz:
                step_x = cur_x
                step_pos = cur_pos
                step_pos_emb = cur_pos_emb
                step_mask = cur_mask
                step_kv: object = past_key_values
                step_active = active
            else:
                step_x = cur_x.index_select(0, active_idx)
                step_pos = cur_pos.index_select(0, active_idx)
                step_pos_emb = (
                    cur_pos_emb[0].index_select(0, active_idx),
                    cur_pos_emb[1].index_select(0, active_idx),
                )
                step_mask = None if cur_mask is None else cur_mask.index_select(0, active_idx)
                step_kv = RowSubsetKVCache(past_key_values, active_idx)
                step_active = active.index_select(0, active_idx)

            with _flash_sdpa_context() if step_mask is None else contextlib.nullcontext():
                act_win_k: Optional[torch.Tensor] = (
                    torch.zeros((n_act, blk_len), dtype=torch.long, device=device) if record_trace else None
                )
                if adaptive_loop and num_extra_loops > 0:
                    normed_0, h_loop_act, anchor_e_act = model.model.forward_pass0_with_states(
                        input_ids=step_x,
                        attention_mask=step_mask,
                        position_ids=step_pos,
                        position_embeddings=step_pos_emb,
                        past_key_values=step_kv,  # type: ignore[arg-type]
                    )
                    act_tok, act_conf, act_max = _predict_masked_positions(
                        model.lm_head, normed_0, step_active,
                        temperature=temperature, top_k=top_k, top_p=top_p,
                    )
                    rem_act = rem_all if n_act == bsz else rem_all.index_select(0, active_idx)
                    if remasking_strategy == "dloop_dynamic":
                        candidates_act, min_commit_act = _frontier_candidates_and_min_commit(
                            step_active,
                            remaining_steps=rem_act,
                        )
                    else:
                        candidates_act = step_active
                        num_u_act = step_active.sum(dim=-1)
                        min_commit_act = torch.div(
                            num_u_act + rem_act.clamp(min=1) - 1,
                            rem_act.clamp(min=1),
                            rounding_mode="floor",
                        )
                        min_commit_act = torch.minimum(min_commit_act, num_u_act)
                    n_above_act = ((act_conf >= gate_tau) & candidates_act).sum(dim=-1)
                    if loop_trigger == LOOP_TRIGGER_RANDOM:
                        random_rel = [
                            rel
                            for rel, global_i in enumerate(active_idx.tolist())
                            if random_loop_should_trigger(
                                trigger_seeds[int(global_i)],
                                int(steps_gpu[int(global_i)].item()),
                                loop_trigger_prob,
                            )
                        ]
                        need_rel = torch.tensor(random_rel, device=device, dtype=torch.long)
                    else:
                        need_rel = (n_above_act < min_commit_act).nonzero(as_tuple=False).squeeze(-1)
                    if int(need_rel.numel()) > 0:
                        triggered_gpu[active_idx.index_select(0, need_rel)] += 1
                        pass0_conf_act = act_max >= confidence_threshold
                        sub_rel = need_rel
                        cur_h = h_loop_act.index_select(0, need_rel)
                        cur_e = anchor_e_act.index_select(0, need_rel)
                        for j_loop in range(num_extra_loops):
                            sub_global = active_idx.index_select(0, sub_rel)
                            if int(sub_global.numel()) == bsz:
                                sub_kv: object = past_key_values
                                sub_pos_emb = cur_pos_emb
                                sub_mask = cur_mask
                            else:
                                sub_kv = RowSubsetKVCache(past_key_values, sub_global)
                                sub_pos_emb = (
                                    cur_pos_emb[0].index_select(0, sub_global),
                                    cur_pos_emb[1].index_select(0, sub_global),
                                )
                                sub_mask = None if cur_mask is None else cur_mask.index_select(0, sub_global)
                            sub_normed, cur_h = model.model.forward_extra_loop_step(
                                cur_h,
                                cur_e,
                                position_embeddings=sub_pos_emb,
                                attention_mask=sub_mask,
                                past_key_values=sub_kv,  # type: ignore[arg-type]
                                num_steps=1,
                            )
                            extra_loops_gpu[sub_global] += 1
                            extra_coda_gpu[sub_global] += 1
                            sub_active = step_active.index_select(0, sub_rel)
                            if adaptive_accept_rule == "monotone":
                                sub_p0_conf = pass0_conf_act.index_select(0, sub_rel)
                                head_mask = sub_active & (~sub_p0_conf)
                                cand_tok, cand_conf, cand_max = _predict_masked_positions(
                                    model.lm_head, sub_normed, head_mask,
                                    temperature=temperature, top_k=top_k, top_p=top_p,
                                )
                                cur_best_tok = act_tok.index_select(0, sub_rel)
                                cur_best_conf = act_conf.index_select(0, sub_rel)
                                cur_best_max = act_max.index_select(0, sub_rel)
                                tally = _second_look_tally(
                                    cur_best_max, cand_max, cur_best_tok, cand_tok,
                                    sub_active, sub_p0_conf, "monotone",
                                )
                                accept = head_mask & (cand_max > cur_best_max)
                                new_tok = torch.where(accept, cand_tok, cur_best_tok)
                                new_conf = torch.where(accept, cand_conf, cur_best_conf)
                                new_max = torch.where(accept, cand_max, cur_best_max)
                                act_tok[sub_rel] = new_tok
                                act_conf[sub_rel] = new_conf
                                act_max[sub_rel] = new_max
                                if act_win_k is not None:
                                    cur_best_k = act_win_k.index_select(0, sub_rel)
                                    act_win_k[sub_rel] = torch.where(
                                        accept, torch.full_like(cur_best_k, j_loop + 1), cur_best_k
                                    )
                                check_conf = new_conf
                            else:
                                cur_best_tok = act_tok.index_select(0, sub_rel)
                                cur_best_conf = act_conf.index_select(0, sub_rel)
                                sub_tok, sub_conf, sub_max = _predict_masked_positions(
                                    model.lm_head, sub_normed, sub_active,
                                    temperature=temperature, top_k=top_k, top_p=top_p,
                                )
                                tally = _second_look_tally(
                                    cur_best_conf, sub_conf, cur_best_tok, sub_tok,
                                    sub_active, pass0_conf_act.index_select(0, sub_rel), "overwrite",
                                )
                                act_tok[sub_rel] = sub_tok
                                act_conf[sub_rel] = sub_conf
                                act_max[sub_rel] = sub_max
                                if act_win_k is not None:
                                    act_win_k[sub_rel] = torch.where(
                                        sub_active,
                                        torch.full_like(act_win_k.index_select(0, sub_rel), j_loop + 1),
                                        act_win_k.index_select(0, sub_rel),
                                    )
                                check_conf = sub_conf
                            protected_gpu[sub_global] += tally[0]
                            reconsidered_gpu[sub_global] += tally[1]
                            accepted_gpu[sub_global] += tally[2]
                            refused_gpu[sub_global] += tally[3]
                            taken_lower_gpu[sub_global] += tally[4].to(torch.long)
                            changed_gpu[sub_global] += tally[5]
                            gain_gpu[sub_global] += tally[6]
                            if j_loop + 1 < num_extra_loops:
                                sub_cands = candidates_act.index_select(0, sub_rel)
                                sub_min = min_commit_act.index_select(0, sub_rel)
                                still_uncertain = ((check_conf >= gate_tau) & sub_cands).sum(dim=-1) < sub_min
                                if not bool(still_uncertain.any()):
                                    break
                                keep_rel = still_uncertain.nonzero(as_tuple=False).squeeze(-1)
                                sub_rel = sub_rel.index_select(0, keep_rel)
                                cur_h = cur_h.index_select(0, keep_rel)
                                cur_e = cur_e.index_select(0, keep_rel)
                else:
                    out = model.model(
                        input_ids=step_x,
                        attention_mask=step_mask,
                        position_ids=step_pos,
                        position_embeddings=step_pos_emb,
                        past_key_values=step_kv,  # type: ignore[arg-type]
                        use_cache=True,
                        store_kv=False,
                        num_extra_loops=num_extra_loops,
                    )
                    act_tok, act_conf, _act_max = _predict_masked_positions(
                        model.lm_head, out.last_hidden_state, step_active,
                        temperature=temperature, top_k=top_k, top_p=top_p,
                    )
                    if act_win_k is not None and num_extra_loops > 0:
                        act_win_k = torch.where(
                            step_active, torch.full_like(act_win_k, num_extra_loops), act_win_k
                        )
                    extra_loops_gpu[active_idx] += num_extra_loops
                    extra_coda_gpu[active_idx] += num_extra_loops
                    if num_extra_loops > 0:
                        triggered_gpu[active_idx] += 1

            if n_act == bsz:
                pred_tok, pred_conf = act_tok, act_conf
                pred_win_k = act_win_k
            else:
                pred_tok = torch.zeros((bsz, blk_len), dtype=torch.long, device=device)
                pred_conf = torch.zeros((bsz, blk_len), dtype=torch.float32, device=device)
                pred_tok[active_idx] = act_tok
                pred_conf[active_idx] = act_conf
                pred_win_k = None
                if act_win_k is not None:
                    pred_win_k = torch.zeros((bsz, blk_len), dtype=torch.long, device=device)
                    pred_win_k[active_idx] = act_win_k
            if prev_top1 is not None and prev_uncommitted is not None:
                still = active & prev_uncommitted
                flips_gpu += ((pred_tok != prev_top1) & still).sum(dim=-1)
            prev_top1 = pred_tok
            prev_uncommitted = active
            if remasking_strategy == "dloop_dynamic":
                transfer = commit_frontier_positions(
                    pred_conf,
                    active,
                    remaining_steps=rem_all,
                    confidence_threshold=confidence_threshold,
                )
            elif remasking_strategy == "low_confidence_dynamic":
                transfer = commit_block_positions(
                    pred_conf,
                    active,
                    remaining_steps=rem_all,
                    confidence_threshold=confidence_threshold,
                )
            else:
                transfer = commit_block_positions(
                    pred_conf,
                    active,
                    remaining_steps=rem_all,
                    confidence_threshold=float("inf"),
                )
            if traces is not None and pred_win_k is not None:
                loop_commit = transfer if trace_pass0 else (transfer & (pred_win_k > 0))
                if bool(loop_commit.any()):
                    rows_hit = loop_commit.any(dim=-1).nonzero(as_tuple=False).squeeze(-1).tolist()
                    cur_x_cpu = cur_x.detach().cpu().tolist()
                    pred_tok_cpu = pred_tok.detach().cpu().tolist()
                    pred_conf_cpu = pred_conf.detach().cpu().tolist()
                    pred_k_cpu = pred_win_k.detach().cpu().tolist()
                    commit_cpu = loop_commit.detach().cpu().tolist()
                    for r in rows_hit:
                        if not alive[r]:
                            continue
                        pos_list = [p for p, ok in enumerate(commit_cpu[r]) if ok]
                        if not pos_list:
                            continue
                        traces[r].append(
                            {
                                "block_start": b_start - pad_list[r],
                                "block_tokens": cur_x_cpu[r],
                                "positions": pos_list,
                                "tokens": [int(pred_tok_cpu[r][p]) for p in pos_list],
                                "win_k": [int(pred_k_cpu[r][p]) for p in pos_list],
                                "old_logp": [math.log(max(float(pred_conf_cpu[r][p]), 1e-12)) for p in pos_list],
                            }
                        )
            cur_x = torch.where(transfer, pred_tok, cur_x)
            steps_gpu += active_rows.to(torch.long)

        x[:, b_start:b_end] = cur_x
        block_x_cpu = x[:, b_start:b_end].tolist()
        still_going = [False] * bsz
        for row, blk_tokens in enumerate(block_x_cpu):
            if not alive[row]:
                continue
            gen_start = max(prompt_end_row[row], b_start)
            gen_limit = min(prompt_end_row[row] + max_new_tokens, b_end)
            if gen_start >= gen_limit:
                alive[row] = False
                continue
            tokens = blk_tokens[gen_start - b_start : gen_limit - b_start]
            hit_eos = False
            for offset, tok_id in enumerate(tokens):
                if tok_id in stop_set:
                    generated_end[row] = gen_start + offset + 1
                    stopped[row] = True
                    alive[row] = False
                    hit_eos = True
                    break
            if hit_eos:
                continue
            generated_end[row] = gen_limit
            if generated_end[row] >= prompt_end_row[row] + max_new_tokens:
                alive[row] = False
                continue
            still_going[row] = True
        alive_t = torch.tensor(alive, dtype=torch.bool, device=device)
        if not any(still_going):
            break
        alive_idx = alive_t.nonzero(as_tuple=False).squeeze(-1)
        if int(alive_idx.numel()) == bsz:
            commit_x = cur_x
            commit_pos = cur_pos
            commit_pos_emb = cur_pos_emb
            commit_mask = cur_mask
            commit_kv: object = past_key_values
        else:
            commit_x = cur_x.index_select(0, alive_idx)
            commit_pos = cur_pos.index_select(0, alive_idx)
            commit_pos_emb = (
                cur_pos_emb[0].index_select(0, alive_idx),
                cur_pos_emb[1].index_select(0, alive_idx),
            )
            commit_mask = None if cur_mask is None else cur_mask.index_select(0, alive_idx)
            commit_kv = RowSubsetKVCache(past_key_values, alive_idx, allow_store=True)
        with _flash_sdpa_context() if commit_mask is None else contextlib.nullcontext():
            model(
                input_ids=commit_x,
                attention_mask=commit_mask,
                position_ids=commit_pos,
                position_embeddings=commit_pos_emb,
                past_key_values=commit_kv,  # type: ignore[arg-type]
                use_cache=True,
                store_kv=True,
                num_extra_loops=0,
                return_logits=False,
            )
        for row, going in enumerate(still_going):
            if going:
                kv_commits[row] += 1

    denoise_steps = steps_gpu.tolist()
    flips = flips_gpu.tolist()
    extra_loops_list = extra_loops_gpu.tolist()
    extra_coda_list = extra_coda_gpu.tolist()
    triggered_list = triggered_gpu.tolist()
    protected_list = protected_gpu.tolist()
    reconsidered_list = reconsidered_gpu.tolist()
    accepted_list = accepted_gpu.tolist()
    refused_list = refused_gpu.tolist()
    taken_lower_list = taken_lower_gpu.tolist()
    changed_list = changed_gpu.tolist()
    gain_list = gain_gpu.tolist()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    share = (time.perf_counter() - started) / bsz
    results: List[GenerationResult] = []
    for row in range(bsz):
        gen_ids = x[row, prompt_end_row[row] : generated_end[row]].tolist()
        full = torch.cat(
            [prompts[row], x[row, prompt_end_row[row] : generated_end[row]]],
            dim=0,
        ).unsqueeze(0)
        row_res = _row_result(
            model,
            full,
            gen_ids,
            denoise_steps[row],
            kv_commits[row],
            row_prefill[row],
            num_extra_loops,
            share,
            stopped[row],
            flips[row],
            extra_loop_passes=extra_loops_list[row],
            extra_coda_passes=extra_coda_list[row],
            loop_triggered_steps=triggered_list[row],
            slots_protected=protected_list[row],
            slots_reconsidered=reconsidered_list[row],
            slots_accepted=accepted_list[row],
            slots_refused=refused_list[row],
            slots_taken_lower=taken_lower_list[row],
            slots_changed=changed_list[row],
            accept_conf_gain=gain_list[row],
        )
        if traces is not None:
            row_res.trace = traces[row]
        results.append(row_res)
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Generate with SDAR + dLoop recurrent latent refinement")
    p.add_argument("--model-dir", type=str, default="JetLM/SDAR-1.7B-Chat")
    p.add_argument("--prompt", type=str, default="If 5x - 3 = 12, what is the value of 5x + 3? Please reason step by step, and put your final answer within \\boxed{}.")
    p.add_argument("--num-extra-loops", type=int, default=1)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--block-length", type=int, default=None)
    p.add_argument("--denoising-steps", type=int, default=None)
    p.add_argument("--confidence-threshold", type=float, default=0.85)
    p.add_argument("--strategy", type=str, default="dloop_dynamic", choices=["dloop_dynamic", "low_confidence_dynamic", "low_confidence_static", "sequential"])
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--adaptive-loop", action="store_true", help="Run extra passes only when pass 0 is below the confidence threshold.")
    p.add_argument("--adaptive-accept-rule", type=str, default="overwrite", choices=["overwrite", "monotone"])
    p.add_argument("--loop-trigger", type=str, default="confidence", choices=["confidence", "random"], help="Start an extra pass from the 0.90 confidence gate, or from a compute-matched random draw.")
    p.add_argument("--loop-trigger-prob", type=float, default=0.4622, help="Bernoulli probability used when --loop-trigger random.")
    p.add_argument("--loop-trigger-seed", type=int, default=42, help="Seed for the random loop trigger. Independent of token sampling.")
    p.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--device", type=str, default=None)
    args = p.parse_args()

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    torch_dtype = dtype_map[args.dtype] if device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    model = SDARDLoopForCausalLM.from_sdar_pretrained(args.model_dir, torch_dtype=torch_dtype).to(device)

    stop_ids: List[int] = [151645, 151643]
    try:
        gen_cfg = GenerationConfig.from_pretrained(args.model_dir)
        if isinstance(gen_cfg.eos_token_id, int):
            stop_ids = [gen_cfg.eos_token_id]
        elif isinstance(gen_cfg.eos_token_id, Iterable):
            stop_ids = list(gen_cfg.eos_token_id)
    except Exception:
        pass

    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    input_ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)

    res = dloop_block_diffusion_generate(
        model=model,
        input_ids=input_ids,
        num_extra_loops=args.num_extra_loops,
        max_new_tokens=args.max_new_tokens,
        block_length=args.block_length,
        denoising_steps=args.denoising_steps,
        confidence_threshold=args.confidence_threshold,
        remasking_strategy=args.strategy,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        stopping_token_ids=stop_ids,
        adaptive_loop=args.adaptive_loop,
        adaptive_accept_rule=args.adaptive_accept_rule,
        loop_trigger=args.loop_trigger,
        loop_trigger_prob=args.loop_trigger_prob,
        loop_trigger_seed=args.loop_trigger_seed,
    )

    decoded = tokenizer.decode(res.generated_ids, skip_special_tokens=False)
    print("=== Generated Output ===")
    print(decoded)
    print(
        f"\n=== Stats ===\n"
        f"extra_loops={res.num_extra_loops} | tokens={res.num_generated_tokens} | "
        f"denoise_steps={res.denoising_steps} | TPF_raw={res.tpf_raw:.3f} | "
        f"TPF_adj={res.tpf_adj:.3f} | flips={res.Candidate_flips} | latency={res.elapsed_s:.3f}s"
    )


if __name__ == "__main__":
    main()
