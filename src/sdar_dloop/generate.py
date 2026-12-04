"""Confidence-aware looped block-diffusion decoding for SDAR + dLoop."""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, GenerationConfig
from transformers.cache_utils import DynamicCache

from .modeling_sdar_dloop import SDARDLoopForCausalLM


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


def _sample_or_greedy(
    logits: torch.Tensor,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(predicted_tokens, max_confidence)` of shape `[batch, block_len]`.

    Following dLoop Eq. `C_t(i) = max_y p_theta(x_i = y | x_t, k)`, confidence is always
    measured from the predictive distribution's maximum probability. When `temperature <= 0`,
    token selection is deterministic argmax; otherwise sampled with temperature/top-k/top-p.
    """
    probs_raw = F.softmax(logits.float(), dim=-1)
    max_conf, greedy_tok = torch.max(probs_raw, dim=-1)

    if temperature <= 0.0:
        return greedy_tok, max_conf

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
    return tok, tok_conf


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
) -> GenerationResult:
    """Generate tokens using SDAR block-causal KV caching and dLoop recurrent latent refinement."""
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

    past_key_values = DynamicCache()
    prefill_blocks = prompt_length // blk_len
    prefill_length = prefill_blocks * blk_len

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    prefill_passes = 0
    kv_commit_passes = 0
    denoise_steps = 0
    candidate_flips = 0

    if prefill_length > 0:
        model(
            input_ids=x[:, :prefill_length],
            attention_mask=block_attn_mask[:, :, :prefill_length, :prefill_length],
            position_ids=position_ids[:, :prefill_length],
            past_key_values=past_key_values,
            use_cache=True,
            store_kv=True,
            num_extra_loops=0,
        )
        prefill_passes += 1

    stopped_by_eos = False
    generated_end = prompt_length

    for blk_idx in range(prefill_blocks, num_blocks):
        b_start = blk_idx * blk_len
        b_end = (blk_idx + 1) * blk_len
        cur_x = x[:, b_start:b_end].clone()
        cur_mask = block_attn_mask[:, :, b_start:b_end, :b_end]
        cur_pos = position_ids[:, b_start:b_end]

        initial_masks = int((cur_x == mask_id).sum().item())
        max_steps_this_blk = max(1, min(steps_per_block, initial_masks))
        prev_top1: Optional[torch.Tensor] = None
        prev_uncommitted: Optional[torch.Tensor] = None

        for step_idx in range(max_steps_this_blk):
            mask_index = cur_x[0] == mask_id
            if not bool(mask_index.any()):
                break

            out = model(
                input_ids=cur_x,
                attention_mask=cur_mask,
                position_ids=cur_pos,
                past_key_values=past_key_values,
                use_cache=True,
                store_kv=False,
                num_extra_loops=num_extra_loops,
            )
            denoise_steps += 1

            pred_tok, pred_conf = _sample_or_greedy(
                out.logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )

            # Count top-1 candidate flips on slots remaining uncommitted across consecutive steps
            if prev_top1 is not None and prev_uncommitted is not None:
                still_masked = mask_index & prev_uncommitted
                if bool(still_masked.any()):
                    candidate_flips += int((pred_tok[0][still_masked] != prev_top1[still_masked]).sum().item())
            prev_top1 = pred_tok[0].clone()
            prev_uncommitted = mask_index.clone()

            # Expanding frontier window W_t <= U_t for larger diffusion blocks (B = 16, 32) in dloop_dynamic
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
        model(
            input_ids=cur_x,
            attention_mask=cur_mask,
            position_ids=cur_pos,
            past_key_values=past_key_values,
            use_cache=True,
            store_kv=True,
            num_extra_loops=0,
        )
        kv_commit_passes += 1

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_s = time.perf_counter() - t0

    gen_ids = x[0, prompt_length:generated_end].tolist()
    # Filter any residual mask tokens if max_new_tokens cut inside a block
    gen_ids = [t for t in gen_ids if t != mask_id]
    n_tok = len(gen_ids)

    loop_layers = model.config.num_loop_layers
    total_layers = model.config.num_hidden_layers
    loop_cost_ratio = 1.0 + (loop_layers * num_extra_loops) / float(total_layers)

    denom_denoise = max(1, denoise_steps)
    tpf_raw = n_tok / float(denom_denoise)
    tpf_adj = tpf_raw / loop_cost_ratio
    equiv_all_calls = denoise_steps * loop_cost_ratio + kv_commit_passes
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
    )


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
        stopping_token_ids=stop_ids,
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
