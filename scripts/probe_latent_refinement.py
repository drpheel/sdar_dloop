"""A few instrumented forwards for the pre-commitment loop claim.

On one denoising step of the trained model, compare k=0 with k=1 and k=2:

- whether loop-layer hidden states move more on still-masked positions than on
  tokens already filled in the same block
- whether attention from those masked positions changes which keys it uses,
  and whether that mass stays in the current block or shifts onto the prompt
- whether the leading token and its gap over the runner-up change

This follows the same block-causal prefill and current-block forward as
``dloop_block_diffusion_generate``. It does not generate a full answer.
"""

from __future__ import annotations

import argparse
import json
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from sdar_dloop.generate import commit_frontier_positions
from sdar_dloop.modeling_sdar_dloop import SDARDLoopForCausalLM, StaticBlockKVCache

QUESTIONS = [
    "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?",
    "Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?",
    "Betty is saving money for a new wallet which costs $100. Betty has only half of the money she needs. Her parents decided to give her $15 for that purpose, and her grandparents twice as much as her parents. How much more money does Betty need to buy the wallet?",
    "Julie is reading a 120-page book. Yesterday, she was able to read 12 pages and today, she read twice as many pages as yesterday. If she wants to read half of the remaining pages tomorrow, how many pages should she read?",
]


def _mean(xs: List[float]) -> Optional[float]:
    return float(sum(xs) / len(xs)) if xs else None


def _cos_and_rel(a: torch.Tensor, b: torch.Tensor, sel: torch.Tensor) -> Dict[str, Optional[float]]:
    """``a`` and ``b`` are [1, block, hidden]. ``sel`` is [block] bool."""
    if int(sel.sum().item()) == 0:
        return {"cosine": None, "rel_l2": None, "n": 0}
    x = a[0, sel].float()
    y = b[0, sel].float()
    cos = F.cosine_similarity(x, y, dim=-1)
    rel = (x - y).norm(dim=-1) / y.norm(dim=-1).clamp_min(1e-6)
    return {"cosine": float(cos.mean().item()), "rel_l2": float(rel.mean().item()), "n": int(sel.sum().item())}


def _attn_rows(attn: torch.Tensor, query_sel: torch.Tensor) -> torch.Tensor:
    """Head-mean attention for selected queries. Returns [n_query, kv]."""
    pooled = attn.float().mean(dim=1)[0]
    return pooled[query_sel]


def _attn_summary(
    rows: torch.Tensor,
    q_pos: torch.Tensor,
    k_pos: torch.Tensor,
    block_start: int,
    local: int,
) -> Dict[str, float]:
    """Summarize attention from masked queries. ``rows`` is [n_query, kv]."""
    n_q, kv = rows.shape
    topk = min(8, kv)
    top_idx = torch.topk(rows, k=topk, dim=-1).indices
    ent = -(rows.clamp_min(1e-12) * rows.clamp_min(1e-12).log()).sum(dim=-1)
    local_mask = (k_pos.view(1, -1) - q_pos.view(-1, 1)).abs() <= local
    in_block = k_pos.view(1, -1) >= block_start
    in_prompt = ~in_block
    return {
        "entropy": float(ent.mean().item()),
        "local_mass": float(rows[local_mask].sum().item() / n_q),
        "block_mass": float((rows * in_block).sum().item() / n_q),
        "prompt_mass": float((rows * in_prompt).sum().item() / n_q),
        "top_idx": top_idx,
    }


def _compare_attn(base_rows: torch.Tensor, new_rows: torch.Tensor, base_top: torch.Tensor, new_top: torch.Tensor) -> Dict[str, float]:
    tv = 0.5 * (base_rows - new_rows).abs().sum(dim=-1)
    inter = (base_top.unsqueeze(-1) == new_top.unsqueeze(-2)).any(dim=-1).sum(dim=-1).float()
    union = (2 * base_top.shape[-1] - inter).clamp_min(1)
    jacc = inter / union
    top1_changed = (base_top[:, 0] != new_top[:, 0]).float()
    return {
        "tv": float(tv.mean().item()),
        "top8_jaccard": float(jacc.mean().item()),
        "top1_key_changed": float(top1_changed.mean().item()),
    }


def _logit_stats(logits: torch.Tensor, sel: torch.Tensor) -> Dict[str, torch.Tensor]:
    masked = logits[0, sel].float()
    probs = F.softmax(masked, dim=-1)
    top2 = torch.topk(probs, k=2, dim=-1)
    return {"top1": top2.indices[:, 0], "p1": top2.values[:, 0], "p2": top2.values[:, 1]}


@torch.inference_mode()
def instrument_block(
    model: SDARDLoopForCausalLM,
    block_ids: torch.Tensor,
    position_embeddings,
    past_key_values,
    max_k: int,
    attention_mask: torch.Tensor,
) -> Dict[str, object]:
    """Run prelude once, then loop passes 0..max_k, scoring with coda after each pass."""
    core = model.model
    loop_start = int(core.config.loop_start)
    loop_end = int(core.config.loop_end)
    n_layers = int(core.config.num_hidden_layers)
    hidden = core.embed_tokens(block_ids)
    for layer_idx in range(loop_start):
        hidden, _, _ = core._run_layer(
            core.layers[layer_idx],
            hidden_states=hidden,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            past_key_value=past_key_values,
            store_kv=False,
            output_attentions=False,
        )
    anchor = hidden
    passes = []
    current = hidden
    for pass_idx in range(max_k + 1):
        if pass_idx > 0:
            current = core.input_fusion(current, anchor)
        layer_h = []
        layer_attn = []
        for layer_idx in range(loop_start, loop_end):
            current, attn, _ = core._run_layer(
                core.layers[layer_idx],
                hidden_states=current,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_value=past_key_values,
                store_kv=False,
                output_attentions=True,
            )
            layer_h.append(current)
            layer_attn.append(attn)
        coda_h = current
        for layer_idx in range(loop_end, n_layers):
            coda_h, _, _ = core._run_layer(
                core.layers[layer_idx],
                hidden_states=coda_h,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_value=past_key_values,
                store_kv=False,
                output_attentions=False,
            )
        logits = model.lm_head(core.norm(coda_h))
        passes.append({"h_layers": layer_h, "attn": layer_attn, "logits": logits})
    return {"passes": passes}


def _new_cache(model: SDARDLoopForCausalLM, total_length: int, device: torch.device) -> StaticBlockKVCache:
    head_dim = getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)
    return StaticBlockKVCache(
        num_layers=model.config.num_hidden_layers,
        batch_size=1,
        num_kv_heads=model.config.num_key_value_heads,
        max_seq_len=total_length,
        head_dim=head_dim,
        dtype=model.model.embed_tokens.weight.dtype,
        device=device,
    )


def analyze_passes(
    passes,
    mask_sel: torch.Tensor,
    visible_sel: torch.Tensor,
    q_positions: torch.Tensor,
    k_positions: torch.Tensor,
    block_start: int,
    local: int,
) -> Dict[str, object]:
    base = passes[0]
    base_logits = _logit_stats(base["logits"], mask_sel)
    out: Dict[str, object] = {"k": []}
    for k, cur in enumerate(passes):
        hid_mask = []
        hid_vis = []
        layer_cos = []
        tvs, jacs, key_flips = [], [], []
        local_mass, block_mass, prompt_mass = [], [], []
        entropies = []
        for layer_i, (h_k, attn_k) in enumerate(zip(cur["h_layers"], cur["attn"])):
            h0 = base["h_layers"][layer_i]
            cos_m = _cos_and_rel(h_k, h0, mask_sel)["cosine"]
            layer_cos.append(cos_m)
            if attn_k is None or int(mask_sel.sum().item()) == 0:
                continue
            rows = _attn_rows(attn_k, mask_sel)
            summary = _attn_summary(rows, q_positions, k_positions, block_start, local)
            entropies.append(summary["entropy"])
            local_mass.append(summary["local_mass"])
            block_mass.append(summary["block_mass"])
            prompt_mass.append(summary["prompt_mass"])
            if k > 0:
                base_rows = _attn_rows(base["attn"][layer_i], mask_sel)
                base_sum = _attn_summary(base_rows, q_positions, k_positions, block_start, local)
                cmp = _compare_attn(base_rows, rows, base_sum["top_idx"], summary["top_idx"])
                tvs.append(cmp["tv"])
                jacs.append(cmp["top8_jaccard"])
                key_flips.append(cmp["top1_key_changed"])
        # Loop-block output is the last loop layer.
        final_h = cur["h_layers"][-1]
        base_h = base["h_layers"][-1]
        mask_move = _cos_and_rel(final_h, base_h, mask_sel)
        vis_move = _cos_and_rel(final_h, base_h, visible_sel)
        hid_mask.append(mask_move)
        hid_vis.append(vis_move)
        stats = _logit_stats(cur["logits"], mask_sel)
        if int(mask_sel.sum().item()) == 0:
            logit_rec = {"n_mask": 0}
        else:
            flip = stats["top1"] != base_logits["top1"]
            margin = stats["p1"] - stats["p2"]
            base_margin = base_logits["p1"] - base_logits["p2"]
            # Hidden movement of the loop output, per masked position, for flip vs stay.
            h_now = final_h[0, mask_sel].float()
            h_ref = base_h[0, mask_sel].float()
            pos_cos = F.cosine_similarity(h_now, h_ref, dim=-1)
            logit_rec = {
                "n_mask": int(mask_sel.sum().item()),
                "top1_changed": float(flip.float().mean().item()) if k > 0 else 0.0,
                "mean_p1": float(stats["p1"].mean().item()),
                "mean_margin": float(margin.mean().item()),
                "mean_margin_k0": float(base_margin.mean().item()),
                "margin_when_stable": float(margin[~flip].mean().item()) if int((~flip).sum()) else None,
                "margin_when_flipped": float(margin[flip].mean().item()) if int(flip.sum()) else None,
                "one_minus_cos_when_stable": float((1 - pos_cos[~flip]).mean().item()) if int((~flip).sum()) else None,
                "one_minus_cos_when_flipped": float((1 - pos_cos[flip]).mean().item()) if int(flip.sum()) else None,
            }
        out["k"].append(
            {
                "k": k,
                "hidden_mask": hid_mask[0],
                "hidden_visible": hid_vis[0],
                "layer_cosine_mask": layer_cos,
                "attn_entropy": _mean(entropies),
                "attn_local_mass": _mean(local_mass),
                "attn_block_mass": _mean(block_mass),
                "attn_prompt_mass": _mean(prompt_mass),
                "attn_tv_vs_k0": _mean(tvs) if k > 0 else 0.0,
                "attn_top8_jaccard_vs_k0": _mean(jacs) if k > 0 else 1.0,
                "attn_top1_key_changed": _mean(key_flips) if k > 0 else 0.0,
                "logits": logit_rec,
            }
        )
    return out


@torch.inference_mode()
def probe_example(
    model: SDARDLoopForCausalLM,
    prompt_ids: torch.Tensor,
    block_length: int,
    max_k: int,
    confidence_threshold: float,
    local: int,
) -> Dict[str, object]:
    device = prompt_ids.device
    mask_id = int(model.config.mask_token_id)
    prompt_length = int(prompt_ids.shape[0])
    # One response block past the prompt is enough for a pre-commitment snapshot.
    num_blocks = (prompt_length // block_length) + 1
    total_length = num_blocks * block_length
    prefill_length = (prompt_length // block_length) * block_length
    b_start = prefill_length
    b_end = b_start + block_length

    position_ids = torch.arange(total_length, device=device).unsqueeze(0)
    cos_all, sin_all = model.model.rotary_emb(model.model.embed_tokens.weight[:1], position_ids)
    x = torch.full((1, total_length), mask_id, dtype=torch.long, device=device)
    x[0, :prompt_length] = prompt_ids

    cache = _new_cache(model, total_length, device)
    if prefill_length > 0:
        block_tril = torch.tril(torch.ones((num_blocks, num_blocks), dtype=torch.bool, device=device))
        block_attn = (
            block_tril.repeat_interleave(block_length, dim=0)
            .repeat_interleave(block_length, dim=1)
            .unsqueeze(0)
            .unsqueeze(0)
        )
        model(
            input_ids=x[:, :prefill_length],
            attention_mask=block_attn[:, :, :prefill_length, :prefill_length],
            position_ids=position_ids[:, :prefill_length],
            position_embeddings=(cos_all[:, :prefill_length], sin_all[:, :prefill_length]),
            past_key_values=cache,
            use_cache=True,
            store_kv=True,
            num_extra_loops=0,
        )

    # Current block may attend to the cached prompt and to every token in the block.
    attn_mask = torch.ones((1, 1, block_length, prefill_length + block_length), dtype=torch.bool, device=device)

    def run_stage(block_ids: torch.Tensor, stage: str) -> Dict[str, object]:
        mask_sel = block_ids[0] == mask_id
        visible_sel = ~mask_sel
        pos_emb = (cos_all[:, b_start:b_end], sin_all[:, b_start:b_end])
        raw = instrument_block(model, block_ids, pos_emb, cache, max_k, attn_mask)
        q_pos = torch.arange(b_start, b_end, device=device)[mask_sel]
        # Cached prefix keys occupy positions [0, prefill), then the current block.
        k_pos = torch.cat(
            [
                torch.arange(prefill_length, device=device),
                torch.arange(b_start, b_end, device=device),
            ],
            dim=0,
        )
        summary = analyze_passes(raw["passes"], mask_sel, visible_sel, q_pos, k_pos, b_start, local)
        summary["stage"] = stage
        summary["n_mask"] = int(mask_sel.sum().item())
        summary["n_visible"] = int(visible_sel.sum().item())
        # Drop tensors before returning.
        del raw
        return summary

    first = run_stage(x[:, b_start:b_end], "first_look")
    # One real commit from the k=0 distribution, then look again at what is still masked.
    k0_logits = None
    # Recompute k=0 logits only for the commit decision, using the same forward the decoder uses.
    with torch.inference_mode():
        out0 = model(
            input_ids=x[:, b_start:b_end],
            attention_mask=attn_mask,
            position_ids=position_ids[:, b_start:b_end],
            position_embeddings=(cos_all[:, b_start:b_end], sin_all[:, b_start:b_end]),
            past_key_values=cache,
            use_cache=True,
            store_kv=False,
            num_extra_loops=0,
        )
        k0_logits = out0.logits
    probs = F.softmax(k0_logits.float(), dim=-1)
    conf, pred = probs.max(dim=-1)
    uncommitted = x[:, b_start:b_end] == mask_id
    remaining = max(1, int(uncommitted.sum().item()))
    transfer = commit_frontier_positions(conf, uncommitted, remaining, confidence_threshold)
    committed = x[:, b_start:b_end].clone()
    committed = torch.where(transfer, pred, committed)
    after = run_stage(committed, "after_one_commit")
    after["n_committed_this_step"] = int(transfer.sum().item())
    return {"block_length": block_length, "prompt_tokens": prompt_length, "prefill_tokens": prefill_length, "stages": [first, after]}


def _pool(records: List[dict], key_path: str) -> Optional[float]:
    vals = []
    for rec in records:
        cur = rec
        ok = True
        for part in key_path.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                ok = False
                break
        if ok and isinstance(cur, (int, float)):
            vals.append(float(cur))
    return _mean(vals)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--tokenizer-dir", required=True)
    parser.add_argument("--block-lengths", type=int, nargs="+", default=[4, 16, 32])
    parser.add_argument("--max-k", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=0.85)
    parser.add_argument("--local-window", type=int, default=8)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir, trust_remote_code=True)
    print(f"loading {args.model_dir}", flush=True)
    model = SDARDLoopForCausalLM.from_sdar_pretrained(args.model_dir, torch_dtype=torch.bfloat16).to(device)
    model.eval()
    fusion = model.model.input_fusion.diagnostics()
    print(f"fusion {fusion}", flush=True)

    prompts = []
    for question in QUESTIONS:
        text = f"{question}\nPlease reason step by step, and put your final answer within \\boxed{{}}."
        chat = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
        )
        ids = tokenizer(chat, return_tensors="pt", add_special_tokens=False)["input_ids"][0].to(device)
        prompts.append(ids)
        print(f"prompt_tokens {int(ids.shape[0])}", flush=True)

    examples = []
    for block_length in args.block_lengths:
        for i, prompt in enumerate(prompts):
            print(f"probe B={block_length} example={i}", flush=True)
            rec = probe_example(
                model,
                prompt,
                block_length,
                args.max_k,
                args.threshold,
                args.local_window,
            )
            rec["example"] = i
            examples.append(rec)
            torch.cuda.empty_cache()

    # Pool k=1 and k=2 against k=0, split by stage and block length.
    pooled = []
    for block_length in args.block_lengths:
        for stage in ("first_look", "after_one_commit"):
            chosen = []
            for ex in examples:
                if ex["block_length"] != block_length:
                    continue
                for st in ex["stages"]:
                    if st["stage"] == stage:
                        chosen.append(st)
            for k in range(args.max_k + 1):
                rows = []
                for st in chosen:
                    row = dict(st["k"][k])
                    row["n_mask"] = st["n_mask"]
                    row["n_visible"] = st["n_visible"]
                    rows.append(row)
                pooled.append(
                    {
                        "block_length": block_length,
                        "stage": stage,
                        "k": k,
                        "n_examples": len(rows),
                        "mean_n_mask": _mean([r["n_mask"] for r in rows]),
                        "mean_n_visible": _mean([r["n_visible"] for r in rows]),
                        "hidden_cosine_mask": _pool(rows, "hidden_mask.cosine"),
                        "hidden_rel_l2_mask": _pool(rows, "hidden_mask.rel_l2"),
                        "hidden_cosine_visible": _pool(rows, "hidden_visible.cosine"),
                        "hidden_rel_l2_visible": _pool(rows, "hidden_visible.rel_l2"),
                        "attn_tv": _pool(rows, "attn_tv_vs_k0"),
                        "attn_top8_jaccard": _pool(rows, "attn_top8_jaccard_vs_k0"),
                        "attn_top1_key_changed": _pool(rows, "attn_top1_key_changed"),
                        "attn_local_mass": _pool(rows, "attn_local_mass"),
                        "attn_block_mass": _pool(rows, "attn_block_mass"),
                        "attn_prompt_mass": _pool(rows, "attn_prompt_mass"),
                        "attn_entropy": _pool(rows, "attn_entropy"),
                        "top1_changed": _pool(rows, "logits.top1_changed"),
                        "mean_p1": _pool(rows, "logits.mean_p1"),
                        "mean_margin": _pool(rows, "logits.mean_margin"),
                        "margin_when_stable": _pool(rows, "logits.margin_when_stable"),
                        "margin_when_flipped": _pool(rows, "logits.margin_when_flipped"),
                        "move_when_stable": _pool(rows, "logits.one_minus_cos_when_stable"),
                        "move_when_flipped": _pool(rows, "logits.one_minus_cos_when_flipped"),
                        "layer_cosine_mask": [
                            _mean(
                                [
                                    r["layer_cosine_mask"][i]
                                    for r in rows
                                    if r["layer_cosine_mask"][i] is not None
                                ]
                            )
                            for i in range(6)
                        ],
                    }
                )

    payload = {
        "model_dir": args.model_dir,
        "fusion": fusion,
        "threshold": args.threshold,
        "local_window": args.local_window,
        "n_questions": len(QUESTIONS),
        "pooled": pooled,
        "examples": examples,
    }
    with open(args.output_json, "w") as f:
        json.dump(payload, f)
    print(json.dumps({"fusion": fusion, "pooled": pooled}, indent=2), flush=True)


if __name__ == "__main__":
    main()
