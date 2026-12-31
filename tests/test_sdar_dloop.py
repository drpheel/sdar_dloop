"""Unit and smoke tests for SDAR + dLoop architecture, training, and decoding."""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import pytest
import torch
from transformers.cache_utils import DynamicCache

from sdar_dloop.configuration_sdar_dloop import SDARDLoopConfig
from sdar_dloop.data import (
    EVAL_PROMPT_SENTENCE,
    BlockDiffusionCollator,
    canonicalize_math_question,
    clean_finetune_example,
    corrupt_decode_visible_prefix,
    corrupt_ending_block,
    crop_to_keep_ending,
    ensure_boxed_answer,
)
from sdar_dloop.eval import extract_gsm8k_pred, extract_last_boxed, is_gsm8k_correct, is_math_correct
from sdar_dloop.generate import (
    _sample_or_greedy,
    commit_block_positions,
    commit_frontier_positions,
    dloop_block_diffusion_generate,
    dloop_block_diffusion_generate_batch,
    select_commit_positions,
)
from sdar_dloop.modeling_sdar_dloop import (
    ParcaeInputFusion,
    SDARDLoopForCausalLM,
    build_block_causal_mask,
    build_dual_stream_block_diffusion_mask,
)
from sdar_dloop.train import (
    LengthGroupedBatchSampler,
    _masked_gold_and_pmax,
    build_optimizer,
    carry_adam_state,
    make_schedule,
    phase_batch,
    save_checkpoint,
    second_look_loss,
)


def _make_tiny_config() -> SDARDLoopConfig:
    return SDARDLoopConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        loop_start=3,
        loop_end=5,
        max_extra_loops=3,
        default_extra_loops=0,
        block_length=4,
        mask_token_id=250,
        pad_token_id=0,
        eos_token_id=1,
    )


def test_parcae_input_fusion_init_and_contractivity() -> None:
    torch.manual_seed(0)
    d = 64
    fusion = ParcaeInputFusion(d)
    h = torch.randn(2, 12, d)
    e = torch.randn(2, 12, d)

    out = fusion(h, e)
    expected = 0.5 * h + 0.5 * e
    assert torch.allclose(out, expected, atol=1e-6), f"Max diff: {(out - expected).abs().max()}"

    diag = fusion.diagnostics()
    assert abs(diag["rho_spec_D"] - 0.5) < 1e-6
    assert abs(diag["mean_delta"] - 0.5) < 1e-6

    # Check post_init inside SDARDLoopForCausalLM preserves 0.5H + 0.5E initialization
    cfg = _make_tiny_config()
    model = SDARDLoopForCausalLM(cfg)
    assert torch.allclose(
        model.model.input_fusion.B.weight,
        torch.eye(cfg.hidden_size),
        atol=1e-6,
    )
    out_m = model.model.input_fusion(h, e)
    assert torch.allclose(out_m, expected, atol=1e-6)

    # Check strict contractivity 0 < D_ii < 1 for moderate parameters
    with torch.no_grad():
        fusion.a.uniform_(-3.0, 3.0)
        fusion.b.uniform_(-3.0, 3.0)
    d_diag, delta = fusion.compute_gates()
    assert bool((delta > 0.0).all())
    assert bool((d_diag > 0.0).all()) and bool((d_diag < 1.0).all())


def test_k0_equivalence_with_unlooped_stack() -> None:
    torch.manual_seed(1)
    cfg = _make_tiny_config()
    model = SDARDLoopForCausalLM(cfg).eval()

    input_ids = torch.randint(2, 200, (2, 12))
    mask = build_block_causal_mask(seq_len=12, block_length=4)
    pos_ids = torch.arange(12).unsqueeze(0).expand(2, -1)

    with torch.no_grad():
        logits_k0 = model(
            input_ids=input_ids,
            attention_mask=mask,
            position_ids=pos_ids,
            use_cache=False,
            num_extra_loops=0,
        ).logits

        # Manual unlooped pass through all 8 layers sequentially
        hs = model.model.embed_tokens(input_ids)
        pos_emb = model.model.rotary_emb(hs, pos_ids)
        for layer in model.model.layers:
            hs, _, _ = layer(hs, position_embeddings=pos_emb, attention_mask=mask)
        hs = model.model.norm(hs)
        logits_manual = model.lm_head(hs)

        assert torch.allclose(logits_k0, logits_manual, atol=1e-6)

        # Verify k=1 differs from k=0 (extra loop performs non-trivial latent computation)
        logits_k1 = model(
            input_ids=input_ids,
            attention_mask=mask,
            position_ids=pos_ids,
            use_cache=False,
            num_extra_loops=1,
        ).logits
        assert not torch.allclose(logits_k0, logits_k1, atol=1e-4)


@pytest.mark.parametrize("k_loops", [0, 1, 2, 3, 4])
def test_dual_stream_training_matches_cached_inference(k_loops: int) -> None:
    torch.manual_seed(42 + k_loops)
    cfg = _make_tiny_config()
    model = SDARDLoopForCausalLM(cfg).eval()
    # Perturb fusion parameters away from symmetric initialization to test general phi={a, b, B}
    with torch.no_grad():
        model.model.input_fusion.a.normal_(0.1, 0.4)
        model.model.input_fusion.b.normal_(-0.2, 0.4)
        model.model.input_fusion.B.weight.normal_(0.0, 0.15)

    seq_len = 16
    blk_len = cfg.block_length
    x_clean = torch.randint(2, 200, (1, seq_len))
    x_noisy = x_clean.clone()
    x_noisy[:, [5, 7, 8, 9, 11, 12, 13, 14, 15]] = cfg.mask_token_id

    dual_ids = torch.cat([x_clean, x_noisy], dim=1)
    pos = torch.arange(seq_len)
    dual_pos = torch.cat([pos, pos], dim=0).unsqueeze(0)
    full_mask, noisy_mask = build_dual_stream_block_diffusion_mask(seq_len=seq_len, block_length=blk_len)

    with torch.no_grad():
        dual_logits = model(
            input_ids=dual_ids,
            position_ids=dual_pos,
            attention_mask=full_mask,
            noisy_attention_mask=noisy_mask,
            use_cache=False,
            store_kv=False,
            num_extra_loops=k_loops,
            dual_stream_seq_len=seq_len,
        ).logits  # [1, seq_len, vocab]

        # Run cached block-by-block inference
        cache = DynamicCache()
        block_logits = []
        num_blocks = seq_len // blk_len
        for m in range(num_blocks):
            s, e = m * blk_len, (m + 1) * blk_len
            cur_pos = pos[s:e].unsqueeze(0)
            cur_mask = torch.ones((1, 1, blk_len, e), dtype=torch.bool)

            # Denoising forward on noisy block m with k_loops extra passes (store_kv=False)
            out_m = model(
                input_ids=x_noisy[:, s:e],
                position_ids=cur_pos,
                attention_mask=cur_mask,
                past_key_values=cache,
                use_cache=True,
                store_kv=False,
                num_extra_loops=k_loops,
            )
            block_logits.append(out_m.logits)

            # Commit clean block m to cache (store_kv=True forces k=0)
            model(
                input_ids=x_clean[:, s:e],
                position_ids=cur_pos,
                attention_mask=cur_mask,
                past_key_values=cache,
                use_cache=True,
                store_kv=True,
                num_extra_loops=k_loops,
            )

        cached_logits = torch.cat(block_logits, dim=1)

    max_diff = float((dual_logits - cached_logits).abs().max().item())
    assert torch.allclose(dual_logits, cached_logits, atol=1e-5), (
        f"Dual-stream vs cached inference mismatch at k={k_loops}: max_diff={max_diff}"
    )


def test_gradients_and_gradient_checkpointing_equivalence() -> None:
    cfg = _make_tiny_config()
    torch.manual_seed(7)
    model_eager = SDARDLoopForCausalLM(cfg)
    model_eager.config.use_cache = False

    model_ckpt = SDARDLoopForCausalLM(cfg)
    model_ckpt.load_state_dict(model_eager.state_dict())
    model_ckpt.config.use_cache = False
    model_ckpt.gradient_checkpointing_enable()

    collator = BlockDiffusionCollator(
        block_length=cfg.block_length,
        mask_token_id=cfg.mask_token_id,
        pad_token_id=cfg.pad_token_id,
        eos_token_id=cfg.eos_token_id,
        max_seq_len=32,
        seed=123,
    )
    batch = collator(
        [
            {"input_ids": [10, 11, 12, 13, 20, 21, 22, 23, 24, 1], "prompt_len": 4},
            {"input_ids": [14, 15, 16, 30, 31, 32, 33, 34, 35, 36, 37, 1], "prompt_len": 3},
        ]
    )

    out_eager = model_eager(
        input_ids=batch["input_ids"],
        position_ids=batch["position_ids"],
        attention_mask=batch["attention_mask"],
        noisy_attention_mask=batch["noisy_attention_mask"],
        labels=batch["labels"],
        use_cache=False,
        num_extra_loops=2,
        dual_stream_seq_len=batch["dual_stream_seq_len"],
    )
    out_eager.loss.backward()

    out_ckpt = model_ckpt(
        input_ids=batch["input_ids"],
        position_ids=batch["position_ids"],
        attention_mask=batch["attention_mask"],
        noisy_attention_mask=batch["noisy_attention_mask"],
        labels=batch["labels"],
        use_cache=False,
        num_extra_loops=2,
        dual_stream_seq_len=batch["dual_stream_seq_len"],
    )
    out_ckpt.loss.backward()

    assert torch.allclose(out_eager.loss, out_ckpt.loss, atol=1e-6)

    for key in (
        "model.input_fusion.a",
        "model.input_fusion.b",
        "model.input_fusion.B.weight",
        "model.layers.0.mlp.down_proj.weight",
        "model.layers.3.self_attn.q_proj.weight",
        "model.layers.6.mlp.up_proj.weight",
        "lm_head.weight",
    ):
        g_e = dict(model_eager.named_parameters())[key].grad
        g_c = dict(model_ckpt.named_parameters())[key].grad
        assert g_e is not None and g_c is not None
        assert torch.isfinite(g_e).all()
        assert float(g_e.abs().sum().item()) > 0.0, f"Zero gradient on {key}"
        assert torch.allclose(g_e, g_c, atol=1e-5), f"Grad mismatch on {key}"


def test_checkpoint_roundtrip_and_generate_and_eval_helpers(tmp_path: Path) -> None:
    torch.manual_seed(99)
    cfg = _make_tiny_config()
    model = SDARDLoopForCausalLM(cfg)
    opt = build_optimizer(model, lr=1e-3, weight_decay=0.01)

    collator = BlockDiffusionCollator(
        block_length=cfg.block_length,
        mask_token_id=cfg.mask_token_id,
        pad_token_id=cfg.pad_token_id,
        eos_token_id=cfg.eos_token_id,
        max_seq_len=16,
        seed=9,
    )
    features = [
        {"input_ids": [5, 6, 7, 8, 40, 41, 42, 43, 1], "prompt_len": 4},
        {"input_ids": [9, 10, 11, 12, 50, 51, 52, 1], "prompt_len": 4},
    ]

    # Run one 4-depth round-robin update (k = 0, 1, 2, 3)
    opt.zero_grad()
    for k in range(4):
        b = collator(features)
        loss = model(
            input_ids=b["input_ids"],
            position_ids=b["position_ids"],
            attention_mask=b["attention_mask"],
            noisy_attention_mask=b["noisy_attention_mask"],
            labels=b["labels"],
            use_cache=False,
            num_extra_loops=k,
            dual_stream_seq_len=b["dual_stream_seq_len"],
        ).loss
        (loss / 4.0).backward()
    opt.step()

    ckpt_dir = tmp_path / "ckpt"
    model.save_pretrained(ckpt_dir, safe_serialization=True)
    reloaded = SDARDLoopForCausalLM.from_sdar_pretrained(str(ckpt_dir))
    assert torch.allclose(reloaded.model.input_fusion.a, model.model.input_fusion.a, atol=1e-6)
    assert torch.allclose(reloaded.model.input_fusion.B.weight, model.model.input_fusion.B.weight, atol=1e-6)

    # Smoke-test looped block-diffusion decoding and TPF accounting
    prompt = torch.tensor([[5, 6, 7, 8, 9]], dtype=torch.long)
    gen_res = dloop_block_diffusion_generate(
        reloaded,
        prompt,
        num_extra_loops=2,
        max_new_tokens=12,
        confidence_threshold=0.5,
        stopping_token_ids=[1],
    )
    expected_ratio = 1.0 + (cfg.num_loop_layers * 2) / float(cfg.num_hidden_layers)
    assert abs(gen_res.loop_cost_ratio - expected_ratio) < 1e-6
    assert abs(gen_res.tpf_adj - gen_res.tpf_raw / expected_ratio) < 1e-6
    assert gen_res.num_generated_tokens >= 1

    # Smoke-test GSM8K & MATH answer parsers
    assert extract_last_boxed("Step 1... \\boxed{\\frac{3}{8}}.") == "\\frac{3}{8}"
    assert is_gsm8k_correct(extract_gsm8k_pred("Therefore we get \\boxed{1,250}."), "1250")
    assert is_math_correct("\\dfrac{3}{8}", "\\frac{3}{8}")


def test_fp32_master_weights_with_bf16_autocast_and_grad_checkpointing() -> None:
    """Verify FP32 master weights + bfloat16 autocast never hits Q/K/V dtype mismatch."""
    torch.manual_seed(123)
    cfg = _make_tiny_config()
    model = SDARDLoopForCausalLM(cfg).float()
    model.gradient_checkpointing_enable()
    model.train()

    collator = BlockDiffusionCollator(
        block_length=cfg.block_length,
        mask_token_id=cfg.mask_token_id,
        pad_token_id=cfg.pad_token_id,
        eos_token_id=cfg.eos_token_id,
        max_seq_len=16,
        seed=11,
    )
    batch = collator(
        [
            {"input_ids": [5, 6, 7, 8, 40, 41, 42, 43, 1], "prompt_len": 4},
            {"input_ids": [9, 10, 11, 12, 50, 51, 52, 1], "prompt_len": 4},
        ]
    )

    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out = model(
            input_ids=batch["input_ids"],
            position_ids=batch["position_ids"],
            attention_mask=batch["attention_mask"],
            noisy_attention_mask=batch["noisy_attention_mask"],
            labels=batch["labels"],
            use_cache=False,
            num_extra_loops=2,
            dual_stream_seq_len=batch["dual_stream_seq_len"],
        )
    out.loss.backward()
    assert torch.isfinite(out.loss)
    assert model.model.input_fusion.a.grad is not None
    assert torch.isfinite(model.model.input_fusion.a.grad).all()


def test_multi_block_lengths_4_8_16_32_collation_and_generation() -> None:
    """Verify block lengths {4, 8, 16, 32} all collate cleanly and decode with expanding frontier W_t."""
    torch.manual_seed(2026)
    cfg = _make_tiny_config()
    model = SDARDLoopForCausalLM(cfg).eval()
    prompt = torch.tensor([[5, 6, 7, 8, 9, 10]], dtype=torch.long)

    for b_len in (4, 8, 16, 32):
        collator = BlockDiffusionCollator(
            block_length=b_len,
            mask_token_id=cfg.mask_token_id,
            pad_token_id=cfg.pad_token_id,
            eos_token_id=cfg.eos_token_id,
            max_seq_len=64,
            seed=b_len,
        )
        batch = collator(
            [{"input_ids": list(range(5, 42)) + [1], "prompt_len": 6}]
        )
        assert batch["dual_stream_seq_len"] % b_len == 0
        out = model(
            input_ids=batch["input_ids"],
            position_ids=batch["position_ids"],
            attention_mask=batch["attention_mask"],
            noisy_attention_mask=batch["noisy_attention_mask"],
            labels=batch["labels"],
            use_cache=False,
            num_extra_loops=1,
            dual_stream_seq_len=batch["dual_stream_seq_len"],
        )
        assert torch.isfinite(out.loss)

        gen = dloop_block_diffusion_generate(
            model,
            prompt,
            num_extra_loops=1,
            max_new_tokens=20,
            block_length=b_len,
            confidence_threshold=0.5,
            remasking_strategy="dloop_dynamic",
            stopping_token_ids=[1],
        )
        assert gen.num_generated_tokens >= 1
        assert gen.tpf_raw <= float(b_len) + 1e-6


def test_commit_block_positions_matches_per_token_rule() -> None:
    torch.manual_seed(0)
    confidence = torch.rand(32, 4)
    uncommitted = torch.rand(32, 4) > 0.25
    for remaining in (1, 2, 3, 4):
        got = commit_block_positions(confidence, uncommitted, remaining, 0.85)
        for row in range(confidence.shape[0]):
            expected = select_commit_positions(
                mask_index_1d=uncommitted[row],
                confidence_1d=confidence[row],
                remaining_steps=remaining,
                confidence_threshold=0.85,
                strategy="dloop_dynamic",
            )
            assert torch.equal(got[row], expected)


def test_frontier_commit_matches_windowed_rule() -> None:
    torch.manual_seed(1)
    for block_length in (16, 32):
        confidence = torch.rand(24, block_length)
        uncommitted = torch.rand(24, block_length) > 0.3
        uncommitted[0] = False
        uncommitted[1, :5] = False
        uncommitted[1, 5:] = True
        for remaining in (1, 2, 4, block_length):
            got = commit_frontier_positions(confidence, uncommitted, remaining, 0.85)
            for row in range(confidence.shape[0]):
                expected = select_commit_positions(
                    mask_index_1d=uncommitted[row],
                    confidence_1d=confidence[row],
                    remaining_steps=remaining,
                    confidence_threshold=0.85,
                    strategy="dloop_dynamic",
                    window_span=None,
                    min_candidates_in_window=min(8, block_length),
                )
                num_u = int(uncommitted[row].sum().item())
                if num_u > 0 and block_length > 8:
                    committed_frac = max(0.0, 1.0 - num_u / float(block_length))
                    span = max(8, math.ceil(8.0 + committed_frac * (block_length - 8.0)))
                    expected = select_commit_positions(
                        mask_index_1d=uncommitted[row],
                        confidence_1d=confidence[row],
                        remaining_steps=remaining,
                        confidence_threshold=0.85,
                        strategy="dloop_dynamic",
                        window_span=span,
                        min_candidates_in_window=min(8, block_length),
                    )
                assert torch.equal(got[row], expected), f"B={block_length} row={row} remaining={remaining}"


def test_batched_decode_matches_single_row() -> None:
    torch.manual_seed(0)
    model = SDARDLoopForCausalLM(_make_tiny_config()).eval()
    cases = (
        (4, [1, 5, 9, 13], 12),
        (16, [7, 23], 20),
    )
    for block_length, lengths, max_new in cases:
        prompts = [torch.randint(2, 200, (n,)) for n in lengths]
        for k in (0, 2):
            for stop_ids in ([255], [1]):
                batched = dloop_block_diffusion_generate_batch(
                    model,
                    prompts,
                    num_extra_loops=k,
                    max_new_tokens=max_new,
                    block_length=block_length,
                    confidence_threshold=0.5,
                    stopping_token_ids=stop_ids,
                )
                for row, prompt in enumerate(prompts):
                    single = dloop_block_diffusion_generate(
                        model,
                        prompt.view(1, -1),
                        num_extra_loops=k,
                        max_new_tokens=max_new,
                        block_length=block_length,
                        confidence_threshold=0.5,
                        remasking_strategy="dloop_dynamic",
                        stopping_token_ids=stop_ids,
                    )
                    assert batched[row].generated_ids == single.generated_ids
                    assert batched[row].denoising_steps == single.denoising_steps
                    assert batched[row].Candidate_flips == single.Candidate_flips
                    assert batched[row].kv_commit_passes == single.kv_commit_passes
                    assert batched[row].stopped_by_eos == single.stopped_by_eos


def test_clean_finetune_example_rewrites_math_prompt_and_answer() -> None:
    question = "What is $2+2$? Let's think step by step, and put your final answer within \\boxed{}."
    response = "2 + 2 = 4.\nThe answer is: 4"
    cleaned, action = clean_finetune_example(
        {
            "question": question,
            "llm_response": response,
            "gt_answer": "4",
            "llm_answer": "4",
            "accept": 1.0,
        }
    )
    assert action == "rewritten_tail"
    assert cleaned["question"] == f"What is $2+2$?\n{EVAL_PROMPT_SENTENCE}"
    assert cleaned["llm_response"].endswith("\\boxed{4}")
    assert "The answer is:" not in cleaned["llm_response"]
    again, again_action = clean_finetune_example(cleaned)
    assert again["question"] == cleaned["question"]
    assert again_action == "already_boxed"

    boxed, boxed_action = ensure_boxed_answer("Therefore the answer is \\boxed{4}.", "4")
    assert boxed_action == "already_boxed"
    assert boxed.startswith("Therefore")

    colon_answer, colon_action = ensure_boxed_answer("Working.\nThe answer: 20.", "20")
    assert colon_action == "rewritten_tail"
    assert colon_answer.endswith("\\boxed{20}")

    code, code_action = clean_finetune_example(
        {"question": "Write a function.", "llm_response": "def f():\n    return 1", "gt_answer": None}
    )
    assert code_action == "code"
    assert code["question"] == "Write a function."
    assert "\\boxed" not in code["llm_response"]
    assert canonicalize_math_question(cleaned["question"]) == cleaned["question"]


def test_v2_phase_a_freezes_backbone_and_uses_separate_learning_rates() -> None:
    cfg = _make_tiny_config()
    model = SDARDLoopForCausalLM(cfg)
    trainable = model.set_trainable_phase("a")
    assert model.model.embed_tokens.weight.requires_grad is False
    assert model.model.layers[0].mlp.down_proj.weight.requires_grad is False
    assert model.model.layers[2].self_attn.q_proj.weight.requires_grad is False
    assert model.model.layers[3].self_attn.q_proj.weight.requires_grad is True
    assert model.model.layers[4].mlp.up_proj.weight.requires_grad is True
    assert model.model.layers[5].mlp.down_proj.weight.requires_grad is False
    assert model.lm_head.weight.requires_grad is False
    assert model.model.input_fusion.a.requires_grad is True
    assert trainable == sum(param.requires_grad for param in model.parameters())

    optimizer = build_optimizer(
        model,
        lr=1.5e-5,
        fusion_lr=1e-3,
        loop_lr=5e-5,
        loop_start=cfg.loop_start,
        loop_end=cfg.loop_end,
    )
    lrs = {group["name"]: group["lr"] for group in optimizer.param_groups}
    assert lrs["fusion"] == 1e-3
    assert lrs["loop_decay"] == 5e-5
    assert "backbone_decay" not in lrs

    model.set_trainable_phase("b")
    assert model.model.embed_tokens.weight.requires_grad is True
    assert model.lm_head.weight.requires_grad is True
    assert phase_batch(16, 4, 64) == (64, 4)
    assert phase_batch(16, 3, 64) == (48, 3)

    schedule = make_schedule(argparse.Namespace(
        schedule="v2",
        max_extra_loops=3,
        lr=2e-5,
        fusion_lr=None,
        phase_a_steps=300,
        phase_a_loop_lr=5e-5,
        phase_a_fusion_lr=1e-3,
        phase_b_steps=1600,
        phase_b_lr=1.5e-5,
        phase_b_fusion_lr=2e-4,
    ), v1_steps=400)
    assert [spec.name for spec in schedule] == ["a", "b"]
    assert schedule[0].depths == [1, 2, 3]
    assert schedule[1].depths == [0, 1, 2, 3]
    assert schedule[0].fusion_lr == 1e-3
    assert schedule[1].fusion_lr == 2e-4


def test_adam_moments_carry_and_reload(tmp_path: Path) -> None:
    torch.manual_seed(5)
    cfg = _make_tiny_config()
    model = SDARDLoopForCausalLM(cfg)
    model.set_trainable_phase("a")
    phase_a = build_optimizer(model, lr=5e-5, fusion_lr=1e-3, loop_lr=5e-5)
    collator = BlockDiffusionCollator(
        block_length=cfg.block_length,
        mask_token_id=cfg.mask_token_id,
        pad_token_id=cfg.pad_token_id,
        eos_token_id=cfg.eos_token_id,
        max_seq_len=16,
        seed=3,
    )
    batch = collator([{"input_ids": [5, 6, 7, 8, 40, 41, 42, 43, 1], "prompt_len": 4}])
    loss = model(
        input_ids=batch["input_ids"],
        position_ids=batch["position_ids"],
        attention_mask=batch["attention_mask"],
        noisy_attention_mask=batch["noisy_attention_mask"],
        labels=batch["labels"],
        use_cache=False,
        num_extra_loops=1,
        dual_stream_seq_len=batch["dual_stream_seq_len"],
    ).loss
    loss.backward()
    phase_a.step()
    assert model.model.input_fusion.a in phase_a.state
    moment = phase_a.state[model.model.input_fusion.a]["exp_avg"].clone()
    assert float(moment.abs().sum().item()) > 0.0

    model.set_trainable_phase("b")
    phase_b = build_optimizer(model, lr=1.5e-5, fusion_lr=2e-4, loop_lr=1.5e-5)
    copied = carry_adam_state(phase_a, phase_b)
    assert copied > 0
    assert torch.allclose(phase_b.state[model.model.input_fusion.a]["exp_avg"], moment)
    assert model.model.embed_tokens.weight not in phase_b.state

    ckpt = tmp_path / "resume"
    save_checkpoint(
        model,
        tokenizer=None,
        save_dir=ckpt,
        step=1,
        metrics_history=[],
        optimizer=phase_b,
        trainer_state={"phase": "b", "phase_step": 1, "global_step": 1, "completed_phases": ["a"]},
    )
    assert (ckpt / "optimizer.pt").is_file()
    assert (ckpt / "trainer_state.json").is_file()
    fresh = build_optimizer(model, lr=1.5e-5, fusion_lr=2e-4, loop_lr=1.5e-5)
    fresh.load_state_dict(torch.load(ckpt / "optimizer.pt", map_location="cpu"))
    assert torch.allclose(fresh.state[model.model.input_fusion.a]["exp_avg"], moment)


def test_length_grouped_batches_stay_tight_and_keep_long_rows() -> None:
    lengths = [40 + (i * 37) % 400 for i in range(2000)]
    sampler = LengthGroupedBatchSampler(lengths, batch_size=16, seed=7)
    batches = list(sampler)
    assert batches
    assert all(len(batch) == 16 for batch in batches)
    seen = [index for batch in batches for index in batch]
    assert len(seen) == len(set(seen))
    spreads = [
        max(lengths[index] for index in batch) - min(lengths[index] for index in batch) for batch in batches
    ]
    assert sum(spreads) / len(spreads) < 30
    long_ids = {index for index, length in enumerate(lengths) if length >= 360}
    early = {index for batch in batches[: int(len(batches) * 0.9)] for index in batch}
    assert early & long_ids


def test_split_pass0_and_extra_loop_matches_full_forward() -> None:
    torch.manual_seed(99)
    cfg = _make_tiny_config()
    model = SDARDLoopForCausalLM(cfg).eval()
    with torch.no_grad():
        model.model.input_fusion.a.normal_(0.2, 0.3)
        model.model.input_fusion.b.normal_(-0.1, 0.3)
        model.model.input_fusion.B.weight.normal_(0.0, 0.2)

    from sdar_dloop.modeling_sdar_dloop import StaticBlockKVCache

    bsz, blk = 3, 4
    prompt = torch.randint(2, 200, (bsz, 8))
    active = torch.randint(2, 200, (bsz, blk))
    pos_all = torch.arange(12).unsqueeze(0).expand(bsz, -1)
    cos_all, sin_all = model.model.rotary_emb(model.model.embed_tokens.weight[:1], pos_all)

    cache = StaticBlockKVCache(
        num_layers=cfg.num_hidden_layers,
        batch_size=bsz,
        num_kv_heads=cfg.num_key_value_heads,
        max_seq_len=12,
        head_dim=cfg.head_dim,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    with torch.no_grad():
        model(
            input_ids=prompt,
            position_ids=pos_all[:, :8],
            position_embeddings=(cos_all[:, :8], sin_all[:, :8]),
            past_key_values=cache,
            use_cache=True,
            store_kv=True,
            num_extra_loops=0,
        )
        cur_pos = pos_all[:, 8:12]
        cur_pos_emb = (cos_all[:, 8:12], sin_all[:, 8:12])
        logits_0, h_loop, anchor_e = model.forward_pass0_with_states(
            input_ids=active,
            position_ids=cur_pos,
            position_embeddings=cur_pos_emb,
            past_key_values=cache,
        )
        ref_0 = model(
            input_ids=active,
            position_ids=cur_pos,
            position_embeddings=cur_pos_emb,
            past_key_values=cache,
            use_cache=True,
            store_kv=False,
            num_extra_loops=0,
        ).logits
        assert torch.allclose(logits_0, ref_0, atol=1e-6)

        cur_h = h_loop
        for k in (1, 2, 3):
            logits_k, cur_h = model.forward_extra_loop_step(
                cur_h,
                anchor_e,
                position_embeddings=cur_pos_emb,
                past_key_values=cache,
                num_steps=1,
            )
            ref_k = model(
                input_ids=active,
                position_ids=cur_pos,
                position_embeddings=cur_pos_emb,
                past_key_values=cache,
                use_cache=True,
                store_kv=False,
                num_extra_loops=k,
            ).logits
            assert torch.allclose(logits_k, ref_k, atol=1e-6)


@pytest.mark.parametrize("blk_len", [4, 16])
def test_adaptive_loop_batched_matches_single_row_and_boundaries(blk_len: int) -> None:
    torch.manual_seed(123 + blk_len)
    cfg = _make_tiny_config()
    model = SDARDLoopForCausalLM(cfg).eval()
    with torch.no_grad():
        model.model.input_fusion.a.normal_(0.15, 0.3)
        model.model.input_fusion.b.normal_(-0.1, 0.3)

    # Share length % blk_len == 2, with different left-pad lengths
    prompts = [
        torch.randint(2, 200, (blk_len + 2,)),
        torch.randint(2, 200, (2 * blk_len + 2,)),
        torch.randint(2, 200, (blk_len + 2,)),
    ]

    # Gate=0.0 -> never loops, must match k=0 identically
    b_never = dloop_block_diffusion_generate_batch(
        model, prompts, num_extra_loops=2, max_new_tokens=16, block_length=blk_len,
        confidence_threshold=0.05, adaptive_loop=True, loop_gate_threshold=0.0,
    )
    b_k0 = dloop_block_diffusion_generate_batch(
        model, prompts, num_extra_loops=0, max_new_tokens=16, block_length=blk_len,
        confidence_threshold=0.05, adaptive_loop=False,
    )
    for r_n, r_0 in zip(b_never, b_k0):
        assert r_n.generated_ids == r_0.generated_ids
        assert r_n.extra_loop_passes == 0
        assert r_n.loop_triggered_steps == 0

    # Gate=1.1 -> always runs full k=2, must match fixed k=2 tokens identically
    b_always = dloop_block_diffusion_generate_batch(
        model, prompts, num_extra_loops=2, max_new_tokens=16, block_length=blk_len,
        confidence_threshold=0.05, adaptive_loop=True, loop_gate_threshold=1.1,
    )
    b_k2 = dloop_block_diffusion_generate_batch(
        model, prompts, num_extra_loops=2, max_new_tokens=16, block_length=blk_len,
        confidence_threshold=0.05, adaptive_loop=False,
    )
    for r_a, r_2 in zip(b_always, b_k2):
        assert r_a.generated_ids == r_2.generated_ids
        assert r_a.extra_loop_passes == r_a.denoising_steps * 2
        assert r_a.extra_coda_passes == r_a.denoising_steps * 2
        assert r_a.loop_triggered_steps == r_a.denoising_steps

    # Mid-range gate -> batched adaptive matches single-row adaptive bit-for-bit
    b_mid = dloop_block_diffusion_generate_batch(
        model, prompts, num_extra_loops=2, max_new_tokens=16, block_length=blk_len,
        confidence_threshold=0.05, adaptive_loop=True, loop_gate_threshold=0.02,
    )
    s_mid = [
        dloop_block_diffusion_generate(
            model, p.unsqueeze(0), num_extra_loops=2, max_new_tokens=16, block_length=blk_len,
            confidence_threshold=0.05, adaptive_loop=True, loop_gate_threshold=0.02,
        )
        for p in prompts
    ]
    for rb, rs in zip(b_mid, s_mid):
        assert rb.generated_ids == rs.generated_ids
        assert rb.denoising_steps == rs.denoising_steps
        assert rb.extra_loop_passes == rs.extra_loop_passes
        assert rb.extra_coda_passes == rs.extra_coda_passes
        assert rb.loop_triggered_steps == rs.loop_triggered_steps
        assert rb.Candidate_flips == rs.Candidate_flips


def test_random_loop_trigger_boundaries_and_batch_parity() -> None:
    torch.manual_seed(7)
    cfg = _make_tiny_config()
    model = SDARDLoopForCausalLM(cfg).eval()
    prompts = [
        torch.randint(2, 200, (6,)),
        torch.randint(2, 200, (10,)),
        torch.randint(2, 200, (6,)),
    ]
    common = dict(
        num_extra_loops=2,
        max_new_tokens=16,
        block_length=4,
        confidence_threshold=0.90,
        adaptive_loop=True,
        loop_gate_threshold=0.90,
        adaptive_accept_rule="overwrite",
        loop_trigger="random",
        loop_trigger_seed=42,
    )

    never = dloop_block_diffusion_generate_batch(model, prompts, loop_trigger_prob=0.0, **common)
    k0 = dloop_block_diffusion_generate_batch(
        model, prompts, num_extra_loops=0, max_new_tokens=16, block_length=4,
        confidence_threshold=0.90, adaptive_loop=False,
    )
    for r_n, r_0 in zip(never, k0):
        assert r_n.generated_ids == r_0.generated_ids
        assert r_n.extra_loop_passes == 0
        assert r_n.loop_triggered_steps == 0

    always = dloop_block_diffusion_generate_batch(model, prompts, loop_trigger_prob=1.0, **common)
    for row in always:
        assert row.loop_triggered_steps == row.denoising_steps
        assert row.extra_loop_passes >= row.denoising_steps

    batched = dloop_block_diffusion_generate_batch(model, prompts, loop_trigger_prob=0.5, **common)
    serial = [
        dloop_block_diffusion_generate(model, p.unsqueeze(0), loop_trigger_prob=0.5, **common)
        for p in prompts
    ]
    for rb, rs in zip(batched, serial):
        assert rb.generated_ids == rs.generated_ids
        assert rb.denoising_steps == rs.denoising_steps
        assert rb.extra_loop_passes == rs.extra_loop_passes
        assert rb.loop_triggered_steps == rs.loop_triggered_steps

    # Official harness uses low_confidence_dynamic and batched decode. The same
    # prompt must keep the same random-loop decisions when its batch neighbors change.
    torch.manual_seed(11)
    p0 = torch.randint(2, 200, (6,))
    p1 = torch.randint(2, 200, (10,))
    lcd = dict(common, remasking_strategy="low_confidence_dynamic", loop_trigger_prob=0.5)
    alone = dloop_block_diffusion_generate_batch(model, [p0], **lcd)[0]
    paired = dloop_block_diffusion_generate_batch(model, [p0, p1], **lcd)[0]
    assert alone.generated_ids == paired.generated_ids
    assert alone.loop_triggered_steps == paired.loop_triggered_steps
    assert alone.extra_loop_passes == paired.extra_loop_passes

    always = dloop_block_diffusion_generate_batch(
        model, prompts, num_extra_loops=2, max_new_tokens=16, block_length=4,
        confidence_threshold=0.90, adaptive_loop=False,
    )
    for row in always:
        assert row.loop_triggered_steps == row.denoising_steps
        assert row.extra_loop_passes == row.denoising_steps * 2
        assert row.extra_coda_passes == row.denoising_steps * 2


def test_sampled_draws_share_one_distribution_confidence() -> None:
    """Keep-if-surer must compare max probability, not the sampled token's probability."""
    logits = torch.tensor([[2.0, 1.2, 0.1, -1.0]])
    torch.manual_seed(0)
    tok_a, conf_a, max_a = _sample_or_greedy(logits, temperature=1.0)
    torch.manual_seed(1)
    tok_b, conf_b, max_b = _sample_or_greedy(logits, temperature=1.0)
    assert torch.equal(max_a, max_b)
    assert float(conf_a.item()) != float(conf_b.item())
    # Two draws from the same distribution can have different sampled probabilities.
    # The old rule accepted the second draw whenever its sampled probability was higher.
    # The distribution confidence is identical, so keep-if-surer must refuse that swap.
    assert not bool((max_b > max_a).item())
    greedy_tok, greedy_conf, greedy_max = _sample_or_greedy(logits, temperature=0.0)
    assert torch.equal(greedy_conf, greedy_max)
    assert int(greedy_tok.item()) == int(logits.argmax().item())


@pytest.mark.parametrize("blk_len", [4, 16])
def test_monotone_adaptive_accept_matches_single_row_and_optimized_inference(blk_len: int) -> None:
    import copy

    torch.manual_seed(456 + blk_len)
    cfg = _make_tiny_config()
    model = SDARDLoopForCausalLM(cfg).eval()
    with torch.no_grad():
        model.model.input_fusion.a.normal_(0.2, 0.3)
        model.model.input_fusion.b.normal_(-0.15, 0.3)

    prompts = [
        torch.randint(2, 200, (blk_len + 1,)),
        torch.randint(2, 200, (2 * blk_len + 1,)),
        torch.randint(2, 200, (blk_len + 1,)),
    ]

    b_mono = dloop_block_diffusion_generate_batch(
        model,
        prompts,
        num_extra_loops=2,
        max_new_tokens=16,
        block_length=blk_len,
        confidence_threshold=0.05,
        adaptive_loop=True,
        loop_gate_threshold=0.025,
        adaptive_accept_rule="monotone",
    )
    s_mono = [
        dloop_block_diffusion_generate(
            model,
            p.unsqueeze(0),
            num_extra_loops=2,
            max_new_tokens=16,
            block_length=blk_len,
            confidence_threshold=0.05,
            adaptive_loop=True,
            loop_gate_threshold=0.025,
            adaptive_accept_rule="monotone",
        )
        for p in prompts
    ]
    for rb, rs in zip(b_mono, s_mono):
        assert rb.generated_ids == rs.generated_ids
        assert rb.denoising_steps == rs.denoising_steps
        assert rb.extra_loop_passes == rs.extra_loop_passes
        assert rb.extra_coda_passes == rs.extra_coda_passes
        assert rb.loop_triggered_steps == rs.loop_triggered_steps
        assert rb.Candidate_flips == rs.Candidate_flips
        assert rb.slots_taken_lower == 0
        assert rs.slots_taken_lower == 0
        assert rb.slots_protected == rs.slots_protected
        assert rb.slots_accepted == rs.slots_accepted
        assert rb.slots_refused == rs.slots_refused
        assert rb.slots_changed == rs.slots_changed

    # Lossless inference optimization (fused QKV + Gate/Up) must match unfused logits and decode
    opt_model = copy.deepcopy(model).optimize_for_inference()
    x_probe = torch.randint(2, 200, (2, blk_len))
    with torch.no_grad():
        ref_logits = model(input_ids=x_probe, num_extra_loops=1).logits
        opt_logits = opt_model(input_ids=x_probe, num_extra_loops=1).logits
    assert torch.allclose(ref_logits, opt_logits, atol=1e-5)

    b_opt = dloop_block_diffusion_generate_batch(
        opt_model,
        prompts,
        num_extra_loops=2,
        max_new_tokens=16,
        block_length=blk_len,
        confidence_threshold=0.05,
        adaptive_loop=True,
        loop_gate_threshold=0.025,
        adaptive_accept_rule="monotone",
    )
    # Mixed prompt lengths (different len % blk_len AND different prefill block counts) must match solo decode
    mixed_prompts = [
        torch.randint(2, 200, (blk_len,)),
        torch.randint(2, 200, (blk_len + 1,)),
        torch.randint(2, 200, (2 * blk_len + min(3, blk_len - 1),)),
        torch.randint(2, 200, (max(1, blk_len - 2),)),
    ]
    b_mixed = dloop_block_diffusion_generate_batch(
        model,
        mixed_prompts,
        num_extra_loops=2,
        max_new_tokens=16,
        block_length=blk_len,
        confidence_threshold=0.05,
        adaptive_loop=True,
        loop_gate_threshold=0.025,
        adaptive_accept_rule="monotone",
    )
    s_mixed = [
        dloop_block_diffusion_generate(
            model,
            p.unsqueeze(0),
            num_extra_loops=2,
            max_new_tokens=16,
            block_length=blk_len,
            confidence_threshold=0.05,
            adaptive_loop=True,
            loop_gate_threshold=0.025,
            adaptive_accept_rule="monotone",
        )
        for p in mixed_prompts
    ]
    for rb, rs in zip(b_mixed, s_mixed):
        assert rb.generated_ids == rs.generated_ids
        assert rb.denoising_steps == rs.denoising_steps
        assert rb.extra_loop_passes == rs.extra_loop_passes
        assert rb.extra_coda_passes == rs.extra_coda_passes
        assert rb.loop_triggered_steps == rs.loop_triggered_steps
        assert rb.Candidate_flips == rs.Candidate_flips

    for rb, ro in zip(b_mono, b_opt):
        assert rb.generated_ids == ro.generated_ids
        assert rb.denoising_steps == ro.denoising_steps
        assert rb.extra_loop_passes == ro.extra_loop_passes


def test_decode_prefix_mask_keeps_a_tail_and_hides_the_future() -> None:
    rng = random.Random(1)
    clean = list(range(2, 40))
    prompt_len = 6
    for _ in range(40):
        xc, xn, labels, freeze = corrupt_decode_visible_prefix(
            clean, prompt_len, 40, 8, 250, 0, 1, rng
        )
        labeled = [i for i, lab in enumerate(labels) if lab != -100]
        assert labeled
        assert labeled == list(range(labeled[0], labeled[-1] + 1))
        assert all(xn[i] == 250 and labels[i] == xc[i] and not freeze[i] for i in labeled)
        assert all(tok != 250 for tok in xn[: labeled[0]])
        assert all(tok == 0 for tok in xc[labeled[-1] + 1 :])
        frozen = [i for i, flag in enumerate(freeze) if flag]
        if frozen:
            assert frozen[-1] == labeled[0] - 1
            assert frozen == list(range(frozen[0], frozen[-1] + 1))
            assert all(xn[i] == xc[i] for i in frozen)


def test_freezing_every_noisy_position_matches_the_first_look() -> None:
    torch.manual_seed(0)
    cfg = _make_tiny_config()
    model = SDARDLoopForCausalLM(cfg).eval()
    seq_len = 12
    ids = torch.randint(2, 200, (2, seq_len))
    noisy = ids.clone()
    noisy[:, 4:8] = cfg.mask_token_id
    dual = torch.cat([ids, noisy], dim=1)
    full_mask, noisy_mask = build_dual_stream_block_diffusion_mask(seq_len, 4)
    pos = torch.arange(seq_len)
    position_ids = torch.cat([pos, pos]).unsqueeze(0).expand(2, -1)
    freeze = torch.ones(2, seq_len, dtype=torch.bool)
    common = dict(
        input_ids=dual,
        attention_mask=full_mask,
        noisy_attention_mask=noisy_mask,
        position_ids=position_ids,
        dual_stream_seq_len=seq_len,
        use_cache=False,
    )
    with torch.no_grad():
        first = model(**common, num_extra_loops=0).logits
        frozen = model(**common, num_extra_loops=1, freeze_noisy_positions=freeze).logits
        free = model(**common, num_extra_loops=1).logits
    assert torch.allclose(first, frozen, atol=1e-5)
    assert not torch.allclose(first, free, atol=1e-4)


def test_second_look_hinge_is_zero_when_the_second_look_is_surer() -> None:
    torch.manual_seed(0)
    head = torch.nn.Linear(4, 6, bias=False)
    hidden = torch.randn(1, 2, 4)
    labels = torch.tensor([[1, -100]])
    gold, pmax = _masked_gold_and_pmax(head, hidden, labels)
    _, _, hinge_better, gap_better = second_look_loss(head, hidden, labels, gold - 1.0, pmax)
    _, _, hinge_worse, gap_worse = second_look_loss(head, hidden, labels, gold + 1.0, pmax)
    assert hinge_better == 0.0
    assert gap_better > 0.0
    assert hinge_worse > 0.0
    assert gap_worse < 0.0


def test_ending_mask_keeps_the_last_token_as_a_label() -> None:
    ids = list(range(10, 80))
    end_token = ids[-1]
    window, prompt_len = crop_to_keep_ending(ids, prompt_len=20, max_seq_len=32, block_length=8)
    assert window[-1] == end_token
    assert len(window) <= 32
    xc, xn, labels, _freeze = corrupt_ending_block(
        window, prompt_len, 32, 8, mask_token_id=250, pad_token_id=0, eos_fill_token_id=1
    )
    labeled = [i for i, lab in enumerate(labels) if lab != -100]
    assert labeled
    assert labeled[-1] == len(window) - 1
    assert labels[labeled[-1]] == end_token
    assert xn[labeled[-1]] == 250
    assert all(lab == -100 for lab in labels[len(window) :])
    assert all(tok == 0 for tok in xc[len(window) :])


def test_v3_stop_schedule_is_fifty_k0_steps() -> None:
    args = argparse.Namespace(
        schedule="v3_stop",
        stop_steps=50,
        phase_c_lr=1e-5,
        phase_c_fusion_lr=1e-4,
    )
    schedule = make_schedule(args, 10)
    assert len(schedule) == 1
    spec = schedule[0]
    assert spec.name == "stop"
    assert spec.depths == [0]
    assert spec.steps == 50
    assert not spec.paired


def test_v3_schedule_is_one_paired_phase() -> None:
    args = argparse.Namespace(
        schedule="v3",
        phase_c_steps=400,
        phase_c_lr=1e-5,
        phase_c_fusion_lr=1e-4,
    )
    schedule = make_schedule(args, 10)
    assert len(schedule) == 1
    spec = schedule[0]
    assert spec.name == "c"
    assert spec.paired
    assert spec.steps == 400
    assert spec.backbone_lr == 1e-5
    assert spec.fusion_lr == 1e-4
    assert spec.trainable == "b"


def test_loop_only_lora_leaves_k0_unchanged_and_trains_k1(tmp_path: Path) -> None:
    import copy

    torch.manual_seed(77)
    base_cfg = _make_tiny_config()
    base_model = SDARDLoopForCausalLM(base_cfg).eval()
    base_dir = tmp_path / "base"
    base_model.save_pretrained(base_dir)

    # Load base checkpoint with k>=1-only LoRA attached
    lora_model = SDARDLoopForCausalLM.from_sdar_pretrained(
        str(base_dir),
        loop_lora_rank=4,
        loop_lora_alpha=8.0,
    ).eval()

    x = torch.randint(2, 200, (2, 8))
    with torch.no_grad():
        base_k0 = base_model(input_ids=x, num_extra_loops=0).logits
        base_k1 = base_model(input_ids=x, num_extra_loops=1).logits
        init_k0 = lora_model(input_ids=x, num_extra_loops=0).logits
        init_k1 = lora_model(input_ids=x, num_extra_loops=1).logits

    # At initialization (lora_B == 0), both k=0 and k=1 match base
    assert torch.equal(init_k0, base_k0)
    assert torch.allclose(init_k1, base_k1, atol=1e-6)

    # Only input_fusion and loop_lora_* are trainable in phase="loop_only"
    n_trainable = lora_model.set_trainable_phase("loop_only")
    assert n_trainable > 3
    for name, p in lora_model.named_parameters():
        expected = ("input_fusion." in name) or (".loop_lora_" in name)
        assert p.requires_grad == expected, f"unexpected requires_grad for {name}"

    # One dual-stream training step with gradient checkpointing enabled
    lora_model.train()
    lora_model.model.gradient_checkpointing = True
    opt = build_optimizer(lora_model, lr=1e-3, fusion_lr=1e-2, loop_lr=1e-2)
    dual_x = torch.cat([x, x], dim=1)
    labels = x.clone()
    out = lora_model(input_ids=dual_x, labels=labels, num_extra_loops=1, dual_stream_seq_len=8)
    out.loss.backward()
    lora_grads = [p.grad for n, p in lora_model.named_parameters() if ".loop_lora_" in n]
    assert any(g is not None and float(g.abs().sum()) > 0.0 for g in lora_grads)
    base_grads = [p.grad for n, p in lora_model.named_parameters() if not p.requires_grad]
    assert all(g is None for g in base_grads)
    opt.step()
    opt.zero_grad()

    # After updating loop-only weights, k=0 is STILL bit-for-bit identical, while k=1 changed
    lora_model.eval()
    with torch.no_grad():
        after_k0 = lora_model(input_ids=x, num_extra_loops=0).logits
        after_k1 = lora_model(input_ids=x, num_extra_loops=1).logits
    assert torch.equal(after_k0, base_k0)
    assert not torch.allclose(after_k1, base_k1, atol=1e-6)

    # Single-row vs batched adaptive monotone decode and fused inference optimization match
    prompts = [torch.randint(2, 200, (5,)), torch.randint(2, 200, (9,))]
    b_res = dloop_block_diffusion_generate_batch(
        lora_model,
        prompts,
        num_extra_loops=2,
        max_new_tokens=12,
        block_length=4,
        confidence_threshold=0.05,
        adaptive_loop=True,
        loop_gate_threshold=0.025,
        adaptive_accept_rule="monotone",
    )
    s_res = [
        dloop_block_diffusion_generate(
            lora_model,
            p.unsqueeze(0),
            num_extra_loops=2,
            max_new_tokens=12,
            block_length=4,
            confidence_threshold=0.05,
            adaptive_loop=True,
            loop_gate_threshold=0.025,
            adaptive_accept_rule="monotone",
        )
        for p in prompts
    ]
    for rb, rs in zip(b_res, s_res):
        assert rb.generated_ids == rs.generated_ids
        assert rb.extra_loop_passes == rs.extra_loop_passes

    opt_model = copy.deepcopy(lora_model).optimize_for_inference()
    with torch.no_grad():
        assert torch.allclose(
            opt_model(input_ids=x, num_extra_loops=1).logits, after_k1, atol=1e-5
        )

    # Save and reload preserves LoRA weights and k=0/k=1 outputs
    saved_dir = tmp_path / "lora_saved"
    lora_model.save_pretrained(saved_dir)
    reloaded = SDARDLoopForCausalLM.from_sdar_pretrained(str(saved_dir)).eval()
    assert reloaded.config.loop_lora_rank == 4
    with torch.no_grad():
        assert torch.equal(reloaded(input_ids=x, num_extra_loops=0).logits, after_k0)
        assert torch.equal(reloaded(input_ids=x, num_extra_loops=1).logits, after_k1)


def test_loop_only_schedule_trains_k1_and_k2() -> None:
    args = argparse.Namespace(
        schedule="loop_only",
        max_extra_loops=2,
        loop_only_steps=400,
        loop_only_lr=1e-4,
        loop_only_fusion_lr=3e-4,
    )
    schedule = make_schedule(args, 10)
    assert len(schedule) == 1
    spec = schedule[0]
    assert spec.name == "loop_only"
    assert spec.depths == [1, 2]
    assert spec.steps == 400
    assert spec.trainable == "loop_only"
    assert not spec.paired


def test_grpo_trace_replay_matches_rollout_logprobs_and_keeps_k0_frozen() -> None:
    from sdar_dloop.grpo import compute_rollout_reward, group_advantages, replay_rollout_grpo_step

    torch.manual_seed(123)
    cfg = _make_tiny_config()
    cfg.loop_lora_rank = 4
    cfg.loop_lora_alpha = 8.0
    model = SDARDLoopForCausalLM(cfg).eval()
    with torch.no_grad():
        model.model.input_fusion.a.normal_(0.1, 0.2)
        model.model.input_fusion.b.normal_(-0.1, 0.2)
        for name, p in model.named_parameters():
            if ".loop_lora_" in name and "lora_B" in name:
                p.normal_(0.0, 0.05)

    model.set_trainable_phase("loop_only")
    x_probe = torch.randint(2, 200, (1, 8))
    with torch.no_grad():
        k0_before = model(input_ids=x_probe, num_extra_loops=0).logits.clone()
        k1_before = model(input_ids=x_probe, num_extra_loops=1).logits.clone()

    # Mixed prompt lengths to verify left-pad stripping during trace replay
    prompts = [torch.randint(2, 200, (5,)), torch.randint(2, 200, (10,))]
    with torch.no_grad():
        rollouts = dloop_block_diffusion_generate_batch(
            model=model,
            prompt_ids=prompts,
            num_extra_loops=2,
            max_new_tokens=12,
            block_length=4,
            confidence_threshold=0.95,
            adaptive_loop=True,
            loop_gate_threshold=0.95,
            adaptive_accept_rule="monotone",
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            record_trace=True,
        )

    assert any(r.trace for r in rollouts), "expected at least one loop-committed trace step"
    opt = build_optimizer(model, lr=1e-2, fusion_lr=1e-2, loop_lr=1e-2)
    opt.zero_grad(set_to_none=True)

    advs = group_advantages([1.0, 0.0])
    assert advs[0] > 0.0 and advs[1] < 0.0
    rew_ok, is_ok = compute_rollout_reward("42", "42", stopped_by_eos=True)
    rew_trunc, _ = compute_rollout_reward("42", "42", stopped_by_eos=False)
    assert is_ok and rew_ok == 1.0 and rew_trunc < rew_ok

    total_toks = 0.0
    max_diff = 0.0
    for res, adv in zip(rollouts, advs):
        stats = replay_rollout_grpo_step(
            model,
            res.full_ids,
            res.trace or [],
            advantage=adv,
            block_length=4,
            kl_beta=0.04,
            clip_eps=0.2,
            loss_scale=0.1,
            use_bf16_amp=False,
            backward=True,
        )
        total_toks += stats["tokens"]
        max_diff = max(max_diff, stats["max_logp_diff"])

    assert total_toks > 0.0
    # Replayed log-probs must match rollout log-probs before any optimizer step
    assert max_diff < 1e-4, f"replay logp mismatch: {max_diff}"

    lora_grads = [p.grad for n, p in model.named_parameters() if ".loop_lora_" in n]
    assert any(g is not None and float(g.abs().sum()) > 0.0 for g in lora_grads)
    base_grads = [p.grad for n, p in model.named_parameters() if not p.requires_grad]
    assert all(g is None for g in base_grads)

    opt.step()
    opt.zero_grad(set_to_none=True)

    with torch.no_grad():
        k0_after = model(input_ids=x_probe, num_extra_loops=0).logits
        k1_after = model(input_ids=x_probe, num_extra_loops=1).logits
    assert torch.equal(k0_after, k0_before)
    assert not torch.allclose(k1_after, k1_before, atol=1e-6)


def test_grpo_group_batched_replay_matches_serial_gradients() -> None:
    from sdar_dloop.grpo import replay_group_grpo_step, replay_rollout_grpo_step

    torch.manual_seed(321)
    cfg = _make_tiny_config()
    cfg.loop_lora_rank = 4
    cfg.loop_lora_alpha = 8.0
    model = SDARDLoopForCausalLM(cfg).eval()
    with torch.no_grad():
        model.model.input_fusion.a.normal_(0.1, 0.2)
        model.model.input_fusion.b.normal_(-0.1, 0.2)
        for name, p in model.named_parameters():
            if ".loop_lora_" in name and "lora_B" in name:
                p.normal_(0.0, 0.05)
    model.set_trainable_phase("loop_only")

    shared_prompt = torch.randint(2, 200, (7,))
    with torch.no_grad():
        rollouts = dloop_block_diffusion_generate_batch(
            model=model,
            prompt_ids=[shared_prompt, shared_prompt, shared_prompt],
            num_extra_loops=2,
            max_new_tokens=12,
            block_length=4,
            confidence_threshold=0.95,
            adaptive_loop=True,
            loop_gate_threshold=0.95,
            adaptive_accept_rule="monotone",
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            record_trace=True,
        )
    advs = [1.2, -0.7, -0.5]

    model.zero_grad(set_to_none=True)
    serial_pg = 0.0
    for res, adv in zip(rollouts, advs):
        st = replay_rollout_grpo_step(
            model, res.full_ids, res.trace or [],
            advantage=adv, block_length=4, kl_beta=0.04, clip_eps=0.2,
            loss_scale=0.05, use_bf16_amp=False, backward=True,
        )
        serial_pg += st["pg_loss_sum"]
    serial_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}

    model.zero_grad(set_to_none=True)
    st_grp = replay_group_grpo_step(
        model, rollouts, advs,
        block_length=4, kl_beta=0.04, clip_eps=0.2,
        loss_scale=0.05, use_bf16_amp=False, backward=True,
    )
    assert st_grp["max_logp_diff"] < 1e-4
    assert abs(st_grp["pg_loss_sum"] - serial_pg) < 1e-4
    for n, g_ser in serial_grads.items():
        g_grp = dict(model.named_parameters())[n].grad
        assert g_grp is not None and torch.allclose(g_grp, g_ser, atol=1e-5, rtol=1e-4), f"grad mismatch on {n}"


def test_parse_draw_schedule_and_multi_depth_eval() -> None:
    from sdar_dloop.eval import evaluate_single_setting, parse_draw_schedule

    sched = parse_draw_schedule("adaptive:2:monotone,adaptive:2:overwrite:0.85,k0")
    assert len(sched) == 3
    assert sched[0]["num_extra_loops"] == 2 and sched[0]["adaptive_loop"] is True
    assert sched[0]["adaptive_accept_rule"] == "monotone" and sched[0]["loop_gate_threshold"] is None
    assert sched[1]["adaptive_accept_rule"] == "overwrite" and abs(sched[1]["loop_gate_threshold"] - 0.85) < 1e-9
    assert sched[2]["num_extra_loops"] == 0 and sched[2]["adaptive_loop"] is False
    assert sched[2]["label"] == "k=0"

    with pytest.raises(ValueError):
        parse_draw_schedule("")
    with pytest.raises(ValueError):
        parse_draw_schedule("adaptive:2:bogus")

    class _DummyTok:
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
            return msgs[0]["content"]

        def __call__(self, text, return_tensors="pt", add_special_tokens=False):
            ids = torch.tensor([[5, 6, 7, 8]], dtype=torch.long)
            return {"input_ids": ids}

        def decode(self, ids, skip_special_tokens=True):
            return "\\boxed{42}"

    torch.manual_seed(7)
    cfg = _make_tiny_config()
    model = SDARDLoopForCausalLM(cfg).eval()
    examples = [{"question": "What is 6*7?", "gold": "42"}, {"question": "What is 40+2?", "gold": "42"}]
    out = evaluate_single_setting(
        model=model,
        tokenizer=_DummyTok(),
        examples=examples,
        task="gsm8k",
        num_extra_loops=2,
        confidence_threshold=0.9,
        max_new_tokens=8,
        block_length=4,
        denoising_steps=4,
        remasking_strategy="low_confidence_dynamic",
        stop_ids=[1],
        decode_batch_size=2,
        adaptive_loop=True,
        adaptive_accept_rule="monotone",
        num_samples=3,
        temperature=1.0,
        strict_boxed=True,
        draw_schedule=sched,
    )
    s = out["summary"]
    assert s["pass_at"] == 3
    assert s["accuracy_pct"] == 100.0
    assert s["pass_at_k_any_pct"] == 100.0
    assert s["avg_at_k_pct"] == 100.0
    assert isinstance(s["backbone_sha256"], str) and len(s["backbone_sha256"]) == 24
    assert s["draw_schedule"] == ["adaptive<=2(monotone)", "adaptive<=2(g=0.85,overwrite)", "k=0"]
    assert len(s["draw_accuracies_pct"]) == 3
    assert len(s["draw_mean_tokens"]) == 3
    assert len(out["examples"]) == 2
    assert len(out["examples"][0]["sample_correct"]) == 3


def test_backbone_fingerprint_invariant_to_loop_adapters_and_sensitive_to_backbone() -> None:
    from sdar_dloop.modeling_sdar_dloop import (
        compute_backbone_fingerprint,
        verify_expected_backbone_sha256,
    )

    torch.manual_seed(11)
    cfg = _make_tiny_config()
    cfg.loop_lora_rank = 4
    model = SDARDLoopForCausalLM(cfg).eval()
    prov0 = compute_backbone_fingerprint(model)
    fp0 = prov0["backbone_sha256"]
    probe0 = prov0["backbone_probe64_sha256"]
    assert isinstance(probe0, str) and len(probe0) == 24

    # Verification accepts either full backbone_sha256 or backbone_probe64_sha256
    verify_expected_backbone_sha256(prov0, None)
    verify_expected_backbone_sha256(prov0, fp0)
    verify_expected_backbone_sha256(prov0, probe0)
    with pytest.raises(RuntimeError, match="Backbone SHA256 mismatch"):
        verify_expected_backbone_sha256(prov0, "000000000000000000000000")

    # Mutating loop adapters & Parcae fusion must NOT change either fingerprint
    with torch.no_grad():
        model.model.input_fusion.a.add_(0.25)
        for name, p in model.named_parameters():
            if ".loop_lora_" in name:
                p.add_(0.1)
    prov1 = compute_backbone_fingerprint(model)
    assert prov1["backbone_sha256"] == fp0
    assert prov1["backbone_probe64_sha256"] == probe0

    # Mutating any backbone weight MUST change backbone fingerprint
    with torch.no_grad():
        model.lm_head.weight[0, 0] += 1.0
    prov2 = compute_backbone_fingerprint(model)
    assert prov2["backbone_sha256"] != fp0


def test_grpo_asymmetric_clip_eps_high() -> None:
    from sdar_dloop.grpo import replay_group_grpo_step

    torch.manual_seed(19)
    cfg = _make_tiny_config()
    cfg.loop_lora_rank = 4
    model = SDARDLoopForCausalLM(cfg).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "loop_lora_B" in name:
                p.normal_(0.0, 0.05)

    prompt = torch.tensor([5, 6, 7, 8], dtype=torch.long)
    res = dloop_block_diffusion_generate_batch(
        model,
        [prompt],
        num_extra_loops=1,
        max_new_tokens=8,
        block_length=4,
        confidence_threshold=0.999,
        remasking_strategy="low_confidence_dynamic",
        adaptive_loop=True,
        loop_gate_threshold=0.999,
        temperature=1.0,
        record_trace=True,
    )[0]
    assert res.trace and any(s["positions"] for s in res.trace)

    # Shift old_logp down by 0.24 so ratio = exp(+0.24) ~= 1.271 (inside [0.8, 1.28], outside [0.8, 1.20])
    for step in res.trace:
        step["old_logp"] = [lp - 0.24 for lp in step["old_logp"]]

    st_sym = replay_group_grpo_step(
        model,
        [res],
        [1.0],
        block_length=4,
        kl_beta=0.0,
        clip_eps=0.2,
        clip_eps_high=None,
        loss_scale=1.0,
        use_bf16_amp=False,
        backward=False,
    )
    st_hi = replay_group_grpo_step(
        model,
        [res],
        [1.0],
        block_length=4,
        kl_beta=0.0,
        clip_eps=0.2,
        clip_eps_high=0.28,
        loss_scale=1.0,
        use_bf16_amp=False,
        backward=False,
    )
    assert st_sym["tokens"] > 0
    assert st_sym["clipped"] == st_sym["tokens"]
    assert st_hi["clipped"] == 0.0
    assert st_hi["pg_loss_sum"] < st_sym["pg_loss_sum"]


def test_is_math_correct_sympy_timeout_guard() -> None:
    import time
    from sdar_dloop.eval import is_math_correct

    assert is_math_correct(r"\frac{1}{2}", "0.5")
    assert is_math_correct("sqrt(8)", "2*sqrt(2)")
    t0 = time.perf_counter()
    assert not is_math_correct("10**100000000", "42")
    assert (time.perf_counter() - t0) < 4.5


def test_overwrite_replay_exact_logp_parity_and_near_anchor_init() -> None:
    import math
    from sdar_dloop.grpo import replay_group_grpo_step

    torch.manual_seed(23)
    cfg = _make_tiny_config()
    cfg.loop_lora_rank = 4
    model = SDARDLoopForCausalLM(cfg).eval()
    with torch.no_grad():
        model.model.input_fusion.b.fill_(math.log(math.expm1(0.95)))
        model.model.input_fusion.a.fill_(math.log(-math.log(0.05) / 0.95))
    diag = model.model.input_fusion.diagnostics()
    assert abs(diag["mean_D"] - 0.05) < 1e-5
    assert abs(diag["mean_delta"] - 0.95) < 1e-5

    prompt = torch.tensor([5, 6, 7, 8], dtype=torch.long)
    res = dloop_block_diffusion_generate_batch(
        model,
        [prompt],
        num_extra_loops=2,
        max_new_tokens=8,
        block_length=4,
        confidence_threshold=0.999,
        remasking_strategy="low_confidence_dynamic",
        adaptive_loop=True,
        loop_gate_threshold=0.999,
        adaptive_accept_rule="overwrite",
        temperature=1.0,
        record_trace=True,
    )[0]
    assert res.trace and any(s["positions"] for s in res.trace)
    st = replay_group_grpo_step(
        model,
        [res],
        [1.0],
        block_length=4,
        kl_beta=0.02,
        clip_eps=0.2,
        clip_eps_high=0.28,
        loss_scale=1.0,
        use_bf16_amp=False,
        backward=True,
    )
    assert st["tokens"] > 0
    assert st["max_logp_diff"] < 1e-4
    # Confirm gradients flow into both Parcae fusion and loop LoRA
    assert model.model.input_fusion.a.grad is not None and float(model.model.input_fusion.a.grad.abs().max()) > 0.0
    assert any(p.grad is not None and float(p.grad.abs().max()) > 0.0 for n, p in model.named_parameters() if ".lora_B." in n)

    # Confirm per_rollout_norm=True eliminates unequal-trace-length negative bias:
    # create a second rollout with 2x as many traced steps and opposite advantage (-1.0 vs +1.0).
    import copy
    res2 = copy.deepcopy(res)
    res2.trace = list(res.trace) + list(res.trace)
    st_unnorm = replay_group_grpo_step(
        model, [res, res2], [1.0, -1.0],
        block_length=4, kl_beta=0.0, clip_eps=0.2, clip_eps_high=0.28,
        loss_scale=1.0, use_bf16_amp=False, backward=False, per_rollout_norm=False,
    )
    st_norm = replay_group_grpo_step(
        model, [res, res2], [1.0, -1.0],
        block_length=4, kl_beta=0.0, clip_eps=0.2, clip_eps_high=0.28,
        loss_scale=1.0, use_bf16_amp=False, backward=False, per_rollout_norm=True,
    )
    assert st_unnorm["pg_loss_sum"] > 0.5  # old code was systematically positive (negative-advantage dominated!)
    assert abs(st_norm["pg_loss_sum"]) < 1e-4  # per_rollout_norm cancels exactly to 0.0!


def test_unlooped_k0_lora_replay_parity_and_gradients() -> None:
    from sdar_dloop.grpo import replay_group_grpo_step
    from sdar_dloop.modeling_sdar_dloop import compute_backbone_fingerprint

    torch.manual_seed(31)
    cfg = _make_tiny_config()
    cfg.loop_lora_rank = 4
    cfg.apply_lora_on_pass0 = True
    model = SDARDLoopForCausalLM(cfg).eval()
    fp0 = compute_backbone_fingerprint(model)["backbone_sha256"]
    n_train = model.set_trainable_phase("lora_only")
    assert n_train > 0
    assert not model.model.input_fusion.a.requires_grad
    with torch.no_grad():
        for name, p in model.named_parameters():
            if ".lora_B." in name:
                p.normal_(0.0, 0.05)

    prompt = torch.tensor([5, 6, 7, 8], dtype=torch.long)
    res = dloop_block_diffusion_generate_batch(
        model,
        [prompt],
        num_extra_loops=0,
        max_new_tokens=8,
        block_length=4,
        confidence_threshold=0.9,
        remasking_strategy="low_confidence_dynamic",
        adaptive_loop=False,
        temperature=1.0,
        record_trace=True,
        trace_pass0=True,
    )[0]
    assert res.extra_loop_passes == 0
    assert res.trace and any(s["positions"] for s in res.trace)
    assert all(k == 0 for s in res.trace for k in s["win_k"])

    st = replay_group_grpo_step(
        model,
        [res],
        [1.0],
        block_length=4,
        kl_beta=0.04,
        clip_eps=0.2,
        clip_eps_high=0.28,
        loss_scale=1.0,
        use_bf16_amp=False,
        backward=True,
        per_rollout_norm=True,
        unlooped_lora=True,
    )
    assert st["tokens"] > 0
    assert st["max_logp_diff"] < 1e-4
    assert st["kl_sum"] > 0.0
    assert model.model.input_fusion.a.grad is None
    assert any(p.grad is not None and float(p.grad.abs().max()) > 0.0 for n, p in model.named_parameters() if ".lora_B." in n)
    assert compute_backbone_fingerprint(model)["backbone_sha256"] == fp0














