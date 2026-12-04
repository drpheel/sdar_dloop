"""Unit and smoke tests for SDAR + dLoop architecture, training, and decoding."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers.cache_utils import DynamicCache

from sdar_dloop.configuration_sdar_dloop import SDARDLoopConfig
from sdar_dloop.data import BlockDiffusionCollator
from sdar_dloop.eval import extract_gsm8k_pred, extract_last_boxed, is_gsm8k_correct, is_math_correct
from sdar_dloop.generate import dloop_block_diffusion_generate
from sdar_dloop.modeling_sdar_dloop import (
    ParcaeInputFusion,
    SDARDLoopForCausalLM,
    build_block_causal_mask,
    build_dual_stream_block_diffusion_mask,
)
from sdar_dloop.train import build_optimizer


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


