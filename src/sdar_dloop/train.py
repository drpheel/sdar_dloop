"""Full-parameter Multi-Depth SFT trainer for SDAR + dLoop (arXiv:2611.26275)."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from .data import BlockDiffusionCollator, SDARBlockDiffusionDataset
from .modeling_sdar_dloop import SDARDLoopForCausalLM


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_optimizer(
    model: SDARDLoopForCausalLM,
    lr: float = 2e-5,
    fusion_lr: Optional[float] = None,
    weight_decay: float = 0.01,
) -> AdamW:
    """Create AdamW parameter groups keeping Parcae fusion (`a, b, B`) and norms free of weight decay."""
    decay_params: List[torch.nn.Parameter] = []
    no_decay_params: List[torch.nn.Parameter] = []
    fusion_params: List[torch.nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "input_fusion." in name:
            fusion_params.append(param)
        elif param.ndim < 2 or name.endswith(".bias") or "norm" in name.lower():
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    eff_fusion_lr = lr if fusion_lr is None else fusion_lr
    groups = [
        {"params": decay_params, "lr": lr, "weight_decay": weight_decay},
        {"params": no_decay_params, "lr": lr, "weight_decay": 0.0},
        {"params": fusion_params, "lr": eff_fusion_lr, "weight_decay": 0.0},
    ]
    use_fused = torch.cuda.is_available()
    return AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=use_fused)


def save_checkpoint(
    model: SDARDLoopForCausalLM,
    tokenizer,
    save_dir: Path,
    step: int,
    metrics_history: List[Dict],
    save_dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Save HF-compatible checkpoint in `bfloat16` alongside tokenizer and training history."""
    save_dir.mkdir(parents=True, exist_ok=True)
    # Save state dict cast to save_dtype without mutating live FP32 master weights
    state_dict = {k: v.detach().to(device="cpu", dtype=save_dtype) for k, v in model.state_dict().items()}
    # Keep Parcae scalar vectors `a` and `b` in float32 if desired, or model config dtype
    for key in ("model.input_fusion.a", "model.input_fusion.b"):
        if key in state_dict:
            state_dict[key] = model.state_dict()[key].detach().to(device="cpu", dtype=torch.float32)

    cfg_copy = copy.deepcopy(model.config)
    cfg_copy.torch_dtype = "bfloat16" if save_dtype == torch.bfloat16 else "float32"
    cfg_copy.save_pretrained(save_dir)
    model.save_pretrained(save_dir, state_dict=state_dict, safe_serialization=True)
    tokenizer.save_pretrained(save_dir)

    with open(save_dir / "training_log.json", "w", encoding="utf-8") as f:
        json.dump({"step": step, "history": metrics_history}, f, indent=2)


def run_training(args: argparse.Namespace) -> Dict:
    set_seed(args.seed)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    print(f"[train] Loading tokenizer and model from {args.model_name_or_path} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)

    master_dtype = torch.float32 if args.master_fp32 else torch.bfloat16
    model = SDARDLoopForCausalLM.from_sdar_pretrained(
        args.model_name_or_path,
        loop_start=args.loop_start,
        loop_end=args.loop_end,
        max_extra_loops=args.max_extra_loops,
        default_extra_loops=args.default_extra_loops,
        block_length=args.block_length,
        mask_token_id=args.mask_token_id,
        torch_dtype=master_dtype,
    )
    model.to(device)
    model.config.use_cache = False
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    print(
        f"[train] Loaded SDARDLoopForCausalLM: layers={model.config.num_hidden_layers}, "
        f"Prelude=0..{args.loop_start - 1}, Loop={args.loop_start}..{args.loop_end - 1}, "
        f"Coda={args.loop_end}..{model.config.num_hidden_layers - 1}, "
        f"fusion_init={model.model.input_fusion.diagnostics()}"
    )

    dataset = SDARBlockDiffusionDataset.from_hf_dataset(
        tokenizer=tokenizer,
        dataset_name=args.dataset_name,
        split=args.dataset_split,
        subset=args.dataset_subset,
        max_seq_len=args.max_seq_len,
        max_samples=args.max_samples,
        strip_empty_think=args.strip_empty_think,
        seed=args.seed,
    )
    print(f"[train] Prepared {len(dataset)} tokenized training examples.")

    eos_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if eos_id is None or eos_id < 0:
        eos_id = tokenizer.eos_token_id or 151645
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 151643

    block_lengths: List[int] = (
        list(args.block_lengths) if getattr(args, "block_lengths", None) else [args.block_length]
    )
    collators: Dict[int, BlockDiffusionCollator] = {
        b_len: BlockDiffusionCollator(
            block_length=b_len,
            mask_token_id=args.mask_token_id,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
            max_seq_len=args.max_seq_len,
            seed=args.seed + b_len,
        )
        for b_len in block_lengths
    }

    num_depths = args.max_extra_loops + 1
    if args.effective_batch_size % args.micro_batch_size != 0:
        raise ValueError(
            f"effective_batch_size ({args.effective_batch_size}) must be divisible by "
            f"micro_batch_size ({args.micro_batch_size})"
        )
    grad_accum_steps = args.effective_batch_size // args.micro_batch_size
    if grad_accum_steps % num_depths != 0:
        raise ValueError(
            f"grad_accum_steps ({grad_accum_steps}) must be a multiple of num_depths ({num_depths}) "
            f"so round-robin depth assignment gives equal examples per k in 0..{args.max_extra_loops}."
        )

    loader = DataLoader(
        dataset,
        batch_size=args.micro_batch_size,
        shuffle=True,
        drop_last=True,
        collate_fn=lambda items: items,
        num_workers=0,
    )

    updates_per_epoch = len(loader) // grad_accum_steps
    total_updates = (
        args.max_steps
        if args.max_steps is not None and args.max_steps > 0
        else max(1, updates_per_epoch * args.epochs)
    )
    warmup_steps = int(math.ceil(total_updates * args.warmup_ratio))

    optimizer = build_optimizer(
        model,
        lr=args.lr,
        fusion_lr=args.fusion_lr,
        weight_decay=args.weight_decay,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_updates,
    )

    use_bf16_amp = device.type == "cuda" and args.bf16
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    print(
        f"[train] Starting Multi-Depth SFT: total_updates={total_updates}, "
        f"effective_batch_size={args.effective_batch_size} "
        f"({args.effective_batch_size // num_depths} examples/depth across k=0..{args.max_extra_loops}), "
        f"block_lengths={block_lengths}, "
        f"micro_batch_size={args.micro_batch_size}, grad_accum_steps={grad_accum_steps}, "
        f"lr={args.lr}, bf16_amp={use_bf16_amp}"
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)

    global_step = 0
    micro_idx = 0
    depth_losses: Dict[int, float] = {k: 0.0 for k in range(num_depths)}
    depth_counts: Dict[int, int] = {k: 0 for k in range(num_depths)}
    block_losses: Dict[int, float] = {b: 0.0 for b in block_lengths}
    block_counts: Dict[int, int] = {b: 0 for b in block_lengths}
    history: List[Dict] = []
    t_start = time.time()

    pbar = tqdm(total=total_updates, desc="Multi-Depth SFT", dynamic_ncols=True)
    done = False
    epoch = 0
    while not done:
        epoch += 1
        for raw_features in loader:
            k_depth = micro_idx % num_depths
            b_len = block_lengths[(global_step + k_depth) % len(block_lengths)]
            batch = collators[b_len](raw_features)

            input_ids = batch["input_ids"].to(device, non_blocking=True)
            position_ids = batch["position_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            noisy_attention_mask = batch["noisy_attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            dual_seq_len = int(batch["dual_stream_seq_len"])

            if use_bf16_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    outputs = model(
                        input_ids=input_ids,
                        position_ids=position_ids,
                        attention_mask=attention_mask,
                        noisy_attention_mask=noisy_attention_mask,
                        labels=labels,
                        use_cache=False,
                        store_kv=False,
                        num_extra_loops=k_depth,
                        dual_stream_seq_len=dual_seq_len,
                    )
                    raw_loss = outputs.loss
            else:
                outputs = model(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    attention_mask=attention_mask,
                    noisy_attention_mask=noisy_attention_mask,
                    labels=labels,
                    use_cache=False,
                    store_kv=False,
                    num_extra_loops=k_depth,
                    dual_stream_seq_len=dual_seq_len,
                )
                raw_loss = outputs.loss

            scaled_loss = raw_loss / grad_accum_steps
            scaled_loss.backward()

            loss_val = float(raw_loss.detach().item())
            depth_losses[k_depth] += loss_val
            depth_counts[k_depth] += 1
            block_losses[b_len] += loss_val
            block_counts[b_len] += 1
            micro_idx += 1

            if micro_idx % grad_accum_steps == 0:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm).item())
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                pbar.update(1)

                if global_step % args.log_every == 0 or global_step == 1 or global_step == total_updates:
                    per_k = {
                        f"loss_k{k}": round(depth_losses[k] / max(1, depth_counts[k]), 4)
                        for k in range(num_depths)
                    }
                    per_b = {
                        f"loss_b{b}": round(block_losses[b] / max(1, block_counts[b]), 4)
                        for b in block_lengths
                    }
                    mean_loss = sum(depth_losses.values()) / max(1, sum(depth_counts.values()))
                    diag = model.model.input_fusion.diagnostics()
                    rec = {
                        "step": global_step,
                        "epoch": epoch,
                        "loss": round(mean_loss, 4),
                        **per_k,
                        **per_b,
                        "lr": scheduler.get_last_lr()[0],
                        "grad_norm": round(grad_norm, 4),
                        "rho_spec_D": round(diag["rho_spec_D"], 5),
                        "mean_D": round(diag["mean_D"], 5),
                        "mean_delta": round(diag["mean_delta"], 5),
                        "elapsed_s": round(time.time() - t_start, 1),
                    }
                    history.append(rec)
                    pbar.set_postfix(
                        loss=f"{mean_loss:.3f}",
                        k0=f"{per_k.get('loss_k0', 0):.3f}",
                        k2=f"{per_k.get('loss_k2', 0):.3f}",
                        rhoD=f"{diag['rho_spec_D']:.3f}",
                    )
                    with open(output_root / "training_log.json", "w", encoding="utf-8") as f:
                        json.dump({"step": global_step, "block_lengths": block_lengths, "history": history}, f, indent=2)
                    depth_losses = {k: 0.0 for k in range(num_depths)}
                    depth_counts = {k: 0 for k in range(num_depths)}
                    block_losses = {b: 0.0 for b in block_lengths}
                    block_counts = {b: 0 for b in block_lengths}

                if args.save_every > 0 and global_step % args.save_every == 0 and global_step < total_updates:
                    ckpt_dir = output_root / f"checkpoint-{global_step}"
                    print(f"\n[train] Saving intermediate checkpoint to {ckpt_dir}...")
                    save_checkpoint(model, tokenizer, ckpt_dir, global_step, history)

                if global_step >= total_updates:
                    done = True
                    break

    pbar.close()
    final_dir = output_root / "final"
    print(f"[train] Saving final checkpoint to {final_dir}...")
    save_checkpoint(model, tokenizer, final_dir, global_step, history)
    return {"final_checkpoint": str(final_dir), "steps": global_step, "history": history}


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Full-parameter Multi-Depth SFT for SDAR + dLoop")
    p.add_argument("--model-name-or-path", type=str, default="JetLM/SDAR-1.7B-Chat")
    p.add_argument("--dataset-name", type=str, default="Zigeng/dParallel_Dream_Distill_Data")
    p.add_argument("--dataset-split", type=str, default="train[:-256]")
    p.add_argument("--dataset-subset", type=str, default=None)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--max-seq-len", type=int, default=512)
    p.add_argument("--strip-empty-think", action="store_true")

    p.add_argument("--loop-start", type=int, default=14)
    p.add_argument("--loop-end", type=int, default=20)
    p.add_argument("--max-extra-loops", type=int, default=3)
    p.add_argument("--default-extra-loops", type=int, default=1)
    p.add_argument("--block-length", type=int, default=4)
    p.add_argument(
        "--block-lengths",
        type=int,
        nargs="+",
        default=None,
        help="Optional list of diffusion block lengths (e.g. 4 8 16 32) paired via Latin-square with k.",
    )
    p.add_argument("--mask-token-id", type=int, default=151669)

    p.add_argument("--effective-batch-size", type=int, default=64)
    p.add_argument("--micro-batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--fusion-lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--master-fp32", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)

    p.add_argument("--output-dir", type=str, default="./checkpoints/sdar_1.7b_dloop")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default=None)
    return p


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
