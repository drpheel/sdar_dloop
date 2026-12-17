"""Full-parameter Multi-Depth SFT trainer for SDAR + dLoop (arXiv:2611.26275)."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Sampler
from tqdm import tqdm
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from .data import BlockDiffusionCollator, SDARBlockDiffusionDataset
from .modeling_sdar_dloop import SDARDLoopForCausalLM


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _layer_index(name: str) -> Optional[int]:
    parts = name.split(".")
    if "layers" not in parts:
        return None
    index = parts.index("layers")
    if index + 1 >= len(parts) or not parts[index + 1].isdigit():
        return None
    return int(parts[index + 1])


def build_optimizer(
    model: SDARDLoopForCausalLM,
    lr: float = 2e-5,
    fusion_lr: Optional[float] = None,
    loop_lr: Optional[float] = None,
    weight_decay: float = 0.01,
    loop_start: Optional[int] = None,
    loop_end: Optional[int] = None,
) -> AdamW:
    """Create AdamW groups. Fusion and norms/biases skip weight decay.

    Frozen parameters are omitted. When ``loop_lr`` is set, loop-layer matrices
    use that learning rate instead of ``lr``. Empty groups are dropped so a
    phase that freezes the backbone does not hand AdamW an empty list.
    """
    start = model.config.loop_start if loop_start is None else loop_start
    end = model.config.loop_end if loop_end is None else loop_end
    buckets: Dict[str, List[torch.nn.Parameter]] = {
        "backbone_decay": [],
        "backbone_nodecay": [],
        "loop_decay": [],
        "loop_nodecay": [],
        "fusion": [],
    }
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        layer_idx = _layer_index(name)
        in_loop = layer_idx is not None and start <= layer_idx < end
        no_decay = param.ndim < 2 or name.endswith(".bias") or "norm" in name.lower()
        if "input_fusion." in name:
            buckets["fusion"].append(param)
        elif in_loop and loop_lr is not None:
            buckets["loop_nodecay" if no_decay else "loop_decay"].append(param)
        elif no_decay:
            buckets["backbone_nodecay"].append(param)
        else:
            buckets["backbone_decay"].append(param)

    eff_fusion_lr = lr if fusion_lr is None else fusion_lr
    eff_loop_lr = lr if loop_lr is None else loop_lr
    group_specs = [
        ("backbone_decay", lr, weight_decay),
        ("backbone_nodecay", lr, 0.0),
        ("loop_decay", eff_loop_lr, weight_decay),
        ("loop_nodecay", eff_loop_lr, 0.0),
        ("fusion", eff_fusion_lr, 0.0),
    ]
    groups = [
        {"params": buckets[name], "lr": group_lr, "weight_decay": decay, "name": name}
        for name, group_lr, decay in group_specs
        if buckets[name]
    ]
    if not groups:
        raise ValueError("Optimizer received no trainable parameters")
    use_fused = torch.cuda.is_available()
    return AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=use_fused)


def phase_batch(micro_batch_size: int, n_depths: int, requested_effective: int) -> Tuple[int, int]:
    """Pick an effective batch whose accumulation count is a multiple of ``n_depths``.

    v1 uses 64 examples and 4 depths, which is one micro-batch per depth. Phase A
    has 3 depths, so the same per-depth batch is 48 examples (accumulation 3).
    """
    if micro_batch_size < 1 or n_depths < 1:
        raise ValueError(f"Invalid batch settings micro={micro_batch_size} depths={n_depths}")
    if requested_effective % micro_batch_size != 0:
        raise ValueError(
            f"effective_batch_size ({requested_effective}) must be divisible by "
            f"micro_batch_size ({micro_batch_size})"
        )
    requested_accum = requested_effective // micro_batch_size
    micros_per_depth = max(1, requested_accum // n_depths)
    accum = micros_per_depth * n_depths
    return micro_batch_size * accum, accum


def noisy_half(hidden: torch.Tensor, dual_seq_len: Optional[int]) -> torch.Tensor:
    if dual_seq_len is None:
        return hidden
    return hidden[:, dual_seq_len:, :]


def _masked_gold_and_pmax(
    lm_head: torch.nn.Module,
    hidden: torch.Tensor,
    labels: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gold-token log probability and max probability at labeled positions. No gradient."""
    flat_labels = labels.reshape(-1)
    valid = flat_labels != -100
    if not bool(valid.any()):
        empty = hidden.new_zeros((0,))
        return empty, empty
    masked_hidden = hidden.reshape(-1, hidden.shape[-1])[valid]
    logits = lm_head(masked_hidden).float()
    log_z = torch.logsumexp(logits, dim=-1)
    gold = flat_labels[valid]
    gold_lp = logits.gather(1, gold[:, None]).squeeze(1) - log_z
    pmax = torch.exp(logits.max(dim=-1).values - log_z)
    return gold_lp, pmax


def second_look_loss(
    lm_head: torch.nn.Module,
    hidden: torch.Tensor,
    labels: torch.Tensor,
    gold_logprob_k0: torch.Tensor,
    pmax_k0: torch.Tensor,
) -> Tuple[torch.Tensor, float, float, float]:
    """Weighted gold CE at k=1, plus a hinge when k=1 is less sure of the gold word than k=0.

    Weights are ``1 - p_max(k=0)``, normalized to sum to 1. The k=0 numbers are a
    reference and do not receive gradient. Returns ``(loss, ce, hinge, gold_gap)``.
    """
    flat_labels = labels.reshape(-1)
    valid = flat_labels != -100
    if not bool(valid.any()):
        zero = hidden.float().sum() * 0.0
        return zero, 0.0, 0.0, 0.0
    masked_hidden = hidden.reshape(-1, hidden.shape[-1])[valid]
    logits = lm_head(masked_hidden).float()
    log_z = torch.logsumexp(logits, dim=-1)
    gold = flat_labels[valid]
    gold_lp = logits.gather(1, gold[:, None]).squeeze(1) - log_z
    if gold_lp.shape != gold_logprob_k0.shape:
        raise ValueError(
            f"k=0 and k=1 masked positions differ: {tuple(gold_logprob_k0.shape)} vs {tuple(gold_lp.shape)}"
        )
    raw_w = (1.0 - pmax_k0.detach()).clamp(min=0)
    if float(raw_w.sum()) <= 0.0:
        weights = torch.full_like(raw_w, 1.0 / raw_w.numel())
    else:
        weights = raw_w / raw_w.sum()
    ce = -(weights * gold_lp).sum()
    hinge = (weights * F.relu(gold_logprob_k0.detach() - gold_lp)).sum()
    gap = float((gold_lp.detach() - gold_logprob_k0.detach()).mean().item())
    return ce + hinge, float(ce.detach().item()), float(hinge.detach().item()), gap


class LengthGroupedBatchSampler(Sampler[List[int]]):
    """Shuffle the pool, then sort only inside a window so each batch has a similar length.

    A full sort would train short rows first. This run stops before one full pass, so that
    order could skip the long scratchwork. Shuffling the batches keeps every length in play.
    """

    def __init__(
        self,
        lengths: Sequence[int],
        batch_size: int,
        seed: int,
        window_batches: int = 64,
    ):
        if batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if window_batches < 1:
            raise ValueError(f"window_batches must be positive, got {window_batches}")
        self.lengths = list(lengths)
        self.batch_size = batch_size
        self.seed = seed
        self.window_batches = window_batches
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.lengths) // self.batch_size

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        order = list(range(len(self.lengths)))
        rng.shuffle(order)
        window = self.batch_size * self.window_batches
        batches: List[List[int]] = []
        for start in range(0, len(order), window):
            chunk = order[start : start + window]
            chunk.sort(key=self.lengths.__getitem__)
            usable = (len(chunk) // self.batch_size) * self.batch_size
            for pos in range(0, usable, self.batch_size):
                batches.append(chunk[pos : pos + self.batch_size])
        rng.shuffle(batches)
        return iter(batches)


def carry_adam_state(donor: AdamW, receiver: AdamW) -> int:
    """Copy Adam moments for parameters that appear in both optimizers.

    The receiver keeps its own learning rates. Parameters the donor never
    trained stay at a fresh moment state.
    """
    donor_params = [param for group in donor.param_groups for param in group["params"]]
    receiver_params = [param for group in receiver.param_groups for param in group["params"]]
    donor_index = {id(param): index for index, param in enumerate(donor_params)}
    donor_state = donor.state_dict()["state"]
    receiver_state = receiver.state_dict()
    copied = 0
    for new_index, param in enumerate(receiver_params):
        old_index = donor_index.get(id(param))
        if old_index is None or old_index not in donor_state:
            continue
        receiver_state["state"][new_index] = donor_state[old_index]
        copied += 1
    receiver.load_state_dict(receiver_state)
    return copied


@dataclass(frozen=True)
class PhaseSpec:
    name: str
    depths: List[int]
    steps: int
    backbone_lr: float
    loop_lr: float
    fusion_lr: float
    trainable: str
    paired: bool = False


def make_schedule(args: argparse.Namespace, v1_steps: int) -> List[PhaseSpec]:
    """v1 is the original single learning rate. v2 is fusion warmup then full SFT."""
    if args.schedule == "v1":
        depths = list(range(args.max_extra_loops + 1))
        fusion_lr = args.lr if args.fusion_lr is None else args.fusion_lr
        return [
            PhaseSpec(
                name="v1",
                depths=depths,
                steps=v1_steps,
                backbone_lr=args.lr,
                loop_lr=args.lr,
                fusion_lr=fusion_lr,
                trainable="b",
            )
        ]
    if args.schedule == "v3":
        return make_phase_c(args)
    if args.schedule == "v3_stop":
        return make_stop(args)
    if args.schedule == "loop_only":
        return make_loop_only(args)
    if args.schedule != "v2":
        raise ValueError(f"Unknown schedule {args.schedule!r}")
    return [
        PhaseSpec(
            name="a",
            depths=[1, 2, 3],
            steps=args.phase_a_steps,
            backbone_lr=0.0,
            loop_lr=args.phase_a_loop_lr,
            fusion_lr=args.phase_a_fusion_lr,
            trainable="a",
        ),
        PhaseSpec(
            name="b",
            depths=list(range(args.max_extra_loops + 1)),
            steps=args.phase_b_steps,
            backbone_lr=args.phase_b_lr,
            loop_lr=args.phase_b_lr,
            fusion_lr=args.phase_b_fusion_lr,
            trainable="b",
        ),
    ]


def make_loop_only(args: argparse.Namespace) -> List[PhaseSpec]:
    """Train only loop-exclusive weights (input_fusion + k>=1 LoRA); k=0 stays frozen bit-for-bit."""
    depths = list(range(1, max(1, int(args.max_extra_loops)) + 1))
    return [
        PhaseSpec(
            name="loop_only",
            depths=depths,
            steps=args.loop_only_steps,
            backbone_lr=0.0,
            loop_lr=args.loop_only_lr,
            fusion_lr=args.loop_only_fusion_lr,
            trainable="loop_only",
            paired=False,
        )
    ]


def make_stop(args: argparse.Namespace) -> List[PhaseSpec]:
    """One short phase: predict the real ending, including the end token, at k=0."""
    return [
        PhaseSpec(
            name="stop",
            depths=[0],
            steps=args.stop_steps,
            backbone_lr=args.phase_c_lr,
            loop_lr=args.phase_c_lr,
            fusion_lr=args.phase_c_fusion_lr,
            trainable="b",
            paired=False,
        )
    ]


def make_phase_c(args: argparse.Namespace) -> List[PhaseSpec]:
    """One phase: the same blank at k=0 and k=1, with the do-no-harm hinge."""
    return [
        PhaseSpec(
            name="c",
            depths=[1],
            steps=args.phase_c_steps,
            backbone_lr=args.phase_c_lr,
            loop_lr=args.phase_c_lr,
            fusion_lr=args.phase_c_fusion_lr,
            trainable="b",
            paired=True,
        )
    ]


def _cpu_state_dict(state: Dict) -> Dict:
    """Move optimizer or scheduler tensors to CPU so a checkpoint can reload anywhere."""

    def convert(value):
        if torch.is_tensor(value):
            return value.detach().to(device="cpu")
        if isinstance(value, dict):
            return {key: convert(item) for key, item in value.items()}
        if isinstance(value, list):
            return [convert(item) for item in value]
        if isinstance(value, tuple):
            return tuple(convert(item) for item in value)
        return value

    return convert(state)


def _bytes_free_for_save(path: Path) -> int:
    """Free bytes that a checkpoint write can actually use.

    Runpod network volumes report the storage cluster through statvfs, so
    ``shutil.disk_usage().free`` stays in the tens of terabytes after this
    volume's own quota is exhausted. Writes then die by signal once the quota
    is crossed. Honor ``DLOOP_VOLUME_QUOTA_BYTES`` when it is set, and refuse
    to trust a multi-terabyte statvfs result on its own.
    """
    reported = shutil.disk_usage(path).free
    raw = os.environ.get("DLOOP_VOLUME_QUOTA_BYTES")
    if raw:
        quota = int(raw)
        root = os.environ.get("DLOOP_VOLUME_ROOT", "/workspace")
        used = 0
        for dirpath, _dirnames, filenames in os.walk(root):
            for name in filenames:
                try:
                    used += os.path.getsize(os.path.join(dirpath, name))
                except OSError:
                    pass
        return quota - used
    if reported > 10 * 1024**4:
        return 0
    return reported


def save_checkpoint(
    model: SDARDLoopForCausalLM,
    tokenizer,
    save_dir: Path,
    step: int,
    metrics_history: List[Dict],
    save_dtype: torch.dtype = torch.bfloat16,
    optimizer: Optional[AdamW] = None,
    scheduler=None,
    trainer_state: Optional[Dict] = None,
) -> None:
    """Save an HF checkpoint. Optimizer and scheduler are included when provided."""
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
    if tokenizer is not None:
        tokenizer.save_pretrained(save_dir)

    with open(save_dir / "training_log.json", "w", encoding="utf-8") as f:
        json.dump({"step": step, "history": metrics_history}, f, indent=2)
    # Write the small resume files before the Adam state. The Adam file is several
    # GB, and a kill during that write must leave trainer_state.json matching the weights.
    if scheduler is not None:
        torch.save(_cpu_state_dict(scheduler.state_dict()), save_dir / "scheduler.pt")
    if trainer_state is not None:
        state_path = save_dir / "trainer_state.json"
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(trainer_state, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
    if optimizer is not None:
        partial = save_dir / "optimizer.pt.partial"
        local_tmp = Path("/tmp/dloop-optimizer.pt")
        dest_free = _bytes_free_for_save(save_dir)
        # A full Adam state is about 14 GiB. The 100 GB volume filled at steps 400,
        # 800, and 1200, and the write died by signal, so the OSError handler never
        # ran. Do not open the file unless it can be finished.
        forced_skip = os.environ.get("DLOOP_SKIP_OPTIMIZER") == "1"
        if forced_skip or dest_free < 16 * 1024**3:
            why = "DLOOP_SKIP_OPTIMIZER=1" if forced_skip else f"{dest_free} bytes free, need 16 GiB"
            print(f"[train] Optimizer checkpoint skipped ({why}). Weights and trainer_state were saved.")
            local_tmp.unlink(missing_ok=True)
            partial.unlink(missing_ok=True)
        else:
            payload = _cpu_state_dict(optimizer.state_dict())
            try:
                staging = os.environ.get("DLOOP_OPTIMIZER_STAGING", "auto")
                tmp_free = shutil.disk_usage("/tmp").free
                use_local = staging != "dest" and tmp_free > 20 * 1024**3
                torch.save(payload, local_tmp if use_local else partial)
                if use_local:
                    shutil.copyfile(local_tmp, partial)
                    local_tmp.unlink(missing_ok=True)
                os.replace(partial, save_dir / "optimizer.pt")
            except Exception as exc:
                print(
                    f"[train] Optimizer checkpoint skipped ({type(exc).__name__}: {exc}). "
                    "Weights and trainer_state were saved."
                )
                local_tmp.unlink(missing_ok=True)
                partial.unlink(missing_ok=True)


def run_training(args: argparse.Namespace) -> Dict:
    set_seed(args.seed)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    resume_dir = Path(args.resume) if getattr(args, "resume", None) else None
    resume_state = None
    if resume_dir is not None:
        state_path = resume_dir / "trainer_state.json"
        if not state_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint has no trainer_state.json: {resume_dir}")
        resume_state = json.loads(state_path.read_text(encoding="utf-8"))
        model_source = str(resume_dir)
    else:
        model_source = args.model_name_or_path

    print(f"[train] Loading tokenizer and model from {model_source} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(model_source, trust_remote_code=True)

    lora_rank_override = args.loop_lora_rank
    if args.schedule == "loop_only" and (lora_rank_override is None or lora_rank_override == 0) and not args.resume:
        lora_rank_override = 32
    lora_alpha_override = args.loop_lora_alpha if lora_rank_override else None

    master_dtype = torch.float32 if args.master_fp32 else torch.bfloat16
    model = SDARDLoopForCausalLM.from_sdar_pretrained(
        model_source,
        loop_start=args.loop_start,
        loop_end=args.loop_end,
        max_extra_loops=args.max_extra_loops,
        default_extra_loops=args.default_extra_loops,
        block_length=args.block_length,
        mask_token_id=args.mask_token_id,
        loop_lora_rank=lora_rank_override if lora_rank_override else None,
        loop_lora_alpha=lora_alpha_override,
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

    lengths = [len(dataset[i]["input_ids"]) for i in range(len(dataset))]
    batch_sampler = LengthGroupedBatchSampler(lengths, args.micro_batch_size, seed=args.seed)
    loader = DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        collate_fn=lambda items: items,
        num_workers=0,
    )
    if len(loader) < 1:
        raise RuntimeError("Training dataset produced no micro-batches. Check the data and micro-batch size.")
    probe_max = []
    batch_sampler.epoch = 1
    for probe_i, probe_batch in enumerate(batch_sampler):
        if probe_i >= 32:
            break
        probe_max.append(max(lengths[j] for j in probe_batch))
    print(
        f"[train] Length-grouped micro-batches of {args.micro_batch_size}: "
        f"mean_longest_row={sum(probe_max) / len(probe_max):.0f} tokens"
    )

    probe_depths = max(1, args.max_extra_loops + 1)
    _, probe_accum = phase_batch(args.micro_batch_size, probe_depths, args.effective_batch_size)
    updates_per_epoch = max(1, len(loader) // probe_accum)
    v1_steps = (
        args.max_steps
        if args.max_steps is not None and args.max_steps > 0
        else max(1, updates_per_epoch * args.epochs)
    )
    if args.schedule == "v2" and args.only_phase != "b" and args.max_extra_loops < 3:
        raise ValueError("v2 phase A trains k=1,2,3, so --max-extra-loops must be at least 3")
    schedule = make_schedule(args, v1_steps)
    if args.only_phase is not None:
        schedule = [spec for spec in schedule if spec.name == args.only_phase]
        if not schedule:
            raise ValueError(f"--only-phase {args.only_phase} is not part of schedule {args.schedule}")

    use_bf16_amp = device.type == "cuda" and args.bf16
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []
    if resume_dir is not None and (resume_dir / "training_log.json").is_file():
        history = list(json.loads((resume_dir / "training_log.json").read_text(encoding="utf-8")).get("history", []))
    global_step = int(resume_state["global_step"]) if resume_state else 0
    completed: List[str] = list(resume_state.get("completed_phases", [])) if resume_state else []
    disk_phase = resume_state.get("phase") if resume_state else None
    disk_opt = (
        torch.load(resume_dir / "optimizer.pt", map_location="cpu")
        if resume_dir is not None and (resume_dir / "optimizer.pt").is_file()
        else None
    )
    disk_sched = (
        torch.load(resume_dir / "scheduler.pt", map_location="cpu")
        if resume_dir is not None and (resume_dir / "scheduler.pt").is_file()
        else None
    )
    if resume_state:
        print(
            f"[train] Resuming schedule={resume_state.get('schedule')} phase={disk_phase} "
            f"phase_step={resume_state.get('phase_step')} global_step={global_step}. "
            "Data order restarts; Adam moments and the learning-rate schedule are restored."
        )

    model.train()
    t_start = time.time()
    prev_optimizer: Optional[AdamW] = None

    def fallback_trainer_state(finished: bool) -> Dict:
        return {
            "schedule": args.schedule,
            "phase": disk_phase,
            "phase_step": int(resume_state["phase_step"]) if resume_state else 0,
            "global_step": global_step,
            "completed_phases": list(completed),
            "finished": finished,
        }

    def make_optimizer(spec: PhaseSpec) -> AdamW:
        fallback_lr = spec.loop_lr if spec.trainable in ("a", "loop_only") else spec.backbone_lr
        return build_optimizer(
            model,
            lr=fallback_lr,
            fusion_lr=spec.fusion_lr,
            loop_lr=spec.loop_lr,
            weight_decay=args.weight_decay,
        )

    for spec in schedule:
        saved_phase_step = int(resume_state["phase_step"]) if resume_state and resume_state.get("phase") == spec.name else 0
        if spec.name in completed or saved_phase_step >= spec.steps:
            if spec.name not in completed:
                completed.append(spec.name)
            continue

        start_step = saved_phase_step
        effective, grad_accum_steps = phase_batch(
            args.micro_batch_size, len(spec.depths), args.effective_batch_size
        )
        donor: Optional[AdamW] = None
        if disk_opt is not None and disk_phase not in (None, spec.name):
            donor_spec = next(item for item in schedule if item.name == disk_phase)
            model.set_trainable_phase(donor_spec.trainable)
            donor = make_optimizer(donor_spec)
            donor.load_state_dict(disk_opt)
            disk_opt = None

        trainable = model.set_trainable_phase(spec.trainable)
        optimizer = make_optimizer(spec)
        warmup_steps = int(math.ceil(spec.steps * args.warmup_ratio))
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=max(1, spec.steps),
        )
        schedule_restored = False
        if disk_opt is not None and disk_phase == spec.name and start_step > 0:
            optimizer.load_state_dict(disk_opt)
            if disk_sched is not None:
                scheduler.load_state_dict(disk_sched)
                schedule_restored = True
                print(f"[train] Restored phase {spec.name} AdamW and scheduler at step {start_step}")
            else:
                print(f"[train] Restored phase {spec.name} AdamW at step {start_step} without a scheduler checkpoint")
            disk_opt = None
        elif donor is not None:
            copied = carry_adam_state(donor, optimizer)
            print(f"[train] Carried Adam moments for {copied} tensors from phase {disk_phase} into phase {spec.name}")
            disk_phase = None
        elif prev_optimizer is not None:
            copied = carry_adam_state(prev_optimizer, optimizer)
            print(f"[train] Carried Adam moments for {copied} tensors into phase {spec.name}")
        if start_step > 0 and not schedule_restored:
            # One scheduler.step() per completed update, matching an uninterrupted run.
            for _ in range(start_step):
                scheduler.step()
            print(
                f"[train] Cosine schedule fast-forwarded {start_step} steps "
                f"to lr={scheduler.get_last_lr()}"
            )

        n_params = sum(1 for _ in model.parameters())
        print(
            f"[train] Phase {spec.name}: steps={start_step}->{spec.steps}, depths={spec.depths}, "
            f"effective_batch={effective}, grad_accum={grad_accum_steps}, "
            f"backbone_lr={spec.backbone_lr}, loop_lr={spec.loop_lr}, fusion_lr={spec.fusion_lr}, "
            f"trainable_tensors={trainable}/{n_params}"
        )
        optimizer.zero_grad(set_to_none=True)
        depth_losses = {k: 0.0 for k in spec.depths}
        depth_counts = {k: 0 for k in spec.depths}
        block_losses = {b: 0.0 for b in block_lengths}
        block_counts = {b: 0 for b in block_lengths}
        hinge_total = 0.0
        ce_total = 0.0
        gap_total = 0.0
        paired_count = 0
        if spec.paired:
            for collator in collators.values():
                collator.mask_pattern = "decode"
            print("[train] Phase C uses the decode mask and the keep-if-not-worse loss on k=0 and k=1.")
        elif spec.name == "stop":
            for collator in collators.values():
                collator.mask_pattern = "stop"
            print("[train] Stop repair labels the real ending, including the end token, at k=0.")
        phase_step = start_step
        micro_idx = 0
        epoch = 0
        pbar = tqdm(total=spec.steps, initial=start_step, desc=f"Phase {spec.name}", dynamic_ncols=True)

        def trainer_state(finished: bool) -> Dict:
            done_phases = list(completed)
            if finished and spec.name not in done_phases:
                done_phases.append(spec.name)
            return {
                "schedule": args.schedule,
                "phase": spec.name,
                "phase_step": phase_step,
                "phase_steps": spec.steps,
                "global_step": global_step,
                "completed_phases": done_phases,
                "depths": list(spec.depths),
            }

        def save_resume(include_weights_snapshot: bool) -> None:
            state = trainer_state(finished=phase_step >= spec.steps)
            save_checkpoint(
                model,
                tokenizer,
                output_root / "checkpoint-resume",
                global_step,
                history,
                optimizer=optimizer,
                scheduler=scheduler,
                trainer_state=state,
            )
            if include_weights_snapshot:
                save_checkpoint(
                    model,
                    tokenizer,
                    output_root / f"checkpoint-{spec.name}-{phase_step}",
                    global_step,
                    history,
                    trainer_state=state,
                )

        done = phase_step >= spec.steps
        while not done:
            epoch += 1
            batch_sampler.epoch = epoch
            for raw_features in loader:
                slot = micro_idx % len(spec.depths)
                k_depth = spec.depths[slot]
                if spec.paired:
                    b_len = block_lengths[micro_idx % len(block_lengths)]
                else:
                    b_len = block_lengths[(phase_step + slot) % len(block_lengths)]
                batch = collators[b_len](raw_features)
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                position_ids = batch["position_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                noisy_attention_mask = batch["noisy_attention_mask"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)
                dual_seq_len = int(batch["dual_stream_seq_len"])
                freeze = batch.get("freeze_positions")
                if freeze is not None:
                    freeze = freeze.to(device, non_blocking=True)

                if spec.paired:
                    common = dict(
                        input_ids=input_ids,
                        position_ids=position_ids,
                        attention_mask=attention_mask,
                        noisy_attention_mask=noisy_attention_mask,
                        use_cache=False,
                        store_kv=False,
                        dual_stream_seq_len=dual_seq_len,
                    )
                    checkpointing = model.model.gradient_checkpointing
                    model.model.gradient_checkpointing = False
                    try:
                        with torch.no_grad():
                            if use_bf16_amp:
                                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                    ref = model.model(**common, num_extra_loops=0)
                                    ref_hidden = noisy_half(ref.last_hidden_state, dual_seq_len)
                                    gold_k0, pmax_k0 = _masked_gold_and_pmax(model.lm_head, ref_hidden, labels)
                            else:
                                ref = model.model(**common, num_extra_loops=0)
                                ref_hidden = noisy_half(ref.last_hidden_state, dual_seq_len)
                                gold_k0, pmax_k0 = _masked_gold_and_pmax(model.lm_head, ref_hidden, labels)
                    finally:
                        model.model.gradient_checkpointing = checkpointing
                    if use_bf16_amp:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            looked = model.model(**common, num_extra_loops=1, freeze_noisy_positions=freeze)
                            raw_loss, ce_val, hinge_val, gap_val = second_look_loss(
                                model.lm_head,
                                noisy_half(looked.last_hidden_state, dual_seq_len),
                                labels,
                                gold_k0,
                                pmax_k0,
                            )
                    else:
                        looked = model.model(**common, num_extra_loops=1, freeze_noisy_positions=freeze)
                        raw_loss, ce_val, hinge_val, gap_val = second_look_loss(
                            model.lm_head,
                            noisy_half(looked.last_hidden_state, dual_seq_len),
                            labels,
                            gold_k0,
                            pmax_k0,
                        )
                    hinge_total += hinge_val
                    ce_total += ce_val
                    gap_total += gap_val
                    paired_count += 1
                elif use_bf16_amp:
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
                            return_logits=False,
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
                        return_logits=False,
                    )
                    raw_loss = outputs.loss

                (raw_loss / grad_accum_steps).backward()
                loss_val = float(raw_loss.detach().item())
                depth_losses[k_depth] += loss_val
                depth_counts[k_depth] += 1
                block_losses[b_len] += loss_val
                block_counts[b_len] += 1
                micro_idx += 1

                if micro_idx % grad_accum_steps != 0:
                    continue

                trainable_params = [param for param in model.parameters() if param.requires_grad]
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm).item())
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                phase_step += 1
                global_step += 1
                pbar.update(1)

                should_log = (
                    phase_step % args.log_every == 0 or phase_step == start_step + 1 or phase_step == spec.steps
                )
                if should_log:
                    per_k = {
                        f"loss_k{k}": round(depth_losses[k] / max(1, depth_counts[k]), 4) for k in spec.depths
                    }
                    per_b = {
                        f"loss_b{b}": round(block_losses[b] / max(1, block_counts[b]), 4) for b in block_lengths
                    }
                    mean_loss = sum(depth_losses.values()) / max(1, sum(depth_counts.values()))
                    diag = model.model.input_fusion.diagnostics()
                    group_lrs = {
                        group.get("name", "group"): float(group["lr"]) for group in optimizer.param_groups
                    }
                    rec = {
                        "step": global_step,
                        "phase": spec.name,
                        "phase_step": phase_step,
                        "epoch": epoch,
                        "loss": round(mean_loss, 4),
                        **per_k,
                        **per_b,
                        "lr": scheduler.get_last_lr()[0],
                        "group_lrs": group_lrs,
                        "grad_norm": round(grad_norm, 4),
                        "rho_spec_D": round(diag["rho_spec_D"], 5),
                        "mean_D": round(diag["mean_D"], 5),
                        "mean_delta": round(diag["mean_delta"], 5),
                        "elapsed_s": round(time.time() - t_start, 1),
                    }
                    history.append(rec)
                    pbar.set_postfix(
                        loss=f"{mean_loss:.3f}",
                        k1=f"{per_k.get('loss_k1', 0):.3f}",
                        rhoD=f"{diag['rho_spec_D']:.3f}",
                    )
                    with open(output_root / "training_log.json", "w", encoding="utf-8") as handle:
                        json.dump(
                            {"step": global_step, "phase": spec.name, "block_lengths": block_lengths, "history": history},
                            handle,
                            indent=2,
                        )
                    if spec.paired and paired_count:
                        rec["loss_ce"] = round(ce_total / paired_count, 4)
                        rec["loss_hinge"] = round(hinge_total / paired_count, 4)
                        rec["gold_gap"] = round(gap_total / paired_count, 4)
                    depth_losses = {k: 0.0 for k in spec.depths}
                    depth_counts = {k: 0 for k in spec.depths}
                    block_losses = {b: 0.0 for b in block_lengths}
                    block_counts = {b: 0 for b in block_lengths}
                    hinge_total = 0.0
                    ce_total = 0.0
                    gap_total = 0.0
                    paired_count = 0

                if args.save_every > 0 and phase_step % args.save_every == 0 and phase_step < spec.steps:
                    print(f"\n[train] Saving phase {spec.name} step {phase_step}...")
                    save_resume(include_weights_snapshot=True)

                if phase_step >= spec.steps:
                    done = True
                    break

        pbar.close()
        if spec.name not in completed:
            completed.append(spec.name)
        print(f"[train] Saving end of phase {spec.name}...")
        save_resume(include_weights_snapshot=False)
        phase_dir = output_root / f"checkpoint-phase-{spec.name}"
        free = _bytes_free_for_save(output_root)
        # final/ still needs its own weight file. A second full copy here is what
        # pushed the volume over quota after the last training step.
        if free < 12 * 1024**3:
            print(
                f"[train] Skipping {phase_dir.name}: {free} bytes free. "
                "Keeping that space for the final weights."
            )
        else:
            save_checkpoint(
                model,
                tokenizer,
                phase_dir,
                global_step,
                history,
                optimizer=optimizer,
                scheduler=scheduler,
                trainer_state=trainer_state(finished=True),
            )
        prev_optimizer = optimizer
        resume_state = None

    final_dir = output_root / "final"
    print(f"[train] Saving final checkpoint to {final_dir}...")
    final_state = trainer_state(finished=True) if "trainer_state" in locals() else fallback_trainer_state(True)
    save_checkpoint(model, tokenizer, final_dir, global_step, history, trainer_state=final_state)
    return {"final_checkpoint": str(final_dir), "steps": global_step, "history": history, "completed_phases": completed}


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Full-parameter Multi-Depth SFT for SDAR + dLoop")
    p.add_argument("--model-name-or-path", type=str, default="JetLM/SDAR-1.7B-Chat")
    p.add_argument(
        "--dataset-name",
        type=str,
        default="Zigeng/dParallel_Dream_Distill_Data",
        help="Hugging Face dataset id, or a local .jsonl of question/llm_response rows. A local file is used in full.",
    )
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
    p.add_argument("--loop-lora-rank", type=int, default=0, help="Rank for k>=1-only LoRA adapters in loop layers (defaults to 32 under --schedule loop_only).")
    p.add_argument("--loop-lora-alpha", type=float, default=32.0, help="Alpha scaling for k>=1-only LoRA adapters.")

    p.add_argument("--effective-batch-size", type=int, default=64)
    p.add_argument("--micro-batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--schedule", type=str, choices=["v1", "v2", "v3", "v3_stop", "loop_only"], default="v1")
    p.add_argument("--only-phase", type=str, choices=["a", "b"], default=None, help="Run one phase of --schedule v2. 'b' skips the fusion warmup.")
    p.add_argument("--phase-a-steps", type=int, default=300)
    p.add_argument("--phase-b-steps", type=int, default=1600)
    p.add_argument("--phase-a-fusion-lr", type=float, default=1e-3)
    p.add_argument("--phase-a-loop-lr", type=float, default=5e-5)
    p.add_argument("--phase-b-lr", type=float, default=1.5e-5)
    p.add_argument("--phase-b-fusion-lr", type=float, default=2e-4)
    p.add_argument("--phase-c-steps", type=int, default=400)
    p.add_argument("--stop-steps", type=int, default=50, help="Steps for --schedule v3_stop.")
    p.add_argument("--phase-c-lr", type=float, default=1e-5)
    p.add_argument("--phase-c-fusion-lr", type=float, default=1e-4)
    p.add_argument("--loop-only-steps", type=int, default=400, help="Steps for --schedule loop_only.")
    p.add_argument("--loop-only-lr", type=float, default=1e-4, help="LoRA LR for --schedule loop_only.")
    p.add_argument("--loop-only-fusion-lr", type=float, default=3e-4, help="Parcae fusion LR for --schedule loop_only.")
    p.add_argument("--resume", type=str, default=None, help="Checkpoint directory with trainer_state.json and optimizer.pt")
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
