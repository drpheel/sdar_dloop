"""Benchmark evaluation harness (GSM8K-CoT & MATH-500) reporting Accuracy and Adjusted TPF."""

from __future__ import annotations

import argparse
import contextlib
import json
import re
import signal
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional

import sympy
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer, GenerationConfig

from .data import BlockDiffusionCollator, SDARBlockDiffusionDataset
from .generate import (
    LOOP_TRIGGER_CONFIDENCE,
    LOOP_TRIGGER_RANDOM,
    dloop_block_diffusion_generate,
    dloop_block_diffusion_generate_batch,
    validate_loop_trigger,
)
from .modeling_sdar_dloop import (
    SDARDLoopForCausalLM,
    compute_backbone_fingerprint,
    verify_expected_backbone_sha256,
)


def extract_last_boxed(text: str) -> Optional[str]:
    """Extract the content of the last `\\boxed{...}` span, handling nested braces."""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        idx_fbox = text.rfind("\\fbox{")
        if idx_fbox < 0:
            return None
        start = idx_fbox + len("\\fbox{")
    else:
        start = idx + len("\\boxed{")

    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
        pos += 1
    if depth == 0:
        return text[start : pos - 1].strip()
    return None


def extract_gsm8k_gold(answer_field: str) -> str:
    if "####" in answer_field:
        return answer_field.split("####")[-1].strip().replace(",", "")
    return answer_field.strip().replace(",", "")


_NUM_RE = re.compile(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?")


def _to_float(val: str) -> Optional[float]:
    cleaned = val.strip().replace(",", "").replace("$", "").replace("%", "").strip()
    cleaned = re.sub(r"\\text\{[^}]*\}", "", cleaned).strip()
    if "/" in cleaned and not cleaned.startswith("\\"):
        parts = cleaned.split("/")
        if len(parts) == 2:
            try:
                denom = float(parts[1])
                return float(parts[0]) / denom if denom != 0 else None
            except ValueError:
                pass
    m_frac = re.fullmatch(r"\\d?frac\{([+-]?\d+(?:\.\d+)?)\}\{([+-]?\d+(?:\.\d+)?)\}", cleaned)
    if m_frac:
        denom = float(m_frac.group(2))
        return float(m_frac.group(1)) / denom if denom != 0 else None
    try:
        return float(cleaned)
    except ValueError:
        m = _NUM_RE.search(cleaned)
        if m:
            tok = m.group(0).replace(",", "")
            if "/" in tok:
                a, b = tok.split("/", 1)
                return float(a) / float(b) if float(b) != 0 else None
            return float(tok)
        return None


def extract_gsm8k_pred(generated_text: str) -> Optional[str]:
    # Strip <think>...</think> if present before searching fallback numbers
    visible = generated_text.split("</think>")[-1] if "</think>" in generated_text else generated_text
    boxed = extract_last_boxed(visible)
    if boxed is not None:
        return boxed
    if "####" in visible:
        after = visible.split("####")[-1].strip()
        m = _NUM_RE.search(after)
        if m:
            return m.group(0)
    m_ans = re.findall(r"(?:answer is|equals|=)\s*\$?([-+]?\d+(?:,\d{3})*(?:\.\d+)?)", visible, flags=re.IGNORECASE)
    if m_ans:
        return m_ans[-1]
    nums = _NUM_RE.findall(visible)
    return nums[-1] if nums else None


def is_gsm8k_correct(pred_raw: Optional[str], gold_raw: str) -> bool:
    if pred_raw is None:
        return False
    p_val = _to_float(pred_raw)
    g_val = _to_float(gold_raw)
    if p_val is not None and g_val is not None:
        return abs(p_val - g_val) <= 1e-5
    return pred_raw.strip().replace(",", "") == gold_raw.strip().replace(",", "")


def _fix_fracs(string: str) -> str:
    substrs = string.split("\\frac")
    new_str = substrs[0]
    if len(substrs) > 1:
        for substr in substrs[1:]:
            new_str += "\\frac"
            if substr and substr[0] == "{":
                new_str += substr
            else:
                if len(substr) < 2:
                    return string
                a, b = substr[0], substr[1]
                if b != "{":
                    post = substr[2:] if len(substr) > 2 else ""
                    new_str += "{" + a + "}{" + b + "}" + post
                else:
                    post = substr[2:] if len(substr) > 2 else ""
                    new_str += "{" + a + "}" + b + post
    return new_str


def _fix_a_slash_b(string: str) -> str:
    if len(string.split("/")) != 2:
        return string
    a_s, b_s = string.split("/")
    try:
        a, b = int(a_s), int(b_s)
        if string == f"{a}/{b}":
            return f"\\frac{{{a}}}{{{b}}}"
    except Exception:
        pass
    return string


def _fix_sqrt(string: str) -> str:
    if "\\sqrt" not in string:
        return string
    splits = string.split("\\sqrt")
    new_str = splits[0]
    for split in splits[1:]:
        if split and split[0] != "{":
            new_str += "\\sqrt{" + split[0] + "}" + split[1:]
        else:
            new_str += "\\sqrt" + split
    return new_str


def _dllm_rl_strip_string(string: str) -> str:
    """Exact string normalizer from Gen-Verse/dLLM-RL reward/math_utils.py."""
    s = string.replace("\n", "")
    s = s.replace("\\!", "")
    s = s.replace("\\\\", "\\")
    s = s.replace("tfrac", "frac").replace("dfrac", "frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "")
    s = s.replace("\\$", "").replace("$", "").replace(",", "")
    if "\\text{ " in s:
        parts = s.split("\\text{ ")
        if len(parts) == 2:
            s = parts[0]
    s = s.replace("\\%", "").replace(r"\%", "")
    s = s.replace(" .", " 0.").replace("{.", "{0.")
    if not s:
        return s
    if s[0] == ".":
        s = "0" + s
    if len(s.split("=")) == 2 and len(s.split("=")[0]) <= 2:
        s = s.split("=")[1]
    s = _fix_sqrt(s)
    s = s.replace(" ", "")
    s = _fix_fracs(s)
    if s == "0.5":
        s = "\\frac{1}{2}"
    s = _fix_a_slash_b(s)
    return s


def normalize_math_str(expr: str) -> str:
    s = expr.strip()
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = s.replace("$", "").replace("\\%", "").replace("%", "")
    s = re.sub(r"\s+", "", s)
    return s


@contextlib.contextmanager
def _sympy_time_limit(seconds: float = 2.0) -> Iterator[None]:
    """Bound expensive SymPy parsing/simplification calls so pathological model outputs never hang grading."""
    if not hasattr(signal, "SIGALRM") or threading.current_thread() is not threading.main_thread():
        yield
        return

    def _handle_timeout(_signum: int, _frame: Any) -> None:
        raise TimeoutError("SymPy grading timed out")

    prev_handler = signal.signal(signal.SIGALRM, _handle_timeout)
    signal.setitimer(signal.ITIMER_REAL, float(seconds))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, prev_handler)


def is_math_correct(pred_raw: Optional[str], gold_raw: str) -> bool:
    if pred_raw is None:
        return False
    # 1. Exact Gen-Verse/dLLM-RL is_equiv check
    try:
        ss1 = _dllm_rl_strip_string(pred_raw)
        ss2 = _dllm_rl_strip_string(gold_raw)
        if ss1 == ss2:
            return True
        try:
            if abs(float(ss1) - float(ss2)) <= 1e-5:
                return True
        except Exception:
            pass
    except Exception:
        pass
    # 2. Legacy normalizer + numeric fallback
    pn = normalize_math_str(pred_raw)
    gn = normalize_math_str(gold_raw)
    if pn == gn:
        return True
    pf = _to_float(pred_raw)
    gf = _to_float(gold_raw)
    if pf is not None and gf is not None and abs(pf - gf) <= 1e-5:
        return True
    # Guard against gigantic or pathological expressions that make SymPy hang indefinitely
    if len(pred_raw) > 256 or len(gold_raw) > 256 or len(pn) > 256 or len(gn) > 256:
        return False
    # 3. SymPy LaTeX parser (matches dLLM-RL reward/math_utils.py _is_latex_equal)
    try:
        from sympy.parsing.latex import parse_latex

        with _sympy_time_limit(2.0):
            sym1 = parse_latex(pred_raw)
            sym2 = parse_latex(gold_raw)
            if sym1 == sym2:
                return True
            if abs(complex(sym1.evalf()) - complex(sym2.evalf())) <= 1e-5:
                return True
    except Exception:
        pass
    try:
        with _sympy_time_limit(2.0):
            diff = sympy.simplify(sympy.sympify(pn) - sympy.sympify(gn))
            if diff == 0:
                return True
    except Exception:
        pass
    return False


def parse_draw_schedule(schedule_str: str) -> List[Dict[str, Any]]:
    """Parse a comma-separated multi-depth Pass@K draw schedule.

    Examples:
        "adaptive:2:monotone,k0,k0"
        "adaptive:2:monotone,adaptive:2:monotone,k0"
        "adaptive:2:monotone:0.9,adaptive:2:overwrite:0.9,k=0"
    """
    tokens = [tok.strip() for tok in schedule_str.split(",") if tok.strip()]
    if not tokens:
        raise ValueError("draw_schedule must contain at least one draw spec")
    specs: List[Dict[str, Any]] = []
    for raw in tokens:
        lower = raw.lower()
        if lower.startswith("k="):
            k = int(lower[2:])
            if k < 0:
                raise ValueError(f"Invalid loop count in draw spec: {raw!r}")
            specs.append(
                {
                    "num_extra_loops": k,
                    "adaptive_loop": False,
                    "adaptive_accept_rule": "overwrite",
                    "loop_gate_threshold": None,
                    "label": f"k={k}",
                }
            )
        elif lower.startswith("k") and lower[1:].isdigit():
            k = int(lower[1:])
            specs.append(
                {
                    "num_extra_loops": k,
                    "adaptive_loop": False,
                    "adaptive_accept_rule": "overwrite",
                    "loop_gate_threshold": None,
                    "label": f"k={k}",
                }
            )
        elif lower.startswith("adaptive:"):
            parts = lower.split(":")
            if len(parts) < 2 or len(parts) > 4:
                raise ValueError(f"Invalid adaptive draw spec: {raw!r}")
            k = int(parts[1])
            if k < 0:
                raise ValueError(f"Invalid loop count in draw spec: {raw!r}")
            rule = parts[2] if len(parts) >= 3 and parts[2] else "monotone"
            if rule not in ("monotone", "overwrite"):
                raise ValueError(f"Invalid accept rule in draw spec: {raw!r}")
            gate = float(parts[3]) if len(parts) == 4 and parts[3] else None
            label = f"adaptive<={k}({rule})" if gate is None else f"adaptive<={k}(g={gate},{rule})"
            specs.append(
                {
                    "num_extra_loops": k,
                    "adaptive_loop": True,
                    "adaptive_accept_rule": rule,
                    "loop_gate_threshold": gate,
                    "label": label,
                }
            )
        else:
            raise ValueError(
                f"Unrecognized draw spec {raw!r}; expected 'k0', 'k=<int>', or 'adaptive:<k>[:<rule>[:<gate>]]'"
            )
    return specs


def evaluate_single_setting(
    model: SDARDLoopForCausalLM,
    tokenizer: Any,
    examples: List[Dict[str, str]],
    task: str,
    num_extra_loops: int,
    confidence_threshold: float,
    max_new_tokens: int = 256,
    block_length: Optional[int] = None,
    denoising_steps: Optional[int] = None,
    remasking_strategy: str = "dloop_dynamic",
    stop_ids: Optional[List[int]] = None,
    decode_batch_size: int = 32,
    adaptive_loop: bool = False,
    loop_gate_threshold: Optional[float] = None,
    adaptive_accept_rule: str = "overwrite",
    loop_trigger: str = LOOP_TRIGGER_CONFIDENCE,
    loop_trigger_prob: float = 1.0,
    loop_trigger_seed: int = 42,
    num_samples: int = 1,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    strict_boxed: bool = False,
    draw_schedule: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    device = next(model.parameters()).device
    correct = 0
    total_tokens = 0
    total_denoise_steps = 0
    total_kv_commits = 0
    total_flips = 0
    total_extra_loops = 0
    total_extra_coda = 0
    total_loop_triggered = 0
    total_protected = 0
    total_reconsidered = 0
    total_accepted = 0
    total_refused = 0
    total_taken_lower = 0
    total_changed = 0
    total_conf_gain = 0.0
    total_latency = 0.0
    long_traj_count = 0
    long_traj_correct = 0
    per_example: List[Dict[str, Any]] = []

    eff_blk = int(block_length if block_length is not None else model.config.block_length)
    if draw_schedule is not None:
        if len(draw_schedule) < 1:
            raise ValueError("draw_schedule must be non-empty when provided")
        n_samples = len(draw_schedule)
        mode_tag = "multi[" + ",".join(s["label"] for s in draw_schedule) + "]"
    else:
        n_samples = max(1, int(num_samples))
        if adaptive_loop and loop_trigger == LOOP_TRIGGER_RANDOM:
            mode_tag = (
                f"random<={num_extra_loops}(p={loop_trigger_prob:.4f},seed={loop_trigger_seed},{adaptive_accept_rule})"
            )
        elif adaptive_loop:
            mode_tag = (
                f"adaptive<={num_extra_loops}(g={confidence_threshold if loop_gate_threshold is None else loop_gate_threshold},{adaptive_accept_rule})"
            )
        else:
            mode_tag = f"k={num_extra_loops}"
    desc = f"{task} | B={eff_blk} | {mode_tag} | tau={confidence_threshold}"
    if n_samples > 1 or temperature > 0.0:
        desc = f"{desc} | samples={n_samples} | temp={temperature}"
    prompt_ids: List[torch.Tensor] = []
    for ex in examples:
        prompt_content = (
            f"{ex['question']}\nPlease reason step by step, and put your final answer within \\boxed{{}}."
        )
        chat_str = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt_content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        prompt_ids.append(tokenizer(chat_str, return_tensors="pt", add_special_tokens=False)["input_ids"][0])

    ordered = sorted(range(len(examples)), key=lambda i: int(prompt_ids[i].shape[0]))
    all_scored: List[List[tuple]] = []
    for sample_i in range(n_samples):
        if draw_schedule is not None:
            spec = draw_schedule[sample_i]
            draw_k = int(spec["num_extra_loops"])
            draw_adaptive = bool(spec["adaptive_loop"])
            draw_rule = str(spec["adaptive_accept_rule"])
            draw_gate = spec.get("loop_gate_threshold")
            if draw_gate is None:
                draw_gate = loop_gate_threshold
            sample_desc = f"{desc} | draw {sample_i + 1}/{n_samples} [{spec['label']}]"
        else:
            draw_k = num_extra_loops
            draw_adaptive = adaptive_loop
            draw_rule = adaptive_accept_rule
            draw_gate = loop_gate_threshold
            sample_desc = desc if n_samples == 1 else f"{desc} | draw {sample_i + 1}/{n_samples}"
        scored: List[Optional[tuple]] = [None] * len(examples)
        bar = tqdm(total=len(examples), desc=sample_desc, dynamic_ncols=True)
        draw_trigger_seed = int(loop_trigger_seed) + int(sample_i) * 10007
        for start in range(0, len(ordered), decode_batch_size):
            chunk = ordered[start : start + decode_batch_size]
            if (
                remasking_strategy in ("dloop_dynamic", "low_confidence_dynamic", "low_confidence_static")
                and decode_batch_size > 1
                and len(chunk) > 1
            ):
                batch_res = dloop_block_diffusion_generate_batch(
                    model=model,
                    prompt_ids=[prompt_ids[i].to(device) for i in chunk],
                    num_extra_loops=draw_k,
                    max_new_tokens=max_new_tokens,
                    block_length=eff_blk,
                    denoising_steps=denoising_steps,
                    confidence_threshold=confidence_threshold,
                    remasking_strategy=remasking_strategy,
                    stopping_token_ids=stop_ids,
                    adaptive_loop=draw_adaptive,
                    loop_gate_threshold=draw_gate,
                    adaptive_accept_rule=draw_rule,
                    loop_trigger=loop_trigger if draw_adaptive else LOOP_TRIGGER_CONFIDENCE,
                    loop_trigger_prob=loop_trigger_prob,
                    loop_trigger_seed=draw_trigger_seed,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                )
            else:
                batch_res = [
                    dloop_block_diffusion_generate(
                        model=model,
                        input_ids=prompt_ids[i].to(device).unsqueeze(0),
                        num_extra_loops=draw_k,
                        max_new_tokens=max_new_tokens,
                        block_length=block_length,
                        denoising_steps=denoising_steps,
                        confidence_threshold=confidence_threshold,
                        remasking_strategy=remasking_strategy,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        stopping_token_ids=stop_ids,
                        adaptive_loop=draw_adaptive,
                        loop_gate_threshold=draw_gate,
                        adaptive_accept_rule=draw_rule,
                        loop_trigger=loop_trigger if draw_adaptive else LOOP_TRIGGER_CONFIDENCE,
                        loop_trigger_prob=loop_trigger_prob,
                        loop_trigger_seed=draw_trigger_seed,
                    )
                    for i in chunk
                ]
            for idx, res in zip(chunk, batch_res):
                scored[idx] = (examples[idx], res)
            bar.update(len(chunk))
        bar.close()
        all_scored.append(scored)  # type: ignore[arg-type]

    sample_hits = 0
    per_draw_hits = [0] * n_samples
    per_draw_tokens = [0] * n_samples
    for idx in range(len(examples)):
        preds: List[Optional[str]] = []
        oks: List[bool] = []
        token_list: List[int] = []
        step_list: List[int] = []
        for sample_i in range(n_samples):
            ex, res = all_scored[sample_i][idx]
            gen_text = tokenizer.decode(res.generated_ids, skip_special_tokens=True)
            if strict_boxed:
                visible = gen_text.split("</think>")[-1] if "</think>" in gen_text else gen_text
                pred = extract_last_boxed(visible)
                ok = is_math_correct(pred, ex["gold"]) if task != "gsm8k" else (
                    is_gsm8k_correct(pred, ex["gold"]) or is_math_correct(pred, ex["gold"])
                )
            elif task == "gsm8k":
                pred = extract_gsm8k_pred(gen_text)
                ok = is_gsm8k_correct(pred, ex["gold"])
            else:
                visible = gen_text.split("</think>")[-1] if "</think>" in gen_text else gen_text
                pred = extract_last_boxed(visible) or extract_gsm8k_pred(visible)
                ok = is_math_correct(pred, ex["gold"])
            preds.append(pred)
            oks.append(ok)
            token_list.append(res.num_generated_tokens)
            step_list.append(res.denoising_steps)
            sample_hits += int(ok)
            per_draw_hits[sample_i] += int(ok)
            per_draw_tokens[sample_i] += res.num_generated_tokens
            total_tokens += res.num_generated_tokens
            total_denoise_steps += res.denoising_steps
            total_kv_commits += res.kv_commit_passes
            total_flips += res.Candidate_flips
            total_extra_loops += res.extra_loop_passes
            total_extra_coda += res.extra_coda_passes
            total_loop_triggered += res.loop_triggered_steps
            total_protected += res.slots_protected
            total_reconsidered += res.slots_reconsidered
            total_accepted += res.slots_accepted
            total_refused += res.slots_refused
            total_taken_lower += res.slots_taken_lower
            total_changed += res.slots_changed
            total_conf_gain += res.accept_conf_gain
            total_latency += res.elapsed_s
            if res.denoising_steps > 32:
                long_traj_count += 1
                long_traj_correct += int(ok)
        passed = any(oks)
        correct += int(passed)
        ex = all_scored[0][idx][0]
        res0 = all_scored[0][idx][1]
        if n_samples == 1:
            per_example.append(
                {
                    "idx": idx,
                    "gold": ex["gold"],
                    "pred": preds[0],
                    "correct": oks[0],
                    "tokens": token_list[0],
                    "denoising_steps": step_list[0],
                    "flips": res0.Candidate_flips,
                    "extra_loop_passes": res0.extra_loop_passes,
                    "extra_coda_passes": res0.extra_coda_passes,
                    "loop_triggered_steps": res0.loop_triggered_steps,
                    "slots_protected": res0.slots_protected,
                    "slots_reconsidered": res0.slots_reconsidered,
                    "slots_accepted": res0.slots_accepted,
                    "slots_refused": res0.slots_refused,
                    "slots_taken_lower": res0.slots_taken_lower,
                    "slots_changed": res0.slots_changed,
                    "accept_conf_gain": round(res0.accept_conf_gain, 4),
                    "elapsed_s": round(res0.elapsed_s, 4),
                }
            )
        else:
            per_example.append(
                {
                    "idx": idx,
                    "gold": ex["gold"],
                    "pred": preds,
                    "correct": passed,
                    "sample_correct": oks,
                    "tokens": token_list,
                    "denoising_steps": step_list,
                }
            )

    n = max(1, len(examples))
    row_n = n * n_samples
    coda_layers = model.config.num_hidden_layers - model.config.loop_end
    denom_steps = max(1, total_denoise_steps)
    equiv_denoise = total_denoise_steps + (
        model.config.num_loop_layers * total_extra_loops + coda_layers * total_extra_coda
    ) / float(model.config.num_hidden_layers)
    loop_ratio = equiv_denoise / float(denom_steps)
    tpf_raw = total_tokens / float(denom_steps)
    tpf_adj = total_tokens / float(max(1.0, equiv_denoise))
    equiv_all = equiv_denoise + total_kv_commits
    tpf_all_calls_adj = total_tokens / float(max(1.0, equiv_all))

    summary = {
        "task": task,
        "num_examples": len(examples),
        "num_extra_loops": num_extra_loops,
        "adaptive_loop": adaptive_loop,
        "adaptive_accept_rule": adaptive_accept_rule if adaptive_loop else None,
        "loop_trigger": loop_trigger if adaptive_loop else None,
        "loop_trigger_prob": float(loop_trigger_prob) if adaptive_loop and loop_trigger == LOOP_TRIGGER_RANDOM else None,
        "loop_trigger_seed": int(loop_trigger_seed) if adaptive_loop and loop_trigger == LOOP_TRIGGER_RANDOM else None,
        "loop_gate_threshold": (
            float(confidence_threshold if loop_gate_threshold is None else loop_gate_threshold)
            if adaptive_loop
            else None
        ),
        "confidence_threshold": confidence_threshold,
        "remasking_strategy": remasking_strategy,
        "block_length": int(block_length if block_length is not None else model.config.block_length),
        "base_model_name_or_path": getattr(model.config, "base_model_name_or_path", None),
        "backbone_sha256": getattr(model.config, "backbone_sha256", None) or compute_backbone_fingerprint(model)["backbone_sha256"],
        "backbone_probe64_sha256": getattr(model.config, "backbone_probe64_sha256", None) or compute_backbone_fingerprint(model)["backbone_probe64_sha256"],
        "accuracy_pct": round(100.0 * correct / n, 2),
        "pass_at_k_any_pct": round(100.0 * correct / n, 2),
        "avg_at_k_pct": round(100.0 * sample_hits / row_n, 2),
        "correct": correct,
        "mean_tokens": round(total_tokens / row_n, 2),
        "mean_denoising_steps": round(total_denoise_steps / row_n, 2),
        "mean_flips": round(total_flips / row_n, 2),
        "loop_trigger_rate_pct": round(100.0 * total_loop_triggered / denom_steps, 2),
        "mean_extra_loops_per_step": round(total_extra_loops / denom_steps, 4),
        "slots_protected": total_protected,
        "slots_reconsidered": total_reconsidered,
        "slots_accepted": total_accepted,
        "slots_refused": total_refused,
        "slots_taken_lower": total_taken_lower,
        "slots_changed": total_changed,
        "mean_accept_conf_gain": round(total_conf_gain / max(1, total_accepted), 4),
        "loop_cost_ratio": round(loop_ratio, 4),
        "tpf_raw": round(tpf_raw, 3),
        "tpf_adj": round(tpf_adj, 3),
        "tpf_all_calls_adj": round(tpf_all_calls_adj, 3),
        "mean_latency_s": round(total_latency / row_n, 3),
        "tokens_per_sec": round(total_tokens / max(1e-6, total_latency), 2),
        "long_trajectories_gt32": long_traj_count,
        "long_trajectory_acc_pct": round(100.0 * long_traj_correct / max(1, long_traj_count), 2)
        if long_traj_count > 0
        else None,
    }
    if n_samples > 1 or temperature > 0.0:
        summary["num_samples"] = n_samples
        summary["temperature"] = temperature
        summary["top_k"] = top_k
        summary["top_p"] = top_p
        summary["pass_at"] = n_samples
        summary["mean_sample_accuracy_pct"] = round(100.0 * sample_hits / row_n, 2)
        summary["draw_accuracies_pct"] = [round(100.0 * h / n, 2) for h in per_draw_hits]
        summary["draw_mean_tokens"] = [round(t / n, 2) for t in per_draw_tokens]
    if draw_schedule is not None:
        summary["draw_schedule"] = [s["label"] for s in draw_schedule]
    print(f"[eval] {json.dumps(summary)}")
    return {"summary": summary, "examples": per_example}


def load_benchmark_examples(task: str, max_samples: Optional[int] = None) -> List[Dict[str, str]]:
    if task == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        rows = [{"question": r["question"].strip(), "gold": extract_gsm8k_gold(r["answer"])} for r in ds]
    elif task == "math500":
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        rows = [{"question": r["problem"].strip(), "gold": str(r["answer"]).strip()} for r in ds]
    else:
        raise ValueError(f"Unsupported task: {task}")
    if max_samples is not None and max_samples < len(rows):
        rows = rows[:max_samples]
    return rows


@torch.no_grad()
def evaluate_multi_depth_val_loss(
    model: SDARDLoopForCausalLM,
    tokenizer: Any,
    block_lengths: List[int],
    extra_loops: List[int],
    val_dataset_name: str = "Zigeng/dParallel_Dream_Distill_Data",
    val_split: str = "train[-128:]",
    max_seq_len: int = 512,
    batch_size: int = 8,
    seed: int = 1234,
) -> List[Dict[str, Any]]:
    """Evaluate exact masked-token cross-entropy across `(block_length, k)` on identical held-out masks."""
    model.eval()
    device = next(model.parameters()).device
    val_ds = SDARBlockDiffusionDataset.from_hf_dataset(
        tokenizer=tokenizer,
        dataset_name=val_dataset_name,
        split=val_split,
        max_seq_len=max_seq_len,
        seed=seed,
    )
    eos_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if eos_id is None or eos_id < 0:
        eos_id = tokenizer.eos_token_id or 151645
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 151643

    loss_sum_fn = torch.nn.CrossEntropyLoss(ignore_index=-100, reduction="sum")
    results: List[Dict[str, Any]] = []

    for b_len in block_lengths:
        # Pre-build deterministic corrupted batches once per block_length so all k see identical masks
        collator = BlockDiffusionCollator(
            block_length=b_len,
            mask_token_id=model.config.mask_token_id,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
            max_seq_len=max_seq_len,
            seed=seed + b_len,
        )
        batches = []
        for start in range(0, len(val_ds), batch_size):
            feats = [val_ds[i] for i in range(start, min(len(val_ds), start + batch_size))]
            batches.append(collator(feats))

        for k in extra_loops:
            total_nll = 0.0
            total_masked_tokens = 0
            for batch in batches:
                labels = batch["labels"].to(device)
                n_tok = int((labels != -100).sum().item())
                if n_tok == 0:
                    continue
                out = model(
                    input_ids=batch["input_ids"].to(device),
                    position_ids=batch["position_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    noisy_attention_mask=batch["noisy_attention_mask"].to(device),
                    use_cache=False,
                    store_kv=False,
                    num_extra_loops=k,
                    dual_stream_seq_len=int(batch["dual_stream_seq_len"]),
                )
                nll = loss_sum_fn(out.logits.float().view(-1, model.config.vocab_size), labels.view(-1))
                total_nll += float(nll.item())
                total_masked_tokens += n_tok

            val_ce = total_nll / max(1, total_masked_tokens)
            rec = {
                "block_length": b_len,
                "num_extra_loops": k,
                "val_masked_ce": round(val_ce, 5),
                "masked_tokens": total_masked_tokens,
            }
            print(f"[val_loss] {json.dumps(rec)}")
            results.append(rec)
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate SDAR + dLoop Accuracy and Adjusted TPF")
    p.add_argument("--model-dir", type=str, required=True)
    p.add_argument("--task", type=str, default="gsm8k", choices=["gsm8k", "math500"])
    p.add_argument("--max-samples", type=int, default=200)
    p.add_argument("--extra-loops", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--thresholds", type=float, nargs="+", default=[0.85])
    p.add_argument("--strategy", type=str, default="dloop_dynamic", choices=["dloop_dynamic", "low_confidence_dynamic", "low_confidence_static", "sequential"])
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--block-length", type=int, default=None)
    p.add_argument("--block-lengths", type=int, nargs="+", default=None)
    p.add_argument("--denoising-steps", type=int, default=None)
    p.add_argument("--eval-val-loss", action="store_true", help="Also evaluate held-out multi-depth masked CE across block_lengths x extra_loops")
    p.add_argument("--skip-generation", action="store_true", help="Only evaluate held-out val loss without running benchmark generation")
    p.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--decode-batch-size", type=int, default=32, help="Prompts decoded together per remainder-aligned bucket (1 for serial).")
    p.add_argument("--num-samples", type=int, default=1, help="Answers drawn per problem. Accuracy is Pass@N: right if any draw is right.")
    p.add_argument("--temperature", type=float, default=0.0, help="0 keeps greedy argmax. Pass@N needs temperature > 0 so the draws differ.")
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--adaptive-loop", action="store_true", help="Commit immediately at k=0 when confident; only run up to k extra loops when pass 0 falls below gate threshold.")
    p.add_argument("--loop-gate-threshold", type=float, default=None, help="Optional confidence gate threshold for --adaptive-loop (defaults to each run's --thresholds value).")
    p.add_argument("--adaptive-accept-rule", type=str, default="overwrite", choices=["overwrite", "monotone"], help="How triggered extra loops update slot predictions: 'overwrite' replaces all slots; 'monotone' protects pass-0 confident slots and accepts only strictly higher-confidence updates.")
    p.add_argument("--loop-trigger", type=str, default="confidence", choices=["confidence", "random"], help="Start extra loops from the confidence gate, or from a compute-matched random draw. Remasking still uses --thresholds.")
    p.add_argument("--loop-trigger-prob", type=float, default=0.4622, help="Bernoulli probability for --loop-trigger random. Default matches the step-50 GSM8K trigger rate.")
    p.add_argument("--loop-trigger-seed", type=int, default=42, help="Seed for the random loop trigger. Independent of --seed token sampling.")
    p.add_argument("--optimize-inference", action="store_true", help="Apply lossless inference-only weight packing (fused QKV and Gate+Up) and TF32 matmul flags.")
    p.add_argument("--tokenizer-dir", type=str, default=None, help="Optional tokenizer directory (defaults to --model-dir).")
    p.add_argument("--resume", action="store_true", help="Reuse val_loss and completed (B, tau, k) runs from an existing output_json.")
    p.add_argument("--strict-boxed", action="store_true", help="Require \\boxed{...} extraction only (matches Gen-Verse/dLLM-RL sdar_sample.py).")
    p.add_argument(
        "--draw-schedule",
        type=str,
        default=None,
        help=(
            "Optional comma-separated per-draw multi-depth Pass@K schedule, e.g. "
            "'adaptive:2:monotone,k0,k0' or 'adaptive:2:monotone,adaptive:2:monotone,k0'. "
            "Overrides --num-samples and --extra-loops for generation."
        ),
    )
    p.add_argument(
        "--official-sdar-harness",
        action="store_true",
        help=(
            "Lock evaluation settings to exact Gen-Verse/dLLM-RL configs/sdar_eval.yaml parity: "
            "max_new_tokens=2000, low_confidence_dynamic, tau=0.9, temp=1.0, top_p=1.0, top_k=0, "
            "num_samples=3 (Pass@3 + avg@3), full test set, strict \\boxed{} extraction."
        ),
    )
    p.add_argument("--output-json", type=str, default="eval_results.json")
    p.add_argument("--expected-backbone-sha256", type=str, default=None, help="Fail fast if loaded model's backbone_sha256 / backbone_probe64_sha256 does not match.")
    p.add_argument("--device", type=str, default=None)
    args = p.parse_args()

    parsed_schedule: Optional[List[Dict[str, Any]]] = None
    if args.draw_schedule:
        parsed_schedule = parse_draw_schedule(args.draw_schedule)

    if args.official_sdar_harness:
        if args.block_length is None and args.block_lengths is None:
            args.block_length = 32
        if args.denoising_steps is None and args.block_length is not None:
            args.denoising_steps = int(args.block_length)
        args.max_new_tokens = 2000
        if args.strategy not in ("low_confidence_dynamic", "low_confidence_static"):
            args.strategy = "low_confidence_dynamic"
        args.thresholds = [0.9]
        args.num_samples = 3
        if parsed_schedule is not None and len(parsed_schedule) != 3:
            raise ValueError(
                f"--official-sdar-harness requires exactly 3 draws (Pass@3), got {len(parsed_schedule)} in --draw-schedule"
            )
        args.temperature = 1.0
        args.top_p = 1.0
        args.top_k = 0
        args.strict_boxed = True
        args.max_samples = 1319 if args.task == "gsm8k" else 500
        sched_msg = f" draw_schedule={[s['label'] for s in parsed_schedule]}" if parsed_schedule else ""
        print(
            f"[eval] Official dLLM-RL SDAR harness locked: task={args.task} n={args.max_samples} "
            f"B={args.block_length} steps={args.denoising_steps} max_new_tokens={args.max_new_tokens} "
            f"strategy={args.strategy} tau={args.thresholds} samples={args.num_samples} "
            f"temp={args.temperature} top_p={args.top_p} top_k={args.top_k} strict_boxed={args.strict_boxed}{sched_msg}",
            flush=True,
        )
    elif parsed_schedule is not None:
        args.num_samples = len(parsed_schedule)

    if args.loop_trigger == LOOP_TRIGGER_RANDOM and not args.adaptive_loop:
        raise ValueError("--loop-trigger random requires --adaptive-loop")
    if args.adaptive_loop:
        validate_loop_trigger(
            args.loop_trigger,
            args.loop_trigger_prob,
            adaptive_loop=True,
            num_extra_loops=max(args.extra_loops) if args.extra_loops else 0,
        )
    if args.seed is not None:
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    torch_dtype = dtype_map[args.dtype] if device.type == "cuda" else torch.float32

    tok_src = args.tokenizer_dir or args.model_dir
    print(f"[eval] Loading model from {args.model_dir} on {device} ({torch_dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True)
    model = SDARDLoopForCausalLM.from_sdar_pretrained(
        args.model_dir,
        block_length=args.block_length,
        torch_dtype=torch_dtype,
    ).to(device)
    backbone_provenance = compute_backbone_fingerprint(model)
    backbone_provenance["model_dir"] = args.model_dir
    print(f"[eval] Backbone provenance: {json.dumps(backbone_provenance)}", flush=True)
    verify_expected_backbone_sha256(backbone_provenance, args.expected_backbone_sha256)
    if args.optimize_inference:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        model.optimize_for_inference()
        print("[eval] Lossless inference optimization enabled (fused QKV + Gate/Up, masked-only lm_head, active-row skip).")

    if args.block_lengths is not None:
        block_lengths = list(args.block_lengths)
    elif args.block_length is not None:
        block_lengths = [int(args.block_length)]
    else:
        block_lengths = [int(model.config.block_length)]

    stop_ids: List[int] = [151645, 151643]
    try:
        gen_cfg = GenerationConfig.from_pretrained(args.model_dir)
    except Exception:
        try:
            gen_cfg = GenerationConfig.from_pretrained(tok_src)
        except Exception:
            gen_cfg = None
    if gen_cfg is not None:
        if isinstance(gen_cfg.eos_token_id, int):
            stop_ids = [gen_cfg.eos_token_id]
        elif isinstance(gen_cfg.eos_token_id, Iterable):
            stop_ids = list(gen_cfg.eos_token_id)

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    prior_elapsed = 0.0
    val_loss_results: List[Dict[str, Any]] = []
    all_runs: List[Dict[str, Any]] = []
    done_keys = set()
    if args.resume and out_path.is_file():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        prior_elapsed = float(existing.get("elapsed_total_s", 0.0))
        val_loss_results = list(existing.get("val_loss", []))
        all_runs = list(existing.get("runs", []))
        for r in all_runs:
            s = r["summary"]
            sched_key = tuple(s["draw_schedule"]) if s.get("draw_schedule") else None
            done_keys.add((
                int(s["block_length"]),
                round(float(s["confidence_threshold"]), 6),
                int(s["num_extra_loops"]),
                bool(s.get("adaptive_loop", False)),
                None if s.get("loop_gate_threshold") is None else round(float(s["loop_gate_threshold"]), 6),
                s.get("adaptive_accept_rule") if s.get("adaptive_loop", False) else None,
                s.get("loop_trigger") if s.get("adaptive_loop", False) else None,
                None if s.get("loop_trigger_prob") is None else round(float(s["loop_trigger_prob"]), 6),
                s.get("loop_trigger_seed"),
                sched_key,
            ))
        print(
            f"[eval] Resuming from {out_path}: {len(val_loss_results)} val_loss entries, "
            f"{len(done_keys)} completed settings.",
            flush=True,
        )

    expected_val = len(block_lengths) * len(args.extra_loops)
    if args.eval_val_loss and len(val_loss_results) < expected_val:
        val_loss_results = evaluate_multi_depth_val_loss(
            model=model,
            tokenizer=tokenizer,
            block_lengths=block_lengths,
            extra_loops=list(args.extra_loops),
        )

    examples: List[Dict[str, str]] = []
    if not args.skip_generation:
        examples = load_benchmark_examples(args.task, max_samples=args.max_samples)
        print(f"[eval] batched decode size {args.decode_batch_size}", flush=True)
        for b_len in block_lengths:
            for tau in args.thresholds:
                if parsed_schedule is not None:
                    sched_key = tuple(s["label"] for s in parsed_schedule)
                    k_list = [max(int(s["num_extra_loops"]) for s in parsed_schedule)]
                    eff_adaptive = any(bool(s["adaptive_loop"]) for s in parsed_schedule)
                    gate_val = None if not eff_adaptive else round(float(tau if args.loop_gate_threshold is None else args.loop_gate_threshold), 6)
                    rule_val = next((str(s["adaptive_accept_rule"]) for s in parsed_schedule if s["adaptive_loop"]), None)
                else:
                    sched_key = None
                    k_list = list(args.extra_loops)
                    eff_adaptive = bool(args.adaptive_loop)
                    gate_val = None if not args.adaptive_loop else round(float(tau if args.loop_gate_threshold is None else args.loop_gate_threshold), 6)
                    rule_val = args.adaptive_accept_rule if args.adaptive_loop else None
                for k in k_list:
                    run_key = (
                        int(b_len),
                        round(float(tau), 6),
                        int(k),
                        eff_adaptive,
                        gate_val,
                        rule_val,
                        args.loop_trigger if eff_adaptive else None,
                        None if not (eff_adaptive and args.loop_trigger == LOOP_TRIGGER_RANDOM) else round(float(args.loop_trigger_prob), 6),
                        args.loop_trigger_seed if (eff_adaptive and args.loop_trigger == LOOP_TRIGGER_RANDOM) else None,
                        sched_key,
                    )
                    if run_key in done_keys:
                        print(f"[eval] Skipping completed B={b_len} tau={tau} k={k} adaptive={eff_adaptive} rule={rule_val} sched={sched_key}", flush=True)
                        continue
                    run_out = evaluate_single_setting(
                        model=model,
                        tokenizer=tokenizer,
                        examples=examples,
                        task=args.task,
                        num_extra_loops=k,
                        confidence_threshold=tau,
                        max_new_tokens=args.max_new_tokens,
                        block_length=b_len,
                        denoising_steps=args.denoising_steps,
                        remasking_strategy=args.strategy,
                        stop_ids=stop_ids,
                        decode_batch_size=args.decode_batch_size,
                        adaptive_loop=eff_adaptive,
                        loop_gate_threshold=args.loop_gate_threshold,
                        adaptive_accept_rule=rule_val or args.adaptive_accept_rule,
                        loop_trigger=args.loop_trigger if eff_adaptive else LOOP_TRIGGER_CONFIDENCE,
                        loop_trigger_prob=args.loop_trigger_prob,
                        loop_trigger_seed=args.loop_trigger_seed if args.loop_trigger_seed is not None else (args.seed or 42),
                        num_samples=args.num_samples,
                        temperature=args.temperature,
                        top_k=args.top_k,
                        top_p=args.top_p,
                        strict_boxed=args.strict_boxed,
                        draw_schedule=parsed_schedule,
                    )
                    all_runs.append(run_out)
                    # Save incremental checkpoint of evaluation results after every setting
                    partial_payload = {
                        "model_dir": args.model_dir,
                        "backbone_provenance": backbone_provenance,
                        "task": args.task,
                        "num_examples": len(examples),
                        "block_lengths": block_lengths,
                        "fusion_diagnostics": model.model.input_fusion.diagnostics(),
                        "elapsed_total_s": round(prior_elapsed + (time.time() - t_start), 2),
                        "val_loss": val_loss_results,
                        "summaries": [r["summary"] for r in all_runs],
                        "runs": all_runs,
                    }
                    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
                    with open(tmp_path, "w", encoding="utf-8") as f:
                        json.dump(partial_payload, f, indent=2)
                    tmp_path.replace(out_path)

    payload = {
        "model_dir": args.model_dir,
        "backbone_provenance": backbone_provenance,
        "task": args.task,
        "num_examples": len(examples),
        "block_lengths": block_lengths,
        "fusion_diagnostics": model.model.input_fusion.diagnostics(),
        "elapsed_total_s": round(prior_elapsed + (time.time() - t_start), 2),
        "val_loss": val_loss_results,
        "summaries": [r["summary"] for r in all_runs],
        "runs": all_runs,
    }
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    tmp_path.replace(out_path)
    print(f"[eval] Saved evaluation results to {out_path}")


if __name__ == "__main__":
    main()
