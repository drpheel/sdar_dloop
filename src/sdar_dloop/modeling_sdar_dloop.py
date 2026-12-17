"""SDAR + dLoop recurrent latent refinement model implementation.

Implements the Prelude-Loop-Coda architecture and Parcae contractive input fusion
from dLoop (arXiv:2611.26275) on top of the Qwen3-derived SDAR block-diffusion
backbone (`JetLM/SDAR-1.7B-Chat`, arXiv:2510.06303).
"""

from __future__ import annotations

import hashlib
import math
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.modeling_utils import PreTrainedModel
from transformers.utils import logging

from .configuration_sdar_dloop import SDARDLoopConfig

logger = logging.get_logger(__name__)

try:
    from flash_attn import flash_attn_func
    from flash_attn.ops.triton.layer_norm import rms_norm_fn as flash_rms_norm

    _FLASH_ATTN_AVAILABLE = True
except Exception:
    flash_attn_func = None
    flash_rms_norm = None
    _FLASH_ATTN_AVAILABLE = False

_SDPA_GQA_SUPPORT: Optional[bool] = None


def _sdpa_supports_gqa() -> bool:
    """JetPack torch 2.5.0a0 rejects ``enable_gqa``; PyTorch 2.5+ final and 2.8 accept it.

    Repeat-KV is the same grouped-query expansion the CPU path already uses, so both
    runtimes execute GQA. The probe runs once on CPU and is cached.
    """
    global _SDPA_GQA_SUPPORT
    if _SDPA_GQA_SUPPORT is None:
        q = torch.ones(1, 2, 1, 4)
        k = torch.ones(1, 1, 1, 4)
        v = torch.ones(1, 1, 1, 4)
        try:
            F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
            _SDPA_GQA_SUPPORT = True
        except TypeError:
            _SDPA_GQA_SUPPORT = False
    return _SDPA_GQA_SUPPORT

try:
    from liger_kernel.ops.swiglu import LigerSiLUMulFunction

    _LIGER_AVAILABLE = True
except Exception:
    LigerSiLUMulFunction = None
    _LIGER_AVAILABLE = False


def build_block_causal_mask(
    seq_len: int,
    block_length: int,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Build single-stream inclusive block-causal boolean mask of shape `[1, 1, seq_len, seq_len]`.

    Query at position `q` (block `q // block_length`) attends to key `k` iff
    `k // block_length <= q // block_length`.
    """
    pos = torch.arange(seq_len, device=device)
    blk = pos // block_length
    mask = blk[:, None] >= blk[None, :]
    return mask.unsqueeze(0).unsqueeze(0)


def build_dual_stream_block_diffusion_mask(
    seq_len: int,
    block_length: int,
    device: torch.device | str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build exact SDAR `[x_clean, x_noisy]` boolean masks for a sequence of length `seq_len`.

    Returns:
        full_mask: `[1, 1, 2 * seq_len, 2 * seq_len]` boolean mask (`True` = allowed to attend):
            - Clean queries (`0..L-1`) attend inclusively block-causally to clean keys (`blk_q >= blk_k`),
              and never to noisy keys.
            - Noisy queries (`L..2L-1`) attend strictly-past block-causally to clean keys (`blk_q > blk_k`)
              and intra-block bidirectionally to noisy keys (`blk_q == blk_k`).
        noisy_to_both_mask: `[1, 1, seq_len, 2 * seq_len]` slice `full_mask[:, :, L:, :]` used during
            extra recurrent loop passes (`j = 1..k`) where only the noisy stream is refined against
            pass-0 clean KV + pass-`j` noisy KV.
    """
    pos = torch.arange(seq_len, device=device)
    blk = pos // block_length

    clean_to_clean = blk[:, None] >= blk[None, :]                     # [L, L]
    clean_to_noisy = torch.zeros((seq_len, seq_len), dtype=torch.bool, device=device)
    noisy_to_clean = blk[:, None] > blk[None, :]                      # [L, L]
    noisy_to_noisy = blk[:, None] == blk[None, :]                     # [L, L]

    top = torch.cat([clean_to_clean, clean_to_noisy], dim=1)          # [L, 2L]
    bottom = torch.cat([noisy_to_clean, noisy_to_noisy], dim=1)       # [L, 2L]
    full_mask = torch.cat([top, bottom], dim=0)[None, None, :, :]     # [1, 1, 2L, 2L]
    noisy_mask = bottom[None, None, :, :]                             # [1, 1, L, 2L]
    return full_mask, noisy_mask


def _keep_pass0_positions(
    updated: torch.Tensor,
    pass0: torch.Tensor,
    freeze: Optional[torch.Tensor],
) -> torch.Tensor:
    """Put pass-0 hidden states back at positions the extra loop must not rewrite."""
    if freeze is None:
        return updated
    return torch.where(freeze.unsqueeze(-1), pass0, updated)


class SDARRMSNorm(nn.Module):
    """RMSNorm matching `SDAR` weights, with CUDA Triton fast-path and portable PyTorch fallback."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        if _FLASH_ATTN_AVAILABLE and hidden_states.is_cuda:
            return flash_rms_norm(
                hidden_states,
                weight=self.weight.to(input_dtype),
                bias=None,
                eps=self.variance_epsilon,
            )
        # Opt-in. The CUDA kernel is a few bf16 ulps off the reference formula, so training
        # and quality evals stay on the reference path unless inference optimization is enabled.
        if getattr(self, "_use_fast_norm", False) and hidden_states.is_cuda and hasattr(F, "rms_norm"):
            w = self.weight if self.weight.dtype == input_dtype else self.weight.to(input_dtype)
            return F.rms_norm(hidden_states, (self.weight.shape[0],), w, self.variance_epsilon)
        hidden_fp32 = hidden_states.to(torch.float32)
        variance = hidden_fp32.pow(2).mean(-1, keepdim=True)
        hidden_fp32 = hidden_fp32 * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight.float() * hidden_fp32).to(input_dtype)

    def extra_repr(self) -> str:
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class LoopLoRAAdapter(nn.Module):
    """Low-rank residual adapter activated only during extra recurrent passes (`k >= 1`).

    Pass 0 (`k = 0`) skips this module entirely, keeping the base model's `k = 0`
    outputs and stopping behavior bit-for-bit unchanged.
    """

    def __init__(self, in_features: int, out_features: int, rank: int, alpha: float = 32.0):
        super().__init__()
        self.rank = int(rank)
        self.scaling = float(alpha) / float(rank)
        self.lora_A = nn.Linear(in_features, self.rank, bias=False)
        self.lora_B = nn.Linear(self.rank, out_features, bias=False)
        self.lora_A._is_loop_lora = True
        self.lora_B._is_loop_lora = True
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lora_B(self.lora_A(x)) * self.scaling


class SDARMLP(nn.Module):
    """SwiGLU MLP matching `SDARMLP` parameter layout."""

    def __init__(self, config: SDARDLoopConfig, layer_idx: int = -1):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]
        lora_rank = int(getattr(config, "loop_lora_rank", 0))
        in_loop = config.loop_start <= layer_idx < config.loop_end
        if lora_rank > 0 and in_loop:
            alpha = float(getattr(config, "loop_lora_alpha", 32.0))
            self.loop_lora_gate: Optional[LoopLoRAAdapter] = LoopLoRAAdapter(
                self.hidden_size, self.intermediate_size, lora_rank, alpha
            )
            self.loop_lora_up: Optional[LoopLoRAAdapter] = LoopLoRAAdapter(
                self.hidden_size, self.intermediate_size, lora_rank, alpha
            )
            self.loop_lora_down: Optional[LoopLoRAAdapter] = LoopLoRAAdapter(
                self.intermediate_size, self.hidden_size, lora_rank, alpha
            )
        else:
            self.loop_lora_gate = None
            self.loop_lora_up = None
            self.loop_lora_down = None

    def forward(self, x: torch.Tensor, use_loop_lora: bool = False) -> torch.Tensor:
        fused = getattr(self, "_fused_gate_up", None)
        if fused is not None:
            gate, up = fused(x).chunk(2, dim=-1)
        else:
            gate = self.gate_proj(x)
            up = self.up_proj(x)
        if use_loop_lora and self.loop_lora_gate is not None:
            gate = gate + self.loop_lora_gate(x)
            up = up + self.loop_lora_up(x)
        if fused is None and not (use_loop_lora and self.loop_lora_gate is not None) and _LIGER_AVAILABLE and x.is_cuda:
            inter = LigerSiLUMulFunction.apply(gate, up)
        else:
            inter = self.act_fn(gate) * up
        out = self.down_proj(inter)
        if use_loop_lora and self.loop_lora_down is not None:
            out = out + self.loop_lora_down(inter)
        return out

    @torch.no_grad()
    def fuse_for_inference(self) -> None:
        """Pack gate_proj and up_proj into one lossless linear projection for inference."""
        if getattr(self, "_fused_gate_up", None) is not None:
            return
        w = torch.cat([self.gate_proj.weight.data, self.up_proj.weight.data], dim=0).contiguous()
        fused = nn.Linear(self.hidden_size, 2 * self.intermediate_size, bias=False, device=w.device, dtype=w.dtype)
        fused.weight.data.copy_(w)
        self._fused_gate_up = fused
        # Free duplicate references on memory-constrained devices while keeping module attributes valid
        self.gate_proj = None  # type: ignore[assignment]
        self.up_proj = None  # type: ignore[assignment]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    cos_q = cos.unsqueeze(unsqueeze_dim).to(q.dtype)
    sin_q = sin.unsqueeze(unsqueeze_dim).to(q.dtype)
    cos_k = cos_q if k.dtype == q.dtype else cos.unsqueeze(unsqueeze_dim).to(k.dtype)
    sin_k = sin_q if k.dtype == q.dtype else sin.unsqueeze(unsqueeze_dim).to(k.dtype)
    q_embed = (q * cos_q) + (rotate_half(q) * sin_q)
    k_embed = (k * cos_k) + (rotate_half(k) * sin_k)
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


class StaticBlockKVCache:
    """Pre-allocated KV buffer for block-diffusion decoding without per-step ``torch.cat`` copies."""

    def __init__(
        self,
        num_layers: int,
        batch_size: int,
        num_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.k = torch.empty(
            (num_layers, batch_size, num_kv_heads, max_seq_len, head_dim),
            dtype=dtype,
            device=device,
        )
        self.v = torch.empty(
            (num_layers, batch_size, num_kv_heads, max_seq_len, head_dim),
            dtype=dtype,
            device=device,
        )
        self.seq_len = [0] * num_layers

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.seq_len[layer_idx]

    def apply(
        self,
        layer_idx: int,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        *,
        store_kv: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        start = self.seq_len[layer_idx]
        if not store_kv and (key_states.requires_grad or value_states.requires_grad):
            if start == 0:
                return key_states, value_states
            return (
                torch.cat([self.k[layer_idx, :, :, :start, :].to(key_states.dtype), key_states], dim=-2),
                torch.cat([self.v[layer_idx, :, :, :start, :].to(value_states.dtype), value_states], dim=-2),
            )
        end = start + int(key_states.shape[-2])
        self.k[layer_idx, :, :, start:end, :] = key_states.to(self.k.dtype)
        self.v[layer_idx, :, :, start:end, :] = value_states.to(self.v.dtype)
        if store_kv:
            self.seq_len[layer_idx] = end
        return self.k[layer_idx, :, :, :end, :], self.v[layer_idx, :, :, :end, :]


class RowSubsetKVCache:
    """Batch-row subset view over a ``StaticBlockKVCache`` for adaptive loops and active-row skipping."""

    def __init__(
        self,
        parent: StaticBlockKVCache,
        row_indices: torch.LongTensor,
        *,
        allow_store: bool = False,
    ) -> None:
        self.parent = parent
        self.row_indices = row_indices
        self.allow_store = allow_store

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.parent.seq_len[layer_idx]

    def apply(
        self,
        layer_idx: int,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        *,
        store_kv: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        start = self.parent.seq_len[layer_idx]
        if store_kv:
            if not self.allow_store:
                raise ValueError("RowSubsetKVCache does not support store_kv=True")
            end = start + int(key_states.shape[-2])
            self.parent.k[layer_idx, self.row_indices, :, start:end, :] = key_states.to(self.parent.k.dtype)
            self.parent.v[layer_idx, self.row_indices, :, start:end, :] = value_states.to(self.parent.v.dtype)
            self.parent.seq_len[layer_idx] = end
            return (
                self.parent.k[layer_idx, self.row_indices, :, :end, :],
                self.parent.v[layer_idx, self.row_indices, :, :end, :],
            )
        if start == 0:
            return key_states, value_states
        k_prefix = self.parent.k[layer_idx, self.row_indices, :, :start, :].to(key_states.dtype)
        v_prefix = self.parent.v[layer_idx, self.row_indices, :, :start, :].to(value_states.dtype)
        return torch.cat([k_prefix, key_states], dim=-2), torch.cat([v_prefix, value_states], dim=-2)


def _get_cached_kv(
    past_key_value: Cache, layer_idx: int
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Retrieve `(key_states, value_states)` from `Cache` without mutating it."""
    if past_key_value.get_seq_length(layer_idx) == 0:
        return None
    if hasattr(past_key_value, "layers") and layer_idx < len(past_key_value.layers):
        layer = past_key_value.layers[layer_idx]
        return layer.keys, layer.values
    if hasattr(past_key_value, "key_cache") and layer_idx < len(past_key_value.key_cache):
        return past_key_value.key_cache[layer_idx], past_key_value.value_cache[layer_idx]
    return past_key_value[layer_idx]


def _normalize_attention_mask(
    attention_mask: Optional[torch.Tensor],
    bsz: int,
    q_len: int,
    kv_len: int,
) -> Optional[torch.Tensor]:
    """Normalize boolean attention masks (`True` = attend) to 4D `[bsz, 1, q_len, kv_len]`."""
    if attention_mask is None:
        return None
    mask = attention_mask.bool()
    if mask.dim() == 2:
        if mask.shape == (q_len, kv_len):
            mask = mask[None, None, :, :]
        elif mask.shape == (bsz, kv_len):
            # 2D padding mask combined with causal visibility
            q_pos = torch.arange(kv_len - q_len, kv_len, device=mask.device)[:, None]
            k_pos = torch.arange(kv_len, device=mask.device)[None, :]
            causal = q_pos >= k_pos
            mask = causal[None, None, :, :] & mask[:, None, None, :]
        else:
            raise ValueError(
                f"Unsupported 2D attention_mask shape {tuple(mask.shape)} for bsz={bsz}, q_len={q_len}, kv_len={kv_len}"
            )
    elif mask.dim() == 3:
        mask = mask.unsqueeze(1)
    elif mask.dim() != 4:
        raise ValueError(f"Expected 2D, 3D, or 4D attention_mask, got shape {tuple(mask.shape)}")

    if mask.shape[-2] != q_len or mask.shape[-1] != kv_len:
        mask = mask[..., :q_len, :kv_len]
    return mask


class SDARAttention(nn.Module):
    """GQA attention with QK-RMSNorm, RoPE, non-mutating KV cache reads, and dual-stream KV support."""

    def __init__(self, config: SDARDLoopConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads

        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )
        self.q_norm = SDARRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = SDARRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        lora_rank = int(getattr(config, "loop_lora_rank", 0))
        in_loop = config.loop_start <= layer_idx < config.loop_end
        if lora_rank > 0 and in_loop:
            alpha = float(getattr(config, "loop_lora_alpha", 32.0))
            q_out = config.num_attention_heads * self.head_dim
            kv_out = config.num_key_value_heads * self.head_dim
            self.loop_lora_q: Optional[LoopLoRAAdapter] = LoopLoRAAdapter(
                config.hidden_size, q_out, lora_rank, alpha
            )
            self.loop_lora_k: Optional[LoopLoRAAdapter] = LoopLoRAAdapter(
                config.hidden_size, kv_out, lora_rank, alpha
            )
            self.loop_lora_v: Optional[LoopLoRAAdapter] = LoopLoRAAdapter(
                config.hidden_size, kv_out, lora_rank, alpha
            )
            self.loop_lora_o: Optional[LoopLoRAAdapter] = LoopLoRAAdapter(
                q_out, config.hidden_size, lora_rank, alpha
            )
        else:
            self.loop_lora_q = None
            self.loop_lora_k = None
            self.loop_lora_v = None
            self.loop_lora_o = None

    @torch.no_grad()
    def fuse_for_inference(self) -> None:
        """Pack q_proj, k_proj, and v_proj into one lossless linear projection for inference."""
        if getattr(self, "_fused_qkv", None) is not None:
            return
        q_dim = self.q_proj.out_features
        kv_dim = self.k_proj.out_features
        has_bias = self.q_proj.bias is not None
        w = torch.cat([self.q_proj.weight.data, self.k_proj.weight.data, self.v_proj.weight.data], dim=0).contiguous()
        fused = nn.Linear(self.hidden_size, q_dim + 2 * kv_dim, bias=has_bias, device=w.device, dtype=w.dtype)
        fused.weight.data.copy_(w)
        if has_bias:
            b = torch.cat([self.q_proj.bias.data, self.k_proj.bias.data, self.v_proj.bias.data], dim=0).contiguous()
            fused.bias.data.copy_(b)
        self._q_dim = q_dim
        self._kv_dim = kv_dim
        self._fused_qkv = fused
        self.q_proj = None  # type: ignore[assignment]
        self.k_proj = None  # type: ignore[assignment]
        self.v_proj = None  # type: ignore[assignment]

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Cache] = None,
        store_kv: bool = False,
        prefix_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        return_clean_kv_len: Optional[int] = None,
        output_attentions: bool = False,
        use_loop_lora: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        input_shape = hidden_states.shape[:-1]
        bsz, q_len = input_shape
        hidden_shape = (*input_shape, -1, self.head_dim)

        fused_qkv = getattr(self, "_fused_qkv", None)
        if fused_qkv is not None:
            q_raw, k_raw, v_raw = fused_qkv(hidden_states).split(
                (self._q_dim, self._kv_dim, self._kv_dim), dim=-1
            )
        else:
            q_raw = self.q_proj(hidden_states)
            k_raw = self.k_proj(hidden_states)
            v_raw = self.v_proj(hidden_states)
        if use_loop_lora and self.loop_lora_q is not None:
            q_raw = q_raw + self.loop_lora_q(hidden_states)
            k_raw = k_raw + self.loop_lora_k(hidden_states)
            v_raw = v_raw + self.loop_lora_v(hidden_states)
        query_states = self.q_norm(q_raw.view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(k_raw.view(hidden_shape)).transpose(1, 2)
        value_states = v_raw.view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        clean_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        if return_clean_kv_len is not None:
            clean_kv = (
                key_states[:, :, :return_clean_kv_len, :],
                value_states[:, :, :return_clean_kv_len, :],
            )

        if prefix_kv is not None:
            key_states = torch.cat([prefix_kv[0], key_states], dim=-2)
            value_states = torch.cat([prefix_kv[1], value_states], dim=-2)
        elif isinstance(past_key_value, (StaticBlockKVCache, RowSubsetKVCache)):
            key_states, value_states = past_key_value.apply(
                self.layer_idx, key_states, value_states, store_kv=store_kv
            )
        elif past_key_value is not None and store_kv:
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx)
        elif past_key_value is not None and not store_kv:
            cached = _get_cached_kv(past_key_value, self.layer_idx)
            if cached is not None:
                key_states = torch.cat([cached[0], key_states], dim=-2)
                value_states = torch.cat([cached[1], value_states], dim=-2)

        kv_len = key_states.shape[-2]
        norm_mask = _normalize_attention_mask(attention_mask, bsz=bsz, q_len=q_len, kv_len=kv_len)

        # Ensure Q, K, V share a uniform dtype under mixed-precision autocast + prefix/cached KV
        target_dtype = value_states.dtype
        if query_states.dtype != target_dtype:
            query_states = query_states.to(target_dtype)
        if key_states.dtype != target_dtype:
            key_states = key_states.to(target_dtype)

        attn_weights: Optional[torch.Tensor] = None
        if output_attentions:
            k_rep = repeat_kv(key_states, self.num_key_value_groups)
            v_rep = repeat_kv(value_states, self.num_key_value_groups)
            scores = torch.matmul(query_states, k_rep.transpose(2, 3)) * self.scaling
            if norm_mask is not None:
                scores = scores.masked_fill(~norm_mask, torch.finfo(scores.dtype).min)
            elif q_len > 1 and kv_len == q_len:
                causal = torch.tril(torch.ones((q_len, kv_len), dtype=torch.bool, device=scores.device))
                scores = scores.masked_fill(~causal[None, None, :, :], torch.finfo(scores.dtype).min)
            attn_weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(query_states.dtype)
            attn_output = torch.matmul(attn_weights, v_rep).transpose(1, 2).contiguous()
        elif (
            _FLASH_ATTN_AVAILABLE
            and query_states.is_cuda
            and query_states.dtype in (torch.float16, torch.bfloat16)
            and norm_mask is not None
            and bool(torch.all(norm_mask))
        ):
            attn_output = flash_attn_func(
                query_states.transpose(1, 2),
                key_states.transpose(1, 2),
                value_states.transpose(1, 2),
                causal=False,
                softmax_scale=self.scaling,
            )
        else:
            is_default_causal = norm_mask is None and q_len > 1 and kv_len == q_len
            if query_states.is_cuda and _sdpa_supports_gqa():
                attn_output = F.scaled_dot_product_attention(
                    query=query_states,
                    key=key_states,
                    value=value_states,
                    attn_mask=norm_mask,
                    is_causal=is_default_causal,
                    scale=self.scaling,
                    enable_gqa=True,
                )
            else:
                k_rep = repeat_kv(key_states, self.num_key_value_groups)
                v_rep = repeat_kv(value_states, self.num_key_value_groups)
                attn_output = F.scaled_dot_product_attention(
                    query=query_states,
                    key=k_rep,
                    value=v_rep,
                    attn_mask=norm_mask,
                    is_causal=is_default_causal,
                    scale=self.scaling,
                )
            attn_output = attn_output.transpose(1, 2).contiguous()

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        proj_out = self.o_proj(attn_output)
        if use_loop_lora and self.loop_lora_o is not None:
            proj_out = proj_out + self.loop_lora_o(attn_output)
        return proj_out, attn_weights, clean_kv


class SDARDecoderLayer(nn.Module):
    """Single Transformer block matching `SDARDecoderLayer` parameter names."""

    def __init__(self, config: SDARDLoopConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = SDARAttention(config=config, layer_idx=layer_idx)
        self.mlp = SDARMLP(config, layer_idx=layer_idx)
        self.input_layernorm = SDARRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = SDARRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Cache] = None,
        store_kv: bool = False,
        prefix_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        return_clean_kv_len: Optional[int] = None,
        output_attentions: bool = False,
        use_loop_lora: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        attn_out, attn_weights, clean_kv = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            past_key_value=past_key_value,
            store_kv=store_kv,
            prefix_kv=prefix_kv,
            return_clean_kv_len=return_clean_kv_len,
            output_attentions=output_attentions,
            use_loop_lora=use_loop_lora,
        )
        hidden_states = residual + attn_out

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states, use_loop_lora=use_loop_lora)
        hidden_states = residual + hidden_states

        return hidden_states, attn_weights, clean_kv


class SDARRotaryEmbedding(nn.Module):
    """Rotary positional embedding matching `SDARRotaryEmbedding`."""

    def __init__(self, config: SDARDLoopConfig, device: Optional[torch.device] = None):
        super().__init__()
        if hasattr(config, "rope_scaling") and config.rope_scaling is not None:
            self.rope_type = config.rope_scaling.get("rope_type", config.rope_scaling.get("type"))
        else:
            self.rope_type = "default"
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings
        self.config = config
        self.rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]

        inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.original_inv_freq = self.inv_freq

    @torch.no_grad()
    @dynamic_rope_update
    def forward(
        self, x: torch.Tensor, position_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        inv_freq_expanded = (
            self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        )
        position_ids_expanded = position_ids[:, None, :].float()

        device_type = (
            x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        )
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


class ParcaeInputFusion(nn.Module):
    r"""Contractive Prelude-anchored input fusion from dLoop (arXiv:2611.26275) / Parcae:

    .. math::
        I_\phi(H, E) = H D + \delta \odot (E B), \quad
        \delta = \log(1 + \exp(b)), \quad
        D = \operatorname{Diag}(\exp[-\delta \odot \exp(a)])

    Initialized so `I_phi(H, E) = 0.5 * H + 0.5 * E` at training step 0 (`dLoop` Appendix A):
    `delta_i = 0.5`, `D_ii = 0.5`, and `B = I_d`.
    """

    INIT_A = math.log(2.0 * math.log(2.0))
    INIT_B = math.log(math.exp(0.5) - 1.0)

    def __init__(self, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.a = nn.Parameter(torch.full((hidden_size,), self.INIT_A, dtype=torch.float32))
        self.b = nn.Parameter(torch.full((hidden_size,), self.INIT_B, dtype=torch.float32))
        self.B = nn.Linear(hidden_size, hidden_size, bias=False)
        self.B._is_parcae_proj = True
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            self.a.fill_(self.INIT_A)
            self.b.fill_(self.INIT_B)
            nn.init.eye_(self.B.weight)

    def compute_gates(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(d_diag, delta)` in float32 with `0 < d_diag < 1` and `delta > 0`."""
        delta = F.softplus(self.b.float())
        d_diag = torch.exp(-delta * torch.exp(self.a.float()))
        return d_diag, delta

    @torch.no_grad()
    def diagnostics(self) -> dict[str, float]:
        """Return scalar stability diagnostics (`rho_spec(D)`, `mean_d`, `mean_delta`)."""
        d_diag, delta = self.compute_gates()
        return {
            "rho_spec_D": float(d_diag.max().item()),
            "min_D": float(d_diag.min().item()),
            "mean_D": float(d_diag.mean().item()),
            "mean_delta": float(delta.mean().item()),
        }

    def forward(self, h: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        orig_dtype = h.dtype
        d_diag, delta = self.compute_gates()
        e_in = e if (e.is_cuda and torch.is_autocast_enabled()) else e.to(self.B.weight.dtype)
        eb = self.B(e_in).float()
        fused = h.float() * d_diag + delta * eb
        return fused.to(orig_dtype)


class SDARDLoopPreTrainedModel(PreTrainedModel):
    config_class = SDARDLoopConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["SDARDecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_sdpa = True
    _supports_cache_class = True

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(module, ParcaeInputFusion):
            module.reset_parameters()
        elif isinstance(module, LoopLoRAAdapter):
            module.reset_parameters()
        elif getattr(module, "_is_parcae_proj", False):
            nn.init.eye_(module.weight)
        elif getattr(module, "_is_loop_lora", False):
            return
        elif isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, SDARRMSNorm):
            module.weight.data.fill_(1.0)


class SDARDLoopModel(SDARDLoopPreTrainedModel):
    """Prelude-Loop-Coda Transformer stack for SDAR + dLoop."""

    def __init__(self, config: SDARDLoopConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [SDARDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.input_fusion = ParcaeInputFusion(config.hidden_size)
        self.norm = SDARRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = SDARRotaryEmbedding(config=config)
        self.gradient_checkpointing = False

        self.post_init()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.embed_tokens = value

    def _run_layer(
        self,
        layer: SDARDecoderLayer,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_value: Optional[Cache],
        store_kv: bool,
        prefix_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        return_clean_kv_len: Optional[int] = None,
        output_attentions: bool = False,
        use_loop_lora: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        if self.gradient_checkpointing and self.training:
            return torch_checkpoint(
                layer,
                hidden_states,
                position_embeddings,
                attention_mask,
                None,
                False,
                prefix_kv,
                return_clean_kv_len,
                output_attentions,
                use_loop_lora,
                use_reentrant=False,
            )
        return layer(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            past_key_value=past_key_value,
            store_kv=store_kv,
            prefix_kv=prefix_kv,
            return_clean_kv_len=return_clean_kv_len,
            output_attentions=output_attentions,
            use_loop_lora=use_loop_lora,
        )

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        store_kv: bool = False,
        num_extra_loops: Optional[int] = None,
        dual_stream_seq_len: Optional[int] = None,
        noisy_attention_mask: Optional[torch.Tensor] = None,
        freeze_noisy_positions: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> BaseModelOutputWithPast:
        """Forward pass supporting both cached block-diffusion inference and dual-stream training.

        Args:
            store_kv: When `True` (prefill or finalized block commit), KV cache is updated and
                `num_extra_loops` is forced to `0` so cached finalized blocks always store pass-0 KV.
            num_extra_loops: Number of extra recurrent passes `k >= 0` through `layers[loop_start:loop_end]`.
                Defaults to `config.default_extra_loops` when `None` (except forced to `0` when `store_kv=True`).
            dual_stream_seq_len: When set to `L`, `input_ids`/`inputs_embeds` has length `2L` formed by
                concatenating `[x_clean, x_noisy]`. Clean tokens execute pass `0` only, and extra loops
                `j = 1..k` refine the noisy stream (`L` tokens) against pass-0 clean KV + pass-`j` noisy KV,
                matching cached block-diffusion inference bit-for-bit.
            noisy_attention_mask: Optional `[bsz, 1, L, 2L]` mask for `dual_stream_seq_len` extra loops.
                If omitted when `dual_stream_seq_len=L` is given, sliced from `attention_mask[..., L:, :]`.
        """
        output_attentions = (
            output_attentions if output_attentions is not None else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if self.gradient_checkpointing and self.training and use_cache:
            use_cache = False

        if not isinstance(past_key_values, (type(None), Cache, StaticBlockKVCache, RowSubsetKVCache)):
            raise ValueError("`past_key_values` must be a `Cache` instance or `None`.")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()

        if position_ids is None and position_embeddings is None:
            if dual_stream_seq_len is not None:
                pos_single = torch.arange(dual_stream_seq_len, device=inputs_embeds.device)
                position_ids = torch.cat([pos_single, pos_single], dim=0).unsqueeze(0)
            elif cache_position is not None:
                position_ids = cache_position.unsqueeze(0)
            else:
                past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
                position_ids = torch.arange(
                    past_seen_tokens,
                    past_seen_tokens + inputs_embeds.shape[1],
                    device=inputs_embeds.device,
                ).unsqueeze(0)

        # Finalized/clean blocks always commit pass-0 KV states
        k_loops = 0 if store_kv else (
            self.config.default_extra_loops if num_extra_loops is None else int(num_extra_loops)
        )
        if k_loops < 0:
            raise ValueError(f"num_extra_loops must be >= 0, got {k_loops}")

        hidden_states = inputs_embeds
        if position_embeddings is None:
            position_embeddings = self.rotary_emb(hidden_states, position_ids)

        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None

        loop_start = self.config.loop_start
        loop_end = self.config.loop_end

        # 1. Prelude: layers[0 : loop_start], evaluated once
        for layer_idx in range(0, loop_start):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)
            hidden_states, attn_w, _ = self._run_layer(
                self.layers[layer_idx],
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_value=past_key_values,
                store_kv=store_kv,
                output_attentions=output_attentions,
            )
            if output_attentions:
                all_self_attns += (attn_w,)

        anchor_e = hidden_states

        # 2. Shared Loop Block pass 0: layers[loop_start : loop_end]
        need_clean_kv = dual_stream_seq_len is not None and k_loops > 0
        clean_loop_kvs: list[Optional[Tuple[torch.Tensor, torch.Tensor]]] = []
        pass0_lora = bool(getattr(self.config, "apply_lora_on_pass0", False))

        for layer_idx in range(loop_start, loop_end):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)
            hidden_states, attn_w, clean_kv = self._run_layer(
                self.layers[layer_idx],
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_value=past_key_values,
                store_kv=store_kv,
                return_clean_kv_len=dual_stream_seq_len if need_clean_kv else None,
                output_attentions=output_attentions,
                use_loop_lora=pass0_lora,
            )
            if need_clean_kv:
                clean_loop_kvs.append(clean_kv)
            if output_attentions:
                all_self_attns += (attn_w,)

        # 3. Extra recurrent passes j = 1 .. k_loops
        if k_loops > 0:
            if dual_stream_seq_len is not None:
                L = dual_stream_seq_len
                if hidden_states.shape[1] != 2 * L:
                    raise ValueError(
                        f"Expected sequence length 2*L={2*L} when dual_stream_seq_len={L}, "
                        f"got {hidden_states.shape[1]}"
                    )
                h_clean_0 = hidden_states[:, :L, :]
                h_noisy = hidden_states[:, L:, :]
                e_noisy = anchor_e[:, L:, :]
                pos_emb_noisy = (
                    position_embeddings[0][:, L:, :],
                    position_embeddings[1][:, L:, :],
                )
                if noisy_attention_mask is None and attention_mask is not None:
                    norm_full = _normalize_attention_mask(
                        attention_mask, bsz=hidden_states.shape[0], q_len=2 * L, kv_len=2 * L
                    )
                    noisy_attention_mask = norm_full[:, :, L:, :]

                h_pass0 = h_noisy
                if freeze_noisy_positions is not None and freeze_noisy_positions.shape[:2] != h_pass0.shape[:2]:
                    raise ValueError(
                        f"freeze_noisy_positions shape {tuple(freeze_noisy_positions.shape)} "
                        f"does not match noisy hidden {tuple(h_pass0.shape[:2])}"
                    )
                for _ in range(k_loops):
                    x_loop = self.input_fusion(h_noisy, e_noisy)
                    x_loop = _keep_pass0_positions(x_loop, h_pass0, freeze_noisy_positions)
                    cur_h = x_loop
                    for offset, layer_idx in enumerate(range(loop_start, loop_end)):
                        if output_hidden_states:
                            all_hidden_states += (cur_h,)
                        cur_h, attn_w, _ = self._run_layer(
                            self.layers[layer_idx],
                            hidden_states=cur_h,
                            position_embeddings=pos_emb_noisy,
                            attention_mask=noisy_attention_mask,
                            past_key_value=None,
                            store_kv=False,
                            prefix_kv=clean_loop_kvs[offset],
                            output_attentions=output_attentions,
                            use_loop_lora=True,
                        )
                        cur_h = _keep_pass0_positions(cur_h, h_pass0, freeze_noisy_positions)
                        if output_attentions:
                            all_self_attns += (attn_w,)
                    h_noisy = cur_h

                hidden_states = torch.cat([h_clean_0, h_noisy], dim=1)
            else:
                for _ in range(k_loops):
                    x_loop = self.input_fusion(hidden_states, anchor_e)
                    cur_h = x_loop
                    for layer_idx in range(loop_start, loop_end):
                        if output_hidden_states:
                            all_hidden_states += (cur_h,)
                        cur_h, attn_w, _ = self._run_layer(
                            self.layers[layer_idx],
                            hidden_states=cur_h,
                            position_embeddings=position_embeddings,
                            attention_mask=attention_mask,
                            past_key_value=past_key_values,
                            store_kv=False,
                            output_attentions=output_attentions,
                            use_loop_lora=True,
                        )
                        if output_attentions:
                            all_self_attns += (attn_w,)
                    hidden_states = cur_h

        # 4. Coda: layers[loop_end : num_hidden_layers] + final RMSNorm
        for layer_idx in range(loop_end, self.config.num_hidden_layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)
            hidden_states, attn_w, _ = self._run_layer(
                self.layers[layer_idx],
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_value=past_key_values,
                store_kv=store_kv,
                output_attentions=output_attentions,
            )
            if output_attentions:
                all_self_attns += (attn_w,)

        hidden_states = self.norm(hidden_states)
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )

    def forward_pass0_with_states(
        self,
        input_ids: torch.LongTensor,
        *,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        past_key_values: Optional[Union[Cache, StaticBlockKVCache, RowSubsetKVCache]] = None,
        use_loop_lora: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run pass 0 (`k=0`, `store_kv=False`) and return `(normed_hidden, h_loop_0, anchor_e)`.

        Used by confidence-gated adaptive decoding so confident rows commit immediately while
        uncertain rows resume directly from `(h_loop_0, anchor_e)` without re-running the Prelude.
        """
        hidden_states = self.embed_tokens(input_ids)
        if position_embeddings is None:
            if position_ids is None:
                past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
                position_ids = torch.arange(
                    past_seen, past_seen + hidden_states.shape[1], device=hidden_states.device
                ).unsqueeze(0)
            position_embeddings = self.rotary_emb(hidden_states, position_ids)

        loop_start = self.config.loop_start
        loop_end = self.config.loop_end
        pass0_lora = bool(getattr(self.config, "apply_lora_on_pass0", False)) if use_loop_lora is None else bool(use_loop_lora)

        for layer_idx in range(0, loop_start):
            hidden_states, _, _ = self._run_layer(
                self.layers[layer_idx],
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_value=past_key_values,
                store_kv=False,
                output_attentions=False,
            )
        anchor_e = hidden_states

        for layer_idx in range(loop_start, loop_end):
            hidden_states, _, _ = self._run_layer(
                self.layers[layer_idx],
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_value=past_key_values,
                store_kv=False,
                output_attentions=False,
                use_loop_lora=pass0_lora,
            )
        h_loop_0 = hidden_states

        coda_h = h_loop_0
        for layer_idx in range(loop_end, self.config.num_hidden_layers):
            coda_h, _, _ = self._run_layer(
                self.layers[layer_idx],
                hidden_states=coda_h,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_value=past_key_values,
                store_kv=False,
                output_attentions=False,
            )
        return self.norm(coda_h), h_loop_0, anchor_e

    def forward_from_anchor_pass0(
        self,
        anchor_e: torch.Tensor,
        *,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Union[Cache, StaticBlockKVCache, RowSubsetKVCache]] = None,
        use_loop_lora: bool = True,
    ) -> torch.Tensor:
        """Run pass-0 layers `[loop_start, num_hidden_layers)` from Prelude `anchor_e` (for unlooped `k=0` LoRA GRPO)."""
        cur_h = anchor_e
        for layer_idx in range(self.config.loop_start, self.config.loop_end):
            cur_h, _, _ = self._run_layer(
                self.layers[layer_idx],
                hidden_states=cur_h,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_value=past_key_values,
                store_kv=False,
                output_attentions=False,
                use_loop_lora=use_loop_lora,
            )
        for layer_idx in range(self.config.loop_end, self.config.num_hidden_layers):
            cur_h, _, _ = self._run_layer(
                self.layers[layer_idx],
                hidden_states=cur_h,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_value=past_key_values,
                store_kv=False,
                output_attentions=False,
            )
        return self.norm(cur_h)

    def forward_extra_loop_step(
        self,
        h_loop: torch.Tensor,
        anchor_e: torch.Tensor,
        *,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Union[Cache, StaticBlockKVCache, RowSubsetKVCache]] = None,
        num_steps: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run `num_steps` extra recurrent loop passes from `(h_loop, anchor_e)` and score via Coda."""
        loop_start = self.config.loop_start
        loop_end = self.config.loop_end

        cur_h = h_loop
        for _ in range(num_steps):
            cur_h = self.input_fusion(cur_h, anchor_e)
            for layer_idx in range(loop_start, loop_end):
                cur_h, _, _ = self._run_layer(
                    self.layers[layer_idx],
                    hidden_states=cur_h,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    past_key_value=past_key_values,
                    store_kv=False,
                    output_attentions=False,
                    use_loop_lora=True,
                )
        next_h_loop = cur_h

        coda_h = next_h_loop
        for layer_idx in range(loop_end, self.config.num_hidden_layers):
            coda_h, _, _ = self._run_layer(
                self.layers[layer_idx],
                hidden_states=coda_h,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_value=past_key_values,
                store_kv=False,
                output_attentions=False,
            )
        return self.norm(coda_h), next_h_loop


def _is_loop_exclusive_param(name: str) -> bool:
    """True only for parameters that never execute at `k = 0` (`input_fusion` + `loop_lora_*`)."""
    return "input_fusion." in name or ".loop_lora_" in name


def _is_fusion_or_loop_param(name: str, loop_start: int, loop_end: int) -> bool:
    """True for Parcae fusion parameters and decoder layers in ``[loop_start, loop_end)``."""
    if "input_fusion." in name:
        return True
    parts = name.split(".")
    if "layers" not in parts:
        return False
    index = parts.index("layers")
    if index + 1 >= len(parts) or not parts[index + 1].isdigit():
        return False
    layer_idx = int(parts[index + 1])
    return loop_start <= layer_idx < loop_end


class SDARDLoopForCausalLM(SDARDLoopPreTrainedModel, GenerationMixin):
    """Causal / Block-Diffusion LM head over `SDARDLoopModel` with Multi-Depth SFT loss."""

    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config: SDARDLoopConfig):
        super().__init__(config)
        self.model = SDARDLoopModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.model.embed_tokens = value

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Linear) -> None:
        self.lm_head = new_embeddings

    def set_decoder(self, decoder: SDARDLoopModel) -> None:
        self.model = decoder

    def get_decoder(self) -> SDARDLoopModel:
        return self.model

    @torch.no_grad()
    def optimize_for_inference(self) -> "SDARDLoopForCausalLM":
        """Apply lossless inference-only weight packing (fused QKV and Gate+Up projections).

        Mathematically identical to unfused linear projections; reduces GEMM kernel launches
        and input activation reads per layer on memory-bandwidth-bound GPUs (e.g. Jetson Orin).
        Do not call before training or ``save_pretrained``.
        """
        self.eval()
        for module in self.modules():
            if isinstance(module, SDARRMSNorm):
                module._use_fast_norm = True
        for layer in self.model.layers:
            layer.self_attn.fuse_for_inference()
            layer.mlp.fuse_for_inference()
        return self

    def set_trainable_phase(self, phase: str) -> int:
        """Freeze or unfreeze parameters for training phases.

        ``phase="a"`` trains the Parcae translator and shared loop layers ``[loop_start, loop_end)``.
        ``phase="b"`` trains every parameter.
        ``phase="loop_only"`` trains only ``input_fusion`` and ``loop_lora_*``, leaving every
        weight executed on pass 0 (`k = 0`) frozen bit-for-bit.
        Returns the number of trainable tensors.
        """
        if phase not in ("a", "b", "loop_only", "lora_only"):
            raise ValueError(f"trainable phase must be 'a', 'b', 'loop_only', or 'lora_only', got {phase!r}")
        loop_start = int(self.config.loop_start)
        loop_end = int(self.config.loop_end)
        trainable = 0
        for name, param in self.named_parameters():
            if phase == "b":
                allowed = True
            elif phase == "loop_only":
                allowed = _is_loop_exclusive_param(name)
            elif phase == "lora_only":
                allowed = ".loop_lora_" in name
            else:
                allowed = _is_fusion_or_loop_param(name, loop_start, loop_end)
            param.requires_grad = allowed
            trainable += int(allowed)
        return trainable

    @classmethod
    def from_sdar_pretrained(
        cls,
        pretrained_model_name_or_path: str,
        *,
        loop_start: Optional[int] = None,
        loop_end: Optional[int] = None,
        max_extra_loops: Optional[int] = None,
        default_extra_loops: Optional[int] = None,
        block_length: Optional[int] = None,
        mask_token_id: Optional[int] = None,
        loop_lora_rank: Optional[int] = None,
        loop_lora_alpha: Optional[float] = None,
        apply_lora_on_pass0: Optional[bool] = None,
        **pretrained_kwargs,
    ) -> "SDARDLoopForCausalLM":
        """Load either an upstream `JetLM/SDAR-*` checkpoint or a saved `SDARDLoop` checkpoint."""
        overrides = {}
        if loop_start is not None:
            overrides["loop_start"] = loop_start
        if loop_end is not None:
            overrides["loop_end"] = loop_end
        if max_extra_loops is not None:
            overrides["max_extra_loops"] = max_extra_loops
        if default_extra_loops is not None:
            overrides["default_extra_loops"] = default_extra_loops
        if block_length is not None:
            overrides["block_length"] = block_length
        if mask_token_id is not None:
            overrides["mask_token_id"] = mask_token_id
        if loop_lora_rank is not None:
            overrides["loop_lora_rank"] = loop_lora_rank
        if loop_lora_alpha is not None:
            overrides["loop_lora_alpha"] = loop_lora_alpha
        if apply_lora_on_pass0 is not None:
            overrides["apply_lora_on_pass0"] = bool(apply_lora_on_pass0)

        config = SDARDLoopConfig.from_sdar_pretrained(
            pretrained_model_name_or_path,
            **overrides,
        )
        model, loading_info = cls.from_pretrained(
            pretrained_model_name_or_path,
            config=config,
            output_loading_info=True,
            **pretrained_kwargs,
        )
        missing = set(loading_info.get("missing_keys", []))
        unexpected = loading_info.get("unexpected_keys", [])
        expected_fusion_keys = {
            "model.input_fusion.a",
            "model.input_fusion.b",
            "model.input_fusion.B.weight",
        }
        expected_lora_keys = {
            name for name, _ in model.named_parameters() if ".loop_lora_" in name
        }
        non_allowed_missing = missing - expected_fusion_keys - expected_lora_keys
        if non_allowed_missing or unexpected:
            raise RuntimeError(
                f"Unexpected checkpoint key mismatch when loading {pretrained_model_name_or_path}: "
                f"non_allowed_missing={sorted(non_allowed_missing)}, unexpected={unexpected}"
            )
        if missing & expected_fusion_keys:
            # Base SDAR checkpoint had no Parcae fusion weights; guarantee exact 0.5H + 0.5E init
            model.model.input_fusion.reset_parameters()
        if missing & expected_lora_keys:
            # Newly added k>=1-only LoRA adapters start at exact zero residual
            for module in model.modules():
                if isinstance(module, LoopLoRAAdapter):
                    module.reset_parameters()
        if not getattr(model.config, "base_model_name_or_path", None):
            model.config.base_model_name_or_path = str(pretrained_model_name_or_path)
        fp = compute_backbone_fingerprint(model)
        model.config.backbone_sha256 = fp["backbone_sha256"]
        model.config.backbone_probe64_sha256 = fp["backbone_probe64_sha256"]
        return model

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        store_kv: bool = False,
        num_extra_loops: Optional[int] = None,
        dual_stream_seq_len: Optional[int] = None,
        noisy_attention_mask: Optional[torch.Tensor] = None,
        freeze_noisy_positions: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        return_logits: bool = True,
    ) -> CausalLMOutputWithPast:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            store_kv=store_kv,
            num_extra_loops=num_extra_loops,
            dual_stream_seq_len=dual_stream_seq_len,
            noisy_attention_mask=noisy_attention_mask,
            freeze_noisy_positions=freeze_noisy_positions,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
        )

        hidden_states = outputs.last_hidden_state
        if dual_stream_seq_len is not None:
            # Only the noisy half (`[L : 2L]`) predicts masked denoised tokens
            hidden_states = hidden_states[:, dual_stream_seq_len:, :]

        slice_indices = (
            slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        )
        hidden_states = hidden_states[:, slice_indices, :].contiguous()

        loss: Optional[torch.Tensor] = None
        logits: Optional[torch.Tensor] = None
        if labels is not None and not return_logits:
            # Project only masked positions (labels != -100) through the 151k-vocab lm_head.
            flat_labels = labels.reshape(-1)
            valid = flat_labels != -100
            if bool(valid.any()):
                masked_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])[valid]
                masked_logits = self.lm_head(masked_hidden)
                loss = F.cross_entropy(masked_logits.float(), flat_labels[valid])
            else:
                loss = hidden_states.float().sum() * 0.0
        elif not return_logits:
            logits = None
        else:
            logits = self.lm_head(hidden_states)
            if labels is not None:
                # Standard unweighted masked-token cross-entropy (dLoop Eq.: -1/|M| sum_{i in M} log p(y_i | x, k))
                if (labels != -100).any():
                    loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
                    loss = loss_fct(logits.float().view(-1, self.config.vocab_size), labels.view(-1))
                else:
                    loss = logits.float().sum() * 0.0

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def forward_pass0_with_states(
        self,
        input_ids: torch.LongTensor,
        *,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        past_key_values: Optional[Union[Cache, StaticBlockKVCache, RowSubsetKVCache]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run pass 0 (`k=0`) and return `(logits, h_loop_0, anchor_e)`."""
        normed, h_loop_0, anchor_e = self.model.forward_pass0_with_states(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            past_key_values=past_key_values,
        )
        return self.lm_head(normed), h_loop_0, anchor_e

    def forward_extra_loop_step(
        self,
        h_loop: torch.Tensor,
        anchor_e: torch.Tensor,
        *,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Union[Cache, StaticBlockKVCache, RowSubsetKVCache]] = None,
        num_steps: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run `num_steps` extra loop passes from `(h_loop, anchor_e)` and return `(logits, next_h_loop)`."""
        normed, next_h_loop = self.model.forward_extra_loop_step(
            h_loop=h_loop,
            anchor_e=anchor_e,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            num_steps=num_steps,
        )
        return self.lm_head(normed), next_h_loop


def compute_backbone_fingerprint(model: SDARDLoopForCausalLM) -> Dict[str, object]:
    """Deterministic weight fingerprint of the frozen SDAR backbone (invariant to loop adapters/dtype).

    Hashes key backbone tensors cast to bf16 CPU bytes so the same upstream checkpoint
    (e.g. `JetLM/SDAR-1.7B-Chat` b4 vs `JetLM/SDAR-1.7B-Chat-b32`) always yields a unique,
    unfakeable `backbone_sha256` regardless of loop LoRA / Parcae fusion weights.
    """
    n_layers = int(model.config.num_hidden_layers)
    probe_names = [
        "model.embed_tokens.weight",
        "model.layers.0.self_attn.q_proj.weight",
        f"model.layers.{n_layers // 2}.mlp.gate_proj.weight",
        f"model.layers.{n_layers - 1}.mlp.down_proj.weight",
        "model.norm.weight",
        "lm_head.weight",
    ]
    named = dict(model.named_parameters())
    overall = hashlib.sha256()
    probe64 = hashlib.sha256()
    per_tensor: Dict[str, str] = {}
    for name in probe_names:
        if name not in named:
            continue
        t = named[name].detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        raw = t.view(torch.int16).numpy().tobytes()
        h = hashlib.sha256(raw).hexdigest()[:16]
        per_tensor[name] = h
        overall.update(name.encode("utf-8"))
        overall.update(raw)
        t64 = t[:64].contiguous() if t.ndim > 1 else t
        probe64.update(name.encode("utf-8"))
        probe64.update(t64.view(torch.int16).numpy().tobytes())
    return {
        "base_model_name_or_path": getattr(model.config, "base_model_name_or_path", None),
        "backbone_sha256": overall.hexdigest()[:24],
        "backbone_probe64_sha256": probe64.hexdigest()[:24],
        "tensor_sha256s": per_tensor,
    }


def verify_expected_backbone_sha256(provenance: Dict[str, object], expected: Optional[str]) -> None:
    """Raise RuntimeError unless `provenance` matches `expected` (full or probe64 SHA256)."""
    if not expected:
        return
    exp = expected.strip().lower()
    full_h = str(provenance.get("backbone_sha256") or "").lower()
    probe_h = str(provenance.get("backbone_probe64_sha256") or "").lower()
    if exp not in (full_h, probe_h):
        raise RuntimeError(
            f"Backbone SHA256 mismatch! Expected {exp!r}, but loaded model has "
            f"backbone_sha256={full_h!r}, backbone_probe64_sha256={probe_h!r} "
            f"(base_model_name_or_path={provenance.get('base_model_name_or_path')!r})."
        )


__all__ = [
    "ParcaeInputFusion",
    "SDARDLoopForCausalLM",
    "SDARDLoopModel",
    "SDARDLoopPreTrainedModel",
    "build_block_causal_mask",
    "build_dual_stream_block_diffusion_mask",
    "compute_backbone_fingerprint",
    "verify_expected_backbone_sha256",
]
