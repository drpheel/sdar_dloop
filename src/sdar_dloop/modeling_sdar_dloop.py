"""SDAR + dLoop recurrent latent refinement model implementation.

Implements the Prelude-Loop-Coda architecture and Parcae contractive input fusion
from dLoop (arXiv:2611.26275) on top of the Qwen3-derived SDAR block-diffusion
backbone (`JetLM/SDAR-1.7B-Chat`, arXiv:2510.06303).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple, Union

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
        hidden_fp32 = hidden_states.to(torch.float32)
        variance = hidden_fp32.pow(2).mean(-1, keepdim=True)
        hidden_fp32 = hidden_fp32 * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight.float() * hidden_fp32).to(input_dtype)

    def extra_repr(self) -> str:
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class SDARMLP(nn.Module):
    """SwiGLU MLP matching `SDARMLP` parameter layout."""

    def __init__(self, config: SDARDLoopConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _LIGER_AVAILABLE and x.is_cuda:
            return self.down_proj(LigerSiLUMulFunction.apply(self.gate_proj(x), self.up_proj(x)))
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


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
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        input_shape = hidden_states.shape[:-1]
        bsz, q_len = input_shape
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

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
            if query_states.is_cuda:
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
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights, clean_kv


class SDARDecoderLayer(nn.Module):
    """Single Transformer block matching `SDARDecoderLayer` parameter names."""

    def __init__(self, config: SDARDLoopConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = SDARAttention(config=config, layer_idx=layer_idx)
        self.mlp = SDARMLP(config)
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
        )
        hidden_states = residual + attn_out

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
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
        elif getattr(module, "_is_parcae_proj", False):
            nn.init.eye_(module.weight)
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
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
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

        if not isinstance(past_key_values, (type(None), Cache)):
            raise ValueError("`past_key_values` must be a `Cache` instance or `None`.")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens,
                past_seen_tokens + inputs_embeds.shape[1],
                device=inputs_embeds.device,
            )

        if position_ids is None:
            if dual_stream_seq_len is not None:
                pos_single = torch.arange(dual_stream_seq_len, device=inputs_embeds.device)
                position_ids = torch.cat([pos_single, pos_single], dim=0).unsqueeze(0)
            else:
                position_ids = cache_position.unsqueeze(0)

        # Finalized/clean blocks always commit pass-0 KV states
        k_loops = 0 if store_kv else (
            self.config.default_extra_loops if num_extra_loops is None else int(num_extra_loops)
        )
        if k_loops < 0:
            raise ValueError(f"num_extra_loops must be >= 0, got {k_loops}")

        hidden_states = inputs_embeds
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

                for _ in range(k_loops):
                    x_loop = self.input_fusion(h_noisy, e_noisy)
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
                        )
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
        non_fusion_missing = missing - expected_fusion_keys
        if non_fusion_missing or unexpected:
            raise RuntimeError(
                f"Unexpected checkpoint key mismatch when loading {pretrained_model_name_or_path}: "
                f"non_fusion_missing={sorted(non_fusion_missing)}, unexpected={unexpected}"
            )
        if missing & expected_fusion_keys:
            # Base SDAR checkpoint had no Parcae fusion weights; guarantee exact 0.5H + 0.5E init
            model.model.input_fusion.reset_parameters()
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
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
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
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            cache_position=cache_position,
        )

        hidden_states = outputs.last_hidden_state
        if dual_stream_seq_len is not None:
            # Only the noisy half (`[L : 2L]`) predicts masked denoised tokens
            hidden_states = hidden_states[:, dual_stream_seq_len:, :]

        slice_indices = (
            slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        )
        hidden_states = hidden_states[:, slice_indices, :].contiguous()
        logits = self.lm_head(hidden_states)

        loss: Optional[torch.Tensor] = None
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


__all__ = [
    "ParcaeInputFusion",
    "SDARDLoopForCausalLM",
    "SDARDLoopModel",
    "SDARDLoopPreTrainedModel",
    "build_block_causal_mask",
    "build_dual_stream_block_diffusion_mask",
]
