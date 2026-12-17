"""Configuration for SDAR + dLoop (Prelude-Loop-Coda recurrent latent refinement)."""

from __future__ import annotations

from transformers.configuration_utils import PretrainedConfig
from transformers.modeling_rope_utils import rope_config_validation


class SDARDLoopConfig(PretrainedConfig):
    """Configuration class for `SDARDLoopModel` and `SDARDLoopForCausalLM`.

    Defaults match `JetLM/SDAR-1.7B-Chat` (28-layer Qwen3-derived block-diffusion LM)
    augmented with dLoop Prelude-Loop-Coda partitioning and Parcae contractive input fusion.
    """

    model_type = "sdar_dloop"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 151936,
        hidden_size: int = 2048,
        intermediate_size: int = 6144,
        num_hidden_layers: int = 28,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 8,
        head_dim: int = 128,
        hidden_act: str = "silu",
        max_position_embeddings: int = 32768,
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-6,
        use_cache: bool = True,
        tie_word_embeddings: bool = False,
        rope_theta: float = 1000000.0,
        rope_scaling: dict | None = None,
        attention_bias: bool = False,
        use_sliding_window: bool = False,
        sliding_window: int | None = None,
        max_window_layers: int = 28,
        attention_dropout: float = 0.0,
        fuse_cross_entropy: bool = False,
        # dLoop + SDAR block-diffusion parameters
        loop_start: int = 14,
        loop_end: int = 20,
        max_extra_loops: int = 3,
        default_extra_loops: int = 0,
        block_length: int = 4,
        mask_token_id: int = 151669,
        loop_lora_rank: int = 0,
        loop_lora_alpha: float = 32.0,
        apply_lora_on_pass0: bool = False,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.use_sliding_window = use_sliding_window
        self.sliding_window = sliding_window
        self.max_window_layers = max_window_layers
        self.num_key_value_heads = (
            num_attention_heads if num_key_value_heads is None else num_key_value_heads
        )
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.fuse_cross_entropy = fuse_cross_entropy

        if not (0 <= loop_start < loop_end <= num_hidden_layers):
            raise ValueError(
                f"Expected 0 <= loop_start < loop_end <= num_hidden_layers, "
                f"got loop_start={loop_start}, loop_end={loop_end}, num_hidden_layers={num_hidden_layers}"
            )
        if max_extra_loops < 0:
            raise ValueError(f"max_extra_loops must be >= 0, got {max_extra_loops}")
        if default_extra_loops < 0:
            raise ValueError(f"default_extra_loops must be >= 0, got {default_extra_loops}")
        if block_length < 1:
            raise ValueError(f"block_length must be >= 1, got {block_length}")
        if loop_lora_rank < 0:
            raise ValueError(f"loop_lora_rank must be >= 0, got {loop_lora_rank}")

        self.loop_start = loop_start
        self.loop_end = loop_end
        self.max_extra_loops = max_extra_loops
        self.default_extra_loops = default_extra_loops
        self.block_length = block_length
        self.mask_token_id = mask_token_id
        self.loop_lora_rank = int(loop_lora_rank)
        self.loop_lora_alpha = float(loop_lora_alpha)
        self.apply_lora_on_pass0 = bool(apply_lora_on_pass0)

        if self.rope_scaling is not None and "type" in self.rope_scaling:
            self.rope_scaling["rope_type"] = self.rope_scaling["type"]
        rope_config_validation(self)

        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)

    @property
    def num_loop_layers(self) -> int:
        return self.loop_end - self.loop_start

    @classmethod
    def from_sdar_pretrained(cls, pretrained_model_name_or_path: str, **overrides) -> "SDARDLoopConfig":
        """Load an `SDARDLoopConfig` directly from an upstream `SDAR` checkpoint's `config.json`."""
        config_dict, kwargs = cls.get_config_dict(pretrained_model_name_or_path, **overrides)
        config_dict = dict(config_dict)
        config_dict.pop("auto_map", None)
        config_dict["model_type"] = cls.model_type
        # Default to standard cross entropy unless explicitly requested
        if "fuse_cross_entropy" not in overrides:
            config_dict["fuse_cross_entropy"] = False
        config_dict.update(overrides)
        return cls.from_dict(config_dict, **kwargs)


__all__ = ["SDARDLoopConfig"]
