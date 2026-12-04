"""
Dense Qwen3.5 text tower, including checkpoints published as Qwen3.8-27B.
"""

import torch
from torch import nn
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

from pithtrain.contexts import distributed, training
from pithtrain.kernels import stage_compile_options
from pithtrain.models.qwen35_moe import (
    Qwen35MoeAttention,
    Qwen35MoeGatedDeltaNet,
    Qwen35MoeRMSNorm,
    Qwen35MoeTextStage,
)
from pithtrain.operators.cp_sequence import contiguous_to_zigzag, zigzag_to_contiguous
from pithtrain.operators.silu_mul import silu_mul

__all__ = ["Qwen35TextStage"]


class Qwen35MLP(nn.Module):
    """
    Apply the dense SwiGLU feed-forward network.
    """

    def __init__(self, config: Qwen3_5TextConfig) -> None:
        """
        Construct the gate, up, and down projections.
        """
        super().__init__()
        if config.hidden_act != "silu":
            raise ValueError(f"Unsupported Qwen3.5 MLP activation: {config.hidden_act}")
        self.gate_proj = training.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = training.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = training.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Project, gate, and reduce the hidden states.
        """
        quantized_x = training.Linear.quantize_input(x)
        gate = self.gate_proj(x, quantized_x)
        up = self.up_proj(x, quantized_x)
        return self.down_proj(silu_mul(gate, up))


class Qwen35DecoderLayer(nn.Module):
    """
    Run hybrid attention and a dense MLP in DualPipeV stages.
    """

    def __init__(self, config: Qwen3_5TextConfig, layer_idx: int) -> None:
        """
        Build the layer and identify its context-parallel layout transitions.
        """
        super().__init__()
        self.idx = layer_idx
        layer_types = config.layer_types
        layer_type = layer_types[layer_idx]
        self.is_linear = layer_type == "linear_attention"
        if self.is_linear:
            self.linear_attn = Qwen35MoeGatedDeltaNet(config, layer_idx)
        elif layer_type == "full_attention":
            self.self_attn = Qwen35MoeAttention(config)
        else:
            raise ValueError(f"Unsupported Qwen3.5 layer type: {layer_type}")
        self.mlp = Qwen35MLP(config)
        self.input_layernorm = Qwen35MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen35MoeRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        previous_is_linear = layer_idx > 0 and layer_types[layer_idx - 1] == "linear_attention"
        next_is_linear = (
            layer_idx + 1 < len(layer_types) and layer_types[layer_idx + 1] == "linear_attention"
        )
        sharded_linear = distributed.cp_size > 1 and self.is_linear
        self.to_contiguous = sharded_linear and not previous_is_linear
        self.to_zigzag = sharded_linear and not next_is_linear

    @torch.compile(fullgraph=True, options=stage_compile_options() or None)
    def forward_stage1(
        self,
        hidden_states: torch.Tensor,
        rotary_posemb: tuple[torch.Tensor, torch.Tensor],
        cu_seqlens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        """
        Apply attention and return the MLP input and residual.
        """
        if self.to_contiguous:
            hidden_states = zigzag_to_contiguous(hidden_states, distributed.cp_group)
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        if self.is_linear:
            hidden_states = self.linear_attn(hidden_states, cu_seqlens)
        else:
            hidden_states = self.self_attn(hidden_states, rotary_posemb, cu_seqlens)
        residual = residual + hidden_states
        return self.post_attention_layernorm(residual), residual, None

    def forward_stage3(
        self,
        gathered_tokens: torch.Tensor,
        expert_idxs: torch.Tensor | None = None,
        expand_idx: torch.Tensor | None = None,
        expert_counts: list[int] | None = None,
    ) -> torch.Tensor:
        """
        Apply the dense token-wise MLP.
        """
        return self.mlp(gathered_tokens)

    @torch.compile(fullgraph=True, options=stage_compile_options() or None)
    def forward_stage5(
        self,
        moe_outs: torch.Tensor,
        moe_local_idxs: torch.Tensor | None,
        topk_weight: torch.Tensor | None,
        residual: torch.Tensor,
    ) -> torch.Tensor:
        """
        Add the MLP output and restore the next layer's sequence layout.
        """
        hidden_states = residual + moe_outs
        if self.to_zigzag:
            hidden_states = contiguous_to_zigzag(hidden_states, distributed.cp_group)
        return hidden_states

    def reference_forward(
        self,
        hidden_states: torch.Tensor,
        rotary_posemb: tuple[torch.Tensor, torch.Tensor],
        cu_seqlens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Apply attention and the MLP outside the pipeline schedule.
        """
        if self.to_contiguous:
            hidden_states = zigzag_to_contiguous(hidden_states, distributed.cp_group)
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        if self.is_linear:
            hidden_states = self.linear_attn(hidden_states, cu_seqlens)
        else:
            hidden_states = self.self_attn(hidden_states, rotary_posemb, cu_seqlens)
        hidden_states = residual + hidden_states
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        if self.to_zigzag:
            hidden_states = contiguous_to_zigzag(hidden_states, distributed.cp_group)
        return hidden_states


class Qwen35TextStage(Qwen35MoeTextStage):
    """
    Reuse hybrid attention and pipeline plumbing; no routed or shared experts are created.
    """

    decoder_layer_class = Qwen35DecoderLayer
