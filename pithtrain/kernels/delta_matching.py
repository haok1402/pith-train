"""
Dispatch the Delta-Matching attention used by the Qwen3.5 MoE training recipes.
"""

import torch

from pithtrain.kernels.arch import ARCH_MAJOR

__all__ = ["delta_matching_fwd", "delta_matching_bwd"]


def delta_matching_fwd(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """
    Causal SM90 attention with BF16 BSHD inputs, grouped query heads and head dim 128 or 256.
    Returns BF16 BSHD output, then E4M3 Q/K/V and FP32 block scales, E4M3 K/Q transposes,
    and FP32 (batch, query_heads, sequence) logsumexp for the matched backward. The sequence
    length is a multiple of 256 for head dim 128 or 128 for head dim 256.
    """
    match ARCH_MAJOR:
        case 9:
            from pithtrain.kernels.delta_matching_sm90 import delta_matching_fwd_sm90
            return delta_matching_fwd_sm90(query, key, value)
        case 10:
            raise NotImplementedError("This Delta-Matching integration requires SM90")
        case _:
            raise NotImplementedError(f"PithTrain supports SM90 and SM100, got {ARCH_MAJOR}.x")


def delta_matching_bwd(grad_out: torch.Tensor, state: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    SM90 matched causal backward. Consumes BF16 BSHD output gradient and the FP8 operands,
    scales, transposes and logsumexp from delta_matching_fwd. Returns BF16 BSHD dQ, dK and dV
    with grouped dK and dV reduced over the query heads in each group.
    """
    match ARCH_MAJOR:
        case 9:
            from pithtrain.kernels.delta_matching_sm90 import delta_matching_bwd_sm90
            return delta_matching_bwd_sm90(grad_out, state)
        case 10:
            raise NotImplementedError("This Delta-Matching integration requires SM90")
        case _:
            raise NotImplementedError(f"PithTrain supports SM90 and SM100, got {ARCH_MAJOR}.x")
