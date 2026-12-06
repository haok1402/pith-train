"""
Delta-Matching D256 forward and backward on SM100.
"""

import torch
from delta_matching.sm100.api_hd256 import dm_fwd_hd256_from_bf16
from delta_matching.sm100.attention_bwd_hd256_sm100 import attention_bwd_hd256
from delta_matching.sm100.pass0_hd256 import dm_delta_hd256
from delta_matching.sm100.quant import quant_do_delta

__all__ = ["delta_matching_fwd_sm100", "delta_matching_bwd_sm100"]


def delta_matching_fwd_sm100(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """
    Return the output, LSE and the quantized inputs saved for matched backward.
    """
    o, lse, state = dm_fwd_hd256_from_bf16(q, k, v, causal=True)
    return o, lse, *state[:-1]


def delta_matching_bwd_sm100(grad: torch.Tensor, lse: torch.Tensor, q8: torch.Tensor, qs: torch.Tensor, k8: torch.Tensor, ks: torch.Tensor, v8: torch.Tensor, vs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute matched delta and use the D256 backward with in-kernel GQA reduction.
    """
    do8, dos, _ = quant_do_delta(grad.contiguous(), None)
    delta = dm_delta_hd256(q8, qs, k8, ks, v8, vs, do8, dos, lse, causal=True)
    return attention_bwd_hd256(q8, qs, k8, ks, v8, vs, do8, dos, lse, delta, causal=True)
