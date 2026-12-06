"""
Matched FP8 causal attention backed by the Delta-Matching package.
"""

from importlib.util import find_spec

import torch

from pithtrain.kernels.arch import ARCH_MAJOR

__all__ = ["delta_matching_supported", "delta_matching_fwd", "delta_matching_bwd"]


def delta_matching_supported(head_dim: int, sequence: int) -> bool:
    """
    Whether the installed backend supports equal-length causal attention at this head dimension
    and sequence length.
    """
    return ARCH_MAJOR == 10 and head_dim == 256 and sequence > 0 and sequence % 128 == 0 and find_spec("delta_matching") is not None


def delta_matching_fwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """
    Run causal Delta-Matching for BF16 BSHD Q, K and V with D=256 on SM100. K and V have the same
    geometry and their head count divides Q's. S must be divisible by 128. Return contiguous BF16
    O, FP32 LSE (B, Hq, S), and the E4M3 Q, K and V with FP32 scales (B, H, S / 32).
    """
    match ARCH_MAJOR:
        case 10:
            from pithtrain.kernels.delta_matching_sm100 import delta_matching_fwd_sm100
            return delta_matching_fwd_sm100(q, k, v)
        case _:
            raise NotImplementedError(f"Delta-Matching requires SM100, got SM{ARCH_MAJOR}x")


def delta_matching_bwd(grad: torch.Tensor, lse: torch.Tensor, q8: torch.Tensor, qs: torch.Tensor, k8: torch.Tensor, ks: torch.Tensor, v8: torch.Tensor, vs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Run matched backward on SM100 from a BF16 BSHD output gradient and the saved forward state.
    Return contiguous BF16 dQ, dK and dV, with each gradient in the corresponding input shape.
    """
    match ARCH_MAJOR:
        case 10:
            from pithtrain.kernels.delta_matching_sm100 import delta_matching_bwd_sm100
            return delta_matching_bwd_sm100(grad, lse, q8, qs, k8, ks, v8, vs)
        case _:
            raise NotImplementedError(f"Delta-Matching requires SM100, got SM{ARCH_MAJOR}x")
