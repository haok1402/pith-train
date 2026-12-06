import torch

from pithtrain.kernels.arch import ARCH_MAJOR

__all__ = ["delta_matching_supported", "delta_matching_fwd", "delta_matching_bwd"]


def delta_matching_supported(head_dim: int, sequence_length: int) -> bool:
    """
    Whether the device supports dense Delta-Matching self-attention at this geometry.
    Requires SM100, head dim 256, and a positive sequence length divisible by 128.
    """
    return ARCH_MAJOR == 10 and head_dim == 256 and sequence_length > 0 and sequence_length % 128 == 0


def delta_matching_fwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """
    Causal SM100 FP8 attention from BF16 BSHD tensors with head dim 256. K and V have the same
    shape and number of heads, which divides Q's number of heads. Returns a new BF16 BSHD
    output and the state for delta_matching_bwd: FP32 LSE (B, Hq, S) followed by the E4M3
    codes of Q, K, and V and their FP32 scales (B, H, S / 32), interleaved in operand order.
    """
    match ARCH_MAJOR:
        case 10:
            from pithtrain.kernels.delta_matching_sm100 import delta_matching_fwd_sm100
            return delta_matching_fwd_sm100(q, k, v)
        case _:
            raise NotImplementedError(f"Delta-Matching D256 requires SM100, got compute capability {ARCH_MAJOR}.x")


def delta_matching_bwd(dout: torch.Tensor, state: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Return new BF16 BSHD dQ, dK, and dV from the BF16 output gradient and the forward state.
    SM100 only. The softmax correction uses the backward's own quantized products. The KV
    kernel accumulates all query heads in each group in FP32 before casting to BF16.
    """
    match ARCH_MAJOR:
        case 10:
            from pithtrain.kernels.delta_matching_sm100 import delta_matching_bwd_sm100
            return delta_matching_bwd_sm100(dout, state)
        case _:
            raise NotImplementedError(f"Delta-Matching D256 requires SM100, got compute capability {ARCH_MAJOR}.x")
