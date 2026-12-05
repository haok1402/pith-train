"""
Select the optional Hopper kernel for causal BF16 packed QKV attention.
"""

import torch

from pithtrain.kernels.arch import ARCH_MAJOR

__all__ = ["packed_attention_available", "packed_attention_supported", "packed_attention_fwd", "packed_attention_bwd"]


@torch.compiler.assume_constant_result
def packed_attention_available() -> bool:
    """
    Whether this device can dispatch to the optional Hopper packed attention provider.
    """
    if ARCH_MAJOR != 9:
        return False
    from pithtrain.kernels.packed_attention_sm90 import packed_attention_available_sm90
    return packed_attention_available_sm90()


def packed_attention_supported(qkv: torch.Tensor) -> bool:
    """
    Whether the SM90 backend supports contiguous BF16 packed BSHD with Dqk = Dv = 256.
    """
    if ARCH_MAJOR != 9 or not qkv.is_cuda or qkv.dtype != torch.bfloat16 or qkv.ndim != 4:
        return False
    batch, sequence, heads, width = qkv.shape
    if width != 3 * 256 or min(batch, sequence, heads) <= 0 or not qkv.is_contiguous() or qkv.storage_offset() % 8:
        return False
    return packed_attention_available()


def packed_attention_fwd(qkv: torch.Tensor, softmax_scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Return fresh BF16 BSHD output and FP32 (B, H, S) logsumexp for supported packed QKV.
    """
    if ARCH_MAJOR != 9:
        raise NotImplementedError("The packed attention kernel requires SM90")
    from pithtrain.kernels.packed_attention_sm90 import packed_attention_fwd_sm90
    return packed_attention_fwd_sm90(qkv, softmax_scale)


def packed_attention_bwd(qkv: torch.Tensor, out: torch.Tensor, lse: torch.Tensor, dout: torch.Tensor, softmax_scale: float) -> torch.Tensor:
    """
    Return a fresh packed BF16 gradient from supported QKV and their forward output and logsumexp.
    """
    if ARCH_MAJOR != 9:
        raise NotImplementedError("The packed attention kernel requires SM90")
    from pithtrain.kernels.packed_attention_sm90 import packed_attention_bwd_sm90
    return packed_attention_bwd_sm90(qkv, out, lse, dout, softmax_scale)
