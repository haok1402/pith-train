"""
Hopper FlashAttention backend with direct stores into packed QKV gradients.
"""

from functools import cache
from importlib import import_module

import torch

__all__ = ["packed_attention_available_sm90", "packed_attention_fwd_sm90", "packed_attention_bwd_sm90"]


@cache
def packed_attention_available_sm90() -> bool:
    try:
        import_module("flash_attn_3._C")
    except (ImportError, OSError):
        return False
    ops = torch.ops.flash_attn_3
    return hasattr(ops, "fwd") and hasattr(ops, "bwd")


def packed_attention_fwd_sm90(qkv: torch.Tensor, softmax_scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    q, k, v = qkv.split(256, dim=-1)
    outputs = torch.ops.flash_attn_3.fwd(q, k, v, softmax_scale=softmax_scale, is_causal=True, num_splits=1)
    return outputs[0], outputs[1]


def packed_attention_bwd_sm90(qkv: torch.Tensor, out: torch.Tensor, lse: torch.Tensor, dout: torch.Tensor, softmax_scale: float) -> torch.Tensor:
    q, k, v = qkv.split(256, dim=-1)
    dqkv = torch.empty_like(qkv)
    dq, dk, dv = dqkv.split(256, dim=-1)
    torch.ops.flash_attn_3.bwd(dout.contiguous(), q, k, v, out, lse, dq=dq, dk=dk, dv=dv, softmax_scale=softmax_scale, is_causal=True)
    return dqkv
