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
        flags = import_module("flash_attn_3.flash_attn_config").CONFIG["build_flags"]
        if flags["FLASHATTENTION_DISABLE_BACKWARD"] or flags["FLASHATTENTION_DISABLE_HDIM256"]:
            return False
        import_module("flash_attn_3._C")
        ops = torch.ops.flash_attn_3
        fwd_args = {arg.name for arg in ops.fwd.default._schema.arguments}
        bwd_args = {arg.name for arg in ops.bwd.default._schema.arguments}
    except (ImportError, OSError, AttributeError, KeyError):
        return False
    return {"softmax_scale", "is_causal", "num_splits"} <= fwd_args and {"dq", "dk", "dv", "softmax_scale", "is_causal"} <= bwd_args


def packed_attention_fwd_sm90(qkv: torch.Tensor, softmax_scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    q, k, v = qkv.split(256, dim=-1)
    outputs = torch.ops.flash_attn_3.fwd(q, k, v, softmax_scale=softmax_scale, is_causal=True, num_splits=1)
    return outputs[0], outputs[1]


def packed_attention_bwd_sm90(qkv: torch.Tensor, out: torch.Tensor, lse: torch.Tensor, dout: torch.Tensor, softmax_scale: float) -> torch.Tensor:
    dout = dout.contiguous()
    # TMA requires a 16-byte-aligned address, even for contiguous views.
    if dout.data_ptr() % 16:
        dout = dout.clone()
    q, k, v = qkv.split(256, dim=-1)
    dqkv = torch.empty_like(qkv)
    dq, dk, dv = dqkv.split(256, dim=-1)
    torch.ops.flash_attn_3.bwd(dout, q, k, v, out, lse, dq=dq, dk=dk, dv=dv, softmax_scale=softmax_scale, is_causal=True)
    return dqkv
