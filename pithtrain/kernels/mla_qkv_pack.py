"""
Fused BF16 rotary embedding and QKV packing for dense MLA attention on Hopper.
"""

import torch

from pithtrain.kernels.arch import ARCH_MAJOR

__all__ = ["mla_qkv_pack_fwd"]


def mla_qkv_pack_fwd(query, key_value, key_tail, cos, sin):
    """
    Return contiguous BF16 (B, S, H, 768) concatenating Q, K and V in that order.
    Takes BF16 query (B, S, H, 256), key/value (B, S, H, 448), shared unrotated key tail
    (B, S, 1, 64), and BF16 cos/sin (1 or B, S, 64) with matching batch axes. Rotate
    the last 64 Q/K channels into split-half order with FP32 arithmetic. The SM90
    kernel requires 16-byte vector alignment; other layouts use PyTorch.
    """
    tensors = query, key_value, key_tail, cos, sin
    if ARCH_MAJOR == 9 and all(t.stride(-1) == 1 and t.data_ptr() % 16 == 0 and all(size == 1 or stride % 8 == 0 for size, stride in zip(t.shape[:-1], t.stride()[:-1], strict=True)) for t in tensors):
        from pithtrain.kernels.mla_qkv_pack_sm90 import mla_qkv_pack_fwd_sm90
        return mla_qkv_pack_fwd_sm90(*tensors)

    cos, sin = cos.unsqueeze(2).float(), sin.unsqueeze(2).float()
    cos_even, cos_odd = cos.chunk(2, dim=-1)
    sin_even, sin_odd = sin.chunk(2, dim=-1)

    def rotate(tail):
        even, odd = tail[..., ::2].float(), tail[..., 1::2].float()
        return torch.cat((even * cos_even - odd * sin_even, odd * cos_odd + even * sin_odd), dim=-1).to(tail.dtype)

    q_plain, q_tail = query.split((192, 64), dim=-1)
    k_plain, value = key_value.split((192, 256), dim=-1)
    return torch.cat((q_plain, rotate(q_tail), k_plain, rotate(key_tail).expand_as(q_tail), value), dim=-1)
