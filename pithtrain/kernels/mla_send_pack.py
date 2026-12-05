"""
Copy projected GLM MLA slices directly to zigzag head-exchange slots.
"""

import torch

from pithtrain.kernels.arch import ARCH_MAJOR

__all__ = ["mla_send_pack_fwd", "mla_send_pack_rotary_fwd", "mla_send_pack_bwd"]


def align_rotary_coefficients(cos, sin, reference, batch, seq):
    if not all(
        coeff.shape in ((1, seq, 64), (batch, seq, 64)) and coeff.dtype == reference.dtype
        and coeff.device == reference.device and coeff.is_contiguous()
        for coeff in (cos, sin)
    ):
        raise ValueError("MLA send packing requires contiguous BF16 rotary coefficients on the payload device")
    if cos.data_ptr() % 16:
        cos = cos.clone()
    if sin.data_ptr() % 16:
        sin = sin.clone()
    return cos, sin


def mla_send_pack_fwd(query, kv, query_tail, key_tail, peers):
    """
    Pack contiguous CUDA BF16 MLA projections and rotated tails into peer-first QKV.
    The projected Q and KV widths are 256 and 448. The RoPE tails have width 64
    and K shares its tail across heads. A positive even sequence and a head
    count divisible by peers yield [peers, batch, 2, sequence / 2, heads / peers, 768].
    """
    if ARCH_MAJOR != 9:
        raise NotImplementedError("MLA send packing requires SM90")
    batch, seq, heads, dim = query.shape
    if peers < 2 or batch < 1 or seq < 2 or seq % 2 or heads < 1 or heads % peers or dim != 256:
        raise ValueError("MLA send packing requires even sequence and divisible heads with D256")
    if kv.shape != (batch, seq, heads, 448) or query_tail.shape != (batch, seq, heads, 64) or key_tail.shape != (batch, seq, 1, 64):
        raise ValueError("MLA send packing requires matching KV and rotated tails")
    if not query.is_cuda or not all(
        tensor.dtype == torch.bfloat16 and tensor.device == query.device and tensor.is_contiguous()
        and tensor.data_ptr() % 16 == 0 for tensor in (query, kv, query_tail, key_tail)
    ):
        raise ValueError("MLA send packing requires aligned contiguous BF16 CUDA inputs")
    from pithtrain.kernels.mla_send_pack_sm90 import mla_send_pack_fwd_sm90
    return mla_send_pack_fwd_sm90(query, kv, query_tail, key_tail, peers)


def mla_send_pack_rotary_fwd(query, kv, latent, cos, sin, peers):
    """
    Pack CUDA BF16 MLA projections into peer-first slots, rotating Q and shared K inline.
    Query, KV and latent are aligned contiguous with widths 256, 448 and 576.
    Cosine and sine are contiguous [1 or batch, sequence, 64] on the same device.
    Sequence is positive and even, and heads are divisible by peers.
    """
    if ARCH_MAJOR != 9:
        raise NotImplementedError("MLA send packing requires SM90")
    batch, seq, heads, dim = query.shape
    if peers < 2 or batch < 1 or seq < 2 or seq % 2 or heads < 1 or heads % peers or dim != 256:
        raise ValueError("MLA send packing requires even sequence and divisible heads with D256")
    if kv.shape != (batch, seq, heads, 448) or latent.shape != (batch, seq, 576):
        raise ValueError("MLA send packing requires matching KV and latent projections")
    if not query.is_cuda or not all(
        tensor.dtype == torch.bfloat16 and tensor.device == query.device and tensor.is_contiguous()
        and tensor.data_ptr() % 16 == 0 for tensor in (query, kv, latent)
    ):
        raise ValueError("MLA send packing requires aligned contiguous BF16 CUDA projections")
    cos, sin = align_rotary_coefficients(cos, sin, query, batch, seq)
    from pithtrain.kernels.mla_send_pack_sm90 import mla_send_pack_rotary_fwd_sm90
    return mla_send_pack_rotary_fwd_sm90(query, kv, latent, cos, sin, peers)


def mla_send_pack_bwd(grad, cos, sin):
    """
    Write dQ and dKV projection gradients from a peer-first BF16 payload.
    The coefficients are contiguous BF16 [1 or batch, sequence, 64] on the
    payload's CUDA device. The caller reduces and unrotates the shared K tail.
    """
    if ARCH_MAJOR != 9:
        raise NotImplementedError("MLA send packing requires SM90")
    peers, batch, halves, block, local_heads, width = grad.shape
    if peers < 2 or batch < 1 or halves != 2 or block < 1 or local_heads < 1 or width != 768 or not grad.is_cuda or grad.dtype != torch.bfloat16:
        raise ValueError("MLA send adjoint requires BF16 CUDA peer-first QKV gradients")
    cos, sin = align_rotary_coefficients(cos, sin, grad, batch, 2 * block)
    grad = grad.contiguous()
    if grad.data_ptr() % 16:
        grad = grad.clone()
    from pithtrain.kernels.mla_send_pack_sm90 import mla_send_pack_bwd_sm90
    return mla_send_pack_bwd_sm90(grad, cos, sin)
