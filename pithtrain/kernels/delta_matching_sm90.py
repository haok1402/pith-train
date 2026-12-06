"""
Adapt the pinned Delta-Matching SM90 package's training kernels to PithTrain's saved tensors.
"""

import torch

__all__ = ["delta_matching_fwd_sm90", "delta_matching_bwd_sm90"]


def bshd(operand: torch.Tensor, batch: int, heads: int) -> torch.Tensor:
    """
    View head-major E4M3 storage in the extension's BSHD interface.
    """
    return operand.unflatten(0, (batch, heads)).transpose(1, 2)


def delta_matching_fwd_sm90(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """
    Quantize causal BF16 BSHD Q/K/V, launch attention and return its backward state.
    """
    from delta_matching.attn import _ops_gt, _refuse_bf16dp
    from delta_matching.core import _check_hd, _check_inputs, blocks
    from delta_matching.producers import quant_qkv_m17

    batch, sequence, heads, dim = query.shape
    kv_heads = key.size(2)
    q, k, v = query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
    _check_inputs(q, k, v, True, None, "matched")
    ops = _ops_gt()
    _refuse_bf16dp(ops)
    _check_hd(dim, ops)
    with torch.cuda.device(query.device):
        q8, qs, k8, ks, v8, vs, kt, qt = quant_qkv_m17(q, k, v, want_qt=True, blocks=blocks(dim))
        output, lse = ops.fwd_fp8(bshd(q8, batch, heads), bshd(k8, batch, kv_heads), bshd(v8, batch, kv_heads), qs.view(batch, heads, -1), ks.view(batch, kv_heads, -1), vs.view(batch, kv_heads, -1), dim**-0.5, True)
    return output, q8, qs, k8, ks, v8, vs, kt, qt, lse.view(batch, heads, sequence)


def delta_matching_bwd_sm90(grad_out: torch.Tensor, state: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Use the saved SM90 operands to compute matched dQ and the grouped dK/dV.
    """
    from delta_matching.attn import _ops_gt
    from delta_matching.core import _matched_delta_inkernel, blocks
    from delta_matching.producers import doq_m17
    from delta_matching.split import _bwd_by_head_groups, _bwd_heads_per_call

    batch, sequence, heads, dim = grad_out.shape
    q8, qs, k8, ks, v8, vs, kt, qt, lse = state
    kv_heads = k8.size(0) // batch
    repeats = heads // kv_heads
    fold_gqa = dim == 256 and repeats in (8, 16)
    ops = _ops_gt()
    with torch.cuda.device(grad_out.device):
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        do8, dos, stale_delta, dot = doq_m17(grad_out, None, heads, blocks(dim)[0], want_delta=False, want_twin=True)
        heads_per_call = _bwd_heads_per_call(batch, heads, kv_heads, repeats, sequence)
        delta = None
        if heads_per_call == heads:
            delta = _matched_delta_inkernel(q8, qs, k8, ks, v8, vs, do8, dos, kt, lse.view(batch * heads, sequence), heads, sequence, dim, causal=True, Hk=kv_heads).view(batch, heads, sequence)
        operands = (bshd(do8, batch, heads), bshd(q8, batch, heads), bshd(k8, batch, kv_heads), bshd(v8, batch, kv_heads), lse, delta, kt.view(batch, kv_heads, dim, sequence), qt.view(batch, heads, dim, sequence), dot.view(batch, heads, dim, sequence), qs.view(batch, heads, -1), ks.view(batch, kv_heads, -1), vs.view(batch, kv_heads, -1), dos.view(batch, heads, -1))
        if heads_per_call == heads:
            if fold_gqa:
                dq, dk, dv = ops.bwd_fp8_t_gqa(*operands, dim**-0.5, True)
                # The extension stacks K and V. Custom-op outputs need separate storages.
                return dq, dk.clone().transpose(1, 2), dv.transpose(1, 2)
            dq, dk, dv = ops.bwd_fp8_t(*operands, dim**-0.5, True)
        else:
            dq, dk, dv = _bwd_by_head_groups(ops, operands, dim**-0.5, batch, heads, kv_heads, repeats, sequence, dim, heads_per_call, matched_delta=True)
        if repeats > 1:
            dk, dv = (tensor.unflatten(2, (kv_heads, repeats)).sum(3) for tensor in (dk, dv))
            if fold_gqa:
                dk, dv = (tensor.transpose(1, 2).contiguous().transpose(1, 2) for tensor in (dk, dv))
    return dq, dk, dv
