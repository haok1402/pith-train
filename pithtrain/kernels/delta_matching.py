"""
Causal FP8 Delta-Matching through the native SM90 library.
"""

from types import SimpleNamespace

import torch

from pithtrain.kernels.arch import ARCH_MAJOR

__all__ = ["delta_matching_fwd", "delta_matching_bwd", "delta_matching_supported"]


def delta_matching_supported() -> bool:
    """
    Whether this device supports the native SM90 Delta-Matching path.
    """
    return ARCH_MAJOR == 9


def delta_matching_fwd(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float) -> tuple[torch.Tensor, ...]:
    """
    Run causal self-attention on BF16 BSHD tensors, with any divisible GQA grouping and head
    dimension 128 or 256. Sequence must be a multiple of 256 or 128, respectively, and scale must
    be head_dim ** -0.5. Return contiguous BF16 output followed by the FP8 operands, FP32 scales,
    transposed FP8 Q and K twins, and FP32 log-sum-exp for matched backward. SM90 only.
    """
    if not delta_matching_supported():
        raise NotImplementedError(f"Delta-Matching requires SM90, got compute capability {ARCH_MAJOR}.x")
    from delta_matching.attn import _DMAttn, _check_inputs

    q, k, v = (tensor.transpose(1, 2) for tensor in (query, key, value))
    _check_inputs(q, k, v, True, scale, "matched")
    ctx = torch.autograd.function.FunctionCtx()
    with torch.cuda.device(query.device):
        output = _DMAttn._forward(ctx, q, k, v, True, "matched")
    q8, qs, k8, ks, v8, vs, kt, qt, _, lse = ctx.to_save
    return output, q8, qs, k8, ks, v8, vs, kt, qt, lse


def delta_matching_bwd(grad: torch.Tensor, state: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Take a BF16 BSHD output gradient and the saved FP8 state from delta_matching_fwd. Compute
    the matched softmax correction and return BF16 BSHD gradients for Q, K and V, with K and V
    folded to the original KV head count. SM90 only.
    """
    if not delta_matching_supported():
        raise NotImplementedError(f"Delta-Matching requires SM90, got compute capability {ARCH_MAJOR}.x")
    from delta_matching.attn import _DMAttn

    batch, sequence, heads, dim = grad.shape
    *operands, lse = state
    ctx = SimpleNamespace(
        dims=(batch, heads, sequence, dim), hk=state[2].shape[0] // batch,
        causal=True, delta_mode="matched", saved_tensors=(*operands, None, lse),
    )
    with torch.cuda.device(grad.device):
        dq, dk, dv, _, _ = _DMAttn._backward(ctx, grad)
    return dq.transpose(1, 2), dk.transpose(1, 2), dv.transpose(1, 2)
