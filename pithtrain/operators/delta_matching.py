"""
Compile-compatible causal FP8 Delta-Matching attention.
"""

import torch

from pithtrain.kernels import delta_matching_bwd, delta_matching_fwd, delta_matching_fwd_fake


@torch.library.custom_op("pithtrain::delta_matching_attn_fwd", mutates_args=(), device_types="cuda")
def attention_fwd(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
) -> list[torch.Tensor]:
    return list(delta_matching_fwd(query, key, value))


@attention_fwd.register_fake
def fake_attention_fwd(query, key, value):
    return delta_matching_fwd_fake(query, key, value)


@torch.library.custom_op("pithtrain::delta_matching_attn_bwd", mutates_args=(), device_types="cuda")
def attention_bwd(
    grad_out: torch.Tensor, state: list[torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return delta_matching_bwd(grad_out, tuple(state))


@attention_bwd.register_fake
def fake_attention_bwd(grad_out, state):
    batch, sequence, heads, dim = grad_out.shape
    key = state[2]
    kv_heads = key.shape[2] if key.ndim == 4 else key.shape[0] // batch

    def grad(count):
        return grad_out.new_empty((batch, sequence, count, dim))

    if key.ndim == 3 and dim == 256 and heads // kv_heads in (8, 16):
        dk = grad_out.new_empty((batch, kv_heads, sequence, dim)).transpose(1, 2)
        return grad(heads), dk, torch.empty_like(dk)
    return grad(heads), grad(kv_heads), grad(kv_heads)


def setup_context(ctx, inputs, output):
    ctx.mark_non_differentiable(*output[1:])
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(*output[1:])


def backward(ctx, gradients):
    return attention_bwd(gradients[0], list(ctx.saved_tensors))


attention_fwd.register_autograd(backward, setup_context=setup_context)


def delta_matching_attn_func(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
) -> torch.Tensor:
    """
    Apply causal Delta-Matching FP8 attention to BF16 BSHD inputs.
    """
    return attention_fwd(query, key, value)[0]
