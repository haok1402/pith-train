"""
Causal FP8 Delta-Matching as a torch.compile-compatible training operator.
"""

import torch

from pithtrain.kernels import delta_matching_bwd, delta_matching_fwd

__all__ = ["delta_matching_attn_func"]


@torch.library.custom_op("pithtrain::delta_matching_attn_fwd", mutates_args=(), device_types="cuda")
def attention_fwd(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float
) -> list[torch.Tensor]:
    return list(delta_matching_fwd(query, key, value, scale))


@attention_fwd.register_fake
def fake_attention_fwd(query, key, value, scale):
    batch, sequence, heads, dim = query.shape
    kv_heads = key.shape[2]
    kv_rows = 8192 // dim

    def codes(nheads, rows, width):
        return query.new_empty((batch * nheads, rows, width), dtype=torch.float8_e4m3fn)

    def scales(nheads, block_rows):
        return query.new_empty((batch * nheads, sequence // block_rows), dtype=torch.float32)

    return [
        query.new_empty(query.shape),
        codes(heads, sequence, dim),
        scales(heads, 2 * kv_rows),
        codes(kv_heads, sequence, dim),
        scales(kv_heads, kv_rows),
        codes(kv_heads, sequence, dim),
        scales(kv_heads, kv_rows),
        codes(kv_heads, dim, sequence),
        codes(heads, dim, sequence),
        query.new_empty((batch, heads, sequence), dtype=torch.float32),
    ]


@torch.library.custom_op("pithtrain::delta_matching_attn_bwd", mutates_args=(), device_types="cuda")
def attention_bwd(
    grad: torch.Tensor, state: list[torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return delta_matching_bwd(grad, state)


@attention_bwd.register_fake
def fake_attention_bwd(grad, state):
    batch, sequence, heads, dim = grad.shape
    kv_heads = state[2].shape[0] // batch
    dq = grad.new_empty(grad.shape)
    if kv_heads == heads:
        return dq, grad.new_empty(grad.shape), grad.new_empty(grad.shape)
    shape = batch, kv_heads, sequence, dim
    return dq, grad.new_empty(shape).transpose(1, 2), grad.new_empty(shape).transpose(1, 2)


def setup_context(ctx, inputs, output):
    ctx.mark_non_differentiable(*output[1:])
    ctx.save_for_backward(*output[1:])


def backward(ctx, gradients):
    return (*attention_bwd(gradients[0], list(ctx.saved_tensors)), None)


attention_fwd.register_autograd(backward, setup_context=setup_context)


def delta_matching_attn_func(query, key, value, scale):
    """
    Run causal FP8 Delta-Matching on BF16 BSHD inputs and return the BF16 attention output.
    """
    return attention_fwd(query, key, value, scale)[0]
