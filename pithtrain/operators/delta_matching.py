"""
Compile-compatible causal FP8 Delta-Matching attention.
"""

import torch

from pithtrain.kernels import delta_matching_bwd, delta_matching_fwd


@torch.library.custom_op("pithtrain::delta_matching_attn_fwd", mutates_args=(), device_types="cuda")
def attention_fwd(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
) -> list[torch.Tensor]:
    return list(delta_matching_fwd(query, key, value))


@attention_fwd.register_fake
def fake_attention_fwd(query, key, value):
    batch, sequence, heads, dim = query.shape
    kv_heads = key.shape[2]

    def codes(count):
        return query.new_empty((batch * count, sequence, dim), dtype=torch.float8_e4m3fn)

    def scales(count, rows):
        return query.new_empty((batch * count, sequence // rows), dtype=torch.float32)

    def transposed(count):
        return query.new_empty((batch * count, dim, sequence), dtype=torch.float8_e4m3fn)

    return [
        query.new_empty(query.shape),
        codes(heads),
        scales(heads, 16384 // dim),
        codes(kv_heads),
        scales(kv_heads, 8192 // dim),
        codes(kv_heads),
        scales(kv_heads, 8192 // dim),
        transposed(kv_heads),
        transposed(heads),
        query.new_empty((batch, heads, sequence), dtype=torch.float32),
    ]


@torch.library.custom_op("pithtrain::delta_matching_attn_bwd", mutates_args=(), device_types="cuda")
def attention_bwd(
    grad_out: torch.Tensor, state: list[torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return delta_matching_bwd(grad_out, tuple(state))


@attention_bwd.register_fake
def fake_attention_bwd(grad_out, state):
    batch, sequence, heads, dim = grad_out.shape
    kv_heads = state[2].shape[0] // batch

    def grad(count):
        return grad_out.new_empty((batch, sequence, count, dim))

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
    Apply causal Delta-Matching FP8 attention to BF16 BSHD inputs on Hopper.
    """
    return attention_fwd(query, key, value)[0]
