"""
Compile-compatible matched FP8 causal attention.
"""

import torch

from pithtrain.kernels import delta_matching_bwd, delta_matching_fwd


@torch.library.custom_op(
    "pithtrain::delta_matching_attn_fwd",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.cudagraph_unsafe,),
)
def attention_fwd(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
) -> list[torch.Tensor]:
    return list(delta_matching_fwd(query, key, value))


@attention_fwd.register_fake
def fake_attention_fwd(query, key, value):
    batch, sequence, heads, _ = query.shape
    output = query.new_empty(query.shape)
    lse = query.new_empty((batch, heads, sequence), dtype=torch.float32)
    state = []
    for x in (query, key, value):
        state.append(x.new_empty(x.shape, dtype=torch.float8_e4m3fn))
        state.append(x.new_empty((batch, x.shape[2], sequence // 32), dtype=torch.float32))
    return [output, lse, *state]


@torch.library.custom_op(
    "pithtrain::delta_matching_attn_bwd",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.cudagraph_unsafe,),
)
def attention_bwd(
    grad: torch.Tensor, state: list[torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return delta_matching_bwd(grad, *state)


@attention_bwd.register_fake
def fake_attention_bwd(grad, state):
    _, q8, _, k8, _, v8, _ = state
    return tuple(grad.new_empty(x.shape) for x in (q8, k8, v8))


def setup_context(ctx, inputs, output):
    ctx.mark_non_differentiable(*output[1:])
    ctx.save_for_backward(*output[1:])


def backward(ctx, grads):
    return attention_bwd(grads[0], list(ctx.saved_tensors))


attention_fwd.register_autograd(backward, setup_context=setup_context)


def delta_matching_attn_func(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor):
    """
    Apply square causal attention with D256 matched backward to BF16 BSHD Q, K and V.
    """
    return attention_fwd(query, key, value)[0]
