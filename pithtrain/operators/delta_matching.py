"""
Compile-compatible causal FP8 Delta-Matching attention.
"""

import torch

from pithtrain.kernels import delta_matching_bwd, delta_matching_fwd

__all__ = ["delta_matching_attn_func"]


@torch.library.custom_op("pithtrain::delta_matching_forward", mutates_args=(), device_types="cuda")
def attention_forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> list[torch.Tensor]:
    return list(delta_matching_fwd(q, k, v))


@attention_forward.register_fake
def fake_attention_forward(q, k, v):
    batch, sequence, heads, _ = q.shape
    output = [q.new_empty(q.shape), q.new_empty((batch, heads, sequence), dtype=torch.float32)]
    for operand in (q, k, v):
        output.append(operand.new_empty(operand.shape, dtype=torch.float8_e4m3fn))
        scales = (batch, operand.shape[2], sequence // 32)
        output.append(operand.new_empty(scales, dtype=torch.float32))
    return output


@torch.library.custom_op("pithtrain::delta_matching_backward", mutates_args=(), device_types="cuda")
def attention_backward(
    dout: torch.Tensor, state: list[torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return delta_matching_bwd(dout, tuple(state))


@attention_backward.register_fake
def fake_attention_backward(dout, state):
    return (
        dout.new_empty(dout.shape),
        dout.new_empty(state[3].shape),
        dout.new_empty(state[5].shape),
    )


def setup_context(ctx, inputs, output):
    ctx.mark_non_differentiable(*output[1:])
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(*output[1:])


def backward(ctx, gradients):
    dout = gradients[0]
    if dout is None:
        return None, None, None
    return attention_backward(dout, list(ctx.saved_tensors))


attention_forward.register_autograd(backward, setup_context=setup_context)


def delta_matching_attn_func(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """
    Run matched causal D256 attention on SM100, with BF16 BSHD inputs and output.
    """
    return attention_forward(q, k, v)[0]
