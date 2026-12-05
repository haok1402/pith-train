"""Deterministic combine for BF16 expert-parallel output slots."""

import torch

from pithtrain.kernels import bf16_expert_combine_bwd, bf16_expert_combine_fwd

__all__ = ["combine_bf16_experts"]


@torch.library.custom_op("pithtrain::bf16_expert_combine_fwd", mutates_args=())
def _combine(
    outputs: torch.Tensor, inverse: torch.Tensor, weights: torch.Tensor, residual: torch.Tensor
) -> torch.Tensor:
    return bf16_expert_combine_fwd(outputs, inverse, weights, residual)


@_combine.register_fake
def _fake_combine(outputs, inverse, weights, residual):
    return torch.empty_like(residual)


@torch.library.custom_op("pithtrain::bf16_expert_combine_bwd", mutates_args=())
def _combine_backward(
    outputs: torch.Tensor, slots: torch.Tensor, weights: torch.Tensor, grad: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return bf16_expert_combine_bwd(outputs, slots, weights, grad)


@_combine_backward.register_fake
def _fake_combine_backward(outputs, slots, weights, grad):
    return torch.empty_like(outputs), torch.empty_like(weights)


class _CombineBF16Experts(torch.autograd.Function):
    @staticmethod
    def forward(ctx, outputs, slots, weights, residual):
        # EP returns each flattened top-k slot once, in expert order.
        rows = torch.arange(slots.numel(), device=slots.device, dtype=slots.dtype)
        inverse = torch.empty_like(slots).scatter_(0, slots, rows).view_as(weights)
        ctx.save_for_backward(outputs, slots, weights)
        return _combine(outputs, inverse, weights, residual)

    @staticmethod
    def backward(ctx, grad):
        outputs, slots, weights = ctx.saved_tensors
        grad_outputs, grad_weights = _combine_backward(outputs, slots, weights, grad)
        return grad_outputs, None, grad_weights, grad


def combine_bf16_experts(outputs, slots, weights, residual):
    """Aggregate the returned rows in a fixed top-k slot order and add the BF16 residual."""
    flat_residual = residual.view(-1, residual.size(-1))
    return _CombineBF16Experts.apply(outputs, slots, weights, flat_residual).view_as(residual)
