"""Reduce GLM's expert-parallel output slots in token order."""

import torch


class CombineSlots(torch.autograd.Function):
    @staticmethod
    def forward(ctx, outputs, slots, weights, residual):
        # The EP combine returns all flattened top-k slots exactly once.
        rows = torch.arange(slots.numel(), device=slots.device, dtype=slots.dtype)
        slot_to_row = torch.empty_like(slots).scatter_(0, slots, rows)
        ordered = outputs[slot_to_row].view(*weights.shape, outputs.shape[-1])
        weighted = (ordered.float() * weights.unsqueeze(-1)).to(outputs.dtype)
        ctx.save_for_backward(outputs, slots, weights)
        return residual + weighted.sum(dim=1, dtype=torch.float32).to(outputs.dtype).view_as(residual)

    @staticmethod
    def backward(ctx, grad):
        outputs, slots, weights = ctx.saved_tensors
        grad_rows = grad.reshape(-1, grad.shape[-1])[slots // weights.shape[1]].float()
        weight_rows = weights.reshape(-1)[slots]
        grad_outputs = (grad_rows * weight_rows.unsqueeze(-1)).to(outputs.dtype)
        grad_weight_rows = (grad_rows * outputs.float()).sum(dim=-1).to(weights.dtype)
        grad_weights = torch.empty_like(weights).view(-1).scatter_(0, slots, grad_weight_rows)
        return grad_outputs, None, grad_weights.view_as(weights), grad


def combine_slots(
    outputs: torch.Tensor,
    slots: torch.Tensor,
    weights: torch.Tensor,
    residual: torch.Tensor,
) -> torch.Tensor:
    """Aggregate EP-returned BF16 expert slots with FP32 reduction."""
    return CombineSlots.apply(outputs, slots, weights, residual)
