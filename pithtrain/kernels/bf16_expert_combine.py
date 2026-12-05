"""
Fixed-order BF16 expert aggregation and its adjoint on Hopper.
"""

from pithtrain.kernels.arch import ARCH_MAJOR

__all__ = ["bf16_expert_combine_supported", "bf16_expert_combine_fwd", "bf16_expert_combine_bwd"]


def bf16_expert_combine_supported(hidden: int) -> bool:
    """
    Whether Hopper can combine the given positive hidden width in complete 1024-channel tiles.
    """
    return ARCH_MAJOR == 9 and hidden > 0 and hidden % 1024 == 0


def bf16_expert_combine_fwd(outputs, inverse, weights, residual):
    """
    Combine BF16 expert outputs (T*K, H) into a fresh BF16 residual (T, H).
    Inverse is the int64 expert row for each (T, K) token slot, and weights are FP32 or BF16.
    Each weighted contribution is rounded to BF16, summed in FP32 in slot order, then added to
    the BF16 residual after rounding the sum. Inputs have contiguous rows. SM90 only.
    """
    if ARCH_MAJOR != 9:
        raise NotImplementedError("The deterministic expert combine kernel requires SM90")
    from pithtrain.kernels.bf16_expert_combine_sm90 import bf16_expert_combine_fwd_sm90
    return bf16_expert_combine_fwd_sm90(outputs, inverse, weights, residual)


def bf16_expert_combine_bwd(outputs, slots, weights, grad):
    """
    Return fresh gradients for BF16 expert outputs (T*K, H) and FP32 or BF16 weights (T, K).
    Slots is the int64 flattened token slot of each expert row. Grad is BF16 (T, H).
    Take each output gradient in expert order and accumulate the weight dot products in FP32.
    Inputs have contiguous rows. SM90 only.
    """
    if ARCH_MAJOR != 9:
        raise NotImplementedError("The deterministic expert combine kernel requires SM90")
    from pithtrain.kernels.bf16_expert_combine_sm90 import bf16_expert_combine_bwd_sm90
    return bf16_expert_combine_bwd_sm90(outputs, slots, weights, grad)
