import torch

from pithtrain.kernels.arch import ARCH_MAJOR

__all__ = ["fp8_wgrad", "fp8_dense_supported", "fp8_wgrad_accumulation_supported"]


def fp8_dense_supported() -> bool:
    """
    Whether the SM90 dense FP8 training kernels are available.
    """
    return ARCH_MAJOR == 9


def fp8_wgrad_accumulation_supported() -> bool:
    """
    Whether the FP8 weight-gradient GEMM can accumulate directly into its FP32 output.
    """
    return ARCH_MAJOR == 10


def fp8_wgrad(grad: torch.Tensor, grad_scale: torch.Tensor, activation: torch.Tensor, activation_scale: torch.Tensor, out: torch.Tensor, accumulate: bool = False) -> None:
    """
    Overwrite row-major FP32 out (M, N) with the FP8 weight gradient grad @ activation.T.

    grad (M, K) and activation (N, K) are aligned row-major E4M3 matrices. grad_scale is FP32
    (M, ceil(K / 128)); activation_scale is FP32 (ceil(N / 128), ceil(K / 128)).
    On SM100, accumulate=True adds the product in place instead of overwriting out.
    """
    match ARCH_MAJOR:
        case 9:
            assert not accumulate
            from pithtrain.kernels.fp8_wgrad_sm90 import fp8_wgrad_sm90
            fp8_wgrad_sm90(grad, grad_scale, activation, activation_scale, out)
        case 10:
            from pithtrain.kernels.fp8_wgrad_sm100 import fp8_wgrad_sm100
            fp8_wgrad_sm100(grad, grad_scale, activation, activation_scale, out, accumulate)
        case _:
            raise NotImplementedError(f"PithTrain supports SM90 and SM100, got {ARCH_MAJOR}.x")
