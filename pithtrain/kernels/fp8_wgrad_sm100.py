import deep_gemm

__all__ = ["fp8_wgrad_sm100"]


def fp8_wgrad_sm100(grad, grad_scale, activation, activation_scale, out, accumulate):
    """
    Run the Blackwell FP8 wgrad GEMM directly into an FP32 buffer.
    """
    deep_gemm.fp8_fp4_gemm_nt((grad, grad_scale), (activation, activation_scale), out, c=out if accumulate else None)
