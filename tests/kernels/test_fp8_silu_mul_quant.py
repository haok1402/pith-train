"""
The fused SiLU-mul + FP8 quantizations at the fp8_silu_mul_quant cases, against float64.
"""

import pytest
import torch

from pithtrain.kernels import (
    fp8_silu_mul_gu_bwd,
    fp8_silu_mul_gu_bwd_wgrad,
    fp8_silu_mul_gu_bwd_wgrad_supported,
    fp8_silu_mul_gu_fwd,
)
from tests.kernels.cases import params, seed_of
from tests.kernels.common import (
    FP8,
    assert_fp8_equal,
    assert_scale_equal,
    check_fp8_expert_activation,
    randn,
)


@pytest.fixture(autouse=True)
def no_tf32():
    """
    Disable TF32 and empty the allocator cache around each test.
    """
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.empty_cache()
    yield
    torch.backends.cuda.matmul.allow_tf32 = previous
    torch.cuda.empty_cache()


@pytest.mark.parametrize("case", params("fp8_silu_mul_quant", keep=lambda c: FP8(c) and c["axes"]["act"] != "clamped_swiglu"))  # fmt: skip
def test_fp8_silu_mul_quant(case: dict) -> None:
    check_fp8_expert_activation(case)


@pytest.mark.parametrize(
    "case",
    params(
        "fp8_silu_mul_quant",
        keep=lambda c: (
            c["model"] in ("qwen3.5-35b-a3b", "qwen3.5-122b-a10b")
            and c["axes"]["ep"] in (4, 8, 16)
            and c["axes"]["T"] in (4096, 16384)
            and c["axes"]["routing"] in ("lognormal", "balanced")
        ),
    ),
)
def test_swiglu_single_layout(case):
    axes = case["axes"]
    rng = torch.Generator(device="cuda").manual_seed(seed_of(case))
    gu = randn(rng, axes["fp8_rows"], 2 * axes["inter"])
    counts = [(count + 127) // 128 * 128 for count in axes["group_sizes"]]
    offsets = torch.tensor(counts, device="cuda").cumsum(0, dtype=torch.int32)
    both = fp8_silu_mul_gu_fwd(gu, offsets)
    rowwise = fp8_silu_mul_gu_fwd(gu, offsets, layout="rowwise")
    kmajor = fp8_silu_mul_gu_fwd(gu, offsets, layout="kmajor")
    assert rowwise[2:] == kmajor[:2] == (None, None)
    assert_fp8_equal(rowwise[0], both[0], "rowwise")
    assert_scale_equal(rowwise[1], both[1], "rowwise scales")
    assert_fp8_equal(kmajor[2], both[2], "K-major")
    assert_scale_equal(kmajor[3], both[3], "K-major scales")

    if fp8_silu_mul_gu_bwd_wgrad_supported(axes["inter"]):
        dh = randn(rng, axes["fp8_rows"], axes["inter"])
        grads = fp8_silu_mul_gu_bwd(dh, gu, offsets)
        fused_grads, fused_h = fp8_silu_mul_gu_bwd_wgrad(dh, gu, offsets)
        for i in (0, 2):
            assert_fp8_equal(fused_grads[i], grads[i], "SwiGLU gradient")
            assert_scale_equal(fused_grads[i + 1], grads[i + 1], "SwiGLU gradient scales")
        assert_fp8_equal(fused_h[0], kmajor[2], "SwiGLU wgrad activation")
        assert_scale_equal(fused_h[1], kmajor[3], "SwiGLU wgrad scales")
