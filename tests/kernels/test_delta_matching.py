"""
Matched FP8 attention against an FP32 reference at the Qwen3.5 MoE 4K training shapes.
"""

import pytest
import torch

from pithtrain.kernels import (
    delta_matching_bwd,
    delta_matching_fwd,
    fp8_dense_scale_packing_supported,
)
from pithtrain.operators.delta_matching import delta_matching_attn_func
from tests.kernels.cases import params, seed_of
from tests.kernels.common import flash_attn_memoize_reference, randn, rel_l2


def is_qwen35_4k(case):
    axes = case["axes"]
    return (
        case["model"] in ("qwen3.5-35b-a3b", "qwen3.5-122b-a10b")
        and axes["kind"] == "dense"
        and axes["Sq"] == 4096
    )


@pytest.mark.parametrize("case", params("delta_matching", is_qwen35_4k))
def test_delta_matching(case, monkeypatch):
    pytest.importorskip("delta_matching")
    if fp8_dense_scale_packing_supported():
        from delta_matching.sm100 import launch_cache_sm100

        def replay(*args, **kwargs):
            pytest.fail("Delta-Matching backward entered the host replay verifier")

        monkeypatch.setattr(launch_cache_sm100, "call", replay)
    axes = case["axes"]
    batch, sequence, dim = (axes[key] for key in ("B", "Sq", "D"))
    heads, kv_heads = axes["Hq"], axes["Hkv"]
    rng = torch.Generator(device="cuda").manual_seed(seed_of(case))
    q, k, v = [
        randn(rng, batch, sequence, count, dim).requires_grad_()
        for count in (heads, kv_heads, kv_heads)
    ]
    grad = randn(rng, batch, heads, sequence, dim).transpose(1, 2)
    result, *state = delta_matching_fwd(q, k, v)
    actual = (result, *delta_matching_bwd(grad, tuple(state)))

    compiled = torch.compile(delta_matching_attn_func, backend="aot_eager", fullgraph=True)
    output = compiled(q, k, v)
    for i, (found, expected) in enumerate(
        zip((output, *torch.autograd.grad(output, (q, k, v), grad)), actual, strict=True)
    ):
        # SM90's FP32 GQA reduction can accumulate query heads in different orders.
        folded_kv = i >= 2 and dim == 256 and heads // kv_heads in (8, 16)
        torch.testing.assert_close(
            found, expected, rtol=0.008 if folded_kv else 0, atol=1e-5 if folded_kv else 0
        )

    refs = [
        flash_attn_memoize_reference(
            q[b].detach(), k[b].detach(), v[b].detach(), dim**-0.5, True, dout=grad[b]
        )
        for b in range(batch)
    ]
    for name, found, bound in zip(("out", "dq", "dk", "dv"), actual, (0.08, 0.12, 0.12, 0.08)):
        expected = torch.stack([ref[name] for ref in refs])
        assert found.dtype == torch.bfloat16 and found.shape == expected.shape
        assert (error := rel_l2(found, expected)) < bound, f"{name}: {error:.5f}"
