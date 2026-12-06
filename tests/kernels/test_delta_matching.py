"""
The compiled training operator matches native SM100 Delta-Matching at the MoE recipe shapes.
"""

import pytest
import torch

from pithtrain.kernels import delta_matching_supported
from pithtrain.operators.delta_matching import delta_matching_attn_func
from tests.kernels.cases import params, seed_of
from tests.kernels.common import randn


@pytest.mark.parametrize("case", params("delta_matching"))
def test_delta_matching(case):
    axes = case["axes"]
    batch, sequence, heads, kv_heads, dim = (
        axes[name] for name in ("B", "Sq", "Hq", "Hkv", "D")
    )
    if not delta_matching_supported(dim, sequence):
        pytest.skip("requires the SM100 Delta-Matching kernel")

    pytest.importorskip("delta_matching.sm100.attention")
    from delta_matching.sm100.attention import dm_attn_func

    gen = torch.Generator(device="cuda").manual_seed(seed_of(case))
    q, k, v = (
        randn(gen, batch, sequence, count, dim).requires_grad_()
        for count in (heads, kv_heads, kv_heads)
    )
    dout = randn(gen, batch, sequence, heads, dim)
    compiled = torch.compile(delta_matching_attn_func, fullgraph=True)
    actual = compiled(q, k, v)
    expected = dm_attn_func(q, k, v, causal=True)
    assert torch.equal(actual, expected)
    for received, reference in zip(
        torch.autograd.grad(actual, (q, k, v), dout),
        torch.autograd.grad(expected, (q, k, v), dout),
        strict=True,
    ):
        assert torch.equal(received, reference)
