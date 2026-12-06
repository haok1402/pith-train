"""
Check the compiled PithTrain operator against the pinned Delta-Matching package.
"""

import pytest
import torch

from pithtrain.kernels import delta_matching_supported
from pithtrain.operators.delta_matching import delta_matching_attn_func
from tests.kernels.cases import params, seed_of
from tests.kernels.common import randn


@pytest.mark.parametrize("case", params("delta_matching", lambda c: c["axes"]["kind"] == "dense"))
def test_delta_matching(case):
    axes = case["axes"]
    batch, sequence, heads, kv_heads, dim = (axes[k] for k in ("B", "Sq", "Hq", "Hkv", "D"))
    if not delta_matching_supported(dim, sequence):
        pytest.skip("requires the Delta-Matching package on Blackwell")
    from delta_matching.sm100.api_hd256 import dm_attn_func_hd256

    gen = torch.Generator(device="cuda").manual_seed(seed_of(case))
    q, k, v = (randn(gen, batch, sequence, h, dim).requires_grad_() for h in (heads, kv_heads, kv_heads))
    grad = randn(gen, batch, sequence, heads, dim)
    reference = dm_attn_func_hd256(q, k, v)
    expected = torch.autograd.grad(reference, (q, k, v), grad)
    output = torch.compile(delta_matching_attn_func, fullgraph=True)(q, k, v)
    actual = torch.autograd.grad(output, (q, k, v), grad)
    torch.testing.assert_close(output, reference, rtol=0, atol=0)
    for observed, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(observed, want, rtol=0, atol=0)
