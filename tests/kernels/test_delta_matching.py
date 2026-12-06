"""
Compare the compiled adapter's output and gradients to the native SM90 package.
"""

import pytest
import torch

from pithtrain.kernels import delta_matching_bwd, delta_matching_fwd
from pithtrain.operators.delta_matching import delta_matching_attn_func
from tests.kernels.cases import params, seed_of
from tests.kernels.common import randn


@pytest.mark.parametrize("case", params("delta_matching"))
def test_delta_matching(case):
    dm = pytest.importorskip("delta_matching")
    axes = case["axes"]
    batch, sequence, dim = axes["B"], axes["Sq"], axes["D"]
    generator = torch.Generator(device="cuda").manual_seed(seed_of(case))
    q = randn(generator, batch, sequence, axes["Hq"], dim).requires_grad_()
    k = randn(generator, batch, sequence, axes["Hkv"], dim).requires_grad_()
    v = randn(generator, batch, sequence, axes["Hkv"], dim).requires_grad_()
    do = randn(generator, *q.shape)
    scale = dim**-0.5

    out, *state = delta_matching_fwd(q, k, v, scale)
    grads = delta_matching_bwd(do, state)
    ref = dm.dm_attn_func(q, k, v, causal=True)
    ref_grads = torch.autograd.grad(ref, (q, k, v), do)
    compiled = torch.compile(delta_matching_attn_func, fullgraph=True)(q, k, v, scale)
    compiled_grads = torch.autograd.grad(compiled, (q, k, v), do)

    for actual, optimized, expected in zip(
        (out, *grads), (compiled, *compiled_grads), (ref, *ref_grads), strict=True
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(optimized, expected, rtol=0, atol=0)
