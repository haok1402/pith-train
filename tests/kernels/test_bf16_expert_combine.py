"""Check fixed-order BF16 expert aggregation and both gradients at training shapes."""

import pytest
import torch

from pithtrain.kernels import (
    bf16_expert_combine_bwd,
    bf16_expert_combine_fwd,
    bf16_expert_combine_supported,
)
from tests.kernels.cases import params, seed_of
from tests.kernels.common import randn, rel_l2


@pytest.mark.parametrize("case", params("bf16_expert_combine"))
@pytest.mark.parametrize("weight_dtype", (torch.float32, torch.bfloat16))
def test_bf16_expert_combine(case, weight_dtype):
    axes = case["axes"]
    tokens, hidden, topk = (axes[key] for key in ("T", "hidden", "top_k"))
    assert bf16_expert_combine_supported(hidden)
    gen = torch.Generator(device="cuda").manual_seed(seed_of(case))
    routes = torch.randint(axes["num_experts"], (tokens * topk,), device="cuda", generator=gen)
    slots = routes.argsort(stable=True)
    inverse = slots.argsort().view(tokens, topk)
    outputs, residual, grad = (
        randn(gen, tokens * topk, hidden),
        randn(gen, tokens, hidden),
        randn(gen, tokens, hidden),
    )
    weights = randn(gen, tokens, topk).float().softmax(dim=-1).to(weight_dtype)

    actual = bf16_expert_combine_fwd(outputs, inverse, weights, residual)
    repeated = bf16_expert_combine_fwd(outputs, inverse, weights, residual)
    torch.testing.assert_close(actual, repeated, rtol=0, atol=0)
    products = (outputs[inverse].float() * weights.float().unsqueeze(-1)).bfloat16()
    # Match the kernel's slot order because a parallel sum can round differently.
    total = torch.zeros_like(residual, dtype=torch.float32)
    for product in products.unbind(dim=1):
        total += product
    expected = residual + total.bfloat16()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    expert_grad, weight_grad = bf16_expert_combine_bwd(outputs, slots, weights, grad)
    expert_repeat, weight_repeat = bf16_expert_combine_bwd(outputs, slots, weights, grad)
    torch.testing.assert_close(expert_grad, expert_repeat, rtol=0, atol=0)
    torch.testing.assert_close(weight_grad, weight_repeat, rtol=0, atol=0)
    token_grad = grad[slots // topk].float()
    expected_expert = (token_grad * weights.flatten()[slots, None].float()).bfloat16()
    expected_weight = (token_grad * outputs.float()).sum(-1)[inverse].to(weight_dtype)
    torch.testing.assert_close(expert_grad, expected_expert, rtol=0, atol=0)
    assert rel_l2(weight_grad, expected_weight) < (3e-6 if weight_dtype == torch.float32 else 3e-3)
