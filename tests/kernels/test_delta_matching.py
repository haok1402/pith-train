"""
Delta-Matching attention against FP32 at the Qwen3.5 training shapes.
"""

import pytest
import torch

from pithtrain.kernels import (
    delta_matching_bwd,
    delta_matching_bwd_prepare,
    delta_matching_fwd,
    delta_matching_supported,
)
from pithtrain.operators.delta_matching import delta_matching_attn_func
from tests.kernels.cases import params
from tests.kernels.common import flash_attn_memoize_reference


FP32_BOUNDS = (0.08, 0.12, 0.12, 0.08)


def attention_inputs(dim, num_heads, num_key_heads, sequence, batch=1):
    generator = torch.Generator(device="cuda").manual_seed(17)

    def sample(heads):
        return torch.randn(
            (batch, sequence, heads, dim),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )

    return sample(num_heads), sample(num_key_heads), sample(num_key_heads), sample(num_heads)


def require_delta_matching(query, key, value):
    if not delta_matching_supported(query, key, value):
        pytest.skip("Delta-Matching requires SM90")


def run_attention(query, key, value, grad_output):
    scale = query.shape[-1] ** -0.5
    out, *state = delta_matching_fwd(query, key, value, scale)
    backward_state = delta_matching_bwd_prepare(grad_output, tuple(state))
    gradients = delta_matching_bwd(grad_output, tuple(state), backward_state, scale)
    return out, *gradients


def fp32_attention(query, key, value, grad_output):
    query, key, value = (
        tensor.transpose(1, 2).float().requires_grad_() for tensor in (query, key, value)
    )
    repeats = query.shape[1] // key.shape[1]
    scores = query @ key.repeat_interleave(repeats, dim=1).transpose(-1, -2)
    scores = scores * (query.shape[-1] ** -0.5)
    mask = torch.ones(scores.shape[-2:], dtype=torch.bool, device=scores.device).tril()
    out = scores.masked_fill(~mask, -torch.inf).softmax(-1) @ value.repeat_interleave(
        repeats, dim=1
    )
    gradients = torch.autograd.grad(out, (query, key, value), grad_output.transpose(1, 2).float())
    return tuple(tensor.transpose(1, 2) for tensor in (out, *gradients))


def relative_error(actual, expected):
    actual, expected = actual.float(), expected.float()
    return ((actual - expected).norm() / expected.norm().clamp_min(1e-30)).item()


@pytest.mark.parametrize("dim", [128, 256])
@pytest.mark.parametrize(("num_heads", "num_key_heads"), [(4, 1), (4, 2), (4, 4), (6, 1)])
def test_delta_matching_fp32_and_determinism(dim, num_heads, num_key_heads):
    query, key, value, grad_output = attention_inputs(dim, num_heads, num_key_heads, 512, batch=2)
    require_delta_matching(query, key, value)
    grad_output = (grad_output.float() * grad_output.float().sigmoid()).to(torch.bfloat16)
    grad_output = grad_output.transpose(1, 2).contiguous().transpose(1, 2)
    actual = run_attention(query, key, value, grad_output)
    repeated = run_attention(query, key, value, grad_output)
    expected = fp32_attention(query, key, value, grad_output)
    for name, tensor, repeat, reference, bound in zip(
        ("O", "dQ", "dK", "dV"), actual, repeated, expected, FP32_BOUNDS, strict=True
    ):
        assert tensor.dtype == torch.bfloat16 and tensor.shape == reference.shape
        assert torch.equal(tensor, repeat), f"{name} is nondeterministic"
        assert (error := relative_error(tensor, reference)) < bound, f"{name}: {error:.5f}"


@pytest.mark.parametrize("dim", [128, 256])
def test_delta_matching_rowsum(dim):
    query, key, value, grad_output = (tensor.sign() for tensor in attention_inputs(dim, 4, 2, 256))
    key = torch.cat((key[:, :128], -key[:, :128]), dim=1)
    require_delta_matching(query, key, value)
    out, *state = delta_matching_fwd(query, key, value, dim**-0.5)
    lse, query_codes, query_scale, _, key_codes, key_scale, _, value_codes, value_scale = state
    grad_codes, grad_scale, _, delta = delta_matching_bwd_prepare(grad_output, tuple(state))
    group_keys = 8192 // dim

    def scales(block_scales, block_rows, repeat=1):
        return block_scales.repeat_interleave(block_rows, dim=-1).repeat_interleave(repeat, dim=0)

    def code_product(left, right):
        return (left.double() @ right.repeat_interleave(2, dim=0).double().mT).float()

    scores = code_product(query_codes, key_codes)
    scores *= scales(query_scale, 2 * group_keys).unsqueeze(-1) * scales(
        key_scale, group_keys, 2
    ).unsqueeze(-2)
    mask = torch.ones(scores.shape[-2:], device=scores.device, dtype=torch.bool).tril()
    probability = (scores - lse.unsqueeze(-1)).exp().masked_fill(~mask, 0)
    grad_probability = code_product(grad_codes, value_codes)
    grad_probability *= scales(grad_scale, 2 * group_keys).unsqueeze(-1) * scales(
        value_scale, group_keys, 2
    ).unsqueeze(-2)
    score_gradient = probability * (grad_probability - delta.unsqueeze(-1))
    magnitude = (probability * (grad_probability.abs() + delta.abs().unsqueeze(-1))).sum(-1)
    residual = score_gradient.sum(-1).abs()
    roundoff_bound = (16 * torch.finfo(torch.float32).eps) * magnitude
    excess = (residual - roundoff_bound).max().item()
    assert excess <= 0, f"a pre-cast row sum exceeded its FP32 round-off bound by {excess:.3g}"

    stale = (out.float() * grad_output.float()).transpose(1, 2).sum(-1).reshape_as(delta)
    stale_residual = (probability * (grad_probability - stale.unsqueeze(-1))).sum(-1)
    assert (stale_residual.abs() / magnitude.clamp_min(1e-6)).median() > 1e-3


def test_delta_matching_geometry():
    query, key, value, _ = attention_inputs(256, 6, 2, 128)
    require_delta_matching(query, key, value)
    for invalid in (
        (query[:, :127], key[:, :127], value[:, :127]),
        (query[:, :, :5], key, value),
        (query[..., :64], key[..., :64], value[..., :64]),
        (query.float(), key, value),
        (query, key[:, :-1], value),
    ):
        assert not delta_matching_supported(*invalid)
        with pytest.raises(ValueError, match="BF16 CUDA BSHD self-attention"):
            delta_matching_fwd(*invalid, softmax_scale=256**-0.5)


@pytest.mark.parametrize("head_dim", [128, 256])
def test_delta_matching_compiled_backward(head_dim):
    generator = torch.Generator(device="cuda").manual_seed(77)
    inputs = tuple(
        torch.randn(
            (1, 256, heads, head_dim),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
            requires_grad=True,
        )
        for heads in (6, 1, 1)
    )
    if not delta_matching_supported(*inputs):
        pytest.skip("Delta-Matching requires SM90")

    compiled = torch.compile(delta_matching_attn_func, backend="aot_eager", fullgraph=True)
    query = inputs[0]
    gate = torch.randn(
        (1, 6, 256, head_dim), dtype=query.dtype, device=query.device, generator=generator
    ).sigmoid()
    grad = torch.randn(gate.shape, dtype=query.dtype, device=query.device, generator=generator)
    gate_scaled = (grad * gate).transpose(1, 2)
    expanded = torch.ones((), device=query.device, dtype=query.dtype).expand_as(query)
    for grad_out, is_zero in (
        (gate_scaled, False),
        (expanded, False),
        (torch.zeros_like(query), True),
    ):
        eager = delta_matching_attn_func(*inputs)
        actual = compiled(*inputs)
        assert actual.is_contiguous()
        torch.testing.assert_close(actual, eager, rtol=0, atol=0)
        actual_grad = torch.autograd.grad(actual, inputs, grad_out)
        eager_grad = torch.autograd.grad(eager, inputs, grad_out)
        for actual_tensor, eager_tensor in zip(actual_grad, eager_grad, strict=True):
            torch.testing.assert_close(actual_tensor, eager_tensor, rtol=0, atol=0)
            if is_zero:
                assert torch.count_nonzero(actual_tensor).item() == 0


def test_delta_matching_operator_validates_causal_and_scale():
    query = torch.empty((1, 128, 2, 256), device="cuda", dtype=torch.bfloat16)
    key = torch.empty((1, 128, 1, 256), device="cuda", dtype=torch.bfloat16)
    if not delta_matching_supported(query, key, key):
        pytest.skip("Delta-Matching requires SM90")
    with pytest.raises(ValueError, match="causal"):
        delta_matching_attn_func(query, key, key, causal=False)
    with pytest.raises(ValueError, match="positive, finite"):
        delta_matching_attn_func(query, key, key, softmax_scale=0.0)


def test_delta_matching_strided_projections():
    generator = torch.Generator(device="cuda").manual_seed(88)

    def operand(heads, channels):
        return torch.randn(
            (2, 128, heads, channels), device="cuda", dtype=torch.bfloat16, generator=generator
        )

    query = operand(6, 512)[..., :256].requires_grad_()
    key = operand(2, 256)[:, :, 1:].requires_grad_()
    value = operand(1, 512)[..., ::2].requires_grad_()
    inputs = query, key, value
    if not delta_matching_supported(*inputs):
        pytest.skip("Delta-Matching requires SM90")

    contiguous = tuple(x.detach().contiguous().requires_grad_() for x in inputs)
    grad_out = operand(6, 512)[..., 256:]
    actual = delta_matching_attn_func(*inputs)
    expected = delta_matching_attn_func(*contiguous)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for actual_grad, expected_grad in zip(
        torch.autograd.grad(actual, inputs, grad_out),
        torch.autograd.grad(expected, contiguous, grad_out.contiguous()),
        strict=True,
    ):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)


@pytest.mark.parametrize("case", params("delta_matching"))
def test_delta_matching_training_shape(case):
    axes = case["axes"]
    query, key, value, grad_output = attention_inputs(
        axes["D"], axes["Hq"], axes["Hkv"], axes["Sq"], batch=axes["B"]
    )
    require_delta_matching(query, key, value)
    results = run_attention(query, key, value, grad_output)
    for batch_idx, (q, k, v, grad) in enumerate(zip(query, key, value, grad_output, strict=True)):
        reference = flash_attn_memoize_reference(q, k, v, axes["D"] ** -0.5, True, dout=grad)
        for name, result, bound in zip(
            ("out", "dq", "dk", "dv"), results, FP32_BOUNDS, strict=True
        ):
            error = relative_error(result[batch_idx], reference[name])
            assert error < bound, f"{name}: {error:.5f}"
