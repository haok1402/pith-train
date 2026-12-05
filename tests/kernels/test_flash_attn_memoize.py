"""
FlashAttention-4 (through memoized_launch) at the flash_attn_memoize cases against fp32 attention.
"""

import json
import os

import pytest
import torch
from flash_attn.cute.interface import _flash_attn_bwd, _flash_attn_fwd

from pithtrain.kernels import (
    delta_matching_bwd,
    delta_matching_bwd_prepare,
    delta_matching_fwd,
    delta_matching_peer_fwd,
    delta_matching_supported,
    packed_attention_available,
    packed_attention_supported,
)
from pithtrain.models.glm4_moe_lite import Glm4MoeLiteAttention
from pithtrain.operators import flash_attn_v4
from pithtrain.operators.cp_sequence import _sequence_to_head_send, reorder_zigzag_head_receive
from pithtrain.operators.delta_matching import (
    delta_matching_attn_from_peers,
    delta_matching_attn_func,
)
from pithtrain.operators.flash_attn_v4 import (
    flash_attn_func,
    flash_attn_qkvpacked_func,
    flash_attn_varlen_func,
)
from pithtrain.operators.mla_send_pack import pack_mla_zigzag_head_send
from tests.kernels.cases import params, seed_of
from tests.kernels.common import flash_attn_memoize_reference, randn, rel_l2

BOUNDS = {
    "out": 7e-3,  # measured 2.31e-3
    "lse": 9e-6,  # max abs error, measured 2.86e-6
    "dq": 7.5e-3,  # measured 2.49e-3
    "dk": 7.5e-3,  # measured 2.48e-3
    "dv": 7.5e-3,  # measured 2.37e-3
    "dsink": 1e-2,  # measured 3.03e-3
}


LSE_SHIFT = 0.5
ERROR_LOG = os.environ.get("PITHTRAIN_SPEC_ERROR_LOG")


def check_attention(case: dict, got: dict, want: dict) -> None:
    errors = {}
    for name, value in got.items():
        value = value.detach()
        assert torch.isfinite(value).all(), f"{name} has non-finite values"
        ref = want[name]
        if name == "lse":
            errors[name] = float((value.float() - ref.float()).abs().max())
        else:
            errors[name] = rel_l2(value, ref)
    if ERROR_LOG:
        with open(ERROR_LOG, "a") as f:
            f.write(json.dumps(dict(id=case["id"], **errors)) + "\n")
    failed = {name: err for name, err in errors.items() if err > BOUNDS[name]}
    assert not failed, f"errors above BOUNDS: {failed} (all: {errors})"


def run_dense(case: dict, gen: torch.Generator) -> None:
    a = case["axes"]
    B, S, Hq, Hkv, D, Dv = a["B"], a["Sq"], a["Hq"], a["Hkv"], a["D"], a["Dv"]
    scale = D**-0.5
    window = (a["window"], 0) if a["window"] is not None else (None, None)
    q = randn(gen, B, S, Hq, D).requires_grad_(True)
    k = randn(gen, B, S, Hkv, D).requires_grad_(True)
    v = randn(gen, B, S, Hkv, Dv).requires_grad_(True)
    dout = randn(gen, B, S, Hq, Dv)
    sink = randn(gen, Hq).requires_grad_(True) if a["sinks"] else None
    out = flash_attn_func(q, k, v, scale, causal=True, window_size=window, learnable_sink=sink)
    out.backward(dout)
    got = dict(out=out, dq=q.grad, dk=k.grad, dv=v.grad)
    if sink is not None:
        got["dsink"] = sink.grad
    want = {name: [] for name in ("out", "dq", "dk", "dv")}
    dsink = 0
    for b in range(B):
        ref = flash_attn_memoize_reference(q[b].detach(), k[b].detach(), v[b].detach(), scale, True, a["window"], sink.detach() if sink is not None else None, dout[b])  # fmt: skip
        for name in want:
            want[name].append(ref[name])
        if sink is not None:
            dsink = dsink + ref["dsink"]
    want = {name: torch.stack(value) for name, value in want.items()}
    want["dsink"] = dsink
    check_attention(case, got, want)


def run_varlen(case: dict, gen: torch.Generator) -> None:
    a = case["axes"]
    T, Hq, Hkv, D, Dv = a["Sq"], a["Hq"], a["Hkv"], a["D"], a["Dv"]
    scale = D**-0.5
    window = (a["window"], 0) if a["window"] is not None else (None, None)
    cu = a["cu_seqlens"]
    cu_t = torch.tensor(cu, dtype=torch.int32, device="cuda")
    q = randn(gen, T, Hq, D).requires_grad_(True)
    k = randn(gen, T, Hkv, D).requires_grad_(True)
    v = randn(gen, T, Hkv, Dv).requires_grad_(True)
    dout = randn(gen, T, Hq, Dv)
    sink = randn(gen, Hq).requires_grad_(True) if a["sinks"] else None
    out = flash_attn_varlen_func(q, k, v, cu_t, T, scale, causal=True, window_size=window, learnable_sink=sink)  # fmt: skip
    out.backward(dout)
    got = dict(out=out, dq=q.grad, dk=k.grad, dv=v.grad)
    if sink is not None:
        got["dsink"] = sink.grad
    want = {name: [] for name in ("out", "dq", "dk", "dv")}
    dsink = 0
    for start, end in zip(cu, cu[1:]):
        ref = flash_attn_memoize_reference(q[start:end].detach(), k[start:end].detach(), v[start:end].detach(), scale, True, a["window"], sink.detach() if sink is not None else None, dout[start:end])  # fmt: skip
        for name in want:
            want[name].append(ref[name])
        if sink is not None:
            dsink = dsink + ref["dsink"]
    want = {name: torch.cat(value) for name, value in want.items()}
    want["dsink"] = dsink
    check_attention(case, got, want)


def run_ring_step(case: dict, gen: torch.Generator) -> None:
    """
    One zigzag ring step's FA4 forward and backward, called as the ring calls them.
    """
    a = case["axes"]
    kind, B, Hq, Hkv, D, Dv = a["kind"], a["B"], a["Hq"], a["Hkv"], a["D"], a["Dv"]
    scale = D**-0.5
    if kind == "ring_diag":
        S = a["Sq"]
        q, k, v = randn(gen, B, S, Hq, D), randn(gen, B, S, Hkv, D), randn(gen, B, S, Hkv, Dv)
        q_call, k_call, v_call, causal = q, k, v, True
    elif kind == "ring_front":
        S, block = a["Sq"], a["Skv"]
        q = randn(gen, B, S, Hq, D)
        k, v = randn(gen, B, 2 * block, Hkv, D), randn(gen, B, 2 * block, Hkv, Dv)
        q_call, k_call, v_call, causal = q, k[:, :block], v[:, :block], False
    else:
        block, S = a["Sq"], a["Skv"]
        q = randn(gen, B, 2 * block, Hq, D)
        k, v = randn(gen, B, S, Hkv, D), randn(gen, B, S, Hkv, Dv)
        q_call, k_call, v_call, causal = q[:, block:], k, v, False
    out, lse, *_ = _flash_attn_fwd(q_call, k_call, v_call, softmax_scale=scale, causal=causal, return_lse=True)  # fmt: skip
    dout = randn(gen, *out.shape)
    lse_in = lse + LSE_SHIFT
    if kind == "ring_back":  # contiguous copies, as the ring passes them
        dq, dk, dv = _flash_attn_bwd(q_call.contiguous(), k_call, v_call, out.contiguous(), dout.contiguous(), lse_in.contiguous(), softmax_scale=scale, causal=False)  # fmt: skip
    else:
        dq, dk, dv = _flash_attn_bwd(q_call, k_call, v_call, out, dout, lse_in, softmax_scale=scale, causal=causal)  # fmt: skip
    got = dict(out=out, lse=lse, dq=dq, dk=dk, dv=dv)
    want = {name: [] for name in got}
    for b in range(B):
        fwd = flash_attn_memoize_reference(q_call[b], k_call[b], v_call[b], scale, causal)
        bwd = flash_attn_memoize_reference(q_call[b], k_call[b], v_call[b], scale, causal, dout=dout[b], o_in=out[b], lse_in=lse_in[b])  # fmt: skip
        want["out"].append(fwd["out"])
        want["lse"].append(fwd["lse"])
        for name in ("dq", "dk", "dv"):
            want[name].append(bwd[name])
    check_attention(case, got, {name: torch.stack(value) for name, value in want.items()})


@pytest.mark.parametrize("case", params("flash_attn_memoize"))
def test_attention(case: dict) -> None:
    gen = torch.Generator(device="cuda").manual_seed(seed_of(case))
    kind = case["axes"]["kind"]
    if kind == "dense":
        run_dense(case, gen)
    elif kind == "varlen":
        run_varlen(case, gen)
    else:
        run_ring_step(case, gen)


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


@pytest.mark.parametrize(
    "case",
    [
        entry
        for entry in params("ring_attention")
        if "glm-4.7-flash" in entry.id
        and entry.values[0]["axes"]["Hq"] % entry.values[0]["axes"]["cp"] == 0
    ],
)
def test_packed_attention_at_training_shapes(case):
    axes = case["axes"]
    d, h = axes["D"], axes["Hq"] // axes["cp"]
    q, k, v, dout = attention_inputs(d, h, h, axes["seq"], batch=axes["B"])
    qkv = torch.cat((q, k, v), dim=-1).detach().requires_grad_()
    scale = d**-0.5
    if not packed_attention_supported(qkv):
        pytest.skip("Packed attention requires the optional Hopper FlashAttention provider")
    out, lse = flash_attn_v4.packed_mha_fwd(qkv, scale)
    (grad,) = torch.autograd.grad(out, (qkv,), dout)
    assert out.shape == q.shape and out.dtype == q.dtype and out.is_contiguous()
    assert lse.shape == (axes["B"], h, axes["seq"]) and lse.dtype == torch.float32
    assert grad.shape == qkv.shape and grad.dtype == qkv.dtype and grad.is_contiguous()
    for b in range(axes["B"]):
        reference = flash_attn_memoize_reference(q[b], k[b], v[b], scale, True, dout=dout[b])
        dq, dk, dv = grad[b].split(d, dim=-1)
        check_attention(case, dict(out=out[b], lse=lse[b], dq=dq, dk=dk, dv=dv), reference)


@pytest.mark.parametrize("force_fallback", [False, True])
def test_packed_attention_compiled_backward(monkeypatch, force_fallback):
    if force_fallback:
        monkeypatch.setattr(flash_attn_v4, "packed_attention_supported", lambda _: False)
    q, k, v, dout = attention_inputs(256, 2, 2, 512)
    qkv = torch.cat((q, k, v), dim=-1).detach().requires_grad_()
    compiled = torch.compile(flash_attn_qkvpacked_func, backend="aot_eager", fullgraph=True)
    out = compiled(qkv, 0.04)
    q_view, k_view, v_view = qkv.chunk(3, dim=-1)
    ref = flash_attn_func(q_view, k_view, v_view.contiguous(), 0.04, causal=True)
    for grad_out in (
        dout,
        dout.transpose(-1, -2).contiguous().transpose(-1, -2),
        torch.ones((), device=qkv.device, dtype=qkv.dtype).expand_as(out),
    ):
        (grad,) = torch.autograd.grad(out, (qkv,), grad_out, retain_graph=True)
        (expected,) = torch.autograd.grad(ref, (qkv,), grad_out, retain_graph=True)
        if force_fallback:
            torch.testing.assert_close(out, ref, rtol=0, atol=0)
            torch.testing.assert_close(grad, expected, rtol=0, atol=0)
        else:
            assert rel_l2(out, ref) <= BOUNDS["out"]
            assert rel_l2(grad, expected) <= BOUNDS["dq"]


@pytest.mark.parametrize("compile_op", [False, True], ids=["eager", "compiled"])
def test_packed_attention_unaligned_backward(monkeypatch, compile_op):
    q, k, v, dout = attention_inputs(256, 2, 2, 512)
    qkv = torch.cat((q, k, v), dim=-1).detach().requires_grad_()
    assert packed_attention_supported(qkv) == packed_attention_available()
    if not packed_attention_available():
        if os.environ.get("PITHTRAIN_REQUIRE_PACKED_ATTENTION") == "1":
            pytest.fail("Packed Hopper attention fell back to FA4")
        pytest.skip("Packed attention requires the optional Hopper FlashAttention provider")

    op = flash_attn_qkvpacked_func
    if compile_op:
        op = torch.compile(op, backend="aot_eager", fullgraph=True)
    out = op(qkv, 0.04)
    storage = dout.new_empty(dout.numel() + 1)
    unaligned = storage[1:].view_as(out)
    unaligned.copy_(dout)
    aligned = unaligned.clone()
    assert unaligned.is_contiguous() and unaligned.storage_offset() == 1
    assert unaligned.data_ptr() % 16 != 0 and aligned.data_ptr() % 16 == 0

    native_backward = torch.ops.flash_attn_3.bwd
    pointers = []

    def check_native_backward(grad_out, *args, **kwargs):
        assert grad_out.is_contiguous() and grad_out.data_ptr() % 16 == 0
        pointers.append(grad_out.data_ptr())
        return native_backward(grad_out, *args, **kwargs)

    monkeypatch.setattr(torch.ops.flash_attn_3, "bwd", check_native_backward)
    (expected,) = torch.autograd.grad(out, (qkv,), aligned, retain_graph=True)
    (actual,) = torch.autograd.grad(out, (qkv,), unaligned)
    assert len(pointers) == 2 and pointers[0] == aligned.data_ptr()
    for got, want in zip(actual.chunk(3, dim=-1), expected.chunk(3, dim=-1), strict=True):
        assert rel_l2(got, want) <= 5e-5


@pytest.mark.parametrize("operand", ["qkv", "dout"])
@pytest.mark.parametrize("compile_op", [False, True], ids=["eager", "compiled"])
def test_packed_attention_singleton_stride(monkeypatch, operand, compile_op):
    q, k, v, dout = attention_inputs(256, 2, 2, 512)
    qkv = torch.cat((q, k, v), dim=-1).detach().requires_grad_()
    if not packed_attention_supported(qkv):
        if os.environ.get("PITHTRAIN_REQUIRE_PACKED_ATTENTION") == "1":
            pytest.fail("Packed Hopper attention fell back to FA4")
        pytest.skip("Packed attention requires the optional Hopper FlashAttention provider")

    op = flash_attn_qkvpacked_func
    if compile_op:
        op = torch.compile(op, backend="aot_eager", fullgraph=True)
    expected_out = op(qkv, 0.04)
    (expected_grad,) = torch.autograd.grad(expected_out, (qkv,), dout)

    operand_tensor = qkv if operand == "qkv" else dout
    odd = operand_tensor.detach().as_strided(
        operand_tensor.shape, (1, *operand_tensor.stride()[1:])
    )
    assert odd.is_contiguous() and odd.stride(0) == 1 and odd.data_ptr() % 16 == 0
    actual_qkv = odd.requires_grad_() if operand == "qkv" else qkv
    actual_dout = odd if operand == "dout" else dout

    native_forward, native_backward = torch.ops.flash_attn_3.fwd, torch.ops.flash_attn_3.bwd
    calls = []

    def check_forward(q, k, v, *args, **kwargs):
        assert all(t.stride(0) == qkv.stride(0) for t in (q, k, v))
        assert q.data_ptr() == actual_qkv.data_ptr()
        calls.append("fwd")
        return native_forward(q, k, v, *args, **kwargs)

    def check_backward(grad_out, q, k, v, *args, **kwargs):
        assert grad_out.stride(0) == dout.stride(0)
        # AOTAutograd can canonicalize the incoming tangent before the custom op.
        if not compile_op or operand != "dout":
            assert grad_out.data_ptr() == actual_dout.data_ptr()
        packed_parts = (q, k, v, kwargs["dq"], kwargs["dk"], kwargs["dv"])
        assert all(t.stride(0) == qkv.stride(0) for t in packed_parts)
        assert q.data_ptr() == actual_qkv.data_ptr()
        calls.append("bwd")
        return native_backward(grad_out, q, k, v, *args, **kwargs)

    monkeypatch.setattr(torch.ops.flash_attn_3, "fwd", check_forward)
    monkeypatch.setattr(torch.ops.flash_attn_3, "bwd", check_backward)
    actual_out = op(actual_qkv, 0.04)
    (actual_grad,) = torch.autograd.grad(actual_out, (actual_qkv,), actual_dout)
    assert calls == ["fwd", "bwd"]
    torch.testing.assert_close(actual_out, expected_out, rtol=0, atol=0)
    for got, want in zip(actual_grad.chunk(3, dim=-1), expected_grad.chunk(3, dim=-1), strict=True):
        assert rel_l2(got, want) <= 5e-5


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


@pytest.mark.parametrize(("peers", "batch"), [(3, 2), (4, 1)])
def test_delta_matching_peer_layout(peers, batch):
    generator = torch.Generator(device="cuda").manual_seed(304)
    recv = torch.randn(
        (peers, batch, 2, 128, 2, 768), device="cuda", dtype=torch.bfloat16, generator=generator
    )
    query, key, value = reorder_zigzag_head_receive(recv).split(256, dim=-1)
    require_delta_matching(query, key, value)
    scale = 0.0625
    expected_state = delta_matching_fwd(query, key, value, scale)
    actual_state = delta_matching_peer_fwd(recv, scale)
    for expected, actual in zip(expected_state, actual_state, strict=True):
        assert torch.equal(expected.view(torch.uint8), actual.view(torch.uint8))

    recv.requires_grad_()
    operands = reorder_zigzag_head_receive(recv).split(256, dim=-1)
    expected_out = delta_matching_attn_func(*operands, scale)
    compiled = torch.compile(delta_matching_attn_from_peers, backend="aot_eager", fullgraph=True)
    actual_out = compiled(recv, scale)
    grad_out = torch.randn_like(expected_out)
    (expected_grad,) = torch.autograd.grad(expected_out, recv, grad_out)
    (actual_grad,) = torch.autograd.grad(actual_out, recv, grad_out)
    assert torch.equal(expected_out.view(torch.int16), actual_out.view(torch.int16))
    assert torch.equal(expected_grad.view(torch.int16), actual_grad.view(torch.int16))


@pytest.mark.parametrize(("peers", "batch", "offset"), [(3, 2, 0), (4, 1, 0), (4, 1, 1)])
def test_delta_matching_mla_send_layout(peers, batch, offset):
    generator = torch.Generator(device="cuda").manual_seed(305)
    seq, heads = 128, 2 * peers

    def sample(shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)

    query = sample((batch, seq, heads, 256)).requires_grad_()
    require_delta_matching(query, query, query)
    kv = sample((batch, seq, heads, 448)).requires_grad_()
    shared_key = sample((batch, seq, 1, 64)).requires_grad_()
    coeff_storage = tuple(sample((batch * seq * 64 + offset,)) for _ in range(2))

    def get_coeffs(cos, sin):
        return cos[offset:].view(batch, seq, 64), sin[offset:].view(batch, seq, 64)

    coeffs = get_coeffs(*coeff_storage)
    assert all(coeff.is_contiguous() and coeff.data_ptr() % 16 == 2 * offset for coeff in coeffs)

    def send(query, kv, shared_key, cos, sin, fuse):
        # Form the offset views inside the compiled graph.
        coeffs = get_coeffs(cos, sin)
        query_tail, key_tail = Glm4MoeLiteAttention.apply_rotary_pairs(
            query[..., 192:], shared_key, coeffs
        )
        if fuse:
            return pack_mla_zigzag_head_send(query, kv, query_tail, key_tail, coeffs, peers)
        qkv = torch.cat(
            (
                query[..., :192],
                query_tail,
                kv[..., :192],
                key_tail.expand_as(query_tail),
                kv[..., 192:],
            ),
            dim=-1,
        )
        return _sequence_to_head_send(qkv, peers).contiguous()

    inputs = query, kv, shared_key
    compiled = torch.compile(send, fullgraph=True, dynamic=False)
    expected, actual = (
        compiled(*inputs, *coeff_storage, False),
        compiled(*inputs, *coeff_storage, True),
    )
    grad = sample(expected.shape)
    assert torch.equal(expected.view(torch.int16), actual.view(torch.int16))
    for before, after in zip(
        torch.autograd.grad(expected, inputs, grad),
        torch.autograd.grad(actual, inputs, grad),
        strict=True,
    ):
        assert torch.equal(before.view(torch.int16), after.view(torch.int16))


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


def glm_delta_cases():
    model = "glm-4.7-flash"
    dense = [
        entry
        for entry in params("flash_attn_memoize")
        if model in entry.id and entry.values[0]["axes"]["kind"] == "dense"
    ]
    head_exchange = [
        entry
        for entry in params("ring_attention")
        if model in entry.id and entry.values[0]["axes"]["Hq"] % entry.values[0]["axes"]["cp"] == 0
    ]
    return dense + head_exchange


@pytest.mark.parametrize("case", glm_delta_cases())
def test_glm_delta_matching_training_shape(case):
    axes = case["axes"]
    cp = axes.get("cp", 1)
    seq = axes["seq"] if cp > 1 else axes["Sq"]
    heads = axes["Hq"] // cp
    dim = axes["D"]
    q, k, v, dout = attention_inputs(dim, heads, heads, seq, batch=axes["B"])
    require_delta_matching(q, k, v)
    actual = run_attention(q, k, v, dout)
    for b in range(axes["B"]):
        expected = flash_attn_memoize_reference(
            q[b], k[b], v[b], dim**-0.5, causal=True, dout=dout[b]
        )
        for name, result, bound in zip(("out", "dq", "dk", "dv"), actual, FP32_BOUNDS, strict=True):
            assert (error := relative_error(result[b], expected[name])) < bound, (
                f"{name}: {error:.5f}"
            )
