"""
FlashAttention-4 (through memoized_launch) at the flash_attn_memoize cases against fp32 attention.
"""

import json
import os

import pytest
import torch
from flash_attn.cute.interface import _flash_attn_bwd, _flash_attn_fwd

from pithtrain.kernels import packed_attention_available, packed_attention_supported
from pithtrain.operators import flash_attn_v4
from pithtrain.operators.flash_attn_v4 import (
    flash_attn_func,
    flash_attn_qkvpacked_func,
    flash_attn_varlen_func,
)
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
