"""
FlashAttention-4 (through memoized_launch) at the flash_attn_memoize cases against fp32 attention.
"""

import json
import os

import pytest
import torch
from flash_attn.cute.interface import _flash_attn_bwd, _flash_attn_fwd
from torch._inductor import config as inductor_config
from transformers.models.glm4_moe_lite.configuration_glm4_moe_lite import Glm4MoeLiteConfig

from pithtrain.contexts import distributed, training
from pithtrain.kernels import (
    delta_matching_bwd,
    delta_matching_bwd_prepare,
    delta_matching_fwd,
    delta_matching_peer_fwd,
    delta_matching_supported,
    stage_compile_options,
)
from pithtrain.models import glm4_moe_lite
from pithtrain.models.glm4_moe_lite import Glm4MoeLiteAttention, Glm4MoeLiteDecoderLayer
from pithtrain.operators.cp_sequence import _zigzag_head_send, reorder_zigzag_head_receive
from pithtrain.operators.delta_matching import (
    attention_bwd,
    delta_matching_attn_from_peers,
    delta_matching_attn_func,
    mla_split_fwd,
)
from pithtrain.operators.flash_attn_v4 import flash_attn_func, flash_attn_varlen_func
from pithtrain.operators.linear import BF16Linear
from pithtrain.operators.mla_send_pack import (
    pack_mla_zigzag_head_send,
    pack_mla_zigzag_rotary_head_send,
)
from tests.kernels.cases import params, seed_of, select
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


(GLM_CP4_32K,) = (
    case["axes"]
    for case in select("ring_attention", "glm-4.7-flash")
    if case["axes"]["seq"] == 32768 and case["axes"]["cp"] == 4
)


@pytest.mark.parametrize(
    ("peers", "batch", "seq", "heads", "offset"),
    [
        (3, 2, 128, 6, 0),
        (4, 1, 128, 8, 0),
        (4, 1, 128, 8, 1),
        pytest.param(
            *(GLM_CP4_32K[key] for key in ("cp", "B", "S_local", "Hq")),
            0,
            id="glm-32k-cp4",
        ),
    ],
)
def test_delta_matching_mla_send_layout(peers, batch, seq, heads, offset):
    generator = torch.Generator(device="cuda").manual_seed(305)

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

    def rotate(query, shared_key, cos, sin):
        # Form the offset views inside the compiled graph.
        coeffs = get_coeffs(cos, sin)
        query_tail, key_tail = Glm4MoeLiteAttention.apply_rotary_pairs(
            query[..., 192:], shared_key, coeffs
        )
        return query_tail, key_tail, coeffs

    def unfused_send(query, kv, shared_key, cos, sin):
        query_tail, key_tail, _ = rotate(query, shared_key, cos, sin)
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
        return _zigzag_head_send(qkv, peers)

    def staged_send(query, kv, shared_key, cos, sin):
        query_tail, key_tail, coeffs = rotate(query, shared_key, cos, sin)
        return pack_mla_zigzag_head_send(query, kv, query_tail, key_tail, coeffs, peers)

    def inline_send(query, kv, shared_key, cos, sin):
        _, key_tail, coeffs = rotate(query, shared_key, cos, sin)
        latent = torch.nn.functional.pad(shared_key.squeeze(2), (512, 0))
        return pack_mla_zigzag_rotary_head_send(query, kv, latent, key_tail, coeffs, peers)

    inputs = query, kv, shared_key
    options = {"emulate_precision_casts": False}
    if seq == GLM_CP4_32K["S_local"]:
        options.update(cpp_wrapper=True, **stage_compile_options())
    expected = torch.compile(unfused_send, fullgraph=True, dynamic=False, options=options)(
        *inputs, *coeff_storage
    )
    grad = sample(expected.shape)
    expected_grads = torch.autograd.grad(expected, inputs, grad)
    for send in (staged_send, inline_send):
        actual = torch.compile(send, fullgraph=True, dynamic=False, options=options)(
            *inputs, *coeff_storage
        )
        assert torch.equal(expected.view(torch.int16), actual.view(torch.int16)), send.__name__
        for before, after in zip(
            expected_grads, torch.autograd.grad(actual, inputs, grad), strict=True
        ):
            assert torch.equal(before.view(torch.int16), after.view(torch.int16)), send.__name__


def test_delta_matching_mla_send_stage_rounding(monkeypatch):
    peers, batch, seq, heads = (GLM_CP4_32K[key] for key in ("cp", "B", "S_local", "Hq"))
    dim, value_dim, rope, lora = (GLM_CP4_32K[key] for key in ("D", "Dv", "rope", "lora"))
    hidden = torch.zeros((batch, seq, 2), device="cuda", dtype=torch.bfloat16)
    probe = hidden.new_empty((batch, 128, heads, dim))
    require_delta_matching(probe, probe, probe)
    hidden[..., 0] = 1
    coeff = hidden.new_full((batch, seq, rope), 0.70703125)
    monkeypatch.setattr(training, "fp8_attention", True)
    monkeypatch.setattr(training, "Linear", BF16Linear, raising=False)
    monkeypatch.setattr(distributed, "cp_size", peers, raising=False)
    monkeypatch.setattr(distributed, "cp_group", None, raising=False)

    def exchange_input(qkv, group, *, reorder):
        assert not reorder
        return _zigzag_head_send(qkv, peers)

    def keep_layout(value, group):
        return value

    def observe_query_tail(payload, scale):
        return payload[0, 0, 0, 0, 0, dim - rope].expand(batch, seq, heads, value_dim)

    monkeypatch.setattr(glm4_moe_lite, "exchange_zigzag_head_input", exchange_input)
    monkeypatch.setattr(glm4_moe_lite, "exchange_zigzag_head_payload", keep_layout)
    monkeypatch.setattr(glm4_moe_lite, "exchange_zigzag_head_output", keep_layout)
    monkeypatch.setattr(glm4_moe_lite, "delta_matching_attn_from_peers", observe_query_tail)
    config = Glm4MoeLiteConfig(
        hidden_size=2,
        intermediate_size=4,
        first_k_dense_replace=1,
        num_attention_heads=heads,
        q_lora_rank=None,
        qk_nope_head_dim=dim - rope,
        qk_rope_head_dim=rope,
        kv_lora_rank=lora,
        v_head_dim=value_dim,
    )
    layer = Glm4MoeLiteDecoderLayer(config, 0).to(device=hidden.device, dtype=hidden.dtype)
    layer.input_layernorm = layer.post_attention_layernorm = torch.nn.Identity()
    with torch.no_grad():
        attn = layer.self_attn
        for projection in (attn.q_proj, attn.kv_a_proj_with_mqa, attn.kv_b_proj, attn.o_proj):
            projection.weight.zero_()
        attn.q_proj.weight[dim - rope, 0] = 1.0078125
        attn.q_proj.weight[dim - rope + 1, 0] = 1
        attn.o_proj.weight[1, 0] = 1
        fallback = torch.compile(layer.forward_stage1_compute, backend="aot_eager", fullgraph=True)
        staged, *_ = fallback(hidden, (coeff, coeff))
        assert torch.equal(staged[..., 1], hidden.new_full((batch, seq), 0.00390625))
        pinned_reference = torch.compile(
            layer.forward_stage1_compute,
            fullgraph=True,
            options={"cpp_wrapper": True, **stage_compile_options()},
        )
        expected, *_ = pinned_reference(hidden, (coeff, coeff))
        layer.forward_stage1_compute(hidden, (coeff, coeff))
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace:
            actual, *_ = layer.forward_stage1_compute(hidden, (coeff, coeff))
        emulate = inductor_config.emulate_precision_casts
        rounded = 0.00390625 if emulate else 0.005523681640625
        assert torch.equal(actual[..., 1], hidden.new_full((batch, seq), rounded))
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
        launched_inline = any(
            event.key == "pithtrain::mla_rotary_head_send_pack" for event in trace.key_averages()
        )
        assert launched_inline == (not emulate)


@pytest.mark.parametrize("backend", ["inductor", "aot_eager"])
def test_delta_matching_cp1_stage_query_adjoint(monkeypatch, backend):
    batch, seq, heads, dim, rope = 2, 4096, 20, 256, 64
    generator = torch.Generator(device="cuda").manual_seed(306)

    def sample(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)

    probe = sample(1, 128, heads, dim)
    require_delta_matching(probe, probe, probe)
    monkeypatch.setattr(training, "fp8_attention", True)
    monkeypatch.setattr(training, "Linear", BF16Linear, raising=False)
    monkeypatch.setattr(distributed, "cp_size", 1, raising=False)

    config = Glm4MoeLiteConfig(
        hidden_size=32,
        intermediate_size=64,
        first_k_dense_replace=1,
        num_attention_heads=heads,
        q_lora_rank=None,
        qk_nope_head_dim=dim - rope,
        qk_rope_head_dim=rope,
        kv_lora_rank=512,
        v_head_dim=dim,
    )
    with torch.random.fork_rng(devices=[probe.device]):
        torch.manual_seed(306)
        layer = Glm4MoeLiteDecoderLayer(config, 0).to(device=probe.device, dtype=probe.dtype)
    hidden = sample(batch, seq, config.hidden_size).requires_grad_()
    fused = backend == "inductor" and not inductor_config.emulate_precision_casts
    # Power-of-two products are exact for the fused comparison. The fallbacks
    # exercise rounding-sensitive products under their own compiler policy.
    coefficient = 0.5 if fused else 0.70703125
    coeffs = tuple(hidden.new_full((batch, seq, rope), coefficient) for _ in range(2))
    tangents = tuple(sample(*hidden.shape) for _ in range(2))
    variables = (hidden, *layer.self_attn.parameters())
    stage_body = Glm4MoeLiteDecoderLayer._forward_stage1_compute.__wrapped__

    class OrdinarySplitAdjoint(torch.autograd.Function):
        @staticmethod
        def forward(ctx, query, kv, query_tail, key_tail, scale):
            output, *state = mla_split_fwd(query, kv, query_tail, key_tail, scale)
            ctx.save_for_backward(*state)
            ctx.scale = scale
            return output

        @staticmethod
        def backward(ctx, grad):
            dq, dk, dv = attention_bwd(grad, list(ctx.saved_tensors), ctx.scale)
            return (
                torch.nn.functional.pad(dq[..., :192], (0, 64)),
                torch.cat((dk[..., :192], dv), dim=-1),
                dq[..., 192:],
                dk[..., 192:].sum(dim=2, keepdim=True),
                None,
            )

    def ordinary_split(query, kv, query_tail, key_tail, rotary, scale):
        return OrdinarySplitAdjoint.apply(query, kv, query_tail, key_tail, scale)

    def ordinary_stage(value, rotary):
        return stage_body(layer, value, rotary, None, None, use_inductor_mla_fusions=fused)

    options = {"cpp_wrapper": True, **stage_compile_options()} if backend == "inductor" else None
    reference = torch.compile(ordinary_stage, backend=backend, fullgraph=True, options=options)
    actual = layer.forward_stage1_compute
    if backend == "aot_eager":
        actual = torch.compile(actual, backend=backend, fullgraph=True)

    def run(entry):
        normalized, residual, *_ = entry(hidden, coeffs)
        outputs = (normalized, residual)
        return outputs, torch.autograd.grad(outputs, variables, tangents)

    with monkeypatch.context() as reference_patch:
        if fused:
            # Hold the optimized forward fixed while routing dQ through ordinary RoPE.
            reference_patch.setattr(
                glm4_moe_lite, "delta_matching_attn_from_mla_projections", ordinary_split
            )
        expected, expected_grads = run(reference)
    run(actual)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace:
        outputs, grads = run(actual)
    events = {event.key: event.count for event in trace.key_averages()}
    assert events.get("pithtrain::delta_matching_query_projection_bwd", 0) == int(fused)
    assert events.get("pithtrain::delta_matching_attn_bwd", 0) == int(not fused)
    labels = (
        "activation",
        "residual",
        "hidden gradient",
        *dict(layer.self_attn.named_parameters()),
    )
    for label, expected_value, actual_value in zip(
        labels, (*expected, *expected_grads), (*outputs, *grads), strict=True
    ):
        assert torch.equal(expected_value.view(torch.int16), actual_value.view(torch.int16)), label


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
