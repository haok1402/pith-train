"""
scatter_quant and fp8_group_indices at the fp8_scatter_quant cases, byte-exact against PyTorch.
"""

import pytest
import torch

from pithtrain.kernels import (
    fp8_dispatch_input_grad,
    fp8_dispatch_quant_grad,
    fp8_dispatch_supported,
    fp8_group_indices,
    fp8_quant_act,
    fp8_quant_grouped,
    fp8_scatter_dispatch_with_route,
    fp8_scatter_packed_dispatch,
    fp8_unpacked_dispatch_route_supported,
    pack_fp8_dispatch,
    scatter_quant,
)
from tests.kernels.cases import MIN_LOCAL, params, seed_of
from tests.kernels.common import (
    BF16,
    BLOCK,
    I64,
    REALISTIC,
    ROUTING_CHUNK,
    assert_fp8_equal,
    assert_scale_equal,
    check_layout,
    check_placement,
    fp8_quant_grad_reference,
    stage3_input,
)


@pytest.fixture(autouse=True)
def empty_cache():
    torch.cuda.empty_cache()
    yield
    torch.cuda.empty_cache()


def routing_row_chunks(sizes: list[int], chunk: int = ROUTING_CHUNK):
    """
    Yield (group, group start, chunk start, chunk end) over grouped rows, chunks within a group.
    """
    start = 0
    for group, size in enumerate(sizes):
        for a in range(start, start + size, chunk):
            yield group, start, a, min(a + chunk, start + size)
        start += size


def received_tokens(rows: int, H: int, gen: torch.Generator) -> torch.Tensor:
    """
    bf16 tokens with row magnitudes from 2^-8 to 2^8 and some zero rows.
    """
    x = torch.randn(rows, H, generator=gen, device="cuda")
    x *= torch.exp2(torch.randint(-8, 9, (rows, 1), generator=gen, device="cuda").float())
    x[3::97] = 0
    return x.to(torch.bfloat16)


def check_scatter_quant(gathered, expert_idxs, expand_idx, counts, result):
    quantized, reverse, offs, ks, ks_tensor = result
    G, H = len(counts), gathered.size(1)
    check_layout(offs, ks_tensor, ks, counts)
    M = sum(ks)
    x_fp8, x_scale, x_ch, x_ch_scale = quantized
    stable = x_ch.ndim == 1
    check_placement(reverse, expert_idxs, counts, ks, M, stable=stable)
    assert x_fp8.shape == (M, H) and x_scale.shape == (M, -(-H // BLOCK))
    if stable:
        assert x_ch.shape == (M * H,) and x_ch_scale.shape == (H, M // BLOCK)
    else:
        assert x_ch.shape == (M, H) and x_ch_scale.shape == (M // BLOCK, H)
    src = torch.full((M,), -1, **I64)
    src[reverse] = expand_idx if expand_idx is not None else torch.arange(expert_idxs.numel(), **I64)  # fmt: skip
    for group, group_start, start, end in routing_row_chunks(ks):
        rows = src[start:end]
        dense = torch.zeros(end - start, H, **BF16)
        valid = rows >= 0
        dense[valid] = gathered[rows[valid]]
        q, s = fp8_quant_grad_reference(dense)
        assert_fp8_equal(x_fp8[start:end], q, "x_fp8")
        assert_scale_equal(x_scale[start:end], s, "x_scale")
        q, s = fp8_quant_grad_reference(dense.T)  # per channel: 128 rows x 1 column blocks
        if stable:
            size, first, last = ks[group], start - group_start, end - group_start
            data = x_ch[group_start * H : (group_start + size) * H].view(H, size)[:, first:last]
            scale = x_ch_scale[:, start // BLOCK : end // BLOCK]
        else:
            data = x_ch[start:end].T
            scale = x_ch_scale[start // BLOCK : end // BLOCK].T
        assert_fp8_equal(data, q, "x_ch_fp8")
        assert_scale_equal(scale, s, "x_ch_scale")
    hint = fp8_group_indices(offs, M)
    if stable:
        want = torch.repeat_interleave(torch.arange(G, device="cuda", dtype=torch.int32), ks_tensor, output_size=M)  # fmt: skip
        assert hint.dtype == torch.int32 and hint.shape == (M,) and torch.equal(hint, want)
    else:
        assert hint is None


@pytest.mark.parametrize("case", params("fp8_scatter_quant", keep=REALISTIC))
def test_scatter_quant(case: dict) -> None:
    a = case["axes"]
    G, H, counts = a["G"], a["hidden"], a["group_sizes"]
    gen = torch.Generator(device="cuda").manual_seed(seed_of(case))
    inp = stage3_input(case, gen)
    expert_idxs, expand_idx = inp["expert_idxs"], inp["expand_idx"]
    gathered = received_tokens(inp["num_src"], H, gen)
    result = scatter_quant(gathered, expert_idxs, G, expand_idx, group_counts=inp["group_counts"])
    assert sum(result[3]) == a["fp8_rows"]
    check_scatter_quant(gathered, expert_idxs, expand_idx, counts, result)


@pytest.mark.parametrize(
    "case",
    params(
        "fp8_scatter_quant",
        keep=lambda c: (
            c["model"] in ("qwen3.5-35b-a3b", "qwen3.5-122b-a10b")
            and c["axes"]["routing"] == "lognormal"
            and (
                (c["axes"]["ep"] in (8, 16) and c["axes"]["T"] in (MIN_LOCAL, 4 * MIN_LOCAL))
                or (c["axes"]["ep"] in (4, 8) and c["axes"]["T"] == 2 * MIN_LOCAL)
            )
        ),
    ),
)
def test_dispatch_unpacked_route(case):
    axes = case["axes"]
    hidden = axes["hidden"]
    if not fp8_unpacked_dispatch_route_supported(hidden):
        pytest.skip("requires saved routes for the BF16 dispatch payload")
    gen = torch.Generator(device="cuda").manual_seed(seed_of(case))
    inp = stage3_input(case, gen)
    experts, expand = inp["expert_idxs"], inp["expand_idx"]
    gathered = received_tokens(inp["num_src"], hidden, gen)
    _, reverse, offsets, sizes, _, slots = fp8_scatter_dispatch_with_route(
        gathered, experts, axes["G"], expand, inp["group_counts"]
    )
    expected_slots = torch.full_like(slots, -1)
    expected_slots[reverse] = torch.arange(reverse.numel(), dtype=torch.int32, device=slots.device)
    assert torch.equal(slots, expected_slots)
    dy = received_tokens(reverse.numel(), hidden, gen)
    grouped = dy.new_zeros((sum(sizes), hidden))
    grouped.index_copy_(0, reverse, dy)
    for found, expected in zip(
        fp8_dispatch_quant_grad(dy, slots, offsets), fp8_quant_grouped(grouped, offsets), strict=True
    ):
        assert torch.equal(found.view(torch.uint8), expected.view(torch.uint8))

    # Small integers sum exactly in BF16 for any order of the atomic additions.
    grad = torch.randint(-8, 9, (sum(sizes), hidden), generator=gen, device=gathered.device)
    grad = grad.to(torch.bfloat16)
    expected = torch.zeros_like(gathered)
    expected.index_add_(0, expand, grad[reverse])
    assert torch.equal(fp8_dispatch_input_grad(grad, reverse, expand, gathered.shape[0]), expected)


@pytest.mark.parametrize("H", [2048, 3072])
@pytest.mark.parametrize("G", [16, 32])
@pytest.mark.parametrize("m", [131072, 262144])
def test_scatter_quant_large(H: int, G: int, m: int) -> None:
    empty = torch.empty((0, H), **BF16)
    offsets = torch.empty(0, dtype=torch.int32, device=empty.device)
    if fp8_quant_grouped(empty, offsets)[2].ndim != 2:
        pytest.skip("large row-range coverage for the matrix-layout grouped quantizer")
    gathered, experts, expand, counts = large_scatter_inputs(H, G, m)
    result = scatter_quant(gathered, experts, G, expand, group_counts=counts)
    check_scatter_quant(gathered, experts, expand, counts, result)


def large_scatter_inputs(H: int, G: int, m: int):
    # Route each token to eight distinct experts out of 256, then select the local routes.
    gen = torch.Generator(device="cuda").manual_seed(31)
    global_experts = 256
    tokens = (m + max(1024, m // 16)) * global_experts // (G * 8)
    scores = torch.rand((tokens, global_experts), generator=gen, device="cuda")
    routes = scores.topk(8, dim=1, sorted=False).indices
    token, rank = (routes < G).nonzero(as_tuple=True)
    assert token.numel() >= m
    experts = routes[token[:m], rank[:m]]
    sources, expand = torch.unique_consecutive(token[:m], return_inverse=True)
    counts = torch.bincount(experts, minlength=G).tolist()
    return received_tokens(sources.numel(), H, gen), experts, expand, counts


@pytest.mark.parametrize(
    "case",
    params(
        "fp8_scatter_quant",
        keep=lambda c: (
            c["model"] in ("qwen3.5-35b-a3b", "qwen3.5-122b-a10b")
            and c["axes"]["ep"] in (4, 8, 16)
            and any(mesh.startswith("ctx4k-cp1-") for mesh in c["meshes"])
            and c["axes"]["routing"] == "lognormal"
        ),
    ),
)
def test_dispatch_payload(case):
    axes = case["axes"]
    groups, hidden = axes["G"], axes["hidden"]
    if not fp8_dispatch_supported(hidden):
        pytest.skip("requires an aligned packed dispatch layout")
    rng = torch.Generator(device="cuda").manual_seed(seed_of(case))
    inp = stage3_input(case, rng)
    expert_idxs, expand = inp["expert_idxs"], inp["expand_idx"]
    source = received_tokens(inp["num_src"], hidden, rng)
    gather = torch.randperm(source.size(0), generator=rng, device=source.device)
    wire = pack_fp8_dispatch(source, gather)
    prequantized, prequantized_scales, *_ = fp8_quant_act(source)
    assert torch.equal(wire, pack_fp8_dispatch(prequantized, gather, prequantized_scales))
    prequantized, packed_scales, *_ = fp8_quant_act(source, packed=True)
    assert torch.equal(wire, pack_fp8_dispatch(prequantized, gather, packed_scales))
    codes, scales = fp8_quant_grad_reference(source[gather])
    assert_fp8_equal(wire[:, :hidden].contiguous().view(torch.float8_e4m3fn), codes, "packed")
    sent_scales = (wire[:, hidden:].to(torch.int32) << 23).view(torch.float32)
    assert_scale_equal(sent_scales, scales, "packed scales")

    args = expert_idxs, groups, expand
    quantized, reverse, offsets, sizes, sizes_tensor, slots, group_ids = fp8_scatter_packed_dispatch(
        wire, *args, inp["group_counts"]
    )
    rowwise, row_scales, kmajor, kmajor_scales = quantized
    assert_fp8_equal(
        rowwise.view(torch.uint8)[reverse].view(torch.float8_e4m3fn),
        codes.view(torch.uint8)[expand].view(torch.float8_e4m3fn),
        "received codes",
    )
    assert_scale_equal(row_scales[reverse], scales[expand], "received scales")
    decoded = (codes.float().unflatten(1, (-1, BLOCK)) * scales.unsqueeze(-1)).flatten(1).bfloat16()
    check_layout(offsets, sizes_tensor, sizes, axes["group_sizes"])
    expected_slots = torch.full_like(slots, -1)
    expected_slots[reverse] = torch.arange(expert_idxs.numel(), device=slots.device, dtype=slots.dtype)
    assert torch.equal(slots, expected_slots)
    expected_groups = fp8_group_indices(offsets, slots.numel())
    if expected_groups is None:
        assert group_ids is None
    else:
        assert torch.equal(group_ids, expected_groups)
    grouped_decoded = decoded.new_zeros((slots.numel(), hidden))
    grouped_decoded.index_copy_(0, reverse, decoded[expand])
    decoded_quant = fp8_quant_grouped(grouped_decoded, offsets)
    assert_fp8_equal(kmajor, decoded_quant[2], "decoded K-major codes")
    assert_scale_equal(kmajor_scales, decoded_quant[3], "decoded K-major scales")

    grad = received_tokens(expert_idxs.numel(), hidden, rng)
    padded_grad = grad.new_zeros((sum(sizes), hidden))
    padded_grad.index_copy_(0, reverse, grad)
    reference = fp8_quant_grouped(padded_grad, offsets)
    fused = fp8_dispatch_quant_grad(grad, slots, offsets)
    assert_fp8_equal(fused[0], reference[0], "fused gradient rowwise")
    assert_scale_equal(fused[1], reference[1], "fused gradient rowwise scales")
    assert_fp8_equal(fused[2], reference[2], "fused gradient K-major")
    assert_scale_equal(fused[3], reference[3], "fused gradient K-major scales")

    # Small integers sum exactly in BF16 through either atomic order.
    values = torch.randint(-8, 9, padded_grad.shape, generator=rng, device=padded_grad.device)
    grouped_grad = values.to(torch.bfloat16)
    expected = torch.zeros_like(source)
    expected.index_add_(0, expand, grouped_grad[reverse])
    actual = fp8_dispatch_input_grad(grouped_grad, reverse, expand, source.shape[0])
    assert torch.equal(actual, expected)
