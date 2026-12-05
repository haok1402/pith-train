"""Check MLA packing against the FP32 rotary equation at the model's dense shapes."""

import pytest
import torch

from pithtrain.kernels import mla_qkv_pack_fwd, mla_qkv_pack_supported
from tests.kernels.cases import params, seed_of
from tests.kernels.common import randn


@pytest.mark.parametrize("case", params("mla_qkv_pack"))
def test_mla_qkv_pack(case):
    batch, seq, heads, dim, rope = (case["axes"][key] for key in ("B", "Sq", "Hq", "D", "rope"))
    peers = case["axes"].get("cp", 1)
    gen = torch.Generator(device="cuda").manual_seed(seed_of(case))
    query = randn(gen, batch, seq, heads, dim)
    key_value = randn(gen, batch, seq, heads, 2 * dim - rope)
    key_tail = randn(gen, batch, seq, 1, 2 * rope)[..., rope:]
    angles = randn(gen, 1, seq, rope).float()
    cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
    assert mla_qkv_pack_supported(query, key_tail, dim, cos, sin)

    def rotate(tail):
        tail = tail.float()
        split = torch.cat((tail[..., ::2], tail[..., 1::2]), dim=-1)
        first, second = split.chunk(2, dim=-1)
        perpendicular = torch.cat((-second, first), dim=-1)
        return (
            split * cos.unsqueeze(2).float() + perpendicular * sin.unsqueeze(2).float()
        ).bfloat16()

    q_plain, q_tail = query.split((dim - rope, rope), dim=-1)
    k_plain, value = key_value.split((dim - rope, dim), dim=-1)
    expected = torch.cat(
        (q_plain, rotate(q_tail), k_plain, rotate(key_tail).expand_as(q_tail), value), dim=-1
    )
    if peers > 1:
        expected = expected.view(batch, 2, seq // 2, peers, heads // peers, 3 * dim)
        expected = expected.permute(3, 0, 1, 2, 4, 5)
    out = torch.empty_like(expected, memory_format=torch.contiguous_format) if peers > 1 else None
    actual = mla_qkv_pack_fwd(query, key_value, key_tail, cos, sin, peers, out=out)
    if out is not None:
        assert actual is out
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
