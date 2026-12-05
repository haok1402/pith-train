import pytest
import torch

from pithtrain.contexts import distributed
from pithtrain.modules.distributed import DistributedCfg
from pithtrain.operators.cp_head import cp_head, cp_head_packed_qkv, pack_cp_head_qkv
from pithtrain.operators.flash_attn_v4 import flash_attn_func, flash_attn_varlen_func
from tests.kernels.common import rel_l2
from tests.utilities import launch


def verify(packed: bool, sinks: bool, qkv: bool) -> None:
    group, device = distributed.cp_group, distributed.device
    rank = group.rank()
    batch, seq, dim = (1 if packed else 2), 130, 64
    scale = dim**-0.5
    size = seq // group.size()
    span = slice(rank * size, (rank + 1) * size)
    bounds = [0, 3, 81, 81, seq]
    cu = torch.tensor(bounds, dtype=torch.int32, device=device) if packed else None
    torch.manual_seed(42)
    alloc = dict(device=device, dtype=torch.bfloat16)
    kv_heads = 4 if qkv else 2
    q, k, v, dout = (torch.randn(batch, seq, h, dim, **alloc) for h in (4, kv_heads, kv_heads, 4))
    opts = dict(window_size=(31, 0), learnable_sink=torch.randn(4, **alloc)) if sinks else {}

    local = tuple(t[:, span].contiguous().requires_grad_() for t in (q, k, v))
    if qkv:
        send = pack_cp_head_qkv(local, group.size())
        out = cp_head_packed_qkv(send, scale, group)
    else:
        out = cp_head(*local, scale, group, cu, **opts)
    out.backward(dout[:, span])

    ref_inputs = tuple(t.requires_grad_() for t in (q, k, v))
    if packed:
        inputs = tuple(t.squeeze(0) for t in ref_inputs)
        ref = flash_attn_varlen_func(*inputs, cu, seq, scale, causal=True, **opts).unsqueeze(0)
    else:
        ref = flash_attn_func(*ref_inputs, scale, causal=True, **opts)
    ref.backward(dout)
    expected = (ref, *(t.grad for t in ref_inputs))
    actual = (out, *(t.grad for t in local))
    for got, want in zip(actual, expected):
        assert rel_l2(got, want[:, span]) < 9e-3


HEAD_CASES = [
    (False, False, False),
    (True, False, False),
    (True, True, False),
    (False, False, True),
]


@pytest.mark.parametrize("packed,sinks,qkv", HEAD_CASES)
def test_cp_head(packed: bool, sinks: bool, qkv: bool) -> None:
    cfg = DistributedCfg()
    cfg.context_parallel_size = 2
    launch(cfg, verify, packed, sinks, qkv)
