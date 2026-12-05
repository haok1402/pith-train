"""Pack MLA projections for local BF16 packed attention."""

import torch

from pithtrain.kernels import mla_qkv_pack_fwd

__all__ = ["pack_local_mla_qkv"]


@torch.library.custom_op("pithtrain::pack_local_mla_qkv", mutates_args=())
def pack_local_mla_qkv(
    query: torch.Tensor,
    key_value: torch.Tensor,
    key_tail: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Rotate the 64-channel MLA tails and return the combined QKV tensor."""
    return mla_qkv_pack_fwd(query, key_value, key_tail, cos, sin)


@pack_local_mla_qkv.register_fake
def _fake_pack(query, key_value, key_tail, cos, sin):
    return query.new_empty((*query.shape[:-1], 3 * query.shape[-1]))


def _setup_pack(ctx, inputs, output):
    *_, cos, sin = inputs
    ctx.save_for_backward(cos, sin)


def _pack_backward(ctx, grad):
    cos, sin = ctx.saved_tensors
    cos_even, cos_odd = cos.float().unsqueeze(2).chunk(2, dim=-1)
    sin_even, sin_odd = sin.float().unsqueeze(2).chunk(2, dim=-1)

    def rotate_adjoint(tail):
        first, second = tail.float().chunk(2, dim=-1)
        even = first * cos_even + second * sin_odd
        odd = second * cos_odd - first * sin_even
        return torch.stack((even, odd), dim=-1).flatten(-2).to(tail.dtype)

    dq_plain, dq_tail, dk_plain, dk_tail, dv = grad.split((192, 64, 192, 64, 256), dim=-1)
    dq = torch.cat((dq_plain, rotate_adjoint(dq_tail)), dim=-1)
    dkv = torch.cat((dk_plain, dv), dim=-1)
    dk_shared = rotate_adjoint(dk_tail.sum(dim=2, keepdim=True))
    return dq, dkv, dk_shared, None, None


pack_local_mla_qkv.register_autograd(_pack_backward, setup_context=_setup_pack)
