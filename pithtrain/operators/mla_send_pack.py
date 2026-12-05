"""
Compiled MLA projection packing for the zigzag head exchange.
"""

import torch

from pithtrain.kernels import mla_send_pack_bwd, mla_send_pack_fwd, mla_send_pack_rotary_fwd

__all__ = ["pack_mla_zigzag_head_send", "pack_mla_zigzag_rotary_head_send"]


@torch.library.custom_op("pithtrain::mla_head_send_pack", mutates_args=(), device_types="cuda")
def head_send_pack(
    query: torch.Tensor,
    kv: torch.Tensor,
    query_tail: torch.Tensor,
    key_tail: torch.Tensor,
    peers: int,
) -> torch.Tensor:
    return mla_send_pack_fwd(query, kv, query_tail, key_tail, peers)


@head_send_pack.register_fake
def fake_head_send_pack(query, kv, query_tail, key_tail, peers):
    return _empty_peer_payload(query, peers)


def _empty_peer_payload(query, peers):
    batch, seq, heads, _ = query.shape
    return query.new_empty((peers, batch, 2, seq // 2, heads // peers, 768))


@torch.library.custom_op(
    "pithtrain::mla_rotary_head_send_pack", mutates_args=(), device_types="cuda"
)
def rotary_head_send_pack(
    query: torch.Tensor,
    kv: torch.Tensor,
    latent: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    peers: int,
) -> torch.Tensor:
    return mla_send_pack_rotary_fwd(query, kv, latent, cos, sin, peers)


@rotary_head_send_pack.register_fake
def fake_rotary_head_send_pack(query, kv, latent, cos, sin, peers):
    return _empty_peer_payload(query, peers)


@torch.library.custom_op("pithtrain::mla_head_send_adjoint", mutates_args=(), device_types="cuda")
def head_send_adjoint(
    grad: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return mla_send_pack_bwd(grad, cos, sin)


@head_send_adjoint.register_fake
def fake_head_send_adjoint(grad, cos, sin):
    peers, batch, _, block, local_heads, _ = grad.shape
    shape = (batch, 2 * block, peers * local_heads)
    return grad.new_empty((*shape, 256)), grad.new_empty((*shape, 448))


class _MLAHeadSendPack(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, kv, query_tail, key_tail, cos, sin, peers):
        ctx.save_for_backward(cos, sin)
        return head_send_pack(query, kv, query_tail, key_tail, peers)

    @staticmethod
    def backward(ctx, grad):
        cos, sin = ctx.saved_tensors
        peers, batch, _, block, local_heads, _ = grad.shape
        grad_query, grad_kv = head_send_adjoint(grad, cos, sin)
        key_tail = grad[..., 448:512].permute(1, 2, 3, 0, 4, 5)
        shared_key = key_tail.reshape(batch, 2 * block, peers * local_heads, 64).sum(
            dim=2, keepdim=True
        )
        return grad_query, grad_kv, None, shared_key, None, None, None


class _MLARotaryHeadSendPack(_MLAHeadSendPack):
    @staticmethod
    def forward(ctx, query, kv, latent, key_tail, cos, sin, peers):
        ctx.save_for_backward(cos, sin)
        return rotary_head_send_pack(query, kv, latent, cos, sin, peers)


def pack_mla_zigzag_head_send(
    query: torch.Tensor,
    kv: torch.Tensor,
    query_tail: torch.Tensor,
    key_tail: torch.Tensor,
    rotary_posemb: tuple[torch.Tensor, torch.Tensor],
    peers: int,
) -> torch.Tensor:
    """
    Pack the projected Q, K and V slots and return the inverse Q rotary gradient directly.
    """
    return _MLAHeadSendPack.apply(query, kv, query_tail.detach(), key_tail, *rotary_posemb, peers)


def pack_mla_zigzag_rotary_head_send(
    query: torch.Tensor,
    kv: torch.Tensor,
    latent: torch.Tensor,
    key_tail: torch.Tensor,
    rotary_posemb: tuple[torch.Tensor, torch.Tensor],
    peers: int,
) -> torch.Tensor:
    """
    Rotate Q and K while packing the send payload. Route the shared K gradient through key_tail.
    """
    return _MLARotaryHeadSendPack.apply(query, kv, latent.detach(), key_tail, *rotary_posemb, peers)
