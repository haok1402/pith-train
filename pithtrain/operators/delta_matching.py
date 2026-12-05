"""
Causal Delta-Matching FP8 attention as a torch.compile-compatible training operator.
"""

import torch

from pithtrain.kernels import (
    delta_matching_bwd,
    delta_matching_bwd_prepare,
    delta_matching_fwd,
    delta_matching_peer_fwd,
)

__all__ = [
    "delta_matching_attn_func",
    "delta_matching_attn_from_mla_projections",
    "delta_matching_attn_with_query_projection_grad",
    "delta_matching_attn_from_peers",
]


@torch.library.custom_op("pithtrain::delta_matching_attn_fwd", mutates_args=(), device_types="cuda")
def attention_fwd(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, softmax_scale: float
) -> list[torch.Tensor]:
    return list(delta_matching_fwd(query, key, value, softmax_scale))


@attention_fwd.register_fake
def fake_attention_fwd(query, key, value, softmax_scale):
    batch, sequence, num_heads, dim = query.shape
    num_key_heads = key.shape[2]
    group_keys = 8192 // dim

    def operand(heads, block_rows):
        return [
            query.new_empty((batch * heads, sequence, dim), dtype=torch.float8_e4m3fn),
            query.new_empty((batch * heads, sequence // block_rows), dtype=torch.float32),
        ]

    return [
        query.new_empty(query.shape),
        query.new_empty((batch * num_heads, sequence), dtype=torch.float32),
        *operand(num_heads, 2 * group_keys),
        query.new_empty((batch * num_heads, dim, sequence), dtype=torch.float8_e4m3fn),
        *operand(num_key_heads, group_keys),
        query.new_empty((batch * num_key_heads, dim, sequence), dtype=torch.float8_e4m3fn),
        *operand(num_key_heads, group_keys),
    ]


@torch.library.custom_op("pithtrain::delta_matching_attn_bwd", mutates_args=(), device_types="cuda")
def attention_bwd(
    grad_out: torch.Tensor,
    state: list[torch.Tensor],
    softmax_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    backward_state = delta_matching_bwd_prepare(grad_out, tuple(state))
    return delta_matching_bwd(grad_out, tuple(state), backward_state, softmax_scale)


@attention_bwd.register_fake
def fake_attention_bwd(grad_out, state, softmax_scale):
    batch, sequence, num_heads, dim = grad_out.shape
    num_key_heads = state[4].shape[0] // batch

    def gradient(heads):
        return grad_out.new_empty((batch, heads, sequence, dim)).transpose(1, 2)

    return gradient(num_heads), gradient(num_key_heads), gradient(num_key_heads)


def setup_context(ctx, inputs, output):
    ctx.mark_non_differentiable(*output[1:])
    ctx.save_for_backward(*output[1:])
    ctx.softmax_scale = inputs[3]


def backward(ctx, gradients):
    grad_query, grad_key, grad_value = attention_bwd(
        gradients[0], list(ctx.saved_tensors), ctx.softmax_scale
    )
    return grad_query, grad_key, grad_value, None


attention_fwd.register_autograd(backward, setup_context=setup_context)


@torch.library.custom_op(
    "pithtrain::delta_matching_peer_attn_bwd", mutates_args=(), device_types="cuda"
)
def peer_attention_bwd(
    grad_out: torch.Tensor,
    state: list[torch.Tensor],
    softmax_scale: float,
    peers: int,
) -> torch.Tensor:
    state_tuple = tuple(state)
    backward_state = delta_matching_bwd_prepare(grad_out, state_tuple)
    return delta_matching_bwd(grad_out, state_tuple, backward_state, softmax_scale, cp_peers=peers)


@peer_attention_bwd.register_fake
def fake_peer_attention_bwd(grad_out, state, softmax_scale, peers):
    batch, length, heads, dim = grad_out.shape
    return grad_out.new_empty((peers, batch, 2, length // (2 * peers), heads, 3 * dim))


@torch.library.custom_op(
    "pithtrain::delta_matching_peer_attn_fwd", mutates_args=(), device_types="cuda"
)
def peer_attention_fwd(recv: torch.Tensor, softmax_scale: float) -> list[torch.Tensor]:
    return list(delta_matching_peer_fwd(recv, softmax_scale))


@peer_attention_fwd.register_fake
def fake_peer_attention_fwd(recv, softmax_scale):
    peers, batch, _, block, heads, _ = recv.shape
    query = recv.new_empty((batch, 2 * peers * block, heads, 256))
    return fake_attention_fwd(query, query, query, softmax_scale)


def setup_peer_context(ctx, inputs, output):
    recv, ctx.softmax_scale = inputs
    ctx.peers = recv.shape[0]
    ctx.mark_non_differentiable(*output[1:])
    ctx.save_for_backward(*output[1:])


def peer_backward(ctx, gradients):
    return peer_attention_bwd(
        gradients[0], list(ctx.saved_tensors), ctx.softmax_scale, ctx.peers
    ), None


peer_attention_fwd.register_autograd(peer_backward, setup_context=setup_peer_context)


def delta_matching_attn_from_peers(recv: torch.Tensor, softmax_scale: float) -> torch.Tensor:
    """
    Apply causal attention to a zigzag peer-first receive payload and return dQKV in peer order.
    """
    return peer_attention_fwd(recv, softmax_scale)[0]


@torch.library.custom_op(
    "pithtrain::delta_matching_query_projection_bwd", mutates_args=(), device_types="cuda"
)
def query_projection_bwd(
    grad_out: torch.Tensor,
    state: list[torch.Tensor],
    softmax_scale: float,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    state_tuple = tuple(state)
    backward_state = delta_matching_bwd_prepare(grad_out, state_tuple)
    return delta_matching_bwd(
        grad_out, state_tuple, backward_state, softmax_scale, query_rotary=(cos, sin)
    )


@query_projection_bwd.register_fake
def fake_query_projection_bwd(grad_out, state, softmax_scale, cos, sin):
    _, grad_key, grad_value = fake_attention_bwd(grad_out, state, softmax_scale)
    return grad_out.new_empty(grad_out.shape), grad_key, grad_value


@torch.library.custom_op(
    "pithtrain::delta_matching_mla_split_fwd", mutates_args=(), device_types="cuda"
)
def mla_split_fwd(
    query: torch.Tensor,
    kv: torch.Tensor,
    query_tail: torch.Tensor,
    key_tail: torch.Tensor,
    softmax_scale: float,
) -> list[torch.Tensor]:
    key_prefix, value = kv.split((192, 256), dim=-1)
    return list(
        delta_matching_fwd(
            query,
            key_prefix,
            value,
            softmax_scale,
            mla_tails=(query_tail, key_tail.squeeze(2)),
        )
    )


@mla_split_fwd.register_fake
def fake_mla_split_fwd(query, kv, query_tail, key_tail, softmax_scale):
    return fake_attention_fwd(query, query, query, softmax_scale)


class _MLASplitProjectionAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, kv, query_tail, key_tail, cos, sin, softmax_scale):
        output, *state = mla_split_fwd(query, kv, query_tail, key_tail, softmax_scale)
        ctx.softmax_scale = softmax_scale
        ctx.save_for_backward(cos, sin, *state)
        return output

    @staticmethod
    def backward(ctx, grad_out):
        cos, sin, *state = ctx.saved_tensors
        grad_query, grad_key, grad_value = query_projection_bwd(
            grad_out,
            state,
            ctx.softmax_scale,
            cos,
            sin,
        )
        grad_kv = torch.cat((grad_key[..., :192], grad_value), dim=-1)
        grad_key_tail = grad_key[..., 192:].sum(dim=2, keepdim=True)
        return grad_query, grad_kv, None, grad_key_tail, None, None, None


def delta_matching_attn_from_mla_projections(
    query: torch.Tensor,
    kv: torch.Tensor,
    query_tail: torch.Tensor,
    key_tail: torch.Tensor,
    rotary_posemb: tuple[torch.Tensor, torch.Tensor],
    softmax_scale: float,
) -> torch.Tensor:
    """
    Consume 4K CP1 MLA projections and rotated tails without assembling BF16 Q or K.
    """
    return _MLASplitProjectionAttention.apply(
        query,
        kv,
        query_tail.detach(),
        key_tail,
        *rotary_posemb,
        softmax_scale,
    )


class _MLAQueryProjectionAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, projected_query, cos, sin, softmax_scale):
        output, *state = attention_fwd(query, key, value, softmax_scale)
        ctx.softmax_scale = softmax_scale
        ctx.save_for_backward(cos, sin, *state)
        return output

    @staticmethod
    def backward(ctx, grad_out):
        cos, sin, *state = ctx.saved_tensors
        grad_query, grad_key, grad_value = query_projection_bwd(
            grad_out, state, ctx.softmax_scale, cos, sin
        )
        return None, grad_key, grad_value, grad_query, None, None, None


def delta_matching_attn_with_query_projection_grad(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    projected_query: torch.Tensor,
    rotary_posemb: tuple[torch.Tensor, torch.Tensor],
    softmax_scale: float,
) -> torch.Tensor:
    """
    Use the ordinary forward and return dQ directly to GLM's pre-RoPE projection.
    """
    return _MLAQueryProjectionAttention.apply(
        query.detach(), key, value, projected_query, *rotary_posemb, softmax_scale
    )


def delta_matching_attn_func(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    softmax_scale: float | None = None,
    causal: bool = True,
) -> torch.Tensor:
    """
    Apply causal FP8 Delta-Matching self-attention on an SM90 CUDA device.

    Query has shape (batch, sequence, query_heads, head_dim). Key and value have
    shape (batch, sequence, kv_heads, head_dim). All three inputs are BF16 on the
    same CUDA device and may be strided. Each KV head serves a consecutive group
    of query_heads // kv_heads query heads. Head dim is 128 or 256 and sequence
    length must be a positive multiple of 256 or 128, respectively.

    The softmax scale defaults to head_dim ** -0.5. An explicit scale must be
    positive and finite. Causal must be true. Returns a contiguous BF16 tensor
    with the query shape. First-order backward accepts any BF16 gradient with
    that shape, including strided or expanded tensors. It uses the matched
    correction from its own FP8 operand products and returns deterministic
    BF16 gradients of query, key and value. Quantization and key centering
    use straight-through gradients.
    """
    if not causal:
        raise ValueError("Delta-Matching attention requires causal=True")
    if softmax_scale is None:
        softmax_scale = query.shape[-1] ** -0.5
    return attention_fwd(query, key, value, softmax_scale)[0]
