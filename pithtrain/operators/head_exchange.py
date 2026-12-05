"""
Ulysses-style context parallelism for causal softmax attention.
"""

import torch
from torch.distributed import ProcessGroup, all_to_all_single, get_rank, get_world_size
from torch.distributed.distributed_c10d import _resolve_process_group

from pithtrain.operators.cp_sequence import zigzag_varlen_index
from pithtrain.operators.flash_attn_v4 import (
    flash_attn_func,
    flash_attn_qkvpacked_func,
    flash_attn_varlen_func,
)

__all__ = [
    "head_exchange_attention",
    "head_exchange_qkvpacked_attention",
    "pack_head_exchange_qkv",
    "validate_head_exchange_heads",
]


def validate_head_exchange_heads(num_heads: int, num_kv_heads: int, cp_size: int) -> None:
    """
    Each peer must receive equally many complete query and KV head groups.
    """
    if num_heads % cp_size or num_kv_heads % cp_size:
        raise ValueError(
            f"head_exchange requires num_attention_heads ({num_heads}) and "
            f"num_key_value_heads ({num_kv_heads}) to be divisible by context_parallel_size "
            f"({cp_size}); KV head replication is unsupported"
        )
    if num_heads % num_kv_heads:
        raise ValueError(
            "head_exchange requires num_attention_heads to be divisible by num_key_value_heads"
        )


@torch.library.custom_op("pithtrain::head_all_to_all", mutates_args=())
def _head_all_to_all(send: torch.Tensor, group_name: str) -> torch.Tensor:
    recv = torch.empty_like(send)
    all_to_all_single(recv, send, group=_resolve_process_group(group_name))
    return recv


@_head_all_to_all.register_fake
def _(send: torch.Tensor, group_name: str) -> torch.Tensor:
    return torch.empty_like(send)


def _setup_context(ctx, inputs: tuple, output: torch.Tensor) -> None:
    _, ctx.group_name = inputs


def _backward(ctx, grad: torch.Tensor) -> tuple:
    return _head_all_to_all(grad.contiguous(), ctx.group_name), None


_head_all_to_all.register_autograd(_backward, setup_context=_setup_context)


def _pack_heads(x: torch.Tensor, cp_size: int) -> torch.Tensor:
    # Keep peer first for the all-to-all. Flatten each peer's head and feature axes for packing.
    return x.unflatten(2, (cp_size, -1)).permute(2, 0, 1, 3, 4).flatten(3)


def pack_head_exchange_qkv(parts: tuple[torch.Tensor, ...], cp_size: int) -> torch.Tensor:
    """Pack dense BSHD parts with the same head count into peer-first zigzag send order."""
    batch, seq, heads, _ = parts[0].shape
    return torch.cat(
        tuple(
            part.reshape(batch, 2, seq // 2, cp_size, heads // cp_size, part.size(-1)).permute(
                3, 0, 1, 2, 4, 5
            )
            for part in parts
        ),
        dim=-1,
    )


def _dense_sequence_from_peers(recv: torch.Tensor) -> torch.Tensor:
    cp_size, batch, _, block, *features = recv.shape
    front = recv[:, :, 0].transpose(0, 1)
    back = recv[:, :, 1].flip(0).transpose(0, 1)
    return torch.cat((front, back), dim=1).reshape(batch, 2 * cp_size * block, *features)


def _dense_sequence_to_peers(out: torch.Tensor, cp_size: int) -> torch.Tensor:
    batch, seq, *features = out.shape
    blocks = out.reshape(batch, 2, cp_size, seq // (2 * cp_size), *features)
    return torch.stack((blocks[:, 0].transpose(0, 1), blocks[:, 1].flip(1).transpose(0, 1)), dim=2)


def head_exchange_qkvpacked_attention(
    send: torch.Tensor, *, cp_group: ProcessGroup, softmax_scale: float
) -> torch.Tensor:
    """
    Run dense causal attention on peer-first packed QKV with equal Q, K and V widths.

    The send order is (CP, B, 2, local S / 2, local H, 3 * D). The result is BSHD
    with local zigzag sequence blocks and all heads.
    """
    cp_size, batch, _, block, local_heads, width = send.shape
    group_name = cp_group.group_name
    qkv = _dense_sequence_from_peers(_head_all_to_all(send.contiguous(), group_name))
    out = flash_attn_qkvpacked_func(qkv, softmax_scale)
    recv = _head_all_to_all(_dense_sequence_to_peers(out, cp_size).contiguous(), group_name)
    return recv.permute(1, 2, 3, 0, 4, 5).reshape(
        batch, 2 * block, cp_size * local_heads, width // 3
    )


def head_exchange_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cp_group: ProcessGroup,
    softmax_scale: float,
    cu_seqlens: torch.Tensor | None = None,
    window_size: tuple[int | None, int | None] = (None, None),
    learnable_sink: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Attend to full causal sequences on local heads and return the original zigzag sequence shard.

    Inputs are BSHD with complete heads and zigzag tokens. Q and KV head counts must both divide evenly
    over CP ranks. Packed inputs have B=1 and whole-sample cu_seqlens, with each document padded
    to a multiple of 2 * CP. A sink, if present, supplies one logit per global query head.
    """
    batch, local_seq, num_heads, qk_dim = q.shape
    cp_size = get_world_size(cp_group)
    num_kv_heads, v_dim = v.shape[-2:]
    validate_head_exchange_heads(num_heads, num_kv_heads, cp_size)
    local_heads, local_kv_heads = num_heads // cp_size, num_kv_heads // cp_size
    full_seq = local_seq * cp_size

    if cu_seqlens is None:
        if local_seq % 2:
            raise ValueError("head_exchange requires two equal zigzag blocks per CP rank")
    else:
        if batch != 1:
            raise ValueError("packed head_exchange requires micro_batch_size=1")
        to_rank_order = torch.cat(
            [zigzag_varlen_index(rank, cp_size, cu_seqlens, full_seq) for rank in range(cp_size)]
        )
        to_sequence_order = to_rank_order.argsort()

    send = torch.cat(
        (_pack_heads(q, cp_size), _pack_heads(k, cp_size), _pack_heads(v, cp_size)), dim=-1
    )
    recv = _head_all_to_all(send, cp_group.group_name)
    if cu_seqlens is None:
        ordered = _dense_sequence_from_peers(recv.unflatten(2, (2, local_seq // 2)))
    else:
        ordered = recv.transpose(0, 1).reshape(batch, to_rank_order.numel(), -1, send.shape[-1])
        ordered = ordered.index_select(1, to_sequence_order).flatten(1, 2)
    q, k, v = ordered.split(
        (local_heads * qk_dim, local_kv_heads * qk_dim, local_kv_heads * v_dim), dim=-1
    )
    q, k, v = (
        q.unflatten(-1, (local_heads, qk_dim)),
        k.unflatten(-1, (local_kv_heads, qk_dim)),
        v.unflatten(-1, (local_kv_heads, v_dim)),
    )
    sink = (
        learnable_sink.narrow(0, get_rank(cp_group) * local_heads, local_heads)
        if learnable_sink is not None
        else None
    )
    kwargs = dict(
        softmax_scale=softmax_scale, causal=True, window_size=window_size, learnable_sink=sink
    )
    if cu_seqlens is None:
        out = flash_attn_func(q, k, v, **kwargs)
        recv = _head_all_to_all(
            _dense_sequence_to_peers(out, cp_size).contiguous(), cp_group.group_name
        )
        return recv.permute(1, 2, 3, 0, 4, 5).reshape(batch, local_seq, num_heads, v_dim)
    else:
        out = flash_attn_varlen_func(
            q.squeeze(0), k.squeeze(0), v.squeeze(0), cu_seqlens, full_seq, **kwargs
        ).unsqueeze(0)

    send = out.reshape(batch, to_rank_order.numel(), -1, local_heads, v_dim)
    send = send.index_select(1, to_rank_order).reshape(
        batch, cp_size, local_seq, local_heads, v_dim
    )
    recv = _head_all_to_all(send.transpose(0, 1).contiguous(), cp_group.group_name)
    return recv.permute(1, 2, 0, 3, 4).reshape(batch, local_seq, num_heads, v_dim)
