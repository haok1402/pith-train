"""
The two sequence layouts under context parallelism, and the collectives that move between them.

Softmax attention uses zigzag, which pairs an early block with a late one so causal work
balances across ranks. A linear-attention recurrence cannot: its state flows from rank to rank,
so it needs contiguous, where rank order is sequence order. A hybrid model runs both kinds of
layer and converts the hidden stream at each boundary. Contiguous is also what lets a causal
convolution fetch the tokens before its shard from the previous rank.
"""

from functools import lru_cache
from typing import Literal

import torch
from torch.distributed import (
    P2POp,
    ProcessGroup,
    all_to_all,
    all_to_all_single,
    batch_isend_irecv,
    get_global_rank,
    get_rank,
    get_world_size,
    irecv,
    isend,
)
from torch.distributed.distributed_c10d import _resolve_process_group

__all__ = [
    "zigzag_spans",
    "zigzag_varlen_index",
    "zigzag_to_contiguous",
    "contiguous_to_zigzag",
    "exchange_zigzag_heads",
    "exchange_zigzag_head_input",
    "exchange_zigzag_head_output",
    "exchange_zigzag_head_payload",
    "reorder_zigzag_head_receive",
    "prepend_conv_state",
]

SequenceLayout = Literal["zigzag", "contiguous"]


def _block_ids(cp_rank: int, cp_size: int, layout: SequenceLayout) -> tuple[int, int]:
    """
    Which two of the 2 * cp_size blocks this rank holds, front first.
    """
    match layout:
        case "zigzag":
            return cp_rank, 2 * cp_size - cp_rank - 1
        case "contiguous":
            return 2 * cp_rank, 2 * cp_rank + 1
        case _:
            raise ValueError(f"unknown CP sequence layout: {layout!r}")


def zigzag_spans(cp_rank: int, cp_size: int, seq_len: int) -> tuple[range, range]:
    """
    The two ranges of the global sequence this rank holds under zigzag, front block then back.

    Call this rather than restating the arithmetic: the data loader, every forward_posemb and
    the relayout below must agree on one partition, and a disagreement mistrains silently.
    """
    block = seq_len // (2 * cp_size)
    front, back = _block_ids(cp_rank, cp_size, "zigzag")
    return range(front * block, (front + 1) * block), range(back * block, (back + 1) * block)


def zigzag_varlen_index(
    cp_rank: int, cp_size: int, cu_seqlens: torch.Tensor, seq_len: int
) -> torch.Tensor:
    """
    Global token indices for this rank, with each document's front and back blocks adjacent.

    cu_seqlens and seq_len describe the whole packed sample. Under CP, pad each document to a
    multiple of 2 * cp_size: every rank then has the same local boundaries, cu_seqlens // cp_size.
    Passing seq_len separately avoids reading it from the device.
    """
    # Checked on the device, since reading cu_seqlens back to the host would sync the stream.
    valid = (cu_seqlens[0] == 0) & (cu_seqlens.diff() >= 0).all() & (cu_seqlens[-1] == seq_len)
    if cp_size > 1:
        valid &= (cu_seqlens % (2 * cp_size) == 0).all()
    torch._assert_async(
        valid,
        "cu_seqlens must be the whole packed sample's boundaries, each document padded to a "
        "multiple of 2 * cp_size under context parallelism",
    )
    cu_local = cu_seqlens // cp_size
    t = torch.arange(seq_len // cp_size, device=cu_seqlens.device, dtype=cu_seqlens.dtype)
    # right=True skips repeated boundaries from empty documents.
    doc = torch.searchsorted(cu_local, t, right=True) - 1
    offset, block = t - cu_local[doc], (cu_local[doc + 1] - cu_local[doc]) // 2
    front, back = _block_ids(cp_rank, cp_size, "zigzag")
    return cu_seqlens[doc] + torch.where(offset < block, front * block, (back - 1) * block) + offset


@lru_cache(maxsize=None)
def _relayout_plan(
    cp_rank: int, cp_size: int, source: SequenceLayout, target: SequenceLayout
) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]:
    """
    Which of this rank's two blocks each peer takes, and where each peer's reply lands.

    Entries are (first slot, count), a slice of the rank's two blocks. Both sides walk peers in
    rank order and break ties by block index, so a sender and its receiver agree on the wire
    order without exchanging it.
    """
    assert source != target, f"relayout from {source!r} to itself"
    src = _block_ids(cp_rank, cp_size, source)
    dst = _block_ids(cp_rank, cp_size, target)

    send: list[tuple[int, int]] = []
    recv: list[tuple[int, int]] = []
    for peer in range(cp_size):
        wanted = _block_ids(peer, cp_size, target)
        slots = sorted(slot for slot, block in enumerate(src) if block in wanted)
        send.append((slots[0] if slots else 0, len(slots)))
        offered = _block_ids(peer, cp_size, source)
        slots = sorted(dst.index(block) for block in dst if block in offered)
        recv.append((slots[0] if slots else 0, len(slots)))

    assert sorted(i for slot, count in send for i in range(slot, slot + count)) == [0, 1], send
    assert sorted(i for slot, count in recv for i in range(slot, slot + count)) == [0, 1], recv
    return tuple(send), tuple(recv)


def _relayout(
    x: torch.Tensor, group: ProcessGroup, source: SequenceLayout, target: SequenceLayout
) -> torch.Tensor:
    """
    Move [B, S, D] from the source layout to the target one with a single all-to-all.

    Both layouts cut the sequence into 2 * cp_size blocks and give each rank two of them,
    differing only in which two. So the conversion is an exchange: send each peer the blocks it
    will own, receive the ones this rank will own, and write them straight into the result. That
    result is allocated here because DualPipeV frees stage outputs by hand and needs them to own
    their storage.
    """
    cp_rank, cp_size = get_rank(group), get_world_size(group)
    send_plan, recv_plan = _relayout_plan(cp_rank, cp_size, source, target)

    B, S, D = x.shape
    block = S // 2
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    for src_row, dst_row in zip(x.reshape(B, 2, block, D), out.view(B, 2, block, D)):
        all_to_all(
            [dst_row[slot : slot + count] for slot, count in recv_plan],
            [src_row[slot : slot + count] for slot, count in send_plan],
            group=group,
        )
    return out


@torch.library.custom_op("pithtrain::zigzag_to_contiguous", mutates_args=())
def _z2c(x: torch.Tensor, group_name: str) -> torch.Tensor:
    return _relayout(x, _resolve_process_group(group_name), "zigzag", "contiguous")


@torch.library.custom_op("pithtrain::contiguous_to_zigzag", mutates_args=())
def _c2z(x: torch.Tensor, group_name: str) -> torch.Tensor:
    return _relayout(x, _resolve_process_group(group_name), "contiguous", "zigzag")


@_z2c.register_fake
def _(x: torch.Tensor, group_name: str) -> torch.Tensor:
    return torch.empty_like(x, memory_format=torch.contiguous_format)


@_c2z.register_fake
def _(x: torch.Tensor, group_name: str) -> torch.Tensor:
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def _setup_context(ctx, inputs: tuple, output: torch.Tensor) -> None:
    _, ctx.group_name = inputs


def _z2c_backward(ctx, grad: torch.Tensor) -> tuple:
    return _c2z(grad, ctx.group_name), None


def _c2z_backward(ctx, grad: torch.Tensor) -> tuple:
    return _z2c(grad, ctx.group_name), None


_z2c.register_autograd(_z2c_backward, setup_context=_setup_context)
_c2z.register_autograd(_c2z_backward, setup_context=_setup_context)


def zigzag_to_contiguous(x: torch.Tensor, cp_group: ProcessGroup) -> torch.Tensor:
    """
    Reshard the hidden states for a linear-attention recurrence, which needs each rank to hold
    one contiguous run of the sequence. They arrive zigzag only because the model also has
    softmax attention layers, whose ring attention needs that pairing to balance causal work.
    """
    return _z2c(x, cp_group.group_name)


def contiguous_to_zigzag(x: torch.Tensor, cp_group: ProcessGroup) -> torch.Tensor:
    """
    Reshard the hidden states back to zigzag on the way out of a linear-attention run, for the
    softmax attention layers that follow.
    """
    return _c2z(x, cp_group.group_name)


def _zigzag_head_send(x: torch.Tensor, cp_size: int) -> torch.Tensor:
    batch, seq, heads, width = x.shape
    return (
        x.reshape(batch, 2, seq // 2, cp_size, heads // cp_size, width)
        .permute(3, 0, 1, 2, 4, 5)
        .contiguous()
    )


def reorder_zigzag_head_receive(recv: torch.Tensor) -> torch.Tensor:
    """
    Place the peer-first receive payload in ascending global sequence order.
    """
    cp_size, batch, _, block, heads, width = recv.shape
    # Front blocks arrive in ascending rank order and back blocks in descending rank order.
    front = recv[:, :, 0].transpose(0, 1)
    back = recv[:, :, 1].flip(0).transpose(0, 1)
    return torch.cat((front, back), dim=1).reshape(batch, 2 * cp_size * block, heads, width)


def _restore_zigzag_sequence(recv: torch.Tensor) -> torch.Tensor:
    cp_size, batch, _, block, heads, width = recv.shape
    return recv.permute(1, 2, 3, 0, 4, 5).reshape(batch, 2 * block, cp_size * heads, width)


def _pack_zigzag_head_output(x: torch.Tensor, cp_size: int) -> torch.Tensor:
    batch, seq, heads, width = x.shape
    blocks = x.reshape(batch, 2, cp_size, seq // (2 * cp_size), heads, width)
    front = blocks[:, 0].transpose(0, 1)
    back = blocks[:, 1].flip(1).transpose(0, 1)
    return torch.stack((front, back), dim=2)


@torch.library.custom_op("pithtrain::exchange_zigzag_heads", mutates_args=())
def _exchange_zigzag_heads(
    x: torch.Tensor, cp_size: int, group_name: str, to_heads: bool
) -> torch.Tensor:
    group = _resolve_process_group(group_name)
    if to_heads:
        send = _zigzag_head_send(x, cp_size)
    else:
        batch, seq, heads, width = x.shape
        block = seq // (2 * cp_size)
        blocks = x.reshape(batch, 2, cp_size, block, heads, width)
        send = torch.stack((blocks[:, 0], blocks[:, 1].flip(1)), dim=2)
        send = send.transpose(0, 1).contiguous()
    recv = torch.empty_like(send)
    all_to_all_single(recv, send, group=group)
    if to_heads:
        return reorder_zigzag_head_receive(recv)
    return _restore_zigzag_sequence(recv)


@torch.library.custom_op("pithtrain::exchange_zigzag_head_peers", mutates_args=())
def _exchange_zigzag_head_peers(
    x: torch.Tensor, cp_size: int, group_name: str, to_heads: bool
) -> torch.Tensor:
    # The forward result remains in peer order and the adjoint consumes that order.
    send = _zigzag_head_send(x, cp_size) if to_heads else x.contiguous()
    recv = _all_to_all_head_peers(send, group_name)
    return recv if to_heads else _restore_zigzag_sequence(recv)


def _all_to_all_head_peers(send: torch.Tensor, group_name: str) -> torch.Tensor:
    recv = torch.empty_like(send)
    all_to_all_single(recv, send, group=_resolve_process_group(group_name))
    return recv


@torch.library.custom_op("pithtrain::exchange_zigzag_head_payload", mutates_args=())
def _exchange_zigzag_head_payload(send: torch.Tensor, group_name: str) -> torch.Tensor:
    return _all_to_all_head_peers(send.contiguous(), group_name)


@_exchange_zigzag_head_payload.register_fake
def _fake_exchange_zigzag_head_payload(send, group_name):
    return send.new_empty(send.shape)


def _setup_head_payload(ctx, inputs, output):
    _, ctx.group_name = inputs


def _head_payload_backward(ctx, grad):
    return _exchange_zigzag_head_payload(grad, ctx.group_name), None


_exchange_zigzag_head_payload.register_autograd(
    _head_payload_backward,
    setup_context=_setup_head_payload,
)


@_exchange_zigzag_head_peers.register_fake
def _fake_exchange_zigzag_head_peers(x, cp_size, group_name, to_heads):
    if to_heads:
        batch, seq, heads, width = x.shape
        return x.new_empty((cp_size, batch, 2, seq // 2, heads // cp_size, width))
    return _restore_zigzag_sequence(x.new_empty(x.shape))


@_exchange_zigzag_heads.register_fake
def _fake_exchange_zigzag_heads(x, cp_size, group_name, to_heads):
    batch, seq, heads, width = x.shape
    if to_heads:
        return x.new_empty((batch, seq * cp_size, heads // cp_size, width))
    return x.new_empty((batch, seq // cp_size, heads * cp_size, width))


def _setup_head_exchange(ctx, inputs, output):
    _, ctx.cp_size, ctx.group_name, ctx.to_heads = inputs


def _head_exchange_backward(ctx, grad):
    return (
        _exchange_zigzag_heads(grad, ctx.cp_size, ctx.group_name, not ctx.to_heads),
        None,
        None,
        None,
    )


_exchange_zigzag_heads.register_autograd(
    _head_exchange_backward, setup_context=_setup_head_exchange
)


def _head_peer_exchange_backward(ctx, grad):
    return (
        _exchange_zigzag_head_peers(grad, ctx.cp_size, ctx.group_name, not ctx.to_heads),
        None,
        None,
        None,
    )


_exchange_zigzag_head_peers.register_autograd(
    _head_peer_exchange_backward, setup_context=_setup_head_exchange
)


def exchange_zigzag_head_input(
    x: torch.Tensor,
    cp_group: ProcessGroup,
    *,
    reorder: bool = True,
) -> torch.Tensor:
    """
    Exchange local input heads, with optional global-sequence reorder.
    """
    recv = _exchange_zigzag_head_peers(x, cp_group.size(), cp_group.group_name, True)
    return reorder_zigzag_head_receive(recv) if reorder else recv


def exchange_zigzag_head_payload(send: torch.Tensor, cp_group: ProcessGroup) -> torch.Tensor:
    """
    Exchange an already packed peer-first head payload, with a peer-first adjoint.
    """
    return _exchange_zigzag_head_payload(send, cp_group.group_name)


def exchange_zigzag_head_output(x: torch.Tensor, cp_group: ProcessGroup) -> torch.Tensor:
    """
    Return head-sharded attention output to local zigzag sequence order.
    """
    send = _pack_zigzag_head_output(x, cp_group.size())
    return _restore_zigzag_sequence(exchange_zigzag_head_payload(send, cp_group))


def exchange_zigzag_heads(
    x: torch.Tensor, cp_group: ProcessGroup, *, to_heads: bool
) -> torch.Tensor:
    """
    Exchange [B, local zigzag sequence, all heads, D] for [B, full sequence, local heads, D],
    or do the inverse. All ranks must hold equal-sized sequence and head shards. This lets
    independent attention heads see the full causal sequence while the residual stays zigzag.
    """
    return _exchange_zigzag_heads(x, cp_group.size(), cp_group.group_name, to_heads)


def _shift(payload: torch.Tensor, into: torch.Tensor, group: ProcessGroup, forward: bool) -> None:
    """
    Send payload one hop (+1 if forward else -1) and receive the peer payload into the buffer.
    """
    cp_rank, cp_size = get_rank(group), get_world_size(group)
    send_to = cp_rank + 1 if forward else cp_rank - 1
    recv_from = cp_rank - 1 if forward else cp_rank + 1
    ops = []
    if 0 <= send_to < cp_size:
        ops.append(P2POp(isend, payload, get_global_rank(group, send_to), group))
    if 0 <= recv_from < cp_size:
        ops.append(P2POp(irecv, into, get_global_rank(group, recv_from), group))
    for work in batch_isend_irecv(ops):
        work.wait()


@torch.library.custom_op("pithtrain::prepend_conv_state", mutates_args=())
def _prepend(x: torch.Tensor, width: int, group_name: str) -> torch.Tensor:
    B, _, D = x.shape
    pad = torch.zeros(B, width, D, dtype=x.dtype, device=x.device)
    _shift(x[:, -width:].contiguous(), pad, _resolve_process_group(group_name), forward=True)
    return torch.cat([pad, x], dim=1)


@_prepend.register_fake
def _(x: torch.Tensor, width: int, group_name: str) -> torch.Tensor:
    B, S, D = x.shape
    return torch.empty((B, S + width, D), dtype=x.dtype, device=x.device)


@torch.library.custom_op("pithtrain::prepend_conv_state_bwd", mutates_args=())
def _prepend_bwd(grad: torch.Tensor, width: int, group_name: str) -> torch.Tensor:
    B, _, D = grad.shape
    tail = torch.zeros(B, width, D, dtype=grad.dtype, device=grad.device)
    _shift(grad[:, :width].contiguous(), tail, _resolve_process_group(group_name), forward=False)
    dx = grad[:, width:].clone(memory_format=torch.contiguous_format)
    dx[:, -width:] += tail
    return dx


@_prepend_bwd.register_fake
def _(grad: torch.Tensor, width: int, group_name: str) -> torch.Tensor:
    B, S, D = grad.shape
    return torch.empty((B, S - width, D), dtype=grad.dtype, device=grad.device)


def _prepend_setup_context(ctx, inputs: tuple, output: torch.Tensor) -> None:
    _, ctx.width, ctx.group_name = inputs


def _prepend_backward(ctx, grad: torch.Tensor) -> tuple:
    return _prepend_bwd(grad, ctx.width, ctx.group_name), None, None


_prepend.register_autograd(_prepend_backward, setup_context=_prepend_setup_context)


def prepend_conv_state(x: torch.Tensor, width: int, cp_group: ProcessGroup) -> torch.Tensor:
    """
    Left-pad [B, S, D] with the width tokens before this shard, fetched from the previous rank.

    Those rows are the conv state a causal depthwise convolution needs for its first width
    outputs. Rank 0 pads with zeros, which is what that convolution assumes at a sequence start.
    Assumes the contiguous layout, which is what puts them there.
    """
    return _prepend(x, width, cp_group.group_name)
