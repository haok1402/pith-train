"""SM90 MLA packing and inverse projection layout with 16-byte channel vectors."""

from functools import lru_cache

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, const_expr
from cutlass.cutlass_dsl import T, dsl_user_op

from pithtrain.kernels.cute_compile_sm90 import TORCH2CUTE, fake, fake_stream
from pithtrain.kernels.cute_ptx_sm90 import asm, to_ir

__all__ = ["mla_send_pack_fwd_sm90", "mla_send_pack_rotary_fwd_sm90", "mla_send_pack_bwd_sm90"]

TILE_ROWS = 32
THREADS = 256
VECTOR = 8


@cute.jit
def projection_slot(row, seq, heads):
    return row // (seq * heads), row // heads % seq, row % heads


@cute.jit
def payload_row(mPayload, batch, token, head):
    _, _, _, block, local_heads, _ = mPayload.shape
    return mPayload[head // local_heads, batch, token // block, token % block, head % local_heads, None]


@cute.kernel
def pack_send(mQuery, mKV, mQueryTail, mKeyTail, mSend):
    tidx, _, _ = cute.arch.thread_idx()
    tile, part, _ = cute.arch.block_idx()
    batch_count, seq, heads, _ = mQuery.shape
    group, row_base = tidx % 32, tidx // 32
    value = cute.make_rmem_tensor(VECTOR, BFloat16)
    for row_offset in cutlass.range_constexpr(TILE_ROWS // 8):
        row = tile * TILE_ROWS + row_base + 8 * row_offset
        if row < batch_count * seq * heads:
            batch, token, head = projection_slot(row, seq, heads)
            if part == 0:
                if group < 24:
                    source = cute.local_tile(mQuery[batch, token, head, None], (VECTOR,), (group,))
                    value.store(source.load())
                else:
                    source = cute.local_tile(mQueryTail[batch, token, head, None], (VECTOR,), (group - 24,))
                    value.store(source.load())
            elif part == 1:
                if group < 24:
                    source = cute.local_tile(mKV[batch, token, head, None], (VECTOR,), (group,))
                    value.store(source.load())
                else:
                    source = cute.local_tile(mKeyTail[batch, token, 0, None], (VECTOR,), (group - 24,))
                    value.store(source.load())
            else:
                source = cute.local_tile(mKV[batch, token, head, None], (VECTOR,), (24 + group,))
                value.store(source.load())
            destination = cute.local_tile(payload_row(mSend, batch, token, head), (VECTOR,), (part * 32 + group,))
            destination.store(value.load())


@cute.jit
def launch_pack_send(mQuery, mKV, mQueryTail, mKeyTail, mSend, stream):
    batch, seq, heads, _ = mQuery.shape
    pack_send(mQuery, mKV, mQueryTail, mKeyTail, mSend).launch(
        grid=(cute.ceil_div(batch * seq * heads, TILE_ROWS), 3, 1),
        block=(THREADS, 1, 1), stream=stream,
    )


@dsl_user_op
def rotary_forward(primary, peer, cos, sin, *, loc=None, ip=None):
    instructions = """{
        .reg .f32 product;
        mul.rn.f32 product, $2, $4;
        fma.rn.f32 $0, $1, $3, product;
    }"""
    operands = [to_ir(item, Float32, loc, ip) for item in (primary, peer, cos, sin)]
    return Float32(asm(T.f32(), operands, instructions, "=f,f,f,f,f"))


@cute.jit
def copy_send_vector(source, destination, group):
    part = cute.local_tile(source, (VECTOR,), (group,))
    destination.store(part.load())


@cute.jit
def write_rotary_vector(source, cos, sin, destination, group, input_group):
    tail_group = group - 192 // VECTOR
    half_groups = 32 // VECTOR
    raw = cute.local_tile(source, (2 * VECTOR,), (input_group + tail_group % half_groups,)).load().to(Float32)
    cosines = cute.local_tile(cos, (VECTOR,), (tail_group,)).load().to(Float32)
    sines = cute.local_tile(sin, (VECTOR,), (tail_group,)).load().to(Float32)
    result = cute.make_rmem_tensor(VECTOR, BFloat16)
    for index in cutlass.range_constexpr(VECTOR):
        even, odd = raw[2 * index], raw[2 * index + 1]
        primary = cutlass.select_(tail_group < half_groups, even, odd)
        peer = cutlass.select_(tail_group < half_groups, -odd, even)
        result[index] = rotary_forward(primary, peer, cosines[index], sines[index]).to(BFloat16)
    destination.store(result.load())


@cute.kernel
def pack_rotary_send(mQuery, mKV, mLatent, mCos, mSin, mSend):
    tidx, _, _ = cute.arch.thread_idx()
    tile, part, _ = cute.arch.block_idx()
    batch_count, seq, heads, _ = mQuery.shape
    group, row_base = tidx % 32, tidx // 32
    for row_offset in cutlass.range_constexpr(TILE_ROWS // 8):
        row = tile * TILE_ROWS + row_base + 8 * row_offset
        if row < batch_count * seq * heads:
            batch, token, head = projection_slot(row, seq, heads)
            cos_batch = 0 if const_expr(mCos.shape[0] == 1) else batch
            sin_batch = 0 if const_expr(mSin.shape[0] == 1) else batch
            cos, sin = mCos[cos_batch, token, None], mSin[sin_batch, token, None]
            payload = payload_row(mSend, batch, token, head)
            destination = cute.local_tile(payload, (VECTOR,), (part * 32 + group,))
            if part == 0:
                source = mQuery[batch, token, head, None]
                if group < 192 // VECTOR:
                    copy_send_vector(source, destination, group)
                else:
                    write_rotary_vector(source, cos, sin, destination, group, 192 // (2 * VECTOR))
            elif part == 1:
                if group < 192 // VECTOR:
                    copy_send_vector(mKV[batch, token, head, None], destination, group)
                else:
                    write_rotary_vector(mLatent[batch, token, None], cos, sin, destination, group, 512 // (2 * VECTOR))
            else:
                copy_send_vector(mKV[batch, token, head, None], destination, 192 // VECTOR + group)


@cute.jit
def launch_pack_rotary_send(mQuery, mKV, mLatent, mCos, mSin, mSend, stream):
    batch, seq, heads, _ = mQuery.shape
    pack_rotary_send(mQuery, mKV, mLatent, mCos, mSin, mSend).launch(
        grid=(cute.ceil_div(batch * seq * heads, TILE_ROWS), 3, 1),
        block=(THREADS, 1, 1), stream=stream,
    )


@dsl_user_op
def rotary_adjoint(primary, cos, peer, sin, *, loc=None, ip=None):
    instructions = """{
        .reg .f32 product, sum;
        mul.rn.f32 product, $3, $4;
        fma.rn.f32 sum, $1, $2, product;
        add.rn.f32 $0, sum, 0f00000000;
    }"""
    operands = [to_ir(item, Float32, loc, ip) for item in (primary, cos, peer, sin)]
    return Float32(asm(T.f32(), operands, instructions, "=f,f,f,f,f"))


@cute.jit
def read_four(row, group):
    return cute.local_tile(row, (4,), (group,)).load().to(Float32)


@cute.jit
def write_query_adjoint(source, mCos, mSin, mQuery, batch, token, head, group):
    destination = cute.local_tile(mQuery[batch, token, head, None], (VECTOR,), (group,))
    if group < 24:
        part = cute.local_tile(source, (VECTOR,), (group,))
        destination.store(part.load())
    else:
        pair_group = group - 24
        cos_batch = 0 if const_expr(mCos.shape[0] == 1) else batch
        sin_batch = 0 if const_expr(mSin.shape[0] == 1) else batch
        cos_row, sin_row = mCos[cos_batch, token, None], mSin[sin_batch, token, None]
        first, second = read_four(source, 48 + pair_group), read_four(source, 56 + pair_group)
        cos_first, cos_second = read_four(cos_row, pair_group), read_four(cos_row, 8 + pair_group)
        sin_first, sin_second = read_four(sin_row, pair_group), read_four(sin_row, 8 + pair_group)
        result = cute.make_rmem_tensor(VECTOR, BFloat16)
        for pair in cutlass.range_constexpr(4):
            even = rotary_adjoint(first[pair], cos_first[pair], second[pair], sin_second[pair])
            odd = rotary_adjoint(second[pair], cos_second[pair], -first[pair], sin_first[pair])
            result[2 * pair], result[2 * pair + 1] = even.to(BFloat16), odd.to(BFloat16)
        destination.store(result.load())


@cute.kernel
def unpack_send(mGrad, mCos, mSin, mQuery, mKV):
    tidx, _, _ = cute.arch.thread_idx()
    tile, part, _ = cute.arch.block_idx()
    batch_count, seq, heads, _ = mQuery.shape
    if part == 0:
        group, row_base = tidx % 32, tidx // 32
        for row_offset in cutlass.range_constexpr(TILE_ROWS // 8):
            row = tile * TILE_ROWS + row_base + 8 * row_offset
            if row < batch_count * seq * heads:
                batch, token, head = projection_slot(row, seq, heads)
                source = payload_row(mGrad, batch, token, head)
                write_query_adjoint(source, mCos, mSin, mQuery, batch, token, head, group)
    else:
        group, row_base = tidx % 64, tidx // 64
        source_group = cutlass.select_(group < 24, 32 + group, 40 + group)
        for row_offset in cutlass.range_constexpr(TILE_ROWS // 4):
            row = tile * TILE_ROWS + row_base + 4 * row_offset
            if row < batch_count * seq * heads and group < 56:
                batch, token, head = projection_slot(row, seq, heads)
                source = cute.local_tile(payload_row(mGrad, batch, token, head), (VECTOR,), (source_group,))
                destination = cute.local_tile(mKV[batch, token, head, None], (VECTOR,), (group,))
                destination.store(source.load())


@cute.jit
def launch_unpack_send(mGrad, mCos, mSin, mQuery, mKV, stream):
    batch, seq, heads, _ = mQuery.shape
    unpack_send(mGrad, mCos, mSin, mQuery, mKV).launch(
        grid=(cute.ceil_div(batch * seq * heads, TILE_ROWS), 2, 1),
        block=(THREADS, 1, 1), stream=stream,
    )


@lru_cache
def compile_send_pack(launcher, layouts):
    arguments = [fake(TORCH2CUTE[dtype], shape, stride) for dtype, shape, stride in layouts]
    return cute.compile(launcher, *arguments, fake_stream(), options="--enable-tvm-ffi")


def launch(launcher, *tensors):
    layouts = tuple((tensor.dtype, tuple(tensor.shape), tensor.stride()) for tensor in tensors)
    kernel = compile_send_pack(launcher, layouts)
    kernel(*(tensor.detach() for tensor in tensors))


def mla_send_pack_fwd_sm90(query, kv, query_tail, key_tail, peers):
    batch, seq, heads, _ = query.shape
    packed = query.new_empty((peers, batch, 2, seq // 2, heads // peers, 768))
    launch(launch_pack_send, query, kv, query_tail, key_tail, packed)
    return packed


def mla_send_pack_rotary_fwd_sm90(query, kv, latent, cos, sin, peers):
    batch, seq, heads, _ = query.shape
    packed = query.new_empty((peers, batch, 2, seq // 2, heads // peers, 768))
    launch(launch_pack_rotary_send, query, kv, latent, cos, sin, packed)
    return packed


def mla_send_pack_bwd_sm90(grad, cos, sin):
    peers, batch, _, block, local_heads, _ = grad.shape
    seq, heads = 2 * block, peers * local_heads
    dq = grad.new_empty((batch, seq, heads, 256))
    dkv = grad.new_empty((batch, seq, heads, 448))
    launch(launch_unpack_send, grad, cos, sin, dq, dkv)
    return dq, dkv
