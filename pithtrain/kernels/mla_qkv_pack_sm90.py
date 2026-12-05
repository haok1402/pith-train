"""
Vectorized MLA QKV packing and rotary embedding on Hopper.
"""

from functools import lru_cache

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, const_expr

from pithtrain.kernels.cute_compile_sm90 import fake, fake_stream

__all__ = ["mla_qkv_pack_fwd_sm90"]

ROWS_PER_BLOCK, PEER_ROWS_PER_BLOCK = 16, 8
THREADS = 128
VECTOR = 8
HEAD_VECTORS = 32
PLAIN_VECTORS = 24
ROTARY_VECTORS = 8


@cute.jit
def copy_vector(source, destination):
    fragment = cute.make_rmem_tensor((VECTOR,), BFloat16)
    cute.autovec_copy(source, fragment)
    cute.autovec_copy(fragment, destination)


@cute.jit
def rotate_vector(source, source_offset, cos, sin, destination, group):
    pair_group = group % (ROTARY_VECTORS // 2)
    pairs = cute.make_rmem_tensor((2 * VECTOR,), BFloat16)
    cosine, sine, result = cute.make_rmem_tensor((VECTOR,), BFloat16), cute.make_rmem_tensor((VECTOR,), BFloat16), cute.make_rmem_tensor((VECTOR,), BFloat16)
    cute.autovec_copy(cute.local_tile(source, (2 * VECTOR,), (source_offset + pair_group,)), pairs)
    cute.autovec_copy(cute.local_tile(cos, (VECTOR,), (group,)), cosine)
    cute.autovec_copy(cute.local_tile(sin, (VECTOR,), (group,)), sine)
    if group < ROTARY_VECTORS // 2:
        for i in cutlass.range_constexpr(VECTOR):
            result[i] = (pairs[2 * i].to(Float32) * cosine[i].to(Float32) - pairs[2 * i + 1].to(Float32) * sine[i].to(Float32)).to(BFloat16)
    else:
        for i in cutlass.range_constexpr(VECTOR):
            result[i] = (pairs[2 * i + 1].to(Float32) * cosine[i].to(Float32) + pairs[2 * i].to(Float32) * sine[i].to(Float32)).to(BFloat16)
    cute.autovec_copy(result, destination)


@cute.kernel
def pack(query, key_value, key_tail, cos, sin, packed, rows_per_block: cutlass.Constexpr):
    thread, _, _ = cute.arch.thread_idx()
    tile, plane, _ = cute.arch.block_idx()
    batches, sequence, heads, _ = query.shape
    lane, warp = thread % HEAD_VECTORS, thread // HEAD_VECTORS
    for i in cutlass.range_constexpr(rows_per_block // 4):
        row = tile * rows_per_block + warp + i * 4
        if row < batches * sequence * heads:
            batch, token, head = row // (sequence * heads), row // heads % sequence, row % heads
            if const_expr(len(packed.shape) == 6):
                _, _, _, block, local_heads, _ = packed.shape
                row_output = packed[head // local_heads, batch, token // block, token % block, head % local_heads, None]
            else:
                row_output = packed[batch, token, head, None]
            destination = cute.local_tile(row_output, (VECTOR,), (plane * HEAD_VECTORS + lane,))
            if plane == 2:
                copy_vector(cute.local_tile(key_value[batch, token, head, None], (VECTOR,), (PLAIN_VECTORS + lane,)), destination)
            elif lane < PLAIN_VECTORS:
                if plane == 0:
                    copy_vector(cute.local_tile(query[batch, token, head, None], (VECTOR,), (lane,)), destination)
                else:
                    copy_vector(cute.local_tile(key_value[batch, token, head, None], (VECTOR,), (lane,)), destination)
            else:
                coeff_batch = 0 if const_expr(cos.shape[0] == 1) else batch
                cos_row, sin_row = cos[coeff_batch, token, None], sin[coeff_batch, token, None]
                rotary_group = lane - PLAIN_VECTORS
                if plane == 0:
                    rotate_vector(query[batch, token, head, None], PLAIN_VECTORS // 2, cos_row, sin_row, destination, rotary_group)
                else:
                    rotate_vector(key_tail[batch, token, 0, None], 0, cos_row, sin_row, destination, rotary_group)


@cute.jit
def launch(query, key_value, key_tail, cos, sin, packed, stream):
    batch, seq, heads, _ = query.shape
    rows = PEER_ROWS_PER_BLOCK if const_expr(len(packed.shape) == 6) else ROWS_PER_BLOCK
    pack(query, key_value, key_tail, cos, sin, packed, rows).launch(grid=(cute.ceil_div(batch * seq * heads, rows), 3, 1), block=(THREADS, 1, 1), stream=stream)


@lru_cache
def compile_pack(layouts):
    arguments = [fake(BFloat16, shape, stride) for shape, stride in layouts]
    return cute.compile(launch, *arguments, fake_stream(), options="--enable-tvm-ffi")


def mla_qkv_pack_fwd_sm90(query, key_value, key_tail, cos, sin, peers, packed):
    if packed is None:
        batch, sequence, heads, dim = query.shape
        shape = (batch, sequence, heads, 3 * dim) if peers == 1 else (peers, batch, 2, sequence // 2, heads // peers, 3 * dim)
        packed = query.new_empty(shape)
    tensors = query, key_value, key_tail, cos, sin, packed
    layouts = tuple((tuple(tensor.shape), tensor.stride()) for tensor in tensors)
    kernel = compile_pack(layouts)
    kernel(*(tensor.detach() for tensor in tensors))
    return packed
