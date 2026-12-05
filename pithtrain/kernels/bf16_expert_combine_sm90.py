"""
Vectorized fixed-order BF16 expert combine and its adjoint on Hopper.
"""

from functools import lru_cache

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int64

from pithtrain.kernels.cute_compile_sm90 import TORCH2CUTE, fake, fake_stream

__all__ = ["bf16_expert_combine_fwd_sm90", "bf16_expert_combine_bwd_sm90"]

WIDTH, THREADS = 8, 128


@cute.jit
def row_tile(tensor, row, group):
    return cute.local_tile(tensor[row, None], (WIDTH,), (group,))


@cute.kernel
def combine(outputs, inverse, weights, residual, result):
    thread, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    hidden, topk = outputs.shape[-1], weights.shape[-1]
    source, total = cute.make_rmem_tensor((WIDTH,), BFloat16), cute.make_rmem_tensor((WIDTH,), Float32)
    for i in cutlass.range_constexpr(hidden // (WIDTH * THREADS)):
        group = thread + i * THREADS
        total.fill(Float32(0))
        for slot in cutlass.range_constexpr(topk):
            source_row, weight = inverse[row, slot], weights[row, slot].to(Float32)
            cute.autovec_copy(row_tile(outputs, source_row, group), source)
            product = (source.load().to(Float32) * weight).to(BFloat16).to(Float32)
            total.store(total.load() + product)
        cute.autovec_copy(row_tile(residual, row, group), source)
        source.store(source.load() + total.load().to(BFloat16))
        cute.autovec_copy(source, row_tile(result, row, group))


@cute.kernel
def combine_adjoint(outputs, slots, weights, grad, grad_outputs, grad_weights):
    thread, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    hidden, topk = outputs.shape[-1], weights.shape[-1]
    slot = slots[row]
    token, position = slot // topk, slot % topk
    weight = weights[token, position].to(Float32)
    grad_tile, output_tile = cute.make_rmem_tensor((WIDTH,), BFloat16), cute.make_rmem_tensor((WIDTH,), BFloat16)
    warp_totals = cutlass.memory.SmemAllocator().allocate_tensor(Float32, cute.make_layout(THREADS // 32), 16)
    total = Float32(0)
    for i in cutlass.range_constexpr(hidden // (WIDTH * THREADS)):
        group = thread + i * THREADS
        cute.autovec_copy(row_tile(grad, token, group), grad_tile)
        cute.autovec_copy(row_tile(outputs, row, group), output_tile)
        for channel in cutlass.range_constexpr(WIDTH):
            total = total + grad_tile[channel].to(Float32) * output_tile[channel].to(Float32)
        grad_tile.store((grad_tile.load().to(Float32) * weight).to(BFloat16))
        cute.autovec_copy(grad_tile, row_tile(grad_outputs, row, group))
    for i in cutlass.range_constexpr(5):
        total = total + cute.arch.shuffle_sync_bfly(total, offset=16 >> i)
    if thread % 32 == 0:
        warp_totals[thread // 32] = total
    cute.arch.sync_threads()
    if thread == 0:
        summed = Float32(0)
        for warp in cutlass.range_constexpr(THREADS // 32):
            summed = summed + warp_totals[warp]
        grad_weights[token, position] = summed.to(grad_weights.element_type)


@cute.jit
def launch_fwd(outputs, inverse, weights, residual, result, stream):
    combine(outputs, inverse, weights, residual, result).launch(grid=(residual.shape[0], 1, 1), block=(THREADS, 1, 1), stream=stream)


@cute.jit
def launch_bwd(outputs, slots, weights, grad, grad_outputs, grad_weights, stream):
    combine_adjoint(outputs, slots, weights, grad, grad_outputs, grad_weights).launch(grid=(outputs.shape[0], 1, 1), block=(THREADS, 1, 1), stream=stream)


@lru_cache
def compile_combine(launcher, layouts):
    dtypes = {**TORCH2CUTE, torch.int64: Int64}
    inputs = [fake(dtypes[dtype], shape, stride, alignment) for dtype, shape, stride, alignment in layouts]
    return cute.compile(launcher, *inputs, fake_stream(), options="--enable-tvm-ffi")


def launch(launcher, *tensors):
    layouts = tuple((tensor.dtype, tuple(tensor.shape), tensor.stride(), 16 if tensor.data_ptr() % 16 == 0 else tensor.element_size()) for tensor in tensors)
    kernel = compile_combine(launcher, layouts)
    kernel(*(tensor.detach() for tensor in tensors))


def bf16_expert_combine_fwd_sm90(outputs, inverse, weights, residual):
    result = torch.empty_like(residual)
    launch(launch_fwd, outputs, inverse, weights, residual, result)
    return result


def bf16_expert_combine_bwd_sm90(outputs, slots, weights, grad):
    grad_outputs, grad_weights = torch.empty_like(outputs), torch.empty_like(weights)
    launch(launch_bwd, outputs, slots, weights, grad.contiguous(), grad_outputs, grad_weights)
    return grad_outputs, grad_weights
