import functools

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

__all__ = ["fp8_dispatch_input_grad_sm100"]

WARPS = 4


@dsl_user_op
def bulk_add_row(source: Int64, output: Int64, tile: Int32, barrier: Int32, row_bytes: int, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None, [value.ir_value(loc=loc, ip=ip) for value in (source, output, tile, barrier)],
        f"""{{
            .reg .pred complete;
            mbarrier.init.shared::cta.b64 [$3], 1;
            fence.mbarrier_init.release.cluster;
            mbarrier.arrive.expect_tx.shared::cta.b64 _, [$3], {row_bytes};
            cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$2], [$0], {row_bytes}, [$3];
        WAIT_FOR_ROW:
            mbarrier.try_wait.parity.shared::cta.b64 complete, [$3], 0;
            @!complete bra WAIT_FOR_ROW;
            cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.bf16 [$1], [$2], {row_bytes};
            cp.async.bulk.commit_group;
            cp.async.bulk.wait_group 0;
        }}""", "l,l,r,r", has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


class DispatchInputGrad:
    """
    Each warp bulk-reduces one grouped BF16 gradient row into the deduplicated receive row.
    """

    def __init__(self, width: int):
        self.row_bytes = width * 2

    @cute.jit
    def __call__(self, grad: cute.Tensor, rows: cute.Tensor, expand: cute.Tensor, out: cute.Tensor, stream):
        self.kernel(grad, rows, expand, out).launch(grid=[(rows.shape[0] + WARPS - 1) // WARPS, 1, 1], block=[32 * WARPS, 1, 1], stream=stream)

    @cute.kernel
    def kernel(self, grad: cute.Tensor, rows: cute.Tensor, expand: cute.Tensor, out: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp = tid // 32
        slot = cta * WARPS + warp
        smem = cutlass.memory.SmemAllocator()
        barriers, tiles = smem.allocate(8 * WARPS, byte_alignment=8).toint(), smem.allocate(self.row_bytes * WARPS, byte_alignment=16).toint()
        if tid % 32 == 0 and slot < rows.shape[0]:
            source, output = grad.iterator.toint() + Int64(rows[slot]) * self.row_bytes, out.iterator.toint() + Int64(expand[slot]) * self.row_bytes
            bulk_add_row(source, output, tiles + warp * self.row_bytes, barriers + warp * 8, self.row_bytes)


@functools.cache
def compile_dispatch_input_grad(width):
    def matrix():
        return cute.runtime.make_fake_tensor(cutlass.BFloat16, (cute.sym_int(), width), stride=(width, 1), assumed_align=16)

    def vector():
        return cute.runtime.make_fake_tensor(Int64, (cute.sym_int(),), stride=(1,), assumed_align=8)

    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(DispatchInputGrad(width), matrix(), vector(), vector(), matrix(), stream, options="--enable-tvm-ffi")


def fp8_dispatch_input_grad_sm100(grad: torch.Tensor, rows: torch.Tensor, expand: torch.Tensor, num_src_rows: int) -> torch.Tensor:
    """
    Gather contiguous BF16 grouped rows and accumulate into the deduplicated receive rows.
    The two contiguous int64 maps have one entry per slot. Repeated destinations sum in any order.
    """
    width = grad.shape[1]
    out = grad.new_zeros((num_src_rows, width))
    if rows.numel():
        compile_dispatch_input_grad(width)(grad, rows, expand, out)
    return out
