"""
SM90 CuTe-DSL scatter_quant: dedup expansion + scatter by expert + K-major FP8 quantization in two
launches and one read of the received tokens; the grouped bf16 input never exists.

1. Prep (one CTA per 2048 token slots) ranks each slot stably within its expert, writes
   grouped_mm_offs and ks_tensor, each slot's rank, and the inverse map inv[g * T + k] = the source
   row of row k of group g (T token slots).
2. ScatterQuant, the rowwise_kmajor tile kernel whose row loads go through inv (padding rows load
   zeros), quantizes and writes both scales MN-major; its column-block-0 CTAs also write
   reverse_shuffle_idxs. It is launched as a programmatic dependent (PDL) of the prep kernel.

Placement is stable (slot order within each group), so the output is deterministic and bit-identical
to the unfused path run with that placement.

The prep kernel orders chunks without a grid barrier: each CTA takes a ticket (chunk index in
dispatch order), publishes its chunk histogram behind a release flag, and waits only for lower
chunks, which already hold their tickets and never wait on it, so forward progress needs no
co-residency. The highest chunk, having waited for all others, writes the group offsets.
"""

from typing import Callable, Optional

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op, select_

from pithtrain.kernels.cute_compile_sm90 import fake, fake_stream
from pithtrain.kernels.cute_ptx_sm90 import asm, atom_add_u64, barrier_expect_tx, barrier_wait, fence_gpu, lanemask_lt, ld_b32, ld_relaxed, ld_v4, lds_b32, match_any, red_add_shared, st_b32, st_b64, sts_b32, ld_u8, ld_v2, st_u8, st_v2, to_ir
from pithtrain.kernels.fp8_e8m0_scale_sm90 import e8m0_scale_bf16x2, quantize_four_from_bits, reduce_bf16x2_amax4
from pithtrain.kernels.fp8_rowwise_kmajor_sm90 import THREADS, TILE, RowwiseKmajor, fp8cast_rowwise_kmajor_sm90
from pithtrain.kernels.fp8_scale_layout import mn_major_scale, mn_pad
from pithtrain.kernels.host_transfer import get_pinned_buffer
from pithtrain.kernels.token_scatter_sm90 import scatter_by_expert_sm90

__all__ = ["Prep", "ScatterQuant", "scatter_quant_sm90", "supports_scatter_quant", "pack_fp8_dispatch_sm90", "fp8_dispatch_input_grad_sm90", "fp8_dispatch_quant_grad_sm90"]

PREP_THREADS = 512
PREP_WARPS = PREP_THREADS // 32
PREP_CHUNK = 2048  # token slots per prep CTA
MAX_GROUPS = PREP_THREADS
ALIGN = 128


class DispatchInputGrad:
    """
    Each warp copies one grouped gradient row through shared memory and bulk-adds it to the
    deduplicated receive row. Both the gather and the expansion adjoint share the same copy.
    """

    WARPS = 4

    def __init__(self, width: int):
        self.row_bytes = width * 2

    @cute.jit
    def __call__(self, grad: cute.Tensor, rows: cute.Tensor, expand: cute.Tensor, out: cute.Tensor, stream):
        self.kernel(grad, rows, expand, out).launch(grid=[(rows.shape[0] + self.WARPS - 1) // self.WARPS, 1, 1], block=[32 * self.WARPS, 1, 1], stream=stream)

    @cute.kernel
    def kernel(self, grad: cute.Tensor, rows: cute.Tensor, expand: cute.Tensor, out: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp = tid // 32
        slot = cta * self.WARPS + warp
        smem = cutlass.memory.SmemAllocator()
        barriers = smem.allocate(8 * self.WARPS, byte_alignment=8).toint()
        data = smem.allocate(self.row_bytes * self.WARPS, byte_alignment=16).toint()
        if tid % 32 == 0 and slot < rows.shape[0]:
            barrier, tile = barriers + warp * 8, data + warp * self.row_bytes
            src_row, dst_row = ld_b32(rows.iterator.toint() + Int64(slot) * 8, Int32(1), Int32(0)), ld_b32(expand.iterator.toint() + Int64(slot) * 8, Int32(1), Int32(0))
            src, dst = grad.iterator.toint() + Int64(src_row) * self.row_bytes, out.iterator.toint() + Int64(dst_row) * self.row_bytes
            asm(None, [to_ir(barrier, Int32)], "mbarrier.init.shared::cta.b64 [$0], 1;", "r", side_effects=True)
            asm(None, [], "fence.mbarrier_init.release.cluster;", "", side_effects=True)
            barrier_expect_tx(barrier, Int32(self.row_bytes))
            asm(None, [to_ir(tile, Int32), to_ir(src, Int64), to_ir(barrier, Int32)], f"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], {self.row_bytes}, [$2];", "r,l,r", side_effects=True)
            barrier_wait(barrier, Int32(0))
            asm(None, [to_ir(dst, Int64), to_ir(tile, Int32)], f"cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.bf16 [$0], [$1], {self.row_bytes};", "l,r", side_effects=True)
            asm(None, [], "cp.async.bulk.commit_group; cp.async.bulk.wait_group 0;", "", side_effects=True)


class PackDispatch:
    """
    Gather rows into E4M3 bytes followed by E8M0 exponents, quantizing BF16 inputs in place.
    """

    def __init__(self, N: int, prequantized: bool):
        self.N, self.prequantized = N, prequantized
        self.blocks = N // TILE

    @cute.jit
    def __call__(self, source: cute.Tensor, indices: cute.Tensor, scales: cute.Tensor, packed: cute.Tensor, stream):
        tiles = indices.shape[0] * self.blocks
        self.kernel(source, indices, scales, packed).launch(grid=[(tiles + 15) // 16, 1, 1], block=[256, 1, 1], stream=stream)

    @cute.kernel
    def kernel(self, source: cute.Tensor, indices: cute.Tensor, scales: cute.Tensor, packed: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        tile, lane = bid * 16 + tid // 16, tid % 16
        row, block = tile // self.blocks, tile % self.blocks
        col, row_ok = block * TILE + lane * 8, Int32(row < indices.shape[0])
        src_row = ld_b32(indices.iterator.toint() + Int64(row) * 8, row_ok, Int32(0))
        src_offset = Int64(src_row) * self.N + col
        if cutlass.const_expr(self.prequantized):
            codes = ld_v2(source.iterator.toint() + src_offset, row_ok)
            scale = ld_b32(scales.iterator.toint() + (Int64(src_row) + Int64(block) * Int64(scales.stride[1])) * 4, row_ok & Int32(lane == 0), Int32(0))
        else:
            words = ld_v4(source.iterator.toint() + src_offset * 2, row_ok)
            amax = reduce_bf16x2_amax4(*(word & Uint32(0x7FFF7FFF) for word in words))
            amax = cutlass.max(amax & Uint32(0xFFFF), amax >> 16)
            for offset in cutlass.range_constexpr(4):
                amax = cutlass.max(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << offset))
            scale, reciprocal = e8m0_scale_bf16x2(amax, Int32(0))
            codes = []
            for j in cutlass.range_constexpr(2):
                lo, hi = words[2 * j], words[2 * j + 1]
                codes.append(quantize_four_from_bits(lo << 16, lo & Uint32(0xFFFF0000), hi << 16, hi & Uint32(0xFFFF0000), reciprocal))
        out = packed.iterator.toint() + Int64(row) * (self.N + self.blocks)
        st_v2(out + col, codes[0], codes[1], row_ok)
        st_u8(out + self.N + block, scale >> 23, row_ok & Int32(lane == 0))


@dsl_user_op
def decode4_to_bf16(codes: Uint32, scale: Uint32, *, loc=None, ip=None) -> tuple:
    """
    Decode four finite scaled E4M3 values into two BF16 pairs. Each nonzero E4M3 decodes to
    a normal FP16 value with at most three fraction bits. Shifting its magnitude and adding
    the exponent-bias difference forms the exact BF16 value before multiplying by the scale.
    """
    result_type = llvm.StructType.get_literal([T.i32(), T.i32()])
    decode_pair = (
        "cvt.rn.f16x2.e4m3x2 h, {src};\n"
        "and.b32 m,h,0x7fff7fff;\n"
        "min.u16x2 bias,m,one;\n"
        "mul.lo.u32 bias,bias,0x3800;\n"
        "shr.u32 m,m,3;\n"
        "add.u32 m,m,bias;\n"
        "lop3.b32 m,h,0x80008000,m,0xea;\n"
        "mul.rn.bf16x2 {dst},m,s;\n"
    )
    packed = asm(result_type, [codes.ir_value(loc=loc, ip=ip), scale.ir_value(loc=loc, ip=ip)],
        "{\n.reg .b16 c0,c1;\n.reg .b32 h,m,bias,s,one;\n"
        "mov.b32 one,0x00010001;\nprmt.b32 s,$3,$3,0x3232;\nmov.b32 {c0,c1},$2;\n"
        + decode_pair.format(src="c0", dst="$0") + decode_pair.format(src="c1", dst="$1") + "}\n",
        "=r,=r,r,r")
    return Uint32(llvm.extractvalue(T.i32(), packed, [0], loc=loc, ip=ip)), Uint32(llvm.extractvalue(T.i32(), packed, [1], loc=loc, ip=ip))


class Prep:
    def __init__(self, num_groups: int, has_expand: bool) -> None:
        assert 0 < num_groups <= MAX_GROUPS
        self.G = num_groups
        self.has_expand = has_expand

    @cute.jit
    def __call__(self, mExperts: cute.Tensor, mExpand: cute.Tensor, mInv: cute.Tensor, mRank: cute.Tensor, mOffs: cute.Tensor, mKs: cute.Tensor, mCounts: cute.Tensor, mFlags: cute.Tensor, mHist: cute.Tensor, mCounter: cute.Tensor, stream) -> None:
        num_chunks = (mExperts.shape[0] + PREP_CHUNK - 1) // PREP_CHUNK
        args = (mExperts, mExpand, mInv, mRank, mOffs, mKs, mCounts, mFlags, mHist, mCounter)
        self.kernel(*args).launch(grid=[num_chunks, 1, 1], block=[PREP_THREADS, 1, 1], stream=stream)

    @cute.kernel
    def kernel(self, mExperts: cute.Tensor, mExpand: cute.Tensor, mInv: cute.Tensor, mRank: cute.Tensor, mOffs: cute.Tensor, mKs: cute.Tensor, mCounts: cute.Tensor, mFlags: cute.Tensor, mHist: cute.Tensor, mCounter: cute.Tensor) -> None:
        G = self.G
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // 32
        T = mExperts.shape[0]
        num_chunks = (T + PREP_CHUNK - 1) // PREP_CHUNK
        experts_base, inv_base, flags_base = mExperts.iterator.toint(), mInv.iterator.toint(), mFlags.iterator.toint()
        hist_base, counter_base = mHist.iterator.toint(), mCounter.iterator.toint()

        smem = cutlass.memory.SmemAllocator()
        s_chunk_count = smem.allocate(G * 4, byte_alignment=16).toint()  # per-expert count in this chunk, running while ranking
        s_lower_count = smem.allocate(G * 4, byte_alignment=16).toint()
        s_warp_count = smem.allocate(PREP_WARPS * G * 4, byte_alignment=16).toint()  # per-warp counts of one round
        s_warp_base = smem.allocate(PREP_WARPS * G * 4, byte_alignment=16).toint()  # per-warp exclusive bases of one round
        s_ticket = smem.allocate(16, byte_alignment=16).toint()
        cute.arch.griddepcontrol_launch_dependents()  # let the main kernel's CTAs get resident

        self.clear_counts(tidx, s_chunk_count, s_lower_count, s_warp_count)
        chunk_idx, epoch = self.take_ticket(tidx, counter_base, s_ticket)
        expert_idxs, src_rows, token_idxs, token_oks = self.load_chunk(experts_base, mExpand, chunk_idx, tidx, T)
        safe_expert_idxs, chunk_ranks = self.rank_in_chunk(expert_idxs, token_oks, tidx, warp, s_chunk_count, s_warp_count, s_warp_base)
        self.publish_histogram(hist_base, flags_base, chunk_idx, epoch, tidx, s_chunk_count)
        self.wait_lower_chunks(flags_base, chunk_idx, epoch, tidx)
        self.sum_lower_chunks(hist_base, chunk_idx, tidx, s_lower_count)
        self.store_ranks(inv_base, mRank.iterator.toint(), T, src_rows, token_idxs, token_oks, safe_expert_idxs, chunk_ranks, s_lower_count)
        if chunk_idx == num_chunks - 1:
            self.store_group_offsets(mOffs.iterator.toint(), mKs.iterator.toint(), mCounts.iterator.toint(), counter_base, num_chunks, tidx, s_chunk_count, s_lower_count)

    @cute.jit
    def clear_counts(self, tidx, s_chunk_count, s_lower_count, s_warp_count) -> None:
        G = self.G
        for j in cutlass.range_constexpr((PREP_WARPS * G + PREP_THREADS - 1) // PREP_THREADS):
            entry_idx = j * PREP_THREADS + tidx
            sts_b32(s_warp_count + entry_idx * 4, Uint32(0), Int32(entry_idx < PREP_WARPS * G))
        sts_b32(s_chunk_count + tidx * 4, Uint32(0), Int32(tidx < G))
        sts_b32(s_lower_count + tidx * 4, Uint32(0), Int32(tidx < G))

    @cute.jit
    def take_ticket(self, tidx, counter_base, s_ticket):
        if tidx == 0:
            # the counter packs (epoch << 32) | tickets taken; the old value gives this CTA both
            counter = atom_add_u64(counter_base, Int64(1))
            sts_b32(s_ticket, Uint32(Int32(counter & 0xFFFFFFFF)), Int32(1))
            sts_b32(s_ticket + 4, Uint32(Int32(counter >> 32)), Int32(1))
        cute.arch.sync_threads()
        chunk_idx, epoch = Int32(lds_b32(s_ticket)), Int32(lds_b32(s_ticket + 4))
        return chunk_idx, epoch

    @cute.jit
    def load_chunk(self, experts_base, mExpand, chunk_idx, tidx, T):
        """
        All loads are issued before any is used.
        """
        expert_idxs, src_rows, token_idxs, token_oks = [], [], [], []
        for i in cutlass.range_constexpr(PREP_CHUNK // PREP_THREADS):
            token_idx = chunk_idx * PREP_CHUNK + i * PREP_THREADS + tidx
            token_ok = Int32(token_idx < T)
            expert_idx = ld_b32(experts_base + Int64(token_idx) * 8, token_ok, Int32(-1))
            src_row = token_idx
            if cutlass.const_expr(self.has_expand):
                src_row = ld_b32(mExpand.iterator.toint() + Int64(token_idx) * 8, token_ok, Int32(0))
            expert_idxs.append(expert_idx)
            src_rows.append(src_row)
            token_idxs.append(token_idx)
            token_oks.append(token_ok)
        return expert_idxs, src_rows, token_idxs, token_oks

    @cute.jit
    def rank_in_chunk(self, expert_idxs, token_oks, tidx, warp, s_chunk_count, s_warp_count, s_warp_base):
        """
        Stable rank of each token slot within its expert inside this chunk, and its expert index (0
        for an invalid slot); leaves the chunk's per-expert counts in s_chunk_count.
        """
        G = self.G
        lower_lanes_mask = lanemask_lt()
        safe_expert_idxs, chunk_ranks = [], []
        for i in cutlass.range_constexpr(PREP_CHUNK // PREP_THREADS):
            expert_idx, token_ok = expert_idxs[i], token_oks[i]
            peers = match_any(expert_idx)
            num_lower_peers = cute.arch.popc(peers & lower_lanes_mask)
            num_peers = cute.arch.popc(peers)
            safe_expert_idx = expert_idx * token_ok  # safe index for invalid lanes (their stores/loads are masked)
            sts_b32(s_warp_count + (warp * G + safe_expert_idx) * 4, Uint32(num_peers), token_ok & Int32(num_lower_peers == 0))
            cute.arch.sync_threads()
            self.scan_warp_counts(tidx, s_chunk_count, s_warp_count, s_warp_base)
            cute.arch.sync_threads()
            chunk_rank = Int32(lds_b32(s_warp_base + (warp * G + safe_expert_idx) * 4)) + num_lower_peers
            safe_expert_idxs.append(safe_expert_idx)
            chunk_ranks.append(chunk_rank)
        return safe_expert_idxs, chunk_ranks

    @cute.jit
    def scan_warp_counts(self, tidx, s_chunk_count, s_warp_count, s_warp_base) -> None:
        """
        Exclusive scan over warps of one round's per-expert counts, continuing the chunk's running
        count; clears the per-warp counts for the next round.
        """
        G = self.G
        if tidx < G:
            acc_count = Int32(lds_b32(s_chunk_count + tidx * 4))
            for warp_idx in cutlass.range_constexpr(PREP_WARPS):
                count_addr = s_warp_count + (warp_idx * G + tidx) * 4
                warp_count = Int32(lds_b32(count_addr))
                sts_b32(count_addr, Uint32(0), Int32(1))
                sts_b32(s_warp_base + (warp_idx * G + tidx) * 4, Uint32(acc_count), Int32(1))
                acc_count = acc_count + warp_count
            sts_b32(s_chunk_count + tidx * 4, Uint32(acc_count), Int32(1))

    @cute.jit
    def publish_histogram(self, hist_base, flags_base, chunk_idx, epoch, tidx, s_chunk_count) -> None:
        G = self.G
        if tidx < G:
            st_b32(hist_base + (Int64(chunk_idx) * G + tidx) * 4, lds_b32(s_chunk_count + tidx * 4), Int32(1))
        # every thread's histogram store is ordered before thread 0's release of the flag
        fence_gpu()
        cute.arch.sync_threads()
        if tidx == 0:
            asm(None, [Int64(flags_base + Int64(chunk_idx) * 4).ir_value(), Int32(epoch).ir_value()], "st.release.gpu.global.b32 [$0], $1;", "l,r", side_effects=True)

    @cute.jit
    def wait_lower_chunks(self, flags_base, chunk_idx, epoch, tidx) -> None:
        for round_idx in cutlass.range((chunk_idx + PREP_THREADS - 1) // PREP_THREADS, unroll=1):
            lower_idx = round_idx * PREP_THREADS + tidx
            # for lower_idx < chunk_idx: spin with acquire loads until that chunk's flag reaches this epoch
            asm(
                None, [Int64(flags_base + Int64(lower_idx) * 4).ir_value(), Int32(epoch).ir_value(), Int32(lower_idx < chunk_idx).ir_value()],
                "{\n\t.reg .pred p, q;\n\t.reg .b32 t;\n\t"
                "setp.eq.b32 q, $2, 0;\n\t"
                "@q bra SQ_DONE_${:uid};\n"
                "SQ_LOOP_${:uid}:\n\t"
                "ld.acquire.gpu.global.b32 t, [$0];\n\t"
                "setp.ne.b32 p, t, $1;\n\t"
                "@p bra SQ_LOOP_${:uid};\n"
                "SQ_DONE_${:uid}:\n\t}",
                "l,r,r", side_effects=True,
            )
        cute.arch.sync_threads()
        fence_gpu()

    @cute.jit
    def sum_lower_chunks(self, hist_base, chunk_idx, tidx, s_lower_count) -> None:
        G = self.G
        num_lower_entries = chunk_idx * G
        for round_idx in cutlass.range((num_lower_entries + PREP_THREADS - 1) // PREP_THREADS, unroll=1):
            entry_idx = round_idx * PREP_THREADS + tidx
            entry_ok = Int32(entry_idx < num_lower_entries)
            count = ld_relaxed(hist_base + Int64(entry_idx) * 4, entry_ok)
            red_add_shared(s_lower_count + (entry_idx % G) * 4, count, entry_ok)
        cute.arch.sync_threads()

    @cute.jit
    def store_ranks(self, inv_base, rank_base, T, src_rows, token_idxs, token_oks, safe_expert_idxs, chunk_ranks, s_lower_count) -> None:
        for i in cutlass.range_constexpr(PREP_CHUNK // PREP_THREADS):
            rank = Int32(lds_b32(s_lower_count + safe_expert_idxs[i] * 4)) + chunk_ranks[i]
            inv_addr = inv_base + (Int64(safe_expert_idxs[i]) * T + rank) * 4
            st_b32(inv_addr, Uint32(src_rows[i]), token_oks[i])
            st_b32(rank_base + Int64(token_idxs[i]) * 4, Uint32(rank), token_oks[i])

    @cute.jit
    def store_group_offsets(self, offs_base, ks_base, counts_base, counter_base, num_chunks, tidx, s_chunk_count, s_lower_count) -> None:
        """
        Run by the last chunk, which has waited for all others.
        """
        G = self.G
        if tidx < G:
            group_end = Int32(0)
            for group_idx in cutlass.range(tidx + 1, unroll=1):
                group_count = Int32(lds_b32(s_lower_count + group_idx * 4)) + Int32(lds_b32(s_chunk_count + group_idx * 4))
                group_end = group_end + (group_count + (ALIGN - 1)) // ALIGN * ALIGN
            count = Int32(lds_b32(s_lower_count + tidx * 4)) + Int32(lds_b32(s_chunk_count + tidx * 4))
            padded_count = (count + (ALIGN - 1)) // ALIGN * ALIGN
            st_b32(offs_base + Int64(tidx) * 4, Uint32(group_end), Int32(1))
            st_b32(ks_base + Int64(tidx) * 4, Uint32(padded_count), Int32(1))
            st_b32(counts_base + Int64(tidx) * 4, Uint32(count), Int32(1))
        if tidx == 0:
            # every CTA holds its ticket (this one took the last): next epoch, zero tickets
            atom_add_u64(counter_base, (Int64(1) << 32) - Int64(num_chunks))


class ScatterQuant(RowwiseKmajor):
    """
    RowwiseKmajor whose row k of group g is gathered[inv[g * T + k]]. With pdl its CTAs become
    resident while the prep kernel runs and wait in griddepcontrol.wait for its results.
    """

    def __init__(self, N: int, num_groups: int, pdl: bool, packed: bool, save_route: bool) -> None:
        super().__init__(N, num_groups)
        self.pdl, self.packed, self.save_route = pdl, packed, save_route

    @cute.jit
    def __call__(self, mX: cute.Tensor, mExperts: cute.Tensor, mRank: cute.Tensor, mInv: cute.Tensor, mCounts: cute.Tensor, mOffs: cute.Tensor, mReverseShuffle: cute.Tensor, mTok: cute.Tensor, mTokScale: cute.Tensor, mKmajor: cute.Tensor, mKmajorScale: cute.Tensor, mSlot: cute.Tensor, mGroups: cute.Tensor, stream) -> None:
        num_row_tiles = mTok.shape[0] // TILE
        args = (mX, mExperts, mRank, mInv, mCounts, mOffs, mReverseShuffle, mTok, mTokScale, mKmajor, mKmajorScale, mSlot, mGroups)
        self.kernel(*args).launch(grid=[self.num_col_tiles, num_row_tiles, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=self.pdl)

    @cute.kernel
    def kernel(self, mX: cute.Tensor, mExperts: cute.Tensor, mRank: cute.Tensor, mInv: cute.Tensor, mCounts: cute.Tensor, mOffs: cute.Tensor, mReverseShuffle: cute.Tensor, mTok: cute.Tensor, mTokScale: cute.Tensor, mKmajor: cute.Tensor, mKmajorScale: cute.Tensor, mSlot: cute.Tensor, mGroups: cute.Tensor) -> None:
        G = self.num_groups
        tidx, _, _ = cute.arch.thread_idx()
        pid_col, pid_row, _ = cute.arch.block_idx()
        T = mReverseShuffle.shape[0]
        x_base, offs_base = mX.iterator.toint(), mOffs.iterator.toint()
        bases = (x_base, offs_base, mTok.iterator.toint(), mTokScale.iterator.toint(), mKmajor.iterator.toint(), mKmajorScale.iterator.toint())
        smem = cutlass.memory.SmemAllocator()
        s_red = smem.allocate_tensor(Uint32, cute.make_layout(self.RED_WORDS), 16)
        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()

        # M = total padded rows: the column stride of the MN-major rowwise scale (M % 128 == 0)
        M = Int64(ld_b32(offs_base + (G - 1) * 4, Int32(1), Int32(0)))
        row_start = Int64(pid_row) * TILE
        if row_start < M:
            group_idx = self.find_group_idx(offs_base, tidx % 32, row_start)
            group_end = Int64(ld_b32(offs_base + Int64(group_idx) * 4, Int32(1), Int32(0)))
            group_start = Int64(ld_b32(offs_base + Int64(group_idx - 1) * 4, Int32(group_idx > 0), Int32(0)))
            count = Int64(ld_b32(mCounts.iterator.toint() + Int64(group_idx) * 4, Int32(1), Int32(0)))
            rows, packed_rows, packed_scales = self.gather_rows(x_base, mInv.iterator.toint() + Int64(group_idx) * T * 4, count, row_start - group_start, pid_col, tidx)
            slot_base = mSlot.iterator.toint() if cutlass.const_expr(self.save_route) else Int64(0)
            self.store_reverse_shuffle(mExperts.iterator.toint(), mRank.iterator.toint(), offs_base, mReverseShuffle.iterator.toint(), slot_base, T, pid_row, pid_col, tidx)
            if cutlass.const_expr(self.save_route):
                row, emit = row_start + tidx, Int32(pid_col == 0) & Int32(tidx < TILE)
                st_b32(mGroups.iterator.toint() + row * 4, Uint32(group_idx), emit)
                st_b32(slot_base + row * 4, Uint32(0xFFFFFFFF), emit & Int32(row >= group_start + count))
            self.quantize_tile(rows, pid_row, pid_col, tidx, M, bases, s_red.iterator.toint(), packed_rows, packed_scales, (group_start, group_end - group_start))

    @cute.jit
    def gather_rows(self, x_base, inv_base, count, start_in_group, pid_col, tidx):
        """
        The thread's 8 rows of the tile, four words (8 bf16) each, read through the inverse map of
        the tile's group; padding rows and columns past N read as zero.
        """
        N = self.N
        _, _, col_vec_idx, row_block_idx = self.thread_coords(tidx)
        col0 = pid_col * TILE + col_vec_idx * 8
        col_ok = Int32(col0 < N)
        rows, packed_rows, packed_scales = [], [], []
        for i in cutlass.range_constexpr(8):
            group_row = start_in_group + row_block_idx * 8 + i
            row_ok = Int32(group_row < count)
            src_row = ld_b32(inv_base + group_row * 4, row_ok, Int32(0))
            if cutlass.const_expr(self.packed):
                source = x_base + Int64(src_row) * (N + self.num_col_tiles)
                codes = ld_v2(source + col0, row_ok & col_ok)
                exponent = ld_u8(source + N + pid_col, row_ok)
                zero_scale, _ = e8m0_scale_bf16x2(Uint32(0), Int32(0))
                scale = select_(row_ok != 0, exponent << 23, zero_scale)
                rows.append((*decode4_to_bf16(codes[0], scale), *decode4_to_bf16(codes[1], scale)))
                packed_rows.append(codes)
                packed_scales.append(scale)
            else:
                rows.append(ld_v4(x_base + (Int64(src_row) * N + col0) * 2, row_ok & col_ok))
        return rows, packed_rows, packed_scales

    @cute.jit
    def store_reverse_shuffle(self, experts_base, rank_base, offs_base, reverse_shuffle_base, slot_base, T, pid_row, pid_col, tidx) -> None:
        """
        reverse_shuffle_idxs[t] = start of expert(t) + rank(t) for the tile's token slots.
        """
        token_idx = Int64(pid_row) * TILE + tidx
        token_ok = Int32(pid_col == 0) & Int32(tidx < TILE) & Int32(token_idx < T)
        expert_idx, rank = ld_b32(experts_base + token_idx * 8, token_ok, Int32(0)), ld_b32(rank_base + token_idx * 4, token_ok, Int32(0))
        expert_start = ld_b32(offs_base + Int64(expert_idx - 1) * 4, token_ok & Int32(expert_idx > 0), Int32(0))
        row = Int64(expert_start) + Int64(rank)
        st_b64(reverse_shuffle_base + token_idx * 8, row, token_ok)
        if cutlass.const_expr(self.save_route):
            st_b32(slot_base + row * 4, Uint32(token_idx), token_ok)


class QuantizeDispatchGrad(RowwiseKmajor):
    """
    Quantize the BF16 combine gradient using the saved expert row-to-slot map.
    """

    @cute.jit
    def __call__(self, mGrad: cute.Tensor, mSlot: cute.Tensor, mOffs: cute.Tensor, mTok: cute.Tensor, mTokScale: cute.Tensor, mKmajor: cute.Tensor, mKmajorScale: cute.Tensor, stream):
        self.kernel(mGrad, mSlot, mOffs, mTok, mTokScale, mKmajor, mKmajorScale).launch(grid=[self.num_col_tiles, mSlot.shape[0] // TILE, 1], block=[THREADS, 1, 1], stream=stream)

    @cute.kernel
    def kernel(self, mGrad: cute.Tensor, mSlot: cute.Tensor, mOffs: cute.Tensor, mTok: cute.Tensor, mTokScale: cute.Tensor, mKmajor: cute.Tensor, mKmajorScale: cute.Tensor):
        tidx, _, _ = cute.arch.thread_idx()
        pid_col, pid_row, _ = cute.arch.block_idx()
        _, _, col_vec, row_block = self.thread_coords(tidx)
        col, row = pid_col * TILE + col_vec * 8, Int64(pid_row) * TILE + row_block * 8
        col_ok = Int32(col < self.N)
        grad_base, slot_base = mGrad.iterator.toint(), mSlot.iterator.toint()
        rows = []
        for i in cutlass.range_constexpr(8):
            slot = ld_b32(slot_base + (row + i) * 4, Int32(1), Int32(0))
            rows.append(ld_v4(grad_base + (Int64(slot) * self.N + col) * 2, col_ok & Int32(slot >= 0)))
        smem = cutlass.memory.SmemAllocator()
        s_red = smem.allocate_tensor(Uint32, cute.make_layout(self.RED_WORDS), 16)
        bases = (grad_base, mOffs.iterator.toint(), mTok.iterator.toint(), mTokScale.iterator.toint(), mKmajor.iterator.toint(), mKmajorScale.iterator.toint())
        self.quantize_tile(rows, pid_row, pid_col, tidx, Int64(mSlot.shape[0]), bases, s_red.iterator.toint())


COMPILED: dict = {}


def fp8_dispatch_input_grad_sm90(grad: torch.Tensor, rows: torch.Tensor, expand: torch.Tensor, num_src_rows: int) -> torch.Tensor:
    """
    Accumulate BF16 grouped gradient rows once per expert slot into deduplicated token order.
    The BF16 reductions may run in any order, as with scatter_add_.
    """
    width = grad.shape[1]
    out = grad.new_zeros((num_src_rows, width))
    if rows.numel():
        key = ("dispatch_input_grad", width)
        fn = COMPILED.get(key)
        if fn is None:
            matrix = lambda: fake(cutlass.BFloat16, (cute.sym_int(), width), (width, 1), 16)
            vector = lambda: fake(Int64, (cute.sym_int(),), (1,), 8)
            fn = COMPILED[key] = cute.compile(DispatchInputGrad(width), matrix(), vector(), vector(), matrix(), fake_stream(), options="--enable-tvm-ffi")
        fn(grad, rows, expand, out)
    return out


class Scratch:
    """
    Per-device prep scratch: a ticket counter, epoch flags and chunk histograms. The counter packs
    (epoch << 32) | tickets; the last chunk of each launch advances the epoch and zeroes the
    tickets, and a chunk's flag holds the epoch it was published in. The state lives on the device,
    so launches may be captured in a CUDA graph; they must not run concurrently on two streams.
    """

    def __init__(self, device: torch.device, num_chunks: int, num_groups: int) -> None:
        self.num_chunks, self.num_groups = num_chunks, num_groups
        self.counter = torch.full((1,), 1 << 32, dtype=torch.int64, device=device)  # epoch 1
        self.flags = torch.zeros(num_chunks, dtype=torch.int32, device=device)
        self.hist = torch.empty(num_chunks * num_groups, dtype=torch.int32, device=device)


SCRATCH: dict = {}
copy_stream: Optional[torch.cuda.Stream] = None
copy_event: Optional[torch.cuda.Event] = None


def get_scratch(device: torch.device, num_chunks: int, num_groups: int) -> Scratch:
    scratch = SCRATCH.get(device.index)
    if scratch is None or scratch.num_chunks < num_chunks or scratch.num_groups < num_groups:
        num_chunks, num_groups = max(num_chunks, scratch.num_chunks if scratch is not None else 0, 64), max(num_groups, scratch.num_groups if scratch is not None else 0)
        scratch = SCRATCH[device.index] = Scratch(device, num_chunks, num_groups)
    return scratch


def compile_prep(G: int, has_expand: bool) -> Callable:
    fake_int32_vector = lambda: fake(Int32, (cute.sym_int(),), (1,), 4)
    return cute.compile(Prep(G, has_expand), fake(Int64, (cute.sym_int(),), (1,), 8), fake(Int64, (cute.sym_int(),), (1,), 8), fake_int32_vector(), fake_int32_vector(), fake(Int32, (G,), (1,), 4), fake(Int32, (G,), (1,), 4), fake(Int32, (G,), (1,), 4), fake_int32_vector(), fake_int32_vector(), fake(Int64, (1,), (1,), 8), fake_stream(), options="--enable-tvm-ffi")


def compile_scatter_quant(N: int, G: int, pdl: bool, packed: bool, save_route: bool) -> Callable:
    M = cute.sym_int()
    num_col_tiles = (N + TILE - 1) // TILE
    source_width = N + num_col_tiles if packed else N
    source_dtype = cutlass.Uint8 if packed else cutlass.BFloat16
    indices = fake(Int32, (M,), (1,), 4) if save_route else None
    return cute.compile(ScatterQuant(N, G, pdl, packed, save_route), fake(source_dtype, (cute.sym_int(), source_width), (source_width, 1)), fake(Int64, (cute.sym_int(),), (1,), 8), fake(Int32, (cute.sym_int(),), (1,), 4), fake(Int32, (cute.sym_int(),), (1,), 4), fake(Int32, (G,), (1,), 4), fake(Int32, (G,), (1,), 4), fake(Int64, (cute.sym_int(),), (1,), 8), fake(cutlass.Float8E4M3FN, (M, N), (N, 1)), fake(cutlass.Float32, (cute.sym_int(), num_col_tiles), (1, cute.sym_int64())), fake(cutlass.Float8E4M3FN, (cute.sym_int64(),), (1,)), fake(cutlass.Float32, (N, cute.sym_int()), (1, mn_pad(N))), indices, indices, fake_stream(), options="--enable-tvm-ffi")


def fp8_dispatch_quant_grad_sm90(grad: torch.Tensor, slots: torch.Tensor, offsets: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """
    Emit MN-major FP8 operands directly from slot-ordered BF16 gradients.
    """
    M, N, G = slots.numel(), grad.shape[1], offsets.numel()
    device = grad.device
    blocks = (N + TILE - 1) // TILE
    outputs = (torch.empty((M, N), dtype=torch.float8_e4m3fn, device=device), mn_major_scale(M, blocks, device), torch.empty(M * N, dtype=torch.float8_e4m3fn, device=device), mn_major_scale(N, M // TILE, device))
    if M:
        key = ("dispatch_quant_grad", N, G)
        fn = COMPILED.get(key)
        if fn is None:
            rows = cute.sym_int()
            fn = COMPILED[key] = cute.compile(QuantizeDispatchGrad(N, G), fake(cutlass.BFloat16, (cute.sym_int(), N), (N, 1)), fake(Int32, (rows,), (1,), 4), fake(Int32, (G,), (1,), 4), fake(cutlass.Float8E4M3FN, (rows, N), (N, 1)), fake(cutlass.Float32, (rows, blocks), (1, cute.sym_int64())), fake(cutlass.Float8E4M3FN, (cute.sym_int64(),), (1,)), fake(cutlass.Float32, (N, cute.sym_int()), (1, mn_pad(N))), fake_stream(), options="--enable-tvm-ffi")
        fn(grad, slots, offsets, *outputs)
    return outputs


def run_unfused(gathered: torch.Tensor, expert_idxs: torch.Tensor, num_groups: int, expand_idx: Optional[torch.Tensor], group_counts: Optional[list[int]]) -> tuple:
    """
    The unfused path for inputs the fused kernels do not cover (rows in token order, as
    scatter_by_expert places them on SM90).
    """
    x = gathered if expand_idx is None else gathered[expand_idx]
    out, reverse_shuffle_idxs, grouped_mm_offs, ks_tensor, ks = scatter_by_expert_sm90(x, expert_idxs, num_groups, group_counts=group_counts)
    return fp8cast_rowwise_kmajor_sm90(out, grouped_mm_offs), reverse_shuffle_idxs, grouped_mm_offs, ks, ks_tensor


def supports_scatter_quant(gathered: torch.Tensor, expert_idxs: torch.Tensor, num_groups: int, expand_idx: Optional[torch.Tensor] = None) -> bool:
    T, N = expert_idxs.shape[0], gathered.shape[1]
    return not (T == 0 or N == 0 or not 0 < num_groups <= MAX_GROUPS or gathered.dtype != torch.bfloat16 or N % 8 != 0 or not gathered.is_contiguous() or gathered.data_ptr() % 16 != 0 or expert_idxs.dtype != torch.int64 or not expert_idxs.is_contiguous() or (expand_idx is not None and (expand_idx.dtype != torch.int64 or not expand_idx.is_contiguous())))


def scatter_quant_sm90(gathered: torch.Tensor, expert_idxs: torch.Tensor, num_groups: int, expand_idx: Optional[torch.Tensor] = None, padding_alignment: int = 128, group_counts: Optional[list[int]] = None, pdl: bool = True, save_route: bool = False) -> tuple:
    """
    Scales are MN-major.
    """
    global copy_stream, copy_event
    assert padding_alignment == ALIGN, "the K-major FP8 layout needs 128-row groups"
    G = num_groups
    packed = gathered.dtype == torch.uint8
    T, source_width = expert_idxs.shape[0], gathered.shape[1]
    N = source_width // (TILE + 1) * TILE if packed else source_width
    device = gathered.device
    if expand_idx is None and gathered.shape[0] != T:
        raise ValueError(f"{gathered.shape[0]=} must equal {T=} without expand_idx")
    if expand_idx is not None and expand_idx.shape[0] != T:
        raise ValueError(f"{expand_idx.shape[0]=} must equal {T=}")
    if packed and T == 0:
        out = run_unfused(torch.empty((0, N), dtype=torch.bfloat16, device=device), expert_idxs, G, expand_idx, group_counts)
        empty = torch.empty(0, dtype=torch.int32, device=device)
        return (*out, empty, empty) if save_route else out
    if not packed and not supports_scatter_quant(gathered, expert_idxs, G, expand_idx):
        return run_unfused(gathered, expert_idxs, G, expand_idx, group_counts)

    # outputs: exact when the host knows the counts, else an upper bound
    if group_counts is not None:
        ks = [(count + ALIGN - 1) // ALIGN * ALIGN for count in group_counts]
        M_alloc = sum(ks)
    else:
        ks = None
        M_alloc = (T + G * (ALIGN - 1) + ALIGN - 1) // ALIGN * ALIGN
    num_col_tiles = (N + TILE - 1) // TILE
    # one int32 allocation: grouped_mm_offs | ks_tensor | counts | rank (T) | inv (G * T)
    meta = torch.empty(3 * G + T + G * T, dtype=torch.int32, device=device)
    grouped_mm_offs, ks_tensor, group_token_counts = meta[:G], meta[G : 2 * G], meta[2 * G : 3 * G]
    rank, inv = meta[3 * G : 3 * G + T], meta[3 * G + T :]
    reverse_shuffle_idxs, x_fp8 = torch.empty(T, dtype=torch.int64, device=device), torch.empty((M_alloc, N), dtype=torch.float8_e4m3fn, device=device)
    # the kernel strides this scale by the device-side M <= M_alloc, so the M_alloc buffer holds it
    x_scale = mn_major_scale(M_alloc, num_col_tiles, device)
    x_ch_fp8 = torch.empty(M_alloc * N, dtype=torch.float8_e4m3fn, device=device)
    x_ch_scale = mn_major_scale(N, M_alloc // TILE, device)
    slots, groups = (torch.empty(M_alloc, dtype=torch.int32, device=device) for _ in range(2)) if save_route else (None, None)

    num_chunks = (T + PREP_CHUNK - 1) // PREP_CHUNK
    scratch = get_scratch(device, num_chunks, G)
    has_expand = expand_idx is not None
    prep_key = ("prep", G, has_expand)
    prep_fn = COMPILED.get(prep_key)
    if prep_fn is None:
        prep_fn = COMPILED[prep_key] = compile_prep(G, has_expand)
    # without expand_idx the kernel never reads mExpand, so any int64 vector fills the slot
    expand_arg = expand_idx if has_expand else expert_idxs
    prep_fn(expert_idxs, expand_arg, inv, rank, grouped_mm_offs, ks_tensor, group_token_counts, scratch.flags, scratch.hist, scratch.counter)

    if ks is None:
        if copy_stream is None:
            copy_stream = torch.cuda.Stream(device=device)
            copy_event = torch.cuda.Event()
        copy_event.record()

    key = ("scatter_quant", N, G, pdl, packed, save_route)
    fn = COMPILED.get(key)
    if fn is None:
        fn = COMPILED[key] = compile_scatter_quant(N, G, pdl, packed, save_route)
    fn(gathered, expert_idxs, rank, inv, group_token_counts, grouped_mm_offs, reverse_shuffle_idxs, x_fp8, x_scale, x_ch_fp8, x_ch_scale, slots, groups)

    if ks is None:
        ks_cpu = get_pinned_buffer("scatter_quant_ks", G, torch.int32)
        with torch.cuda.stream(copy_stream):
            copy_stream.wait_event(copy_event)
            ks_cpu.copy_(ks_tensor, non_blocking=True)
        copy_stream.synchronize()
        ks = ks_cpu.tolist()
        M = sum(ks)
        if M != M_alloc:
            x_fp8, x_ch_fp8 = x_fp8[:M], x_ch_fp8[: M * N]
            x_scale = x_scale.as_strided((M, num_col_tiles), (1, M))
            x_ch_scale = x_ch_scale[:, : M // TILE]
    outputs = (x_fp8, x_scale, x_ch_fp8, x_ch_scale), reverse_shuffle_idxs, grouped_mm_offs, ks, ks_tensor
    return (*outputs, slots[:x_fp8.shape[0]], groups[:x_fp8.shape[0]]) if save_route else outputs


def pack_fp8_dispatch_sm90(source: torch.Tensor, indices: torch.Tensor, scales: torch.Tensor | None = None) -> torch.Tensor:
    """
    Gather indexed rows into a contiguous packed E4M3 and E8M0 uint8 payload.
    """
    N = source.shape[1]
    rows, width = indices.numel(), N + N // TILE
    padded = (rows + 1023) // 1024 * 1024
    output = torch.empty((padded, width), dtype=torch.uint8, device=source.device)[:rows]
    if rows:
        prequantized = scales is not None
        key = ("pack_dispatch", N, prequantized)
        fn = COMPILED.get(key)
        if fn is None:
            dtype = cutlass.Float8E4M3FN if prequantized else cutlass.BFloat16
            source_arg = fake(dtype, (cute.sym_int(), N), (N, 1))
            scales_arg = fake(cutlass.Float32, (cute.sym_int(), N // TILE), (1, cute.sym_int64())) if prequantized else source_arg
            fn = cute.compile(PackDispatch(N, prequantized), source_arg, fake(Int64, (cute.sym_int(),), (1,), 8), scales_arg, fake(cutlass.Uint8, (cute.sym_int(), width), (width, 1)), fake_stream(), options="--enable-tvm-ffi")
            COMPILED[key] = fn
        fn(source, indices, source if scales is None else scales, output)
    return output
