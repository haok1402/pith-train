from typing import Optional

import torch

from pithtrain.kernels.arch import ARCH_MAJOR

__all__ = ["fp8_dispatch_input_grad", "fp8_dispatch_quant_grad", "fp8_dispatch_supported", "fp8_scatter_dispatch_with_route", "fp8_scatter_packed_dispatch", "fp8_unpacked_dispatch_input_grad_supported", "fp8_unpacked_dispatch_route_supported", "pack_fp8_dispatch", "scatter_quant"]


def fp8_dispatch_supported(hidden_size: int) -> bool:
    """
    Whether the accelerator can dispatch E4M3 blocks and byte scales with aligned wire rows.
    """
    return ARCH_MAJOR in (9, 10) and hidden_size > 0 and hidden_size % 1024 == 0


def pack_fp8_dispatch(source: torch.Tensor, indices: torch.Tensor, scales: torch.Tensor | None = None) -> torch.Tensor:
    """
    Gather contiguous BF16 (tokens, hidden) rows using contiguous int64 indices.
    The uint8 (rows, hidden + hidden / 128) payload stores E4M3 codes followed by
    one E8M0 scale exponent per 128 consecutive channels. Source values are finite. When scales
    are supplied, source is contiguous E4M3 and scales are the MN-major rowwise operands from
    fp8_quant_act (FP32, or packed int32 on SM100). Gather their bytes and exponents directly.
    """
    match ARCH_MAJOR:
        case 9:
            from pithtrain.kernels.fp8_scatter_quant_sm90 import pack_fp8_dispatch_sm90
            return pack_fp8_dispatch_sm90(source, indices, scales)
        case 10:
            from pithtrain.kernels.fp8_scatter_quant_sm100 import pack_fp8_dispatch_sm100
            return pack_fp8_dispatch_sm100(source, indices, scales)
        case _:
            raise NotImplementedError(f"Packed FP8 dispatch requires SM90 or SM100, got {ARCH_MAJOR}.x")


def fp8_dispatch_input_grad(grad: torch.Tensor, rows: torch.Tensor, expand: torch.Tensor, num_src_rows: int) -> torch.Tensor:
    """
    Fuse the gather and BF16 scatter-add adjoint of dispatch. The gradient is contiguous BF16
    (padded grouped rows, hidden), with 16-byte aligned rows. Contiguous int64 vectors rows and
    expand map each slot to its grouped row and deduplicated receive row. Return contiguous BF16
    (num_src_rows, hidden). Repeated destinations sum in any order. SM100 uses the PyTorch
    gather and scatter-add for unsupported input layouts.
    """
    match ARCH_MAJOR:
        case 9:
            from pithtrain.kernels.fp8_scatter_quant_sm90 import fp8_dispatch_input_grad_sm90
            return fp8_dispatch_input_grad_sm90(grad, rows, expand, num_src_rows)
        case 10:
            aligned = fp8_unpacked_dispatch_input_grad_supported(grad.shape[1]) and grad.data_ptr() % 16 == 0
            valid_indices = rows.ndim == expand.ndim == 1 and rows.shape == expand.shape and rows.dtype == expand.dtype == torch.int64 and rows.device == expand.device == grad.device
            if grad.dtype == torch.bfloat16 and aligned and valid_indices and all(t.is_contiguous() for t in (grad, rows, expand)):
                from pithtrain.kernels.fp8_scatter_quant_sm100 import fp8_dispatch_input_grad_sm100
                return fp8_dispatch_input_grad_sm100(grad, rows, expand, num_src_rows)
            selected = grad[rows]
            out = grad.new_zeros((num_src_rows, grad.shape[1]))
            return out.scatter_add_(0, expand.unsqueeze(-1).expand_as(selected), selected)
        case _:
            raise NotImplementedError(f"pithtrain.kernels supports SM90 and SM100, not compute capability {ARCH_MAJOR}.x")


def fp8_unpacked_dispatch_input_grad_supported(hidden_size: int) -> bool:
    """
    Whether the fused gradient applies to the BF16 expert dispatch payload.
    """
    return ARCH_MAJOR == 10 and 0 < hidden_size <= 8192 and hidden_size % 8 == 0


def fp8_unpacked_dispatch_route_supported(hidden_size: int) -> bool:
    """
    Whether the BF16 receive path can save and reuse the expert slot map in FP8 backward.
    """
    return ARCH_MAJOR == 10 and hidden_size % 16 == 0


def fp8_scatter_dispatch_with_route(gathered: torch.Tensor, expert_idxs: torch.Tensor, num_groups: int, expand_idx: torch.Tensor | None, group_counts: list[int] | None) -> tuple:
    """
    SM100 scatter_quant for the BF16 receive payload. Also return the contiguous int32 map from
    each grouped row to its original slot. Padding rows contain -1.
    """
    from pithtrain.kernels.fp8_scatter_quant_sm100 import scatter_quant_sm100
    return scatter_quant_sm100(gathered, expert_idxs, num_groups, expand_idx, group_counts=group_counts, save_route=True)


def fp8_scatter_packed_dispatch(packed: torch.Tensor, expert_idxs: torch.Tensor, num_groups: int, expand_idx: torch.Tensor | None, group_counts: list[int] | None) -> tuple:
    """
    Scatter and quantize uint8 packed dispatch. Also return the contiguous int32 slot map of
    length M (-1 for padding) and, on SM90, the int32 expert ID of every grouped row. SM100
    returns None for the expert IDs.
    """
    match ARCH_MAJOR:
        case 9:
            from pithtrain.kernels.fp8_scatter_quant_sm90 import scatter_quant_sm90
            return scatter_quant_sm90(packed, expert_idxs, num_groups, expand_idx, group_counts=group_counts, save_route=True)
        case 10:
            from pithtrain.kernels.fp8_scatter_quant_sm100 import scatter_quant_sm100
            return (*scatter_quant_sm100(packed, expert_idxs, num_groups, expand_idx, group_counts=group_counts, save_route=True), None)
        case _:
            raise NotImplementedError(f"Packed FP8 dispatch requires SM90 or SM100, got {ARCH_MAJOR}.x")


def fp8_dispatch_quant_grad(grad: torch.Tensor, slots: torch.Tensor, offsets: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """
    Quantize contiguous BF16 (num_slots, hidden) in grouped row order using the saved int32 slot
    map and cumulative int32 expert ends. Padding quantizes as zero. Returns both layouts of
    fp8_quant_grouped, including row-major per-channel data and scales on SM100.
    """
    match ARCH_MAJOR:
        case 9:
            from pithtrain.kernels.fp8_scatter_quant_sm90 import fp8_dispatch_quant_grad_sm90
            return fp8_dispatch_quant_grad_sm90(grad, slots, offsets)
        case 10:
            from pithtrain.kernels.fp8_rowwise_colwise_sm100 import fp8_dispatch_quant_grad_sm100
            return fp8_dispatch_quant_grad_sm100(grad, slots, offsets)
        case _:
            raise NotImplementedError(f"pithtrain.kernels supports SM90 and SM100, not compute capability {ARCH_MAJOR}.x")


def scatter_quant(gathered: torch.Tensor, expert_idxs: torch.Tensor, num_groups: int, expand_idx: Optional[torch.Tensor] = None, padding_alignment: int = 128, group_counts: Optional[list[int]] = None) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor, list[int], torch.Tensor]:
    """
    The MoE stage-3 FP8 input: x = gathered[expand_idx] scattered by expert as scatter_by_expert
    does, then quantized as fp8_quant_grouped does. Returns ((x_fp8, x_scale, x_ch_fp8,
    x_ch_scale), reverse_shuffle_idxs, grouped_mm_offs, ks, ks_tensor).

    - gathered: bf16 (m_src, N) received (deduplicated) tokens. expert_idxs: int64 (m,), the
      local expert (< num_groups) of each token slot. expand_idx: int64 (m,), the row of gathered
      of each slot, or None for the identity (then m_src must equal m, else ValueError). Inputs
      are not modified. Both devices also accept pack_fp8_dispatch's uint8 payload. Its rowwise bytes
      and scales are carried through directly, and its K-major operand is quantized from the
      decoded values for weight gradients.
    - padding_alignment must be 128. group_counts: the true per-expert slot counts on the host, if
      known; it must match expert_idxs and saves the device-to-host copy (and host sync) of the
      padded group sizes.
    - The 4-tuple is fp8_quant_grouped's layout over the M = sum(ks) grouped rows (each group padded
      with zero rows to a multiple of 128). reverse_shuffle_idxs: int64 (m,), the grouped row of
      each slot. grouped_mm_offs: int32 (G,) cumulative padded group ends. ks: host list of the
      padded group sizes; ks_tensor: the same as int32 (G,) on the device. With m == 0 every output
      is empty, grouped_mm_offs and ks_tensor of shape (0,).

    Row placement within a group: stable (slot order, fully deterministic) where the fused SM90
    kernels cover the input; atomic_add order otherwise on SM90 (m or N zero, more than 512 groups,
    N not a multiple of 8, non-contiguous or misaligned inputs, non-int64 indices). On SM100 each
    CTA's slots keep slot order inside its run of a group, but the runs of different CTAs are
    ordered by an atomic add, so placement may change from call to call. The rowwise FP8 of each
    slot, grouped_mm_offs and ks do not depend on placement; the per-channel FP8 does (128-row
    blocks share a scale). Consumers locate a slot only through reverse_shuffle_idxs.

    Used where fp8_fused_experts_supported(). The per-channel pair is K-major per group on SM90 and
    (M, N) with scale (M / 128, N) on SM100, the layouts k_grouped_fp8_gemm reads on each. Scale
    strides are unspecified. On SM100, m must fit int32 and N be a multiple of 4.
    """
    match ARCH_MAJOR:
        case 9:
            from pithtrain.kernels.fp8_scatter_quant_sm90 import scatter_quant_sm90
            return scatter_quant_sm90(gathered, expert_idxs, num_groups, expand_idx, padding_alignment, group_counts)
        case 10:
            from pithtrain.kernels.fp8_scatter_quant_sm100 import scatter_quant_sm100
            return scatter_quant_sm100(gathered, expert_idxs, num_groups, expand_idx, padding_alignment, group_counts)
        case _:
            raise NotImplementedError(f"pithtrain.kernels supports SM90 and SM100, not compute capability {ARCH_MAJOR}.x")
