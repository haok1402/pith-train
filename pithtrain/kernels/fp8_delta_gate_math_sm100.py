"""
FP32 DeltaNet gate arithmetic shared by the SM100 activation and gradient quantizers.
"""

import tirx_kernels.tirx_lite as txl
import tvm_tirx

__all__ = ["DELTA_GATE_TARGET", "delta_gate_chunk", "delta_gate_inverse_rms", "delta_gate_load", "delta_gate_load_rms", "delta_gate_load_weight"]


# PyTorch SiLU uses expf, so keep NVCC from substituting its fast approximation.
DELTA_GATE_TARGET = tvm_tirx.target.Target({"kind": "cuda", "arch": "sm_100a", "backend_config": {"cuda": {"compiler": "nvcc", "target_format": "cubin", "nvcc": []}}})


def mul_rn(left, right):
    result = txl.local_scalar("float32")
    txl.ptx.mul.rn.f32(result, left, right)
    return result


def widen_word(word):
    return txl.reinterpret(word << txl.uint32(16), ty="float32"), txl.reinterpret(word & txl.uint32(0xFFFF0000), ty="float32")


def delta_gate_load(tensor, offset):
    """
    Load 16 adjacent bytes in four words.
    """
    words = txl.alloc_local([4], "uint32")
    txl.ptx.ld.global_.v4.b32(words[0], words[1], words[2], words[3], tensor.ptr_to([offset]))
    return words


def delta_gate_load_rms(inverse_rms, row_head):
    rms = txl.local_scalar("float32")
    txl.ptx.ld.global_.f32(rms, inverse_rms.ptr_to([row_head]))
    return rms


def delta_gate_load_weight(weight, dtype, col):
    if dtype == "bfloat16":
        words = delta_gate_load(weight, col)
        return tuple(value for i in range(4) for value in widen_word(words[i]))
    lo, hi = delta_gate_load(weight, col), delta_gate_load(weight, col + 4)
    return tuple(txl.reinterpret(words[i], ty="float32") for words in (lo, hi) for i in range(4))


def sum_four_squares(word0, word1):
    values = (*widen_word(word0), *widen_word(word1))
    return ((mul_rn(values[0], values[0]) + mul_rn(values[1], values[1])) + mul_rn(values[2], values[2])) + mul_rn(values[3], values[3])


def delta_gate_inverse_rms(lo, hi, eps):
    """
    Reproduce CUDA mean's FP32 summation of a 128-wide row. The eight lanes hold the 32
    four-element vectors as four groups of eight, with virtual lanes 2*i and 2*i+1 at lane i.
    """
    sums = txl.alloc_local([2], "float32")
    for pair in range(2):
        txl.assign(sums[pair], sum_four_squares(lo[2 * pair], lo[2 * pair + 1]) + sum_four_squares(hi[2 * pair], hi[2 * pair + 1]))
    peer = txl.local_scalar("uint32")
    for offset in (4, 2, 1):
        for pair in range(2):
            txl.ptx.shfl_sync.bfly.b32(peer, txl.reinterpret(sums[pair], ty="uint32"), txl.uint32(offset), txl.uint32(31), txl.uint32(0xFFFFFFFF))
            txl.assign(sums[pair], sums[pair] + txl.reinterpret(peer, ty="float32"))
    rms = txl.local_scalar("float32")
    txl.ptx.rsqrt.approx.f32(rms, mul_rn(sums[0] + sums[1], txl.float32(1.0 / 128.0)) + eps)
    return rms


def gate_value(value, gate, weight, inverse_rms, grad):
    one = txl.float32(1.0)
    normalized = mul_rn(mul_rn(value, inverse_rms), weight)
    denominator = one + txl.call_pure_extern("expf", -gate, ty=txl.float32)
    quotient = txl.local_scalar("float32")
    if grad is None:
        txl.ptx.div.rn.f32(quotient, gate, denominator)
        return mul_rn(normalized, quotient)
    txl.ptx.div.rn.f32(quotient, one, denominator)
    factor = txl.local_scalar("float32")
    txl.ptx.fma.rn.f32(factor, gate, one - quotient, one)
    return mul_rn(mul_rn(mul_rn(grad, normalized), quotient), factor)


def delta_gate_chunk(out, x_words, gate_words, weight, inverse_rms, grad_words=None):
    """
    Compute and BF16-round eight values before either FP8 reduction reads them.
    """
    for idx in range(4):
        x_lo, x_hi = widen_word(x_words[idx])
        z_lo, z_hi = widen_word(gate_words[idx])
        weight_lo, weight_hi = weight[2 * idx], weight[2 * idx + 1]
        grad_lo, grad_hi = (None, None) if grad_words is None else widen_word(grad_words[idx])
        lo, hi = gate_value(x_lo, z_lo, weight_lo, inverse_rms, grad_lo), gate_value(x_hi, z_hi, weight_hi, inverse_rms, grad_hi)
        txl.ptx.cvt.rn.bf16x2.f32(out[idx], hi, lo)
