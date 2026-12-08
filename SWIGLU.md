## How Kernel Fusion Reduces Quantization Overhead

When one kernel writes a BF16 tensor and the next reads it, the handoff
moves four bytes per element. A fusion can avoid that round trip while
preserving BF16 rounding and producing the same outputs. Consider one
operator in each diagram for a single 4K sequence at 27B.

- In forward, post-mixer RMSNorm produces the 4,096 × 5,120 input to
  the gate–up projection. Quantizing it inside RMSNorm could avoid 80 MiB
  of logical traffic per block. The skip connection still uses the BF16
  residual.
- In backward, the attention output gate produces a 4,096 × 6,144 BF16
  gradient, `dO`, for the attention quantizer. Fusing its computation
  with quantization could avoid 96 MiB of logical traffic per
  full-attention block. The separate gradient for the gate still feeds
  the query projection backward.

## A closer look at SwiGLU

The forward diagram draws SwiGLU and its quantizer as separate steps. The
fused path combines them before the MLP’s down projection. For one 4K
sequence at 27B, the SwiGLU product would occupy 136 MiB in BF16. The fused
kernel writes FP8 directly, avoiding a theoretical 272 MiB of reads and
writes per layer. In backward, the measured fusion combines the SwiGLU
derivative with quantization of `dGate` and `dUp`, avoiding two gradient
round trips and saving another 544 MiB per layer.

In an isolated 27B-shaped probe with 8,192 tokens on one H200, fusion cut
forward time from **348 to 221 µs** and backward time from **633 to 384 µs**.
How much of that reaches the full training step? We switched off both
SwiGLU fusions together in 4K FP8 training on H200 and kept the rest of the
setup fixed. Traffic estimates count logical reads and writes avoided per
GPU per step, excluding the extra savings when checkpointing reruns SwiGLU
during backward at 27B.

| Model | Traffic avoided | Throughput loss |
| --- | ---: | ---: |
| 4B | 108 GiB | 0.58% |
| 9B | 144 GiB | 1.14% |
| 27B | 204 GiB | 1.38% |
