## How Kernel Fusion Reduces Quantization Overhead

When one kernel writes a BF16 tensor and the next reads it to quantize
it, the handoff moves four bytes per element. A fused producer can avoid
that round trip while preserving BF16 rounding and emitting the same
scaled FP8 layouts. For one 4K sequence at 27B, the forward and backward
diagrams show these opportunities.

- **Forward · Post-mixer RMSNorm → quantize MLP input.** The normalized gate–up
  input has 4,096 × 5,120 elements. Quantizing it inside RMSNorm could
  avoid **80 MiB** of logical traffic per block. The skip connection
  still uses the BF16 residual.
- **Forward · Attention output gate → quantize the output projection’s input.**
  The gate produces 4,096 × 6,144 BF16 values. Fusing the sigmoid,
  multiply, and quantization could avoid **96 MiB** of logical traffic
  per full-attention block.
- **Backward · Down-projection GEMM → SwiGLU backward.** The GEMM produces
  a 4,096 × 17,408 BF16 gradient, `dHidden`. Passing it directly into the
  SwiGLU backward calculation after rounding on-chip could avoid
  **272 MiB** of logical traffic per block.

The same four-byte cost applies if a dequantizer writes a BF16 operand
for a GEMM to read. The native FP8 GEMMs in the diagram already apply
the scales inside the multiply.

## A closer look at SwiGLU

The forward diagram draws SwiGLU and its quantizer as separate steps. The
fused path combines them before the MLP’s down projection. For one 4K
sequence at 27B, the SwiGLU product would occupy 136 MiB in BF16. The fused
kernel writes FP8 directly, avoiding a theoretical **272 MiB** of reads and
writes per layer. In backward, the measured fusion combines the SwiGLU
derivative with quantization of `dGate` and `dUp`, avoiding two gradient
round trips and saving another **544 MiB** per layer.

In an isolated 27B-shaped probe with 8,192 tokens on one H200, fusion cut
forward time from **348 to 221 µs** and backward time from **633 to 384 µs**.
How much of that reaches the full training step? We turned off SwiGLU fusion
in 4K FP8 training on H200 and kept the rest of the setup fixed. Traffic
estimates count logical reads and writes avoided per GPU per step, excluding
the extra savings when checkpointing reruns SwiGLU during backward at 27B.

| Model | Traffic avoided | Throughput loss |
| --- | ---: | ---: |
| 4B | 108 GiB | 0.58% |
| 9B | 144 GiB | 1.14% |
| 27B | 204 GiB | 1.38% |
