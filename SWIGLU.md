## How Kernel Fusion Reduces Quantization Overhead

Follow a tensor across a kernel boundary. Writing a BF16 intermediate and
reading it back moves four bytes per element. The training diagrams show
two places where we can avoid those bytes.

- **RMSNorm into FP8 quantization.** The normalized MLP input is 5,120
  features wide at 27B. If RMSNorm emitted FP8 directly, one 4K sequence
  would avoid **80 MiB** of reads and writes per layer. The BF16 residual
  still feeds the skip connection.
- **FP8 dequantization inside the GEMM.** A separate dequantizer would
  write an expanded BF16 operand for the GEMM to read back. A native FP8
  GEMM takes the FP8 values and applies their scales internally, avoiding
  that round trip. The forward GEMM still writes its result in BF16.

### A closer look at SwiGLU

Take the handoff between SwiGLU and the MLP’s down projection. For one 4K
sequence at 27B, the SwiGLU product would occupy 136 MiB in BF16. The fused
kernel writes FP8 directly, avoiding a theoretical **272 MiB** of reads and
writes per layer. Backward avoids two gradient round trips of the same size,
saving another **544 MiB** per layer.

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
