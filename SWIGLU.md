## How Kernel Fusion Reduces Quantization Overhead

In the forward diagram, **Post-mixer RMSNorm** writes a BF16 activation
that **Quantize MLP input** reads once to prepare the gate–up input.
For a 4K sequence at 27B, the write and read cost
4,096 × 5,120 × 4 bytes, or **80 MiB** of logical traffic per layer. A
fusion could save that traffic by rounding to BF16 in registers and
emitting the same FP8 layouts and scales for forward and backward. The
skip connection still uses the BF16 residual.

**Block scales in GEMM**, shown in the backward diagram, is already part
of the FP8 path. Expanding an FP8 operand in a separate kernel would add a
BF16 write and read, four logical bytes per element, on top of reading the
FP8 codes and scales. The GEMM applies the scales internally. It still
writes its result in the required precision, such as BF16 in forward.
Both SwiGLU benchmark arms use the same GEMMs.

### A closer look at SwiGLU

The forward diagram draws SwiGLU and its quantizer as separate steps. The
fused path combines them before the MLP’s down projection. For one 4K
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
