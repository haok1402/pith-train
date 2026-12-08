## How Kernel Fusion Reduces Quantization Overhead

Take the handoff between SwiGLU and the MLP’s down projection. At 27B,
SwiGLU produces 17,408 features per token. Two 4,096-token sequences per
GPU per microbatch give a 272 MiB BF16 tensor. Writing it out and reading
it back for FP8 quantization moves **544 MiB** per layer. The fused kernel
rounds the SwiGLU product to BF16 in registers and writes the scaled FP8
layouts directly.

Backward produces two gradients of the same size, one for each input to
SwiGLU. Fusing their quantization avoids another **1,088 MiB** of reads and
writes per layer at this shape. Checkpointing reruns the forward kernel, so
fusion saves traffic again. The 24 checkpointed blocks at 27B bring the
estimated saving from 204 to **229.5 GiB per GPU per step**. These counts
describe tensor reads and writes. Cache reuse and overlap affect how much
of that saving reaches the full step.

How much training time does that save? We turned off SwiGLU fusion in 4K
FP8 pretraining on H200 and kept the rest of the setup fixed.

| Model | Traffic avoided per GPU per step, before replay | Fused → staged tokens/s/GPU | FP8 throughput change |
| --- | ---: | ---: | ---: |
| 4B | 108 GiB | 23,977 → 23,837 | −0.58% |
| 9B | 144 GiB | 14,514 → 14,348 | −1.14% |
| 27B | 204 GiB | 3,765 → 3,713 | −1.38% |

At 27B, leaving SwiGLU and quantization separate added about **61 ms** to
a **4.4-second** training step, including checkpoint replay.
