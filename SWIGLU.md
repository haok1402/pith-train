## How Kernel Fusion Reduces Quantization Overhead

Take the handoff between SwiGLU and the MLP’s down projection. For one 4K
sequence at 27B, the SwiGLU product would occupy 136 MiB in BF16. The fused
kernel writes FP8 directly, avoiding a theoretical **272 MiB** of reads and
writes per layer. Backward avoids two gradient round trips of the same size,
saving another **544 MiB** per layer.

These savings can compound with activation checkpointing. When backward
recomputes the forward pass, the same fusion avoids the intermediate again.

How much training time does that save? We turned off SwiGLU fusion in 4K
FP8 pretraining on H200 and kept the rest of the setup fixed.

| Model | Traffic avoided per GPU per step, before replay | Fused → staged tokens/s/GPU | FP8 throughput change |
| --- | ---: | ---: | ---: |
| 4B | 108 GiB | 23,977 → 23,837 | −0.58% |
| 9B | 144 GiB | 14,514 → 14,348 | −1.14% |
| 27B | 204 GiB | 3,765 → 3,713 | −1.38% |

At 27B, leaving SwiGLU and quantization separate added about **61 ms** to
a **4.4-second** training step, including checkpoint replay.
