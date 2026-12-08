## How Kernel Fusion Reduces Quantization Overhead

Take the handoff between SwiGLU and the MLP’s down projection. For one 4K
sequence at 27B, the SwiGLU product would occupy 136 MiB in BF16. The fused
kernel writes FP8 directly, avoiding a theoretical **272 MiB** of reads and
writes per layer. Backward avoids two gradient round trips of the same size,
saving another **544 MiB** per layer. These savings can compound with
activation checkpointing. When backward recomputes the forward pass, the
same fusion avoids the intermediate again.

How much does that matter for training? On H200 at 4K, turning off SwiGLU
fusion reduced end-to-end FP8 throughput by **0.6–1.4%** across the three
models with the rest of the training setup held fixed.

| Model | Traffic avoided per GPU per step, before replay | Fused → staged tokens/s/GPU | FP8 throughput change |
| --- | ---: | ---: | ---: |
| 4B | 108 GiB | 23,977 → 23,837 | −0.58% |
| 9B | 144 GiB | 14,514 → 14,348 | −1.14% |
| 27B | 204 GiB | 3,765 → 3,713 | −1.38% |
