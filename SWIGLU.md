## How Kernel Fusion Reduces Quantization Overhead

Take the handoff between SwiGLU and the MLP’s down projection. For one 4K
sequence at 27B, the SwiGLU product would occupy 136 MiB in BF16. The fused
kernel writes FP8 directly, avoiding a theoretical **272 MiB** of reads and
writes per layer. Backward avoids two gradient round trips of the same size,
saving another **544 MiB** per layer. These savings can compound with
activation checkpointing. When backward recomputes the forward pass, the
same fusion avoids the intermediate again.

How much does that matter for training? On H200 at 4K, turning off SwiGLU
fusion reduced end-to-end FP8 throughput with the rest of the setup held
fixed. Traffic estimates count logical reads and writes avoided by fusion
per GPU per step, before checkpoint replay.

| Model | Traffic avoided | Throughput loss |
| --- | ---: | ---: |
| 4B | 108 GiB | 0.58% |
| 9B | 144 GiB | 1.14% |
| 27B | 204 GiB | 1.38% |
