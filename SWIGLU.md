## How Kernel Fusion Reduces Quantization Overhead

Take the handoff between SwiGLU and the MLP’s down projection. At 27B,
SwiGLU produces 17,408 features per token. Two 4,096-token sequences per
GPU per microbatch give a 272 MiB BF16 tensor. Writing it out and reading
it back for FP8 quantization moves **544 MiB** per layer. The fused kernel
rounds the SwiGLU product to BF16 in registers and writes the scaled FP8
layouts directly.

Backward avoids the same round trip for both `dGate` and `dUp`. For `T`
tokens and MLP width `I`, fusion avoids `4TI` bytes in forward and `8TI`
in backward. These are logical reads and writes. Cache reuse and overlap
determine how much of that traffic translates into step time.

We measured the cost of staging the BF16 intermediates in both passes
in 4K Qwen3.5 pretraining on H200. Both arms used FP8, `torch.compile`,
and the same BF16-matched settings for each model.

| Model | Logical traffic avoided per GPU per step | Fused → staged tokens/s/GPU | FP8 throughput change |
| --- | ---: | ---: | ---: |
| 4B | 108 GiB | 23,977 → 23,837 | −0.58% |
| 9B | 144 GiB | 14,514 → 14,348 | −1.14% |
| 27B | 204 GiB | 3,765 → 3,713 | −1.38% |

Checkpointing reruns SwiGLU during backward, so the same fusion saves
traffic again. At 27B, replaying 24 blocks brings the estimated saving
from 204 to **229.5 GiB per GPU per step**. The measured 61 ms step penalty
from staging already includes checkpoint replay.
