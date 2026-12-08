## How Kernel Fusion Reduces Quantization Overhead

When one kernel produces a BF16 activation and the next quantizes it to
FP8, the write and reread move four bytes per element. Fusing the
producer with quantization can avoid the round trip while preserving
BF16 rounding and the same FP8 outputs. Both examples below use one 4K
sequence at 27B.

- In forward, post-mixer RMSNorm produces the 4,096 × 5,120 input to
  the gate–up projection. Quantizing it inside RMSNorm could avoid 80 MiB
  of logical traffic per block.
- In backward, the attention output gate produces a 4,096 × 6,144 BF16
  gradient, `dO`, for the attention quantizer. Fusing its computation
  with quantization could avoid 96 MiB of logical traffic per
  full-attention block.

We measured the throughput effect of this fusion in SwiGLU. The down
projection takes `SiLU(gate) × up` in FP8. The fused kernel computes the
product, rounds it to BF16 in registers, and quantizes it. In backward,
one kernel computes and quantizes `dGate` and `dUp`. For one 4K sequence at
27B, fusion removes 272 MiB of logical traffic per layer in forward and
544 MiB in backward.

We switched off both SwiGLU fusions in 4K FP8 training on H200 with the
rest of the setup fixed. The measured throughput loss rose from 0.44%
at 2B to 1.38% at 27B. Activation checkpointing compounds the savings
because fusion removes the same BF16 round trip whenever backward
recomputes SwiGLU. Counting those replays brings the 27B total to
229.5 GiB of logical traffic saved per GPU per step.

| Model | Traffic avoided | Throughput loss |
| --- | ---: | ---: |
| 2B | 54 GiB | 0.44% |
| 4B | 108 GiB | 0.58% |
| 9B | 144 GiB | 1.14% |
| 27B | 229.5 GiB | 1.38% |

Fuse quantization into the producer when its BF16 output is used only
for conversion, preserving the original rounding and scales.
