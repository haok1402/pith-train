## How Kernel Fusion Reduces Quantization Overhead

When one kernel writes a BF16 tensor and the next reads it, the handoff
moves four bytes per element. A fusion can avoid that round trip while
preserving BF16 rounding and producing the same outputs. Consider one
operator in each diagram for a single 4K sequence at 27B.

- In forward, post-mixer RMSNorm produces the 4,096 × 5,120 input to
  the gate–up projection. Quantizing it inside RMSNorm could avoid 80 MiB
  of logical traffic per block.
- In backward, the attention output gate produces a 4,096 × 6,144 BF16
  gradient, `dO`, for the attention quantizer. Fusing its computation
  with quantization could avoid 96 MiB of logical traffic per
  full-attention block.

SwiGLU has the same BF16 write-and-read pattern in both passes, so we
used it to measure the effect of eliminating those transfers on training
throughput.

## A closer look at SwiGLU

SwiGLU applies SiLU to the gate activation and multiplies it by the up
activation. The down projection takes that product in FP8. The fused
kernel computes the product, rounds it to BF16 in registers, and quantizes
it before writing it out. For one 4K sequence at 27B, this avoids a
theoretical 272 MiB of reads and writes per layer. In backward, one kernel
computes and quantizes `dGate` and `dUp`, avoiding another 544 MiB per layer.

We timed the forward and backward SwiGLU kernels separately at each
model’s 4K training shape on H200. Across the four models, fusion cut
SwiGLU forward time by 33–36% and backward time by about 39%. For the
full training step, we switched off both fusions together and kept the
rest of the FP8 setup fixed. At 2B, the measured loss was smaller than the
spread between fused repeats. Traffic estimates count logical reads and
writes avoided per GPU per step, excluding the extra savings when
checkpointing reruns SwiGLU during backward at 27B.

| Model | Traffic avoided | Throughput loss |
| --- | ---: | ---: |
| 2B | 54 GiB | 0.44% |
| 4B | 108 GiB | 0.58% |
| 9B | 144 GiB | 1.14% |
| 27B | 204 GiB | 1.38% |
