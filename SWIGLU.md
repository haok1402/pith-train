## Fusing SwiGLU with FP8 quantization

In one 4B microbatch, `SiLU(gate) * up` produces a `16,384 × 9,216` BF16
tensor per GPU. Staging writes that 288 MiB tensor and reads it back for
quantization. Fusion emits the E4M3 codes and packed scales directly, removing
the 576 MiB round trip. Backward produces two tensors, `dGate` and `dUp`,
so fusing their quantization removes two more BF16 write-and-read trips.
How much does that save in a full training step?

Counting local tokens and decoder layers, those three round trips total
**216 GiB at 4B, 288 GiB at 9B, 204 GiB at 27B, and 108 GiB at 2B** in
logical traffic per GPU per step. Checkpoint replay of a SwiGLU producer would
add another forward round trip. These recipes have zero replay.

We ran each BF16-matched 4K recipe in FP8 on GB200 in fused → staged → fused
order on the same allocation, forcing forward fusion at 8,192 rows.

Both paths produced bitwise-identical E4M3 codes and packed scales at the recipe
shapes. Each arm uses the median throughput of steps 7–12, and the fused column
averages the two control medians.

| Model | Fused tok/s/GPU | Staged tok/s/GPU | Staged change |
| --- | ---: | ---: | ---: |
| 4B | 49,817 | 49,349 | −0.94% |
| 9B | 28,977 | 28,919 | −0.20% |
| 27B | 7,961 | 7,943 | −0.22% |
| 2B | 103,865 | 104,894 | +0.99% |

The two fused medians differed by 0.91% at 4B, 1.89% at 9B, 1.38% at 27B,
and 4.54% at 2B. Staging was slower than both fused controls at 4B. At the
other sizes, staged throughput fell between the controls.
