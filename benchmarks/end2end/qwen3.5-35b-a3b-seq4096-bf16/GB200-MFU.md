# Qwen3.5 MoE BF16 MFU at 4K on GB200

| Qwen3.5-35B-A3B steady training step | GB200 2×4, PP1/EP8/mb2 | H200 1×8, PP2/EP4/mb2 |
| --- | ---: | ---: |
| Captured step | 14,343 ms | 17,377 ms |
| Expert grouped GEMMs | 1,705 ms (11.9%) | 4,034 ms (23.2%) |
| Dense, attention and DeltaNet GEMMs | 1,733 ms (12.1%) | 3,713 ms (21.4%) |
| FA4 forward and backward | 477 ms (3.3%) | 1,010 ms (5.8%) |
| GDN recurrence and convolution | 773 ms (5.4%) | 1,891 ms (10.9%) |
| Norms, elementwise, router and permute | 1,719 ms (12.0%) | 2,388 ms (13.7%) |
| EP dispatch and combine, exposed | 5,007 ms (34.9%) | 908 ms (5.2%) |
| FSDP, exposed | 289 ms (2.0%) | 41 ms (0.2%) |
| PP send and receive, exposed | 0 | 1,197 ms (6.9%) |
| PP fill/drain idle, upper bound | 0 | 86 ms (0.5%) |
| LM head and cross-entropy | 495 ms (3.5%) | 1,226 ms (7.1%) |
| Optimizer kernels | 198 ms (1.4%) | 365 ms (2.1%) |
| GPU idle gaps | 1,874 ms (13.1%) | 419 ms (2.4%) |

GB200 job 9661517 captures step 7 on all eight ranks and reports their median. H200 job
1681327 captures step 6 on all eight ranks and reports their mean. Exposed communication is
the time NCCL ran without compute on the same GPU. It includes time spent waiting for
other ranks. Rows can overlap, and miscellaneous collectives, copies and unclassified
kernels account for additional time. The GB200 capture took 14.34 s versus 9.62 s for the
previous step of that process and about 9.1 s in unprofiled runs with the same layout. Use the
unprofiled timings for MFU and treat the captured communication and idle costs as
measurements of the instrumented run. See the [H200 profile and benchmark](../qwen3.5-35b-a3b-seq4096-fp8-dm/H200.md).

A second all-rank capture on current source, job 9667152, took 14.66 s with Nsight
and 10.42 s before capture on the same nodes. It measured 7.17 s of compute/copy,
5.08 s exposed EP, 0.52 s exposed FSDP and 1.80 s GPU idle, including 1.18 s before
the next matched submission. Changing Nsight's CUDA event tracing left substantial
overhead and reproduced the main proportions of the earlier trace.

The 28.8k tok/s/GPU result comes from PP1/EP8/mb2 on two nodes in the same NVL72 rack
(job 9665861).
PP1 still uses DualPipeV's local forward/backward chunk schedule. The attention and
expert meshes each cover one pipeline stage, so eight GPUs support EP8 at PP1 and at
most EP4 at PP2.

## Attention validation

- Job 9666958 imported Delta-Matching FA4 build `b2edfab9f8fa81205884cdc9c0b8859cd32934d3`. BF16 causal attention used B=2, S=4,096, 16 Q heads, 2 KV heads and D=256. The first loss was finite and the post-backward gradient norm was NaN. Isolated forward and backward at that shape were finite on both builds in job 9667234, so the failing kernel is unconfirmed. The released-package rerun 9667152 had finite losses and gradients in all nine steps.
- The published BF16 35B timing used released FA4 4.0.0b28. Native SM100 FP8+DM dispatches through separate forward and backward kernels, which returned finite outputs and gradients in the mb4 probe. Its published 24-step loss check was finite.

## FLOP accounting

MFU is model training FLOPs per token × unprofiled tok/s/GPU ÷ dense BF16 peak per GPU.
The NVIDIA peaks are 2,500 TFLOP/s for GB200 and 989.4 TFLOP/s for H200, a 2.53× ratio.
HBM bandwidth increases from 4.8 to 8.0 TB/s, or 1.67×. A kernel that scales only with
HBM bandwidth would reach about 66% of its original fraction of compute peak.
[NVIDIA GB200](https://www.nvidia.com/en-gb/data-center/gb200-nvl72/) ·
[NVIDIA H200](https://www.nvidia.com/en-us/data-center/h200/)

| Model math in GFLOP/training token | 35B-A3B | 122B-A10B |
| --- | ---: | ---: |
| Top-8 routed expert gate/up/down | 6.040 | 21.743 |
| Shared expert gate/up/down | 0.755 | 2.718 |
| Full-attention Q/K/V, output gate and output projections | 1.636 | 5.662 |
| Causal QK and PV at 4K | 1.007 | 2.416 |
| DeltaNet input, gate and output projections | 6.063 | 19.110 |
| GDN recurrence estimate and depthwise convolution | 0.383 | 0.917 |
| LM-head projection | 3.051 | 4.577 |
| **Total** | **18.935** | **57.143** |

Each matrix multiply uses 2 FLOPs per multiply-accumulate and a factor of three for
forward, input gradient and weight gradient. The full-attention term uses causal
half-matrix work. Megatron estimates GDN convolution and recurrence MACs at
`kernel_size × qkv_dim + 4 × key_head_dim × value_dim`. The model estimate omits router
projection (about 0.126 GFLOP/token on 35B), embedding lookup, cross-entropy, norms,
activation functions, communication, optimizer work and rematerialization.
[PithTrain model implementation](../../../pithtrain/models/qwen35_moe.py) ·
[Megatron GDN estimate](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/ssm/gated_delta_net/common.py)

| Unprofiled timing | tok/s/GPU | Model TFLOP/s/GPU | MFU |
| --- | ---: | ---: | ---: |
| 35B H200 1×8 | 15,115 | 286 | 28.93% |
| 35B GB200 2×4 | 28,750 | 544 | 21.78% |
| 122B GB200 5×4 | 10,242 | 585 | 23.41% |

The historical GB200 35B report inferred 19.045 GFLOP/token from a rounded upstream
H200 row. That convention gives 548 TFLOP/s and 21.90% at 28,750 tok/s/GPU, a 0.13-point
difference. At the same 35B model FLOP count, throughput increases 1.90×, about 75% of
the peak-compute ratio.
[122B timing and profile](../qwen3.5-122b-a10b-seq4096-fp8-dm/GB200.md)

## Where the time goes

Forty percent MFU requires about 52,800 tok/s/GPU, a 4.96 s step at 262,144 tokens/GPU.
The measured 9.12 s step needs to lose 4.15 s (46%). That target is 3.49× H200's
throughput and requires raising utilization above the H200 result as well. Profiled
bucket times and peak-based bounds can overlap and use a longer step than the target.
The union of compute and copy intervals is 7.15 s at the captured kernel speeds.
Even with all exposed waits removed, that leaves 2.19 s of GPU work to recover.

1. **EP and rank arrival skew.** The old trace exposes 5,007 ms of EP and 289 ms of FSDP.
   EP includes data movement and skew from earlier work. Profiled peer waiting is large
   enough that this trace cannot establish the production link cost. PP1 has zero PP
   transfers or fills across ranks. Moving EP4 inside a node trades the cross-node expert
   traffic for FSDP or pipeline traffic, depending on PP. The replay's cross-node BF16
   expert payload is about 683 GB sent and 683 GB received per GPU per step, including
   both directions of dispatch and combine. At 1.8 TB/s bidirectional NVLink peak this
   implies a 0.76 s payload-only floor, before message latency, contention and overlap.
2. **GPU submission gaps.** GPU idle is 1,874 ms in the captured GB200 step. It is 419 ms
   on H200. Of the GB200 gaps, 1,186 ms elapsed before submission of the next matched
   kernel. The trace has a median 177,155 GPU kernel launches per rank. Per-layer
   dispatch waits on a device-to-host routing metadata event before posting variable-size
   collectives. The measured gaps include synchronization and profiler overhead alongside
   CPU dispatch time.
3. **Grouped and dense math.** The traced expert kernels achieve about 929 TFLOP/s
   (37% of GB200 peak) versus 392 (40% of H200 peak). Dense GEMMs achieve about
   1,279 TFLOP/s (51%) versus 597 (60%). Reaching peak would save at most 1,071 ms
   for experts and 846 ms for dense GEMMs in the old capture, before overlap.
   Numerators are useful model FLOPs divided by kernel-active time. Dense includes
   shared experts and excludes the LM head. The active path is fused TIRx BF16.
   EP8/mb2 averages 2,048 rows per expert, while H200 EP4/mb2 averages 1,024.
   For an ideal one-read/one-write BF16 down projection at 2,048 rows, arithmetic
   intensity is about 341 FLOP/byte, close to GB200's 313 FLOP/byte ridge point.
   Indexed reads, fragmented stores and FP32 weight-gradient accumulation can
   further reduce effective intensity.
4. **Other GPU work.** FA4, GDN and norms/router/permute occupy 2,971 ms
   (20.7%) of the old GB200 capture. Norms and permutation contain streaming data
   passes, for which HBM bandwidth is a more relevant scaling hypothesis. This
   capture provides kernel times without DRAM counters, so it cannot establish an
   HBM-bound fraction. Norms/router/permute sped up 1.39× and head/loss sped up 2.48×.
   The head/loss and optimizer account for another 693 ms.

## Measured tuning

Both arms of job 9667152 used `5e94ad5`, released FA4, PP1/EP8, 512 sequences of 4,096
tokens, routing replay, the default allocator and the same two nodes
(`nvl72003-T01/T02`). The comparison uses the median of unprofiled steps 7 and 8.

| PP1/EP8 recipe | Step | tok/s/GPU | MFU | Peak allocated/reserved GiB |
| --- | ---: | ---: | ---: | ---: |
| mb2 control | 10.417 s | 25,165 | 19.06% | 137.20 / 154.21 |
| mb4, 1,024-row head chunks, activation memory budget 0.5 | 9.422 s | 27,823 | 21.07% | 164.44 / 177.41 |

Doubling microbatch halves the number of EP exchanges and routing metadata handoffs for
the same tokens. The combined mb4 recipe increased throughput by 10.6% over the fresh
control. It used 23.2 GiB more reserved memory and remained 3.2% below the published
28,750 tok/s/GPU result on the earlier source and nodes. Use `--micro-batch-size 4` on
the [two-node BF16 recipe](gb200-2n4g/pp1-dp8-cp1-ep8/script.py) to reproduce the tuned
configuration. The timings measure the combined change in batching, head chunking and
recomputation.

### 122B confirmation

The 5×4 PP5/EP4/mb1 122B BF16 step reaches 585 model TFLOP/s/GPU. Existing job
9656978 traced a 9,632 ms step, sampling one rank per PP stage. Expert GEMMs occupied
1,596 ms (16.6%, about 893 TFLOP/s during activity) and dense GEMMs 1,302 ms
(13.5%, about 1,384 TFLOP/s). EP exposed 610 ms (6.3%), while PP exposed 1,916 ms
(19.9%). Another 1,420 ms (14.7%) elapsed on idle GPUs before the next matched kernel
submission. Fill/drain idle is bounded above by 230 ms (2.4%). Job 9661817 independently
found 1,592 ms expert GEMMs, 1,294 ms dense GEMMs, 609 ms exposed EP, 2,995 ms exposed
PP, and 1,710 ms before next submission in a 10,970 ms capture. Both captures point to
PP/peer waiting and host submission as larger targets than the schedule's fill/drain
bubble. The production 23.41% MFU step is 6.40 s, so the same profiler caveat applies.

### KDA handoff

Optimize the existing SM100 BF16 grouped expert GEMM family, with useful FLOPs as the
denominator. Use PithTrain's `bf16_expert_gemm` cases in
`tests/kernels/cases.py`: BF16 input and weights, 35B H=2,048 and I=512 with 32 local
experts and mean M=2,048 at EP8/mb2, and 122B H=3,072 and I=1,024 with 64 local experts
and mean M=512 at EP4/mb1. Use replay's actual uneven lengths and the spec's tail and
stress cases. Include forward, both dgrads and both wgrads. Preserve index maps, the
fused SwiGLU epilogues and FP32 main-gradient accumulation. Start with gate/up forward
(456 ms summed residency per GPU), down forward (415 ms) and gate/up wgrad (386 ms).
These calls include indexed input gathering and scatter stores. Measure each entry point
in isolation and in its forward/backward schedule, verify the existing PyTorch
references, and target ≥20% lower work-weighted expert residency on GB200. At the traced
35B cost, that is roughly 340 ms before overlap, far short of the required 4.15 s.
