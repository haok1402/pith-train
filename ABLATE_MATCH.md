# The Cost of Quantization and Which Fusions Help

Each panel uses FP8 at the corresponding shared BF16 recipe. The 0.8B 4K
recipe keeps GDN forward CUDA graphs off.
[Matched benchmark](REPORT_MATCH.md)

The variants keep optimizer settings, sharding, microbatch, recompute, and
context exchange fixed. All use native FP8 GEMMs and Delta-Matching attention.
SwiGLU and GDN materialize BF16 intermediates before quantization
in forward and backward. The weight variant separates packing and transposition
on shapes that use direct packing. It keeps the FP8 all-gather, the existing
fallback, and the packing buffer semantics. The combined variant stages all
three. SwiGLU and weight packing apply across
model families. The GDN output-gate measurement applies to models with
Gated DeltaNet blocks. The attention fusions discussed in the precision
benchmark remain fixed in this study.

Fusion speedup is fused tokens/s/GPU divided by staged tokens/s/GPU. The
main panels bracket the staged runs with fused controls in the same allocation. Rates use
the median of steps 7–12 on the same synthetic inputs and seed, and the
fused rate averages the two medians.
All reported runs pass the timed JIT audit. The loss gap compares each arm to
the fused repeats at the same step. Peak reserved memory uses the maximum
over ranks and logged steps. Effects on the scale of the control spread
are hard to distinguish from run variation.

| Model and context | SwiGLU | GDN gate | Weight pack | All three |
| --- | ---: | ---: | ---: | ---: |
| 0.8B 4K | 1.000× | 1.007× | 0.996× | 0.964× / 1.024× |
| 2B 4K | 1.004× | 0.999× | 0.999× | 1.018× |
| 4B 4K | 1.006× | 0.994× | 0.990× | 1.021× |
| 9B 4K | 1.012× | 1.004× | 1.004× | 1.017× |
| 27B 4K | 1.014× | 1.003× | 1.010× | 1.026× |
| 9B 64K ring | 1.005× | 1.001× | 1.010× | 1.019× |
| 9B 64K head | 1.011× | 1.003× | 1.012× | 1.023× |

The two 0.8B combined figures are the initial and reverse-order measurements.

## 4K pretraining

4,096 tokens per sequence. Global batch 64.

### 0.8B

**FP8 recipe** — 8 H200s, CP1, microbatch 8, 8-layer FSDP groups, retain decoder groups, recompute none, unchunked head, GDN forward CUDA graphs off.

**Activation producers**

| FP8 path | Tok/s/GPU | Fusion speedup | Peak reserved GiB/GPU | Max loss gap |
| --- | ---: | ---: | ---: | ---: |
| Fused control | 86,164 | — | 75.46 | — |
| Stage SwiGLU | 86,205 | 1.000× | 75.48 | 0.0000 |
| Stage GDN gate | 85,579 | 1.007× | 75.45 | 0.0010 |

Fused repeats differed by 2.39% in throughput and at most 0.0000 in loss.

Slurm job `1702000` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

**Weight packing and combined**

| FP8 path | Tok/s/GPU | Fusion speedup | Peak reserved GiB/GPU | Max loss gap |
| --- | ---: | ---: | ---: | ---: |
| Fused control | 82,729 | — | 75.46 | — |
| Separate weight packing | 83,028 | 0.996× | 75.46 | 0.0000 |
| Stage all three | 85,825 | 0.964× | 75.49 | 0.0000 |

Fused repeats differed by 4.74% in throughput and at most 0.0000 in loss.

Slurm job `1702177` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

The reverse-order repeat staged all three, ran both fused controls, then staged
all three again. It measured **1.024×** (87,030 fused / 85,028 staged
tok/s/GPU), with repeat spreads of 0.09% fused and 0.99% staged.
Slurm job `1702316` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

### 2B

**FP8 recipe** — 8 H200s, CP1, microbatch 4, 12-layer FSDP groups, retain decoder groups, recompute none, unchunked head.

**Activation producers**

| FP8 path | Tok/s/GPU | Fusion speedup | Peak reserved GiB/GPU | Max loss gap |
| --- | ---: | ---: | ---: | ---: |
| Fused control | 49,891 | — | 61.15 | — |
| Stage SwiGLU | 49,670 | 1.004× | 61.17 | 0.0000 |
| Stage GDN gate | 49,930 | 0.999× | 61.15 | 0.0000 |

Fused repeats differed by 1.60% in throughput and at most 0.0000 in loss.

Slurm job `1702002` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

**Weight packing and combined**

| FP8 path | Tok/s/GPU | Fusion speedup | Peak reserved GiB/GPU | Max loss gap |
| --- | ---: | ---: | ---: | ---: |
| Fused control | 50,962 | — | 61.15 | — |
| Separate weight packing | 50,994 | 0.999× | 61.15 | 0.0000 |
| Stage all three | 50,075 | 1.018× | 61.17 | 0.0000 |

Fused repeats differed by 0.58% in throughput and at most 0.0000 in loss.

Slurm job `1702194` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

### 4B

**FP8 recipe** — 8 H200s, CP1, microbatch 4, 16-layer FSDP groups, retain decoder groups, recompute none, unchunked head.

**Activation producers**

| FP8 path | Tok/s/GPU | Fusion speedup | Peak reserved GiB/GPU | Max loss gap |
| --- | ---: | ---: | ---: | ---: |
| Fused control | 23,977 | — | 117.81 | — |
| Stage SwiGLU | 23,837 | 1.006× | 118.26 | 0.0000 |
| Stage GDN gate | 24,126 | 0.994× | 117.86 | 0.0000 |

Fused repeats differed by 0.27% in throughput and at most 0.0000 in loss.

Slurm job `1701962` · pith-train `d699e4fd71e4e3b699e2637db59ddbd020d81150` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

**Weight packing and combined**

| FP8 path | Tok/s/GPU | Fusion speedup | Peak reserved GiB/GPU | Max loss gap |
| --- | ---: | ---: | ---: | ---: |
| Fused control | 23,733 | — | 117.81 | — |
| Separate weight packing | 23,981 | 0.990× | 117.81 | 0.0000 |
| Stage all three | 23,235 | 1.021× | 118.41 | 0.0000 |

Fused repeats differed by 1.30% in throughput and at most 0.0000 in loss.

Slurm job `1702113` · pith-train `d699e4fd71e4e3b699e2637db59ddbd020d81150` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

### 9B

**FP8 recipe** — 8 H200s, CP1, microbatch 2, 4-layer FSDP groups, retain decoder groups, recompute none, unchunked head.

**Activation producers**

| FP8 path | Tok/s/GPU | Fusion speedup | Peak reserved GiB/GPU | Max loss gap |
| --- | ---: | ---: | ---: | ---: |
| Fused control | 14,514 | — | 114.34 | — |
| Stage SwiGLU | 14,348 | 1.012× | 114.35 | 0.0000 |
| Stage GDN gate | 14,461 | 1.004× | 114.34 | 0.0000 |

Fused repeats differed by 0.44% in throughput and at most 0.0000 in loss.

Slurm job `1701977` · pith-train `d699e4fd71e4e3b699e2637db59ddbd020d81150` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

**Weight packing and combined**

| FP8 path | Tok/s/GPU | Fusion speedup | Peak reserved GiB/GPU | Max loss gap |
| --- | ---: | ---: | ---: | ---: |
| Fused control | 14,637 | — | 114.34 | — |
| Separate weight packing | 14,582 | 1.004× | 114.34 | 0.0000 |
| Stage all three | 14,397 | 1.017× | 114.35 | 0.0000 |

Fused repeats differed by 0.76% in throughput and at most 0.0000 in loss.

Slurm job `1702115` · pith-train `d699e4fd71e4e3b699e2637db59ddbd020d81150` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

### 27B

**FP8 recipe** — 16 H200s, CP1, microbatch 2, 2-layer FSDP groups, reshard decoder groups, recompute 24 blocks, head chunks 2,048.

**Activation producers**

| FP8 path | Tok/s/GPU | Fusion speedup | Peak reserved GiB/GPU | Max loss gap |
| --- | ---: | ---: | ---: | ---: |
| Fused control | 3,765 | — | 117.42 | — |
| Stage SwiGLU | 3,713 | 1.014× | 118.57 | 0.0028 |
| Stage GDN gate | 3,753 | 1.003× | 117.27 | 0.0028 |

Fused repeats differed by 0.69% in throughput and at most 0.0028 in loss.

Slurm job `1701981` · pith-train `d699e4fd71e4e3b699e2637db59ddbd020d81150` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

**Weight packing and combined**

| FP8 path | Tok/s/GPU | Fusion speedup | Peak reserved GiB/GPU | Max loss gap |
| --- | ---: | ---: | ---: | ---: |
| Fused control | 3,741 | — | 117.42 | — |
| Separate weight packing | 3,705 | 1.010× | 117.42 | 0.0000 |
| Stage all three | 3,647 | 1.026× | 118.73 | 0.0000 |

Fused repeats differed by 0.45% in throughput and at most 0.0000 in loss.

Slurm job `1702256` · pith-train `d699e4fd71e4e3b699e2637db59ddbd020d81150` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

## 64K context parallelism

65,536 tokens per sequence. Global batch 8. The long-context check uses 9B.
Ring uses the same recipe in both reports and shares a measurement.

### 9B

#### Zigzag ring

**FP8 recipe** — 8 H200s, CP4 ring, microbatch 1, 4-layer FSDP groups, reshard decoder groups, recompute none, head chunks 2,048.

**Activation producers**

| FP8 path | Tok/s/GPU | Fusion speedup | Peak reserved GiB/GPU | Max loss gap |
| --- | ---: | ---: | ---: | ---: |
| Fused control | 9,015 | — | 119.72 | — |
| Stage SwiGLU | 8,970 | 1.005× | 120.01 | 0.0024 |
| Stage GDN gate | 9,006 | 1.001× | 119.73 | 0.0024 |

Fused repeats differed by 0.34% in throughput and at most 0.0024 in loss.

Slurm job `1702023` · pith-train `ccc5b70983d2bdf6966b61887de0f35dce05748c` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

**Weight packing and combined**

| FP8 path | Tok/s/GPU | Fusion speedup | Peak reserved GiB/GPU | Max loss gap |
| --- | ---: | ---: | ---: | ---: |
| Fused control | 9,037 | — | 119.78 | — |
| Separate weight packing | 8,944 | 1.010× | 119.17 | 0.0037 |
| Stage all three | 8,866 | 1.019× | 119.21 | 0.0055 |

Fused repeats differed by 0.11% in throughput and at most 0.0037 in loss.

Slurm job `1702257` · pith-train `ccc5b70983d2bdf6966b61887de0f35dce05748c` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

#### Head exchange

**FP8 recipe** — 8 H200s, CP4 head, microbatch 1, 4-layer FSDP groups, reshard decoder groups, recompute none, head chunks 2,048.

**Activation producers**

| FP8 path | Tok/s/GPU | Fusion speedup | Peak reserved GiB/GPU | Max loss gap |
| --- | ---: | ---: | ---: | ---: |
| Fused control | 9,543 | — | 124.55 | — |
| Stage SwiGLU | 9,442 | 1.011× | 123.80 | 0.0000 |
| Stage GDN gate | 9,518 | 1.003× | 123.89 | 0.0000 |

Fused repeats differed by 0.22% in throughput and at most 0.0000 in loss.

Slurm job `1702025` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

**Weight packing and combined**

| FP8 path | Tok/s/GPU | Fusion speedup | Peak reserved GiB/GPU | Max loss gap |
| --- | ---: | ---: | ---: | ---: |
| Fused control | 9,550 | — | 124.05 | — |
| Separate weight packing | 9,435 | 1.012× | 124.42 | 0.0000 |
| Stage all three | 9,336 | 1.023× | 123.86 | 0.0000 |

Fused repeats differed by 0.08% in throughput and at most 0.0000 in loss.

Slurm job `1702260` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

## Kernel measurements

CUDA graph event timings on one H200. The fused and staged producer comparisons
use the same operands and per-rank token counts as the training recipes.
Staged SwiGLU and GDN outputs matched the fused FP8 codes
and scales bitwise on these shapes. Ratios are staged time divided by fused time.

| Model | Token rows | SwiGLU forward / backward | GDN gate forward / backward |
| --- | ---: | ---: | ---: |
| 0.8B 4K | 32,768 | 1.53× / 1.64× | 1.31× / 1.21× |
| 2B 4K | 16,384 | 1.51× / 1.64× | 1.27× / 1.24× |
| 4B 4K | 16,384 | 1.57× / 1.64× | 1.31× / 1.20× |
| 9B 4K | 8,192 | 1.49× / 1.63× | 1.27× / 1.22× |
| 27B 4K | 8,192 | 1.57× / 1.65× | 1.31× / 1.21× |
| 9B 64K | 16,384 | 1.59× / 1.65× | 1.31× / 1.20× |

A separate BF16 intermediate adds one write and one read, or four bytes per
element. SwiGLU backward stages two such gradients. For `T` token rows and
intermediate width `I`, the forward and backward boundaries therefore add
`4TI` and `8TI` logical bytes. At the 4B shape of 16,384 rows and width 9,216,
that is 576 MiB forward and 1,152 MiB backward per layer per microbatch.
If the intermediate also feeds another consumer, the producer may still
have to write it. The GDN gate comparison shares the existing inverse RMS
calculation. The speedups include
effects from layout, launch count, and cache behavior. Job `1701918`.

### Weight packing

The fast path reads each eligible gathered slice and emits both packed layouts.
The staged path copies the forward layout first, then reads it again for the
transpose. For a weight with `E` one-byte elements, that adds `E` logical
bytes to the `3E` needed for one source read and two layout writes. Both paths
preserve the FP8 bytes and the all-gather wire format. The staged training
variant uses separate tensor copies, so the ratio also includes differences in
copy and transpose implementation.

| Model | MLP up speedup | GDN QKV speedup |
| --- | ---: | ---: |
| 0.8B | Fallback | 4.32× |
| 2B | 4.57× | 4.53× |
| 4B | 3.59× | 3.54× |
| 9B | 3.54× | 3.37× |
| 27B | Fallback | 3.60× |

Fallback indicates a shard geometry that already uses separate copies in
the existing path. Job `1702041`. The staged implementation also matched
the packed bytes and scratch-buffer version behavior for contiguous weights,
direct gathered slices, and the fallback. Job `1702292`.

The fused pack ran 3.40–4.59× faster than separate copies in a repeat.
Using the fastest of three tiled Triton transposes for the separate path
reduced that range to 3.10–4.01×. All outputs matched byte for byte.
Only the packing probe uses this tiled alternative. Job `1702146`.

### Quantization, dequantization, and GEMM

The MLP down-projection probe times the full activation quantizer, which emits
the forward and saved backward layouts. FP8 GEMM consumes codes and scales
directly. The BF16 GEMM below uses operands reconstructed from those same
FP8 values. Quantizing weights and preparing their layouts are separate from
this per-microbatch activation measurement.

| Model | Activation quantization (µs) | FP8 GEMM (µs) | BF16 GEMM (µs) |
| --- | ---: | ---: | ---: |
| 0.8B 4K | 122.1 | 175.5 | 292.5 |
| 2B 4K | 104.9 | 293.1 | 538.9 |
| 4B 4K | 157.0 | 559.2 | 1065.0 |
| 9B 4K | 105.2 | 591.5 | 1114.9 |
| 27B 4K | 153.0 | 1058.5 | 2054.6 |
| 9B 64K | 208.9 | 1199.0 | 2367.9 |

The 0.8B FP8 GEMM was 1.67× as fast as BF16. Adding
standalone activation quantization raised the serial total to 297.6 µs
from 175.5 µs, against 292.5 µs for BF16. In the 27B shape,
the same calculation leaves a 1.70× advantage.
For a linear with `M` token rows, `K` input features and `N` output features,
activation preparation scales with `MK`, while the GEMM does `2MKN` FLOPs.
For a fixed activation, wider outputs or reuse across projections amortize
its preparation. These serial sums describe one down projection.

A staged implementation that dequantizes explicitly also has to write BF16
operands. That adds at least three logical bytes per element at the conversion
boundary, one FP8 byte read and two BF16 bytes written, plus scale reads. The
GEMM then consumes the BF16 operands. The probe separates activation and
weight materialization so a cached weight can be accounted for independently.

| Model | Explicit activation dequant (µs) | Explicit weight dequant (µs) |
| --- | ---: | ---: |
| 0.8B 4K | 129.5 | 5.6 |
| 2B 4K | 82.8 | 8.8 |
| 4B 4K | 123.9 | 20.1 |
| 9B 4K | 83.4 | 40.0 |
| 27B 4K | 116.9 | 68.7 |
| 9B 64K | 164.9 | 40.2 |

Job `1702040` measures these stages separately. Production native FP8 GEMMs
apply the scales inside the operation. The explicit dequant reference measures
the cost of materializing BF16 inputs for a separate GEMM.

## What carries across recipes

### Fuse activation producers on the training path

SwiGLU improved 9B and 27B 4K throughput by 1.2% and
1.4%. Both gains exceeded the spread between fused repeats.
A producer fusion removes temporary traffic every time the layer runs. Its
contribution to step time depends on how much of that work is exposed.

The combined 0.8B runs measured 0.964× and 1.024× on independent
allocations with reversed order. The direction of the effect varied.

### Count gathers when evaluating weight packing

At 9B 4K, fusing the pack measured 1.018× with the tuned recipe
and 1.004× with the BF16-matched recipe. The tuned recipe
reshards most decoder groups. The matched recipe retains them and uses a
different microbatch and group size. Packing pays off when eligible weights
are gathered often and the packing work extends the step.

### Measure long context with its own exchange

At 9B 64K, the three fusions together measured 1.019× with ring
and 1.023× with head. SwiGLU improved throughput by
0.5% and 1.1%, respectively, with the same
local token count. The share of the step spent on attention and communication
changes how much a linear-layer fusion can save.
