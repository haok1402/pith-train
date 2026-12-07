# The Cost of Quantization and Which Fusions Help

## Full-attention fusions in eager and Torch Compile

The table shows the end-to-end throughput change from enabling both experimental
full-attention fusions. The first folds Q/K RMSNorm and partial RoPE into the
Delta-Matching FP8 operand producers. The second folds the output sigmoid gate
into the quantizer for the output projection.

| Model | Eager | Torch Compile |
| --- | ---: | ---: |
| 0.8B | +1.59% | +1.45% |
| 2B | +0.77% | +1.25% |
| 4B | +1.44% | −0.64% |
| 9B | +1.19% | −0.01% |
| 27B | +0.89% | −0.14% |

All runs used H200 at 4K and CP1. Within each model and mode, the baseline and
fused runs used the same training recipe. Throughput for each arm is the median
of steps 7–12. The reference averages the medians of two baseline runs on the
same allocation, one before and one after the variants. Every reported arm
passed the timed JIT audit. The eager runs disabled Torch Compile on every rank.

The eager 4B and 9B recipes used a 4,096-token vocabulary-head chunk and
checkpointed 8 and 16 decoder blocks, respectively. Eager 27B used microbatch 1
and 24 checkpointed blocks. The compile-dependent 0.8B GDN CUDA graphs were
disabled in eager mode. Each column measures the fusion effect under its own
recipe. The original 4B eager recipe measured +55.29% with both fusions near
the memory limit, where baseline step times varied widely. The headroom repeat
reported in the table measured +1.44%.

The compiled 0.8B and 2B figures are from the reverse-order repeats. Baseline
spread fell from 9.85% to 0.51% at 0.8B and from 4.77% to 1.50% at 2B. The
initial compiled 2B run measured −1.42% with both fusions, so the direction of
the effect remains uncertain.

In the 4B-shaped local probe, fusing Q/K preparation reduced attention forward
plus backward time from 9.32 to 7.84 ms in eager mode and from 4.82 to 4.76 ms
with Torch Compile. Fusing the sigmoid gate reduced gate-plus-projection forward
time from 634 to 390 µs in eager mode and from 408 to 393 µs with Torch Compile.
The eager gate alone was within baseline spread at every model size in the
table. The Q/K prototype showed small numerical differences, with a maximum
absolute training-loss gap of 0.0250 in the eager 27B run.

Training jobs in table order were `1705418`, `1705419`, `1705560`, `1705561`,
and `1705639` for eager, and `1704637`, `1704926`, `1703833`, `1703834`, and
`1704476` for Torch Compile. Local timing jobs were `1705323`, `1704109`, and
`1703832`.

## SwiGLU, GDN gate, and weight packing

Each panel uses the independently tuned FP8 recipe for its model and context.
[Independently tuned benchmark](REPORT.md)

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
| 0.8B 4K | 1.045× | 0.998× | 0.991× | 1.023× / 1.031× |
| 2B 4K | 1.027× | 1.015× | 0.984× | 1.004× |
| 4B 4K | 1.004× | 0.988× | 0.996× | 1.027× |
| 9B 4K | 1.014× | 1.006× | 1.018× | 1.036× |
| 27B 4K | 1.015× | 1.004× | 1.010× | 1.025× |
| 9B 64K ring | 1.005× | 1.001× | 1.010× | 1.019× |
| 9B 64K head | 1.011× | 1.002× | 1.008× | 1.023× |

The two 0.8B combined figures are the initial and reverse-order measurements.

## 4K pretraining

4,096 tokens per sequence. Global batch 64.

### 0.8B

**FP8 recipe** — 8 H200s, CP1, microbatch 8, 8-layer FSDP groups, retain decoder groups, recompute none, unchunked head, GDN forward CUDA graphs.

**Activation producers**

| FP8 path | Tok/s/GPU | Fusion speedup | Peak reserved GiB/GPU | Max loss gap |
| --- | ---: | ---: | ---: | ---: |
| Fused control | 85,741 | — | 76.22 | — |
| Stage SwiGLU | 82,061 | 1.045× | 76.42 | 0.0000 |
| Stage GDN gate | 85,870 | 0.998× | 75.31 | 0.0000 |

Fused repeats differed by 2.94% in throughput and at most 0.0000 in loss.

Slurm job `1701999` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

**Weight packing and combined**

| FP8 path | Tok/s/GPU | Fusion speedup | Peak reserved GiB/GPU | Max loss gap |
| --- | ---: | ---: | ---: | ---: |
| Fused control | 84,574 | — | 76.22 | — |
| Separate weight packing | 85,338 | 0.991× | 76.19 | 0.0000 |
| Stage all three | 82,644 | 1.023× | 76.46 | 0.0000 |

Fused repeats differed by 5.61% in throughput and at most 0.0000 in loss.

Slurm job `1702119` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

The reverse-order repeat staged all three, ran both fused controls, then staged
all three again. It measured **1.031×** (87,281 fused / 84,666 staged
tok/s/GPU), with repeat spreads of 0.62% fused and 2.27% staged.
Slurm job `1702315` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

### 2B

**FP8 recipe** — 8 H200s, CP1, microbatch 8, 12-layer FSDP groups, retain decoder groups, recompute none, unchunked head.

**Activation producers**

| FP8 path | Tok/s/GPU | Fusion speedup | Peak reserved GiB/GPU | Max loss gap |
| --- | ---: | ---: | ---: | ---: |
| Fused control | 51,963 | — | 96.41 | — |
| Stage SwiGLU | 50,619 | 1.027× | 96.42 | 0.0000 |
| Stage GDN gate | 51,219 | 1.015× | 96.41 | 0.0000 |

Fused repeats differed by 1.23% in throughput and at most 0.0000 in loss.

Slurm job `1702001` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

**Weight packing and combined**

| FP8 path | Tok/s/GPU | Fusion speedup | Peak reserved GiB/GPU | Max loss gap |
| --- | ---: | ---: | ---: | ---: |
| Fused control | 50,473 | — | 96.41 | — |
| Separate weight packing | 51,286 | 0.984× | 96.41 | 0.0000 |
| Stage all three | 50,251 | 1.004× | 96.42 | 0.0000 |

Fused repeats differed by 3.31% in throughput and at most 0.0000 in loss.

Slurm job `1702178` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

### 4B

**FP8 recipe** — 8 H200s, CP1, microbatch 4, 8-layer FSDP groups, retain decoder groups, recompute none, unchunked head.

**Activation producers**

| FP8 path | Tok/s/GPU | Fusion speedup | Peak reserved GiB/GPU | Max loss gap |
| --- | ---: | ---: | ---: | ---: |
| Fused control | 23,774 | — | 122.54 | — |
| Stage SwiGLU | 23,676 | 1.004× | 115.76 | 0.0000 |
| Stage GDN gate | 24,067 | 0.988× | 115.11 | 0.0000 |

Fused repeats differed by 3.45% in throughput and at most 0.0000 in loss.

Slurm job `1701960` · pith-train `d699e4fd71e4e3b699e2637db59ddbd020d81150` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

**Weight packing and combined**

| FP8 path | Tok/s/GPU | Fusion speedup | Peak reserved GiB/GPU | Max loss gap |
| --- | ---: | ---: | ---: | ---: |
| Fused control | 24,120 | — | 122.54 | — |
| Separate weight packing | 24,213 | 0.996× | 122.54 | 0.0000 |
| Stage all three | 23,482 | 1.027× | 115.70 | 0.0000 |

Fused repeats differed by 0.98% in throughput and at most 0.0000 in loss.

Slurm job `1702112` · pith-train `d699e4fd71e4e3b699e2637db59ddbd020d81150` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

### 9B

**FP8 recipe** — 8 H200s, CP1, microbatch 4, 8-layer FSDP groups, reshard decoder groups except final groups covering 8 layers, recompute none, unchunked head.

**Activation producers**

| FP8 path | Tok/s/GPU | Fusion speedup | Peak reserved GiB/GPU | Max loss gap |
| --- | ---: | ---: | ---: | ---: |
| Fused control | 14,483 | — | 121.82 | — |
| Stage SwiGLU | 14,287 | 1.014× | 121.80 | 0.0000 |
| Stage GDN gate | 14,401 | 1.006× | 121.82 | 0.0000 |

Fused repeats differed by 0.70% in throughput and at most 0.0000 in loss.

Slurm job `1701976` · pith-train `d699e4fd71e4e3b699e2637db59ddbd020d81150` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

**Weight packing and combined**

| FP8 path | Tok/s/GPU | Fusion speedup | Peak reserved GiB/GPU | Max loss gap |
| --- | ---: | ---: | ---: | ---: |
| Fused control | 14,517 | — | 121.82 | — |
| Separate weight packing | 14,256 | 1.018× | 121.82 | 0.0000 |
| Stage all three | 14,014 | 1.036× | 121.80 | 0.0000 |

Fused repeats differed by 0.05% in throughput and at most 0.0000 in loss.

Slurm job `1702254` · pith-train `d699e4fd71e4e3b699e2637db59ddbd020d81150` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

### 27B

**FP8 recipe** — 16 H200s, CP1, microbatch 2, 2-layer FSDP groups, reshard decoder groups, recompute 16 blocks, head chunks 2,048.

**Activation producers**

| FP8 path | Tok/s/GPU | Fusion speedup | Peak reserved GiB/GPU | Max loss gap |
| --- | ---: | ---: | ---: | ---: |
| Fused control | 3,826 | — | 130.46 | — |
| Stage SwiGLU | 3,770 | 1.015× | 131.12 | 0.0000 |
| Stage GDN gate | 3,811 | 1.004× | 130.11 | 0.0000 |

Fused repeats differed by 0.79% in throughput and at most 0.0000 in loss.

Slurm job `1701979` · pith-train `d699e4fd71e4e3b699e2637db59ddbd020d81150` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

**Weight packing and combined**

| FP8 path | Tok/s/GPU | Fusion speedup | Peak reserved GiB/GPU | Max loss gap |
| --- | ---: | ---: | ---: | ---: |
| Fused control | 3,801 | — | 130.46 | — |
| Separate weight packing | 3,765 | 1.010× | 130.46 | 0.0000 |
| Stage all three | 3,709 | 1.025× | 131.51 | 0.0057 |

Fused repeats differed by 0.05% in throughput and at most 0.0000 in loss.

Slurm job `1702255` · pith-train `d699e4fd71e4e3b699e2637db59ddbd020d81150` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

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

**FP8 recipe** — 8 H200s, CP4 head, microbatch 1, 4-layer FSDP groups, reshard decoder groups except final groups covering 8 layers, recompute none, head chunks 2,048.

**Activation producers**

| FP8 path | Tok/s/GPU | Fusion speedup | Peak reserved GiB/GPU | Max loss gap |
| --- | ---: | ---: | ---: | ---: |
| Fused control | 9,567 | — | 125.40 | — |
| Stage SwiGLU | 9,465 | 1.011× | 125.71 | 0.0000 |
| Stage GDN gate | 9,549 | 1.002× | 125.40 | 0.0000 |

Fused repeats differed by 0.06% in throughput and at most 0.0000 in loss.

Slurm job `1702024` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

**Weight packing and combined**

| FP8 path | Tok/s/GPU | Fusion speedup | Peak reserved GiB/GPU | Max loss gap |
| --- | ---: | ---: | ---: | ---: |
| Fused control | 9,486 | — | 125.77 | — |
| Separate weight packing | 9,407 | 1.008× | 125.41 | 0.0000 |
| Stage all three | 9,277 | 1.023× | 125.41 | 0.0000 |

Fused repeats differed by 0.43% in throughput and at most 0.0000 in loss.

Slurm job `1702258` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

## Kernel measurements

CUDA graph event timings on one H200. The fused and staged producer comparisons
use the same operands and per-rank token counts as the training recipes.
Staged SwiGLU and GDN outputs matched the fused FP8 codes
and scales bitwise on these shapes. Ratios are staged time divided by fused time.

| Model | Token rows | SwiGLU forward / backward | GDN gate forward / backward |
| --- | ---: | ---: | ---: |
| 0.8B 4K | 32,768 | 1.53× / 1.64× | 1.31× / 1.21× |
| 2B 4K | 32,768 | 1.57× / 1.65× | 1.30× / 1.20× |
| 4B 4K | 16,384 | 1.57× / 1.64× | 1.31× / 1.20× |
| 9B 4K | 16,384 | 1.59× / 1.65× | 1.31× / 1.20× |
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
| 2B 4K | 208.1 | 605.6 | 1132.9 |
| 4B 4K | 157.0 | 559.2 | 1065.0 |
| 9B 4K | 208.9 | 1199.0 | 2367.9 |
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
| 2B 4K | 164.1 | 8.8 |
| 4B 4K | 123.9 | 20.1 |
| 9B 4K | 164.9 | 40.2 |
| 27B 4K | 116.9 | 68.7 |
| 9B 64K | 164.9 | 40.2 |

Job `1702040` measures these stages separately. Production native FP8 GEMMs
apply the scales inside the operation. The explicit dequant reference measures
the cost of materializing BF16 inputs for a separate GEMM.

## What carries across recipes

### Fuse activation producers on the training path

SwiGLU improved 9B and 27B 4K throughput by 1.4% and
1.5%. Both gains exceeded the spread between fused repeats.
A producer fusion removes temporary traffic every time the layer runs. Its
contribution to step time depends on how much of that work is exposed.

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
