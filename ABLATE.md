# The Cost of Quantization and Which Fusions Help

Each panel uses the independently tuned FP8 recipe for its model and context.
[Independently tuned benchmark](REPORT.md)

Each variant keeps its recipe, native FP8 GEMMs, and Delta-Matching attention.
The SwiGLU and GDN variants materialize BF16 intermediates before quantization
in forward and backward. The weight variant separates packing and transposition
on shapes that use direct packing, while retaining the FP8 all-gather. The
combined variant stages all three. SwiGLU and weight packing apply across
model families. The GDN output-gate measurement applies to models with
Gated DeltaNet blocks.

Fusion speedup is fused tokens/s/GPU divided by staged tokens/s/GPU. Each
pair of fused controls brackets two variants in the same allocation. Rates use the
median of steps 7–12 and each arm passes the timed JIT audit. The loss gap
compares each arm to the fused repeats at the same step.

| Model and context | SwiGLU | GDN gate | Weight pack | All three |
| --- | ---: | ---: | ---: | ---: |
| 0.8B 4K | — | — | — | — |
| 2B 4K | — | — | — | — |
| 4B 4K | — | — | — | — |
| 9B 4K | — | — | — | — |
| 27B 4K | — | — | — | — |
| 9B 64K ring | — | — | — | — |
| 9B 64K head | — | — | — | — |

## 4K pretraining

4,096 tokens per sequence. Global batch 64.

### 0.8B

**FP8 recipe** — 8 H200s, CP1, microbatch 8, 8-layer FSDP groups, retain decoder groups, recompute none, unchunked head, GDN forward CUDA graphs.

**Activation producers**

| FP8 path | Tok/s/GPU | Fusion speedup | Peak reserved GiB/GPU | Max loss gap |
| --- | ---: | ---: | ---: | ---: |
| Fused control | 86,999 | — | 76.22 | — |
| Stage SwiGLU | 82,061 | Pending repeat | 76.42 | 0.0000 |
| Stage GDN gate | 85,870 | Pending repeat | 75.31 | 0.0000 |

Slurm job `1701999` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

**Weight packing and combined**

Pending.

### 2B

**FP8 recipe** — 8 H200s, CP1, microbatch 8, 12-layer FSDP groups, retain decoder groups, recompute none, unchunked head.

**Activation producers**

| FP8 path | Tok/s/GPU | Fusion speedup | Peak reserved GiB/GPU | Max loss gap |
| --- | ---: | ---: | ---: | ---: |
| Fused control | 52,282 | — | 96.41 | — |
| Stage SwiGLU | 50,619 | Pending repeat | 96.42 | 0.0000 |
| Stage GDN gate | Pending | — | — | — |

Slurm job `1702001` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

**Weight packing and combined**

Pending.

### 4B

**FP8 recipe** — 8 H200s, CP1, microbatch 4, 8-layer FSDP groups, retain decoder groups, recompute none, unchunked head.

**Activation producers**

| FP8 path | Tok/s/GPU | Fusion speedup | Peak reserved GiB/GPU | Max loss gap |
| --- | ---: | ---: | ---: | ---: |
| Fused control | 23,364 | — | 115.16 | — |
| Stage SwiGLU | 23,676 | Pending repeat | 115.76 | 0.0000 |
| Stage GDN gate | Pending | — | — | — |

Slurm job `1701960` · pith-train `d699e4fd71e4e3b699e2637db59ddbd020d81150` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

**Weight packing and combined**

Pending.

### 9B

**FP8 recipe** — 8 H200s, CP1, microbatch 4, 8-layer FSDP groups, reshard decoder groups except final groups covering 8 layers, recompute none, unchunked head.

**Activation producers**

| FP8 path | Tok/s/GPU | Fusion speedup | Peak reserved GiB/GPU | Max loss gap |
| --- | ---: | ---: | ---: | ---: |
| Fused control | 14,433 | — | 121.82 | — |
| Stage SwiGLU | Pending | — | — | — |
| Stage GDN gate | Pending | — | — | — |

Slurm job `1701976` · pith-train `d699e4fd71e4e3b699e2637db59ddbd020d81150` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

**Weight packing and combined**

Pending.

### 27B

**FP8 recipe** — 16 H200s, CP1, microbatch 2, 2-layer FSDP groups, reshard decoder groups, recompute 16 blocks, head chunks 2,048.

**Activation producers**

Pending.

**Weight packing and combined**

Pending.

## 64K context parallelism

65,536 tokens per sequence. Global batch 8. The long-context check uses 9B.
Ring uses the same recipe in both reports and shares a measurement.

### 9B

#### Zigzag ring

**FP8 recipe** — 8 H200s, CP4 ring, microbatch 1, 4-layer FSDP groups, reshard decoder groups, recompute none, head chunks 2,048.

**Activation producers**

Pending.

**Weight packing and combined**

Pending.

#### Head exchange

**FP8 recipe** — 8 H200s, CP4 head, microbatch 1, 4-layer FSDP groups, reshard decoder groups except final groups covering 8 layers, recompute none, head chunks 2,048.

**Activation producers**

Pending.

**Weight packing and combined**

Pending.

## Kernel measurements

CUDA graph event timings on one H200. The fused and staged producer comparisons
use the same operands. Staged SwiGLU and GDN outputs matched the fused FP8 codes
and scales bitwise on these shapes. Ratios are staged time divided by fused time.

| Model | Token rows | SwiGLU forward / backward | GDN gate forward / backward |
| --- | ---: | ---: | ---: |
| 0.8B | 32,768 | 1.53× / 1.64× | 1.31× / 1.21× |
| 2B | 32,768 | 1.57× / 1.65× | 1.30× / 1.20× |
| 4B | 16,384 | 1.57× / 1.64× | 1.31× / 1.20× |
| 9B | 16,384 | 1.59× / 1.65× | 1.31× / 1.20× |
| 27B | 8,192 | 1.57× / 1.65× | 1.31× / 1.21× |

A separate BF16 intermediate adds one write and one read, or four bytes per
element. SwiGLU backward stages two such gradients. This explains the traffic
the fused paths can avoid. Kernel time also depends on layout, occupancy, and
cache behavior. Job `1701918`.

### Weight packing

The fast path reads each eligible gathered slice and emits both packed layouts.
The staged path copies the forward layout first, then reads it again for the
transpose. Both paths preserve the FP8 bytes and the all-gather wire format.

| Model | MLP up speedup | GDN QKV speedup |
| --- | ---: | ---: |
| 0.8B | Fallback | 4.32× |
| 2B | 4.57× | 4.53× |
| 4B | 3.59× | 3.54× |
| 9B | 3.54× | 3.37× |
| 27B | Fallback | 3.60× |

Fallback indicates a shard geometry that already uses separate copies in
the existing path. Job `1702041`.

### Quantization, dequantization, and GEMM

The MLP down-projection probe times the full activation quantizer, which emits
the forward and saved backward layouts. FP8 GEMM consumes codes and scales
directly. The BF16 GEMM below uses operands reconstructed from those same
FP8 values. Quantizing weights and preparing their layouts are separate from
this per-microbatch activation measurement.

| Model | Activation quantization (µs) | FP8 GEMM (µs) | BF16 GEMM (µs) |
| --- | ---: | ---: | ---: |
| 0.8B | 122.1 | 175.5 | 292.5 |
| 2B | 208.1 | 605.6 | 1132.9 |
| 4B | 157.0 | 559.2 | 1065.0 |
| 9B | 208.9 | 1199.0 | 2367.9 |
| 27B | 153.0 | 1058.5 | 2054.6 |

The 0.8B FP8 GEMM was 1.67× as fast as BF16. Adding
standalone activation quantization raised the serial total to 297.6 µs
from 175.5 µs, against 292.5 µs for BF16. In the 27B shape,
the same calculation leaves a 1.70× advantage.
For a linear with `M` token rows, `K` input features and `N` output features,
activation preparation scales with `MK`, while the GEMM does `2MKN` FLOPs.
For a fixed activation, wider outputs or reuse across projections amortize
its preparation. These serial sums describe one down projection.

A staged implementation that dequantizes explicitly also has to write BF16
operands. The probe separates activation and weight materialization so a cached
weight can be accounted for independently.

| Model | Explicit activation dequant (µs) | Explicit weight dequant (µs) |
| --- | ---: | ---: |
| 0.8B | 129.5 | 5.6 |
| 2B | 164.1 | 8.8 |
| 4B | 123.9 | 20.1 |
| 9B | 164.9 | 40.2 |
| 27B | 116.9 | 68.7 |

Job `1702040` measures these stages separately. Production native FP8 GEMMs
apply the scales inside the operation. The explicit dequant reference measures
the cost of materializing BF16 inputs for a separate GEMM.
