# Dense Qwen3.5 on H200 with matched BF16 settings

Each model and context uses one recipe selected for BF16. The table shows the
end-to-end speedup when switching that recipe to FP8 with Delta-Matching (FP8+DM).

| Model | 4K | 64K ring | 64K head |
| --- | ---: | ---: | ---: |
| 0.8B | 1.085× | 1.200× | 1.218× |
| 2B | 1.235× | 1.237× | 1.258× |
| 4B | 1.293× | 1.275× | 1.330× |
| 9B | 1.350× | 1.322× | 1.364× |
| 27B | 1.391× | 1.409× | 1.432× |

Each comparison starts with the same seed and synthetic inputs. Both precisions use
the same H200 allocation, microbatch, sharding, recompute, vocabulary-head chunking,
and context exchange. GDN forward CUDA graphs are off in both 0.8B 4K arms.

Throughput averages the two arm medians for steps 7–12 in BF16/FP8/FP8/BF16 order.
All timed steps passed the JIT audit. Both MFUs use the H200 dense BF16 peak of
0.99 PFLOP/s. Peak memory is the maximum across ranks and the two runs for each
precision. The loss gap is the largest absolute difference at the same step across
the BF16 and FP8 repeats.

## 4K pretraining

4,096 tokens per sequence. Global batch 64.

### 0.8B

**1.085× speedup** · Max loss gap 0.0039

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 76,090 | 82,534 |
| MFU | 37.9% | 41.1% |
| TFLOP/s/GPU | 375.1 | 406.8 |
| Peak GiB, allocated / reserved | 77.90 / 80.21 | 73.30 / 75.46 |
| GPUs | 1×8 | 1×8 |
| CP degree | 1 | 1 |
| Decoder recompute | none | none |

- **Shared recipe** — CP1, microbatch 8, 8-layer FSDP groups, retain decoder groups, recompute none, unchunked head, GDN forward CUDA graphs off.

Slurm job `1699029` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

### 2B

**1.235× speedup** · Max loss gap 0.0042

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 41,088 | 50,744 |
| MFU | 48.6% | 60.0% |
| TFLOP/s/GPU | 481.0 | 594.0 |
| Peak GiB, allocated / reserved | 59.21 / 66.54 | 55.79 / 61.15 |
| GPUs | 1×8 | 1×8 |
| CP degree | 1 | 1 |
| Decoder recompute | none | none |

- **Shared recipe** — CP1, microbatch 4, 12-layer FSDP groups, retain decoder groups, recompute none, unchunked head.

Slurm job `1699031` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

### 4B

**1.293× speedup** · Max loss gap 0.0195

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 18,566 | 24,009 |
| MFU | 49.4% | 63.9% |
| TFLOP/s/GPU | 489.0 | 632.4 |
| Peak GiB, allocated / reserved | 112.12 / 128.60 | 104.89 / 117.81 |
| GPUs | 1×8 | 1×8 |
| CP degree | 1 | 1 |
| Decoder recompute | none | none |

- **Shared recipe** — CP1, microbatch 4, 16-layer FSDP groups, retain decoder groups, recompute none, unchunked head.

Slurm job `1699022` · pith-train `d699e4fd71e4e3b699e2637db59ddbd020d81150` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

### 9B

**1.350× speedup** · Max loss gap 0.0045

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 10,750 | 14,517 |
| MFU | 52.9% | 71.4% |
| TFLOP/s/GPU | 523.8 | 707.3 |
| Peak GiB, allocated / reserved | 111.48 / 119.60 | 106.93 / 114.34 |
| GPUs | 1×8 | 1×8 |
| CP degree | 1 | 1 |
| Decoder recompute | none | none |

- **Shared recipe** — CP1, microbatch 2, 4-layer FSDP groups, retain decoder groups, recompute none, unchunked head.

Slurm job `1699024` · pith-train `d699e4fd71e4e3b699e2637db59ddbd020d81150` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

### 27B

**1.391× speedup** · Max loss gap 0.0448

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 2,700 | 3,755 |
| MFU | 42.8% | 59.6% |
| TFLOP/s/GPU | 424.2 | 589.8 |
| Peak GiB, allocated / reserved | 114.21 / 124.95 | 105.52 / 117.43 |
| GPUs | 2×8 | 2×8 |
| CP degree | 1 | 1 |
| Decoder recompute | 24 blocks | 24 blocks |

- **Shared recipe** — CP1, microbatch 2, 2-layer FSDP groups, reshard decoder groups, recompute 24 blocks, head chunks 2,048.

Slurm job `1699026` · pith-train `d699e4fd71e4e3b699e2637db59ddbd020d81150` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

## 64K context parallelism

65,536 tokens per sequence. Global batch 8.
Ring and head exchange use separate benchmark allocations.

### 0.8B

#### Zigzag ring

**1.200× speedup** · Max loss gap 0.0030

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 31,674 | 38,021 |
| MFU | 30.3% | 36.3% |
| TFLOP/s/GPU | 299.6 | 359.6 |
| Peak GiB, allocated / reserved | 66.51 / 75.62 | 61.45 / 71.99 |
| GPUs | 1×8 | 1×8 |
| CP degree | 2 | 2 |
| Decoder recompute | none | none |

- **Shared recipe** — CP2 ring, microbatch 1, 8-layer FSDP groups, retain decoder groups, recompute none, head chunks 4,096.

Slurm job `1699030` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

#### Head exchange

**1.218× speedup** · Max loss gap 0.0028

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 32,594 | 39,686 |
| MFU | 31.1% | 37.9% |
| TFLOP/s/GPU | 308.3 | 375.4 |
| Peak GiB, allocated / reserved | 69.15 / 77.86 | 63.81 / 76.36 |
| GPUs | 1×8 | 1×8 |
| CP degree | 2 | 2 |
| Decoder recompute | none | none |

- **Shared recipe** — CP2 head, microbatch 1, 8-layer FSDP groups, retain decoder groups, recompute none, head chunks 8,192.

Slurm job `1690746` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

### 2B

#### Zigzag ring

**1.237× speedup** · Max loss gap 0.0071

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 22,961 | 28,411 |
| MFU | 37.7% | 46.6% |
| TFLOP/s/GPU | 372.8 | 461.3 |
| Peak GiB, allocated / reserved | 92.00 / 106.74 | 84.70 / 97.71 |
| GPUs | 1×8 | 1×8 |
| CP degree | 2 | 2 |
| Decoder recompute | none | none |

- **Shared recipe** — CP2 ring, microbatch 1, 12-layer FSDP groups, retain decoder groups, recompute none, head chunks 4,096.

Slurm job `1699032` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

#### Head exchange

**1.258× speedup** · Max loss gap 0.0066

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 23,350 | 29,366 |
| MFU | 38.3% | 48.2% |
| TFLOP/s/GPU | 379.1 | 476.8 |
| Peak GiB, allocated / reserved | 94.63 / 107.39 | 87.05 / 101.42 |
| GPUs | 1×8 | 1×8 |
| CP degree | 2 | 2 |
| Decoder recompute | none | none |

- **Shared recipe** — CP2 head, microbatch 1, 12-layer FSDP groups, retain decoder groups, recompute none, head chunks 8,192.

Slurm job `1699033` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

### 4B

#### Zigzag ring

**1.275× speedup** · Max loss gap 0.0182

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 9,809 | 12,507 |
| MFU | 38.1% | 48.5% |
| TFLOP/s/GPU | 376.9 | 480.5 |
| Peak GiB, allocated / reserved | 105.54 / 127.97 | 97.67 / 116.03 |
| GPUs | 1×8 | 1×8 |
| CP degree | 4 | 4 |
| Decoder recompute | none | none |

- **Shared recipe** — CP4 ring, microbatch 1, 8-layer FSDP groups, retain decoder groups, recompute none, head chunks 2,048.

Slurm job `1690041` · pith-train `ccc5b70983d2bdf6966b61887de0f35dce05748c` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

#### Head exchange

**1.330× speedup** · Max loss gap 0.0173

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 9,991 | 13,290 |
| MFU | 38.8% | 51.6% |
| TFLOP/s/GPU | 383.9 | 510.6 |
| Peak GiB, allocated / reserved | 106.53 / 128.88 | 100.79 / 120.38 |
| GPUs | 1×8 | 1×8 |
| CP degree | 4 | 4 |
| Decoder recompute | none | none |

- **Shared recipe** — CP4 head, microbatch 1, 8-layer FSDP groups, retain decoder groups, recompute none, head chunks 2,048.

Slurm job `1689596` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

### 9B

#### Zigzag ring

**1.322× speedup** · Max loss gap 0.0176

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 6,823 | 9,020 |
| MFU | 41.9% | 55.4% |
| TFLOP/s/GPU | 414.9 | 548.5 |
| Peak GiB, allocated / reserved | 116.50 / 130.33 | 106.05 / 119.67 |
| GPUs | 1×8 | 1×8 |
| CP degree | 4 | 4 |
| Decoder recompute | none | none |

- **Shared recipe** — CP4 ring, microbatch 1, 4-layer FSDP groups, reshard decoder groups, recompute none, head chunks 2,048.

Slurm job `1690044` · pith-train `ccc5b70983d2bdf6966b61887de0f35dce05748c` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

#### Head exchange

**1.364× speedup** · Max loss gap 0.0178

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 6,950 | 9,481 |
| MFU | 42.7% | 58.2% |
| TFLOP/s/GPU | 422.6 | 576.5 |
| Peak GiB, allocated / reserved | 117.49 / 130.77 | 107.71 / 123.86 |
| GPUs | 1×8 | 1×8 |
| CP degree | 4 | 4 |
| Decoder recompute | none | none |

- **Shared recipe** — CP4 head, microbatch 1, 4-layer FSDP groups, reshard decoder groups, recompute none, head chunks 2,048.

Slurm job `1699025` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

### 27B

#### Zigzag ring

**1.409× speedup** · Max loss gap 0.1846

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 1,882 | 2,652 |
| MFU | 36.8% | 51.8% |
| TFLOP/s/GPU | 363.9 | 512.7 |
| Peak GiB, allocated / reserved | 80.69 / 114.64 | 77.23 / 108.97 |
| GPUs | 2×8 | 2×8 |
| CP degree | 2 | 2 |
| Decoder recompute | 60 blocks | 60 blocks |

- **Shared recipe** — CP2 ring, microbatch 1, 2-layer FSDP groups, reshard decoder groups, recompute 60 blocks, head chunks 2,048.

Slurm job `1699027` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

The largest loss gap occurred at step 9. At that step, the BF16 repeats
differed by 0.0052 and the FP8 repeats differed by 0.0198.

#### Head exchange

**1.432× speedup** · Max loss gap 0.1784

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 1,898 | 2,718 |
| MFU | 37.1% | 53.1% |
| TFLOP/s/GPU | 366.9 | 525.3 |
| Peak GiB, allocated / reserved | 112.99 / 130.79 | 104.44 / 122.43 |
| GPUs | 2×8 | 2×8 |
| CP degree | 4 | 4 |
| Decoder recompute | 46 blocks | 46 blocks |

- **Shared recipe** — CP4 head, microbatch 1, 2-layer FSDP groups, reshard decoder groups, recompute 46 blocks, head chunks 2,048.

Slurm job `1699028` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

The largest loss gap occurred at step 12. At that step, the BF16 repeats
differed by 0.1109 and the FP8 repeats differed by 0.0000.

## Findings

- **Throughput.** FP8+DM was faster in every matched case. The speedup grew with
  model size in all three workloads, reaching 1.391× at 4K, 1.409× at 64K ring,
  and 1.432× at 64K head for 27B.
- **Memory.** FP8+DM fit in all 15 cases and reduced peak reserved memory by
  1.50–11.94 GiB/GPU. Its highest peak was 123.86 GiB/GPU.
- **Loss.** Losses and gradient norms remained finite. The largest loss gaps were
  0.0448 at 4K and 0.0182 at 64K through 9B. The 27B 64K gaps were 0.1846 for ring
  and 0.1784 for head exchange.

## Absolute FP8 throughput under the BF16 recipe

The table shows the percentage change in FP8+DM tokens/s/GPU from independently
tuned settings to the matched BF16 recipe. Four cases already used the same
recipe and share the same run. The eleven reruns used separate allocations, so
their differences include run-to-run variation.
[Independently tuned results](https://github.com/haok1402/pith-train/blob/c2be29de557f0721c09e6097d9804482cc906639/REPORT.md)

| Model | 4K | 64K ring | 64K head |
| --- | ---: | ---: | ---: |
| 0.8B | −2.97% | +0.52% | Same run |
| 2B | −0.89% | +0.49% | +0.42% |
| 4B | −0.70% | Same run | Same run |
| 9B | +0.62% | Same run | −0.06% |
| 27B | −2.03% | −1.79% | +0.13% |

Eight of the eleven reruns were within 1%. The largest observed drops were
0.8B at 4K (85,057 → 82,534 tok/s/GPU), 27B at 4K (3,833 → 3,755), and
27B at 64K ring (2,700 → 2,652). Matching BF16 disabled the GDN forward graphs
at 0.8B and used more decoder recompute in the two 27B cases.
