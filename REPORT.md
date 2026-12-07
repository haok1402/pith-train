# Dense Qwen3.5 on GB200

FP8+DM throughput speedups over BF16 by model and context.

| Model | 4K | 64K ring | 64K head |
| --- | ---: | ---: | ---: |
| 0.8B | 1.114× | 1.151× | 1.203× |
| 2B | 1.224× | 1.220× | 1.255× |
| 4B | 1.318× | 1.284× | 1.317× |
| 9B | 1.371× | 1.308× | 1.348× |
| 27B | 1.367× | 1.356× | 1.451× |

Both MFUs use the GB200 BF16 dense peak of 2.5 PFLOP/s.
Throughput averages the two arm medians for steps 7–12.
Peak memory is the maximum across ranks and the two runs for each precision.

## 4K pretraining

4,096 tokens per sequence. Global batch 64 through 9B and 48 at 27B.

### 0.8B

**1.114× speedup** · Max loss gap 0.0044

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 157,047 | 174,906 |
| MFU | 30.97% | 34.49% |
| TFLOP/s/GPU | 774.1 | 862.2 |
| Peak GiB, allocated / reserved | 153.40 / 159.10 | 145.49 / 154.21 |
| GPUs | 4 | 4 |
| CP degree | 1 | 1 |
| Decoder recompute | none | none |

- **BF16 recipe** · CP1, microbatch 16, 8-layer FSDP groups, retain decoder groups, unchunked head.
- **FP8+DM recipe** · CP1, microbatch 16, 8-layer FSDP groups, retain decoder groups, unchunked head, GDN forward CUDA graphs.

Slurm job `9681436` · pith-train `1a9d2311bc46487ac7b93fd0f39681fe0f6610b0` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

- **FP8+DM profile** · Nsight step 7 in job `9680911` recorded GEMMs falling from 130 to 79 ms/rank
  and attention from 34 to 18 ms. GDN took 78 ms and the BF16 head and loss took 73 ms.
  Host launches rose from 1,875 to 1,959 per rank, including 18 FP8+DM CUDA graph replays.
  GPU kernels rose from 1,874–1,875 to 2,534–2,535 per rank.

### 2B

**1.224× speedup** · Max loss gap 0.0047

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 86,317 | 105,639 |
| MFU | 40.42% | 49.46% |
| TFLOP/s/GPU | 1,010.4 | 1,236.6 |
| Peak GiB, allocated / reserved | 123.98 / 130.53 | 118.63 / 123.07 |
| GPUs | 4 | 4 |
| CP degree | 1 | 1 |
| Decoder recompute | none | none |

- **BF16 recipe** · CP1, microbatch 8, 12-layer FSDP groups, retain decoder groups, unchunked head.
- **FP8+DM recipe** · CP1, microbatch 8, 12-layer FSDP groups, retain decoder groups, unchunked head.

Slurm job `9680459` · pith-train `1a9d2311bc46487ac7b93fd0f39681fe0f6610b0` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

- **FP8+DM profile** · Nsight step 7 in job `9680457` recorded GEMMs falling from 359 to 200 ms/rank
  and attention from 39 to 20 ms. GDN took 83 ms and the BF16 head and loss took 133 ms.
  Exposed NCCL fell from 26 to 16 ms. GPU idle rose from 18 to 45 ms, and CUDA launch
  calls rose from 3,798 to 4,805 per rank.

### 4B

**1.318× speedup** · Max loss gap 0.0217

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 38,375 | 50,583 |
| MFU | 40.43% | 53.30% |
| TFLOP/s/GPU | 1,010.8 | 1,332.4 |
| Peak GiB, allocated / reserved | 121.52 / 136.93 | 120.15 / 141.14 |
| GPUs | 4 | 4 |
| CP degree | 1 | 1 |
| Decoder recompute | none | none |

- **BF16 recipe** · CP1, microbatch 4, 8-layer FSDP groups, retain decoder groups, unchunked head.
- **FP8+DM recipe** · CP1, microbatch 4, 16-layer FSDP groups, retain decoder groups, unchunked head.

Slurm job `9673152` · pith-train `9a59cebd537d7538de45ee75b3634585d8d21a7c` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

- **FP8+DM profile** · Nsight step 7 in job `9672780` recorded GEMMs falling from 951 to
  515 ms/rank and attention from 107 to 56 ms. GDN and elementwise work took 330 ms and the
  BF16 head and loss took 162 ms. Exposed FSDP rose from 15 to 40 ms. GPU idle rose from 27
  to 59 ms, and CUDA launch calls rose from 9,887 to 12,002 per rank.

### 9B

**1.371× speedup** · Max loss gap 0.0051

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 21,641 | 29,670 |
| MFU | 42.18% | 57.83% |
| TFLOP/s/GPU | 1,054.5 | 1,445.7 |
| Peak GiB, allocated / reserved | 124.27 / 148.02 | 125.20 / 145.43 |
| GPUs | 4 | 4 |
| CP degree | 1 | 1 |
| Decoder recompute | none | none |

- **BF16 recipe** · CP1, microbatch 2, 8-layer FSDP groups, retain decoder groups, unchunked head.
- **FP8+DM recipe** · CP1, microbatch 2, 8-layer FSDP groups, retain decoder groups, unchunked head.

Slurm job `9673891` · pith-train `9a59cebd537d7538de45ee75b3634585d8d21a7c` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

- **FP8+DM profile** · Nsight step 7 in job `9673891` recorded GEMMs falling from 1,869 to
  1,024 ms/rank and attention from 117 to 62 ms. GDN and elementwise work took 468 ms and the
  BF16 head and loss took 257 ms. Exposed FSDP fell from 161 to 124 ms. GPU idle rose from 45
  to 88 ms, and CUDA launch calls rose from 19,765 to 23,644 per rank.

### 27B

**1.367× speedup** · Max loss gap 0.0435

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 5,807 | 7,938 |
| MFU | 36.49% | 49.87% |
| TFLOP/s/GPU | 912.2 | 1,246.7 |
| Peak GiB, allocated / reserved | 165.94 / 180.82 | 154.67 / 176.45 |
| GPUs | 12 | 12 |
| CP degree | 1 | 1 |
| Decoder recompute | none | none |

- **BF16 recipe** · CP1, microbatch 2, 2-layer FSDP groups, reshard, 2,048-token head chunks.
- **FP8+DM recipe** · CP1, microbatch 2, 4-layer FSDP groups, reshard, forward prefetch, 4,096-token head chunks.

Slurm job `9692878` · pith-train `50c31a301580ba2932826f9f9f7b5424df88d281` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

Both recipes keep AdamW moments on GPU.

#### Scaling from 8 to 12 GPUs

Both comparisons use global batch 48, microbatch 2, zero decoder checkpointing, and
the same FSDP and LM-head settings for each precision. The 8-GPU control keeps AdamW
moments on host between steps. The 12-GPU recipe keeps them on GPU.

| GPUs | BF16 tokens/s | FP8+DM tokens/s | FP8 speedup |
| --- | ---: | ---: | ---: |
| 8 | 43,900 | 59,123 | 1.347× |
| 12 | 69,690 | 95,253 | 1.367× |

Aggregate throughput rises **1.59× in BF16** and **1.61× in FP8+DM**. These figures
include the change in GPU count and AdamW moment placement.

Slurm job `9692384` · pith-train `da1b65cf0e564f35ab2959f5edf74fd670ced490`

#### Additional 12-GPU tuning

An FP8-only pilot raised throughput from 7,780 to 7,883 tokens/s/GPU by increasing
LM-head chunks from 4,096 to 8,192 tokens. Peak reserved memory increased from
176.35 to 178.53 GiB/GPU. Eight-layer FSDP groups exceeded GPU memory in the same
sweep (job `9694292`).

The larger head chunk and a direct pack from uneven FP8 gather shards both fit
with GPU-resident AdamW moments in the four-arm comparisons.

| FP8 recipe | BF16 tokens/s/GPU | FP8+DM tokens/s/GPU | FP8 speedup |
| --- | ---: | ---: | ---: |
| 8,192-token head chunks | 5,800 | 7,898 | 1.362× |
| 8,192-token head chunks and direct uneven-shard packing | 5,848 | 7,957 | 1.361× |

The headline recipe reached the highest tuned speedup at 1.367×. The two follow-ups
ran in jobs `9696139` and `9697062`, respectively.

#### Eight-GPU profile at global batch 64

The original 8-GPU comparison reached 5,713 → 7,707 tokens/s/GPU (1.349×) with
host-resident AdamW moments between steps. Slurm job `9676671` used PithTrain
`a6fb82be270945e63e2291bf48d2343b82f9396a`.

- **FP8+DM profile** · Separate step-7 captures in jobs `9676279` and `9675961` recorded
  GEMMs falling from 3,546 to 2,081 ms/rank and attention from 202 to 98 ms.
  AdamW moment transfers took about 660 ms/rank in both traces. Exposed NCCL rose from 335 to
  431 ms, while FSDP packing fell from 440 to 355 ms. CUDA launch calls rose from 21,710 to
  34,193 per rank.

## 64K context parallelism

65,536 tokens per sequence. Global batch 8.

FP8+DM ring exchanges FP8 KV. FP8+DM head exchanges BF16 Q/K/V before local Delta-Matching attention.

### 0.8B

#### Ring exchange

**1.151× speedup** · Max loss gap 0.0031

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 75,372 | 86,742 |
| MFU | 28.52% | 32.82% |
| TFLOP/s/GPU | 713.0 | 820.5 |
| Peak GiB, allocated / reserved | 91.80 / 104.98 | 88.16 / 102.23 |
| GPUs | 4 | 4 |
| CP degree | 2 | 2 |
| Decoder recompute | none | none |

- **BF16 recipe** · CP2 ring, microbatch 1, 8-layer FSDP groups, retain decoder groups, 16,384-token head chunks.
- **FP8+DM recipe** · CP2 ring, microbatch 1, 8-layer FSDP groups, retain decoder groups, 16,384-token head chunks.

Slurm job `9680668` · pith-train `1a9d2311bc46487ac7b93fd0f39681fe0f6610b0` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

- **FP8+DM profile** · Nsight step 7 in job `9680669` recorded attention falling from 668 to
  520 ms/rank and GEMMs from 273 to 159 ms. GDN took 250 ms and the BF16 head and loss took
  185 ms. Exposed NCCL fell from 91 to 86 ms. GPU idle rose from 28 to 62 ms, and CUDA launch
  calls rose from 9,034–9,178 to 10,966–11,158 per rank.

#### Head exchange

**1.203× speedup** · Max loss gap 0.0043

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 75,465 | 90,818 |
| MFU | 28.55% | 34.36% |
| TFLOP/s/GPU | 713.8 | 859.1 |
| Peak GiB, allocated / reserved | 92.54 / 107.25 | 87.98 / 101.35 |
| GPUs | 4 | 4 |
| CP degree | 2 | 2 |
| Decoder recompute | none | none |

- **BF16 recipe** · CP2 head, microbatch 1, 8-layer FSDP groups, retain decoder groups, 16,384-token head chunks.
- **FP8+DM recipe** · CP2 head, microbatch 1, 8-layer FSDP groups, retain decoder groups, 16,384-token head chunks.

Slurm job `9681864` · pith-train `1a9d2311bc46487ac7b93fd0f39681fe0f6610b0` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

- **FP8+DM profile** · Nsight step 7 in job `9681865` recorded attention falling from 634 to 443 ms/rank
  and GEMMs from 270 to 156 ms. GDN took 247 ms and the BF16 head and loss took 183 ms.
  Exposed NCCL fell from 130 to 90 ms. CUDA launch calls rose from 8,558–8,702 to
  10,274–10,418 per rank.

### 2B

#### Ring exchange

**1.220× speedup** · Max loss gap 0.0051

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 52,003 | 63,465 |
| MFU | 33.77% | 41.22% |
| TFLOP/s/GPU | 844.3 | 1,030.4 |
| Peak GiB, allocated / reserved | 100.74 / 112.41 | 95.44 / 109.22 |
| GPUs | 4 | 4 |
| CP degree | 2 | 2 |
| Decoder recompute | none | none |

- **BF16 recipe** · CP2 ring, microbatch 1, 8-layer FSDP groups, retain decoder groups, 4,096-token head chunks.
- **FP8+DM recipe** · CP2 ring, microbatch 1, 8-layer FSDP groups, retain decoder groups, 4,096-token head chunks.

Slurm job `9680666` · pith-train `1a9d2311bc46487ac7b93fd0f39681fe0f6610b0` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

- **FP8+DM profile** · Nsight step 7 in job `9680667` recorded GEMMs falling from 688 to 388 ms/rank
  and attention from 705 to 532 ms. GDN took 253 ms and the BF16 head and loss took 362 ms.
  Exposed NCCL fell from 121 to 111 ms. CUDA launch calls rose from 8,778–8,922 to
  11,166–11,358 per rank.

#### Head exchange

**1.255× speedup** · Max loss gap 0.0073

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 53,731 | 67,447 |
| MFU | 34.89% | 43.80% |
| TFLOP/s/GPU | 872.3 | 1,095.0 |
| Peak GiB, allocated / reserved | 101.48 / 112.99 | 96.34 / 111.69 |
| GPUs | 4 | 4 |
| CP degree | 2 | 2 |
| Decoder recompute | none | none |

- **BF16 recipe** · CP2 head, microbatch 1, 8-layer FSDP groups, retain decoder groups, 4,096-token head chunks.
- **FP8+DM recipe** · CP2 head, microbatch 1, 8-layer FSDP groups, retain decoder groups, 4,096-token head chunks.

Slurm job `9681544` · pith-train `1a9d2311bc46487ac7b93fd0f39681fe0f6610b0` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

- **FP8+DM profile** · Nsight step 7 in job `9681543` recorded GEMMs falling from 696 to 386 ms/rank
  and attention from 684 to 456 ms. GDN took 253 ms and the BF16 head and loss took 369 ms.
  Exposed NCCL fell from 125 to 92 ms. CUDA launch calls rose from 8,302–8,446 to
  10,474–10,618 per rank.

### 4B

#### Ring exchange

**1.284× speedup** · Max loss gap 0.0196

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 21,976 | 28,213 |
| MFU | 33.77% | 43.36% |
| TFLOP/s/GPU | 844.3 | 1,083.9 |
| Peak GiB, allocated / reserved | 115.78 / 143.30 | 109.79 / 138.10 |
| GPUs | 4 | 4 |
| CP degree | 4 | 4 |
| Decoder recompute | none | none |

- **BF16 recipe** · CP4 ring, microbatch 1, 8-layer FSDP groups, retain decoder groups, 4,096-token head chunks.
- **FP8+DM recipe** · CP4 ring, microbatch 1, 16-layer FSDP groups, retain decoder groups, 4,096-token head chunks.

Slurm job `9674912` · pith-train `49d577c5e4f58f5f9ecd720dfdad78f65cb005f6` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

- **FP8+DM profile** · Nsight step 7 in job `9674911` recorded attention falling from 1,980 to
  1,465 ms/rank and GEMMs from 1,781 to 988 ms. GDN took 520 ms and the BF16 head and loss took
  423 ms. Exposed NCCL fell from 529 to 414 ms, with send/receive falling from 436 to 294 ms.
  CUDA launch calls rose from 23,387–23,771 to 31,678–32,190 per rank.

#### Head exchange

**1.317× speedup** · Max loss gap 0.0113

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 22,818 | 30,058 |
| MFU | 35.07% | 46.19% |
| TFLOP/s/GPU | 876.7 | 1,154.9 |
| Peak GiB, allocated / reserved | 116.78 / 145.37 | 111.16 / 141.81 |
| GPUs | 4 | 4 |
| CP degree | 4 | 4 |
| Decoder recompute | none | none |

- **BF16 recipe** · CP4 head, microbatch 1, 8-layer FSDP groups, retain decoder groups, 4,096-token head chunks.
- **FP8+DM recipe** · CP4 head, microbatch 1, 16-layer FSDP groups, retain decoder groups, 4,096-token head chunks.

Slurm job `9674499` · pith-train `49d577c5e4f58f5f9ecd720dfdad78f65cb005f6` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

- **FP8+DM profile** · Nsight step 7 in job `9674499` recorded GEMMs falling from 1,818 to
  986 ms/rank and attention from 1,821 to 1,221 ms. GDN took 542 ms and the BF16 head and loss
  took 427 ms. Exposed NCCL send/receive fell from 325 to 231 ms. CUDA launch calls rose from
  20,595–20,979 to 25,878–26,262 per rank.

### 9B

#### Ring exchange

**1.308× speedup** · Max loss gap 0.0167

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 15,228 | 19,912 |
| MFU | 37.04% | 48.43% |
| TFLOP/s/GPU | 926.0 | 1,210.8 |
| Peak GiB, allocated / reserved | 138.26 / 157.99 | 128.72 / 143.26 |
| GPUs | 4 | 4 |
| CP degree | 4 | 4 |
| Decoder recompute | none | none |

- **BF16 recipe** · CP4 ring, microbatch 1, 4-layer FSDP groups, reshard, retain final groups covering 8 layers, forward prefetch, 4,096-token head chunks.
- **FP8+DM recipe** · CP4 ring, microbatch 1, 4-layer FSDP groups, reshard, retain final groups covering 8 layers, forward prefetch, 4,096-token head chunks.

Slurm job `9674903` · pith-train `49d577c5e4f58f5f9ecd720dfdad78f65cb005f6` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

- **FP8+DM profile** · Nsight step 7 in job `9674902` recorded GEMMs falling from 3,384 to
  1,978 ms/rank and attention from 2,125 to 1,535 ms. GDN took 511 ms and the BF16 head and
  loss took 692 ms. Exposed NCCL fell from 815 to 585 ms, with send/receive falling from 528 to
  368 ms. CUDA launch calls rose from 25,594–25,978 to 41,789–42,301 per rank. The FP8+DM
  device was idle for 84 ms, with 17 ms overlapping launch calls.

#### Head exchange

**1.348× speedup** · Max loss gap 0.0208

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 15,429 | 20,805 |
| MFU | 37.53% | 50.60% |
| TFLOP/s/GPU | 938.2 | 1,265.0 |
| Peak GiB, allocated / reserved | 139.25 / 153.30 | 128.72 / 142.31 |
| GPUs | 4 | 4 |
| CP degree | 4 | 4 |
| Decoder recompute | none | none |

- **BF16 recipe** · CP4 head, microbatch 1, 4-layer FSDP groups, reshard, retain final groups covering 8 layers, forward prefetch, 4,096-token head chunks.
- **FP8+DM recipe** · CP4 head, microbatch 1, 4-layer FSDP groups, reshard, retain final groups covering 8 layers, forward prefetch, 4,096-token head chunks.

Slurm job `9674774` · pith-train `49d577c5e4f58f5f9ecd720dfdad78f65cb005f6` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

- **FP8+DM profile** · Nsight step 7 in job `9674772` recorded GEMMs falling from 3,634 to
  2,105 ms/rank and attention from 1,922 to 1,282 ms. The BF16 head and loss took 720 ms and
  GDN took 547 ms. Exposed NCCL fell from 681 to 482 ms, with send/receive falling from
  349 to 245 ms. CUDA launch calls rose from 22,802–23,186 to 35,989–36,373 per rank.

### 27B

#### Ring exchange

**1.356× speedup** · Max loss gap 0.2741

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 3,985 | 5,403 |
| MFU | 30.82% | 41.78% |
| TFLOP/s/GPU | 770.4 | 1,044.4 |
| Peak GiB, allocated / reserved | 167.51 / 178.21 | 157.73 / 176.47 |
| GPUs | 8 | 8 |
| CP degree | 8 | 8 |
| Decoder recompute | none | none |

- **BF16 recipe** · CP8 ring, microbatch 1, 1-layer FSDP groups, reshard, 512-token head chunks.
- **FP8+DM recipe** · CP8 ring, microbatch 1, 2-layer FSDP groups, reshard, 1,024-token head chunks.

Slurm jobs `9676895` / `9677417` · pith-train `c077183e8cfd3f7f89b5f390509b389f24027596` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

Both recipes use fused GPU AdamW with host-resident moments between steps. The FP8+DM backward uses workspace-free dS recomputation inside attention.

All four loss trajectories declined overall. The maximum within-precision per-step gap was 0.0356 for BF16 and 0.0313 for FP8+DM.

- **FP8+DM profile** · Separate Nsight step-7 captures in jobs `9675158` and `9674675`
  recorded GEMMs falling from 6,162 to 3,987 ms/rank and attention from 3,522 to 2,397 ms.
  Exposed NCCL fell from 2,939 to 1,816 ms. AdamW moment transfers moved 50.10 GiB/rank
  in each trace, taking 378 ms in BF16 and 298 ms in FP8+DM. CUDA launch calls rose from
  61,206–61,974 to 102,809–103,833 per rank.

#### Head exchange

**1.451× speedup** · Max loss gap 0.3340

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 4,061 | 5,892 |
| MFU | 31.40% | 45.56% |
| TFLOP/s/GPU | 785.0 | 1,139.0 |
| Peak GiB, allocated / reserved | 164.72 / 178.24 | 160.18 / 178.18 |
| GPUs | 8 | 8 |
| CP degree | 8 | 8 |
| Decoder recompute | none | none |

- **BF16 recipe** · CP8 head, microbatch 1, 1-layer FSDP groups, reshard, 512-token head chunks.
- **FP8+DM recipe** · CP8 head, microbatch 1, 2-layer FSDP groups, reshard, 1,024-token head chunks.

Slurm job `9678586` · pith-train `1a9d2311bc46487ac7b93fd0f39681fe0f6610b0` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

Head exchange replicates each KV head across two ranks. Both recipes use fused GPU AdamW with host-resident moments between steps. BF16 also keeps six layers' saved SwiGLU activations on host.

The maximum within-precision per-step loss gap was 0.0626 for BF16 and 0.0000 for FP8+DM.

- **FP8+DM profile** · Separate Nsight step-7 captures in jobs `9678589` and `9678005` recorded
  GEMMs falling from 6,542 to 4,099 ms/rank and attention from 2,665 to 1,801 ms.
  Exposed NCCL fell from 1,992 to 1,057 ms. BF16 saved-activation transfers moved
  76.50 GiB/rank in 436 ms. CUDA launch calls rose from 49,646–50,414 to
  72,049–72,817 per rank.

## SM100 kernel follow-ups

- **Delta-Matching · D256 operand producers.** For BSHD inputs, reproduce staged Q/K RMSNorm
  and 64-channel partial RoPE followed by E4M3 quantization. The dO producer must also return
  the same BF16 gate gradient. Check FP8 bytes and FP32 per-32-token scales against the
  staged Qwen operations followed by `quant_qkv` and `quant_do_delta`.
- **Delta-Matching · D256 ring scale and merge kernels.** Pass0, KV2 and dQ should consume the
  native int32 K/V scale words `[B, Hkv, L/64]` for 4,096–32,768-token panels. Match
  `unpack_kv_scales` and the existing attention kernels bitwise. Fuse selected-row updates
  to FP32 output and natural-log LSE, with BF16 partial output and FP32 partial LSE, against
  `combine_partial` for both square and rectangular blocks. KV2 already folds 4:1 and 6:1 GQA.

## Fusion and quantization findings

### General FP8 training

- **Quantize at the producer and share the result.** When the next operation consumes FP8,
  have the producer emit E4M3 values in the GEMM's native scale layout. SwiGLU and recurrent
  output gates are good candidates. Share one quantized activation across projections that
  read it. Preserve the original rounding boundaries and FP32 weight-gradient accumulation.
- **Fuse layout work at the collective boundary.** Read the gather buffer directly and produce
  the forward and transposed weight layouts in one pass. Reuse quantized shards and packed
  scales while the weight version is unchanged. Measure the cost of retaining each buffer
  alongside activations and optimizer state.
- **Optimize the part of the step where FP8 saves the least.** A BF16 vocabulary head can remain
  a major cost even when decoder GEMMs get faster. Keep its precision and loss semantics, fuse
  the projection and loss where feasible, and bound logit workspace as context grows.
- **Measure exposure as well as launch count.** Prioritize GPU work and communication that
  extend the step. Use idle intervals to decide whether batching small launches pays off.
  Test replay for repeated launch groups with stable shapes and buffer addresses. Include
  allocator time and host-device optimizer transfers when comparing memory policies.

### Delta-Matching extensions

- **Delta-Matching · Produce attention operands at their source.** When attention takes a
  material share of the step, fuse Q/K normalization and RoPE into quantization, quantize V
  at its projection output, and produce quantized dO in the output-gate backward. Preserve
  the global K center, quantization scales, rounding boundaries and matched-softmax gradient.
- **Delta-Matching · Keep context-parallel traffic in the layout the kernel consumes.** For a
  ring, carry FP8 KV scales through forward and backward and fuse partial-softmax merges.
  For head exchange, measure the cost of redistributing Q/K/V against the attention work it
  avoids. Compare both with the context length and CP degree held fixed. Fold GQA gradients
  inside the backward kernel when the KV group is local.
