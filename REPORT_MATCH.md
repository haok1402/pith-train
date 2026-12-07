# Dense Qwen3.5 on GB200 with matched training recipes

We measured whether FP8+Delta-Matching fits and how much training throughput it gains
when BF16 and FP8 use one shared recipe. The study covers five dense Qwen3.5 sizes at
4K, and at 64K with both ring and head context exchange.

| Model | 4K | 64K ring | 64K head |
| --- | ---: | ---: | ---: |
| 0.8B | 1.129× | 1.151× | 1.203× |
| 2B | 1.224× | 1.220× | 1.255× |
| 4B | 1.320× | 1.282× | 1.325× |
| 9B | 1.371× | 1.308× | 1.348× |
| 27B | 1.356× | 1.327× | 1.368× |

## Experimental setup

For each case we picked one BF16-feasible recipe and ran it in both precisions. GPU
count, context exchange, batch sizes, FSDP grouping and retention, LM-head chunking,
optimizer placement, and CUDA graph policy are shared within each pair. All runs use
zero decoder checkpointing. The precision switch selects the FP8 linear kernels,
FP8 weight gather for supported layers, and Delta-Matching attention. The embedding
and LM-head projection use BF16 in both arms.

Each comparison ran BF16, FP8, FP8, BF16 in sequence on the same GB200 GPUs, starting
from the same seeded weights and synthetic training inputs. Throughput is the mean of
two arm medians over steps 7–12. Those steps exclude compilation and graph capture.
Peak memory is the maximum across ranks and both arms of each precision. MFU uses
the GB200 BF16 dense peak of 2.5 PFLOP/s for both precisions. The Delta-Matching
revision is `3cdfa31f5527b6e99f6b2c1a905d215142a29536`.

## 4K pretraining

All runs use CP1. Global batch is 64 sequences through 9B and 48 at 27B.

### 0.8B

**1.129× speedup** · Max loss gap 0.0053

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 151,440 | 170,998 |
| MFU | 29.86% | 33.72% |
| TFLOP/s/GPU | 746.5 | 842.9 |
| Peak GiB, allocated / reserved | 153.40 / 159.10 | 145.31 / 150.11 |

4 GPUs, microbatch 16, 8-layer FSDP groups kept gathered, unchunked LM head, GDN CUDA
graphs off.

Run `9689421` · pith-train `1a9d2311bc46487ac7b93fd0f39681fe0f6610b0`

### 2B

**1.224× speedup** · Max loss gap 0.0047

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 86,317 | 105,639 |
| MFU | 40.42% | 49.46% |
| TFLOP/s/GPU | 1,010.4 | 1,236.6 |
| Peak GiB, allocated / reserved | 123.98 / 130.53 | 118.63 / 123.07 |

4 GPUs, microbatch 8, 12-layer FSDP groups kept gathered, unchunked LM head.

Run `9680459` · pith-train `1a9d2311bc46487ac7b93fd0f39681fe0f6610b0`

### 4B

**1.320× speedup** · Max loss gap 0.0215

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 36,957 | 48,786 |
| MFU | 38.94% | 51.40% |
| TFLOP/s/GPU | 973.5 | 1,285.0 |
| Peak GiB, allocated / reserved | 121.52 / 136.93 | 119.32 / 139.52 |

4 GPUs, microbatch 4, 8-layer FSDP groups kept gathered, unchunked LM head.

Run `9689275` · pith-train `626ec71c32c07a52d34ffd58bd8444f5ee85b9ef`

### 9B

**1.371× speedup** · Max loss gap 0.0051

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 21,641 | 29,670 |
| MFU | 42.18% | 57.83% |
| TFLOP/s/GPU | 1,054.5 | 1,445.7 |
| Peak GiB, allocated / reserved | 124.27 / 148.02 | 125.20 / 145.43 |

4 GPUs, microbatch 2, 8-layer FSDP groups kept gathered, unchunked LM head.

Run `9673891` · pith-train `9a59cebd537d7538de45ee75b3634585d8d21a7c`

### 27B

**1.356× speedup** · Max loss gap 0.0583

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 5,821 | 7,893 |
| MFU | 36.57% | 49.59% |
| TFLOP/s/GPU | 914.3 | 1,239.8 |
| Peak GiB, allocated / reserved | 165.94 / 180.82 | 153.95 / 172.58 |

12 GPUs, microbatch 2, 2-layer FSDP groups resharded after forward, 2,048-token LM-head
chunks, GPU-resident AdamW moments.

Run `9694287` · pith-train `50c31a301580ba2932826f9f9f7b5424df88d281`

An additional 12-GPU run with direct packing of uneven FP8 weight shards reached
5,695 → 7,830 tokens/s/GPU (1.375×). Relative to the headline run, BF16 throughput
fell 2.2% and FP8 throughput fell 0.8%, raising the ratio. The headline uses the
higher FP8 throughput. Run `9697246` · experimental revision `28ac420`.

The earlier 8-GPU matched comparison used global batch 64 and kept AdamW moments on
host between steps. It reached 4,668 → 6,266 tokens/s/GPU (1.342×) in run `9689256`.

## 64K context parallelism

All runs use microbatch 1 and a global batch of 8 sequences.

### 0.8B

4 GPUs, CP2, 8-layer FSDP groups kept gathered, 16,384-token LM-head chunks.

#### Ring exchange

**1.151× speedup** · Max loss gap 0.0031

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 75,372 | 86,742 |
| MFU | 28.52% | 32.82% |
| TFLOP/s/GPU | 713.0 | 820.5 |
| Peak GiB, allocated / reserved | 91.80 / 104.98 | 88.16 / 102.23 |

Run `9680668` · pith-train `1a9d2311bc46487ac7b93fd0f39681fe0f6610b0`

#### Head exchange

**1.203× speedup** · Max loss gap 0.0043

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 75,465 | 90,818 |
| MFU | 28.55% | 34.36% |
| TFLOP/s/GPU | 713.8 | 859.1 |
| Peak GiB, allocated / reserved | 92.54 / 107.25 | 87.98 / 101.35 |

Run `9681864` · pith-train `1a9d2311bc46487ac7b93fd0f39681fe0f6610b0`

### 2B

4 GPUs, CP2, 8-layer FSDP groups kept gathered, 4,096-token LM-head chunks.

#### Ring exchange

**1.220× speedup** · Max loss gap 0.0051

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 52,003 | 63,465 |
| MFU | 33.77% | 41.22% |
| TFLOP/s/GPU | 844.3 | 1,030.4 |
| Peak GiB, allocated / reserved | 100.74 / 112.41 | 95.44 / 109.22 |

Run `9680666` · pith-train `1a9d2311bc46487ac7b93fd0f39681fe0f6610b0`

#### Head exchange

**1.255× speedup** · Max loss gap 0.0073

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 53,731 | 67,447 |
| MFU | 34.89% | 43.80% |
| TFLOP/s/GPU | 871.1 | 1,093.5 |
| Peak GiB, allocated / reserved | 101.48 / 112.99 | 96.34 / 111.69 |

Run `9681544` · pith-train `1a9d2311bc46487ac7b93fd0f39681fe0f6610b0`

### 4B

4 GPUs, CP4, 8-layer FSDP groups kept gathered, 4,096-token LM-head chunks.

#### Ring exchange

**1.282× speedup** · Max loss gap 0.0143

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 21,519 | 27,596 |
| MFU | 33.07% | 42.41% |
| TFLOP/s/GPU | 826.8 | 1,060.2 |
| Peak GiB, allocated / reserved | 115.78 / 143.18 | 109.78 / 132.32 |

Run `9689277` · pith-train `626ec71c32c07a52d34ffd58bd8444f5ee85b9ef`

#### Head exchange

**1.325× speedup** · Max loss gap 0.0113

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 23,044 | 30,534 |
| MFU | 35.41% | 46.93% |
| TFLOP/s/GPU | 885.4 | 1,173.1 |
| Peak GiB, allocated / reserved | 116.78 / 145.33 | 111.01 / 133.33 |

Run `9689407` · pith-train `626ec71c32c07a52d34ffd58bd8444f5ee85b9ef`

### 9B

4 GPUs, CP4, 4-layer FSDP groups resharded after forward, final 8 layers
kept gathered, forward prefetch, 4,096-token LM-head chunks.

#### Ring exchange

**1.308× speedup** · Max loss gap 0.0167

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 15,228 | 19,912 |
| MFU | 37.04% | 48.43% |
| TFLOP/s/GPU | 926.0 | 1,210.8 |
| Peak GiB, allocated / reserved | 138.26 / 157.99 | 128.72 / 143.26 |

Run `9674903` · pith-train `49d577c5e4f58f5f9ecd720dfdad78f65cb005f6`

#### Head exchange

**1.348× speedup** · Max loss gap 0.0208

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 15,429 | 20,805 |
| MFU | 37.53% | 50.60% |
| TFLOP/s/GPU | 938.2 | 1,265.0 |
| Peak GiB, allocated / reserved | 139.25 / 153.30 | 128.72 / 142.31 |

Run `9674774` · pith-train `49d577c5e4f58f5f9ecd720dfdad78f65cb005f6`

### 27B

8 GPUs, CP8, 1-layer FSDP groups resharded after forward, 512-token LM-head
chunks, host-resident AdamW moments between steps.

Head exchange also keeps saved BF16 SwiGLU activations from the first six decoder layers
in pinned host memory in both precisions. The FP8 kernel saves its quantized intermediate
on GPU.

#### Ring exchange

**1.327× speedup** · Max loss gap 0.3657

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 3,947 | 5,236 |
| MFU | 30.52% | 40.48% |
| TFLOP/s/GPU | 762.9 | 1,012.1 |
| Peak GiB, allocated / reserved | 167.51 / 178.23 | 158.99 / 175.81 |

Run `9689292` · pith-train `626ec71c32c07a52d34ffd58bd8444f5ee85b9ef`

#### Head exchange

**1.368× speedup** · Max loss gap 0.3400

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 3,656 | 5,004 |
| MFU | 28.27% | 38.69% |
| TFLOP/s/GPU | 706.8 | 967.2 |
| Peak GiB, allocated / reserved | 164.72 / 178.25 | 157.54 / 178.17 |

Run `9689441` · pith-train `002fa4780a9c72cd5a272b090de11e092be40dd5`

## Findings

- **4K.** Speedup rises through 9B at 1.371× and reaches 1.356× at 27B. Both sizes
  use microbatch 2 and keep AdamW moments on GPU. The 9B recipe keeps decoder weights
  gathered. The 27B recipe reshards two-layer groups after forward and gathers them
  again in backward.
- **64K.** Speedup rises with model size for both exchange methods, reaching 1.327×
  with ring and 1.368× with head at 27B. Each speedup uses the BF16 control for its
  own exchange and recipe.
- **Memory.** Both precisions completed all 15 shared recipes. FP8 reserved less
  memory in 14 cases. At 4B and 4K, FP8 peak allocation fell from 121.52 to 119.32
  GiB, and peak reservation rose from 136.93 to 139.52 GiB.

## Effect of matching the FP8 recipe

Two FP8-only pilots measured the cost of matching specific BF16 settings. Each pair
ran on the same GPUs and used the median of steps 5–8.

- **0.8B at 4K.** Using eager GDN forwards lowered throughput from 173,285 to
  165,729 tokens/s/GPU (**4.4%**) relative to GDN CUDA graphs. Peak reserved memory
  went from 153.72 to 150.11 GiB. Run `9678708`.
- **27B at 4K on 8 GPUs.** The common two-layer FSDP recipe reached 6,730 tokens/s/GPU at
  165.84 GiB reserved. The FP8-tuned recipe used four-layer groups, forward prefetch,
  and 4,096-token LM-head chunks. It reached 6,836 tokens/s/GPU at 172.76 GiB. The
  common recipe was **1.6% slower** and reserved **6.92 GiB less** per GPU.
  Run `9690410`.
