# Dense Qwen3.5 on H200

Both MFUs use the H200 BF16 dense peak of 0.99 PFLOP/s.
Throughput averages the two arm medians for steps 7–12.
Peak memory is the maximum across ranks and the two runs for each precision.

## 4K pretraining

4,096 tokens per sequence. Global batch 64.

### 0.8B

Pending.

### 2B

Pending.

### 4B

**1.246× speedup** · Max loss gap 0.0117

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 18,559 | 23,126 |
| MFU | 49.4% | 61.5% |
| TFLOP/s/GPU | 488.9 | 609.2 |
| Peak GiB, allocated / reserved | 112.12 / 128.60 | 104.26 / 114.25 |
| GPUs | 1×8 | 1×8 |
| CP degree | 1 | 1 |
| Decoder recompute | none | none |

- **BF16 recipe** — CP1, microbatch 4, 16-layer FSDP groups, retain decoder groups, recompute none, unchunked head.
- **FP8+DM recipe** — CP1, microbatch 4, 8-layer FSDP groups, retain decoder groups, recompute none, unchunked head.

Slurm job `1689272` · pith-train `5cdbabf7143f17c4203dbb0d35eb6adc875d81e2` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

- **FP8+DM profile** — Pending.

### 9B

Pending.

### 27B

Pending.

## 64K context parallelism

65,536 tokens per sequence. Global batch 8.

### 0.8B

Pending.

### 2B

Pending.

### 4B

Pending.

### 9B

Pending.

### 27B

Pending.

## Fusion and quantization findings

Pending.
