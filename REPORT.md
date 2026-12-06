# Dense Qwen3.5 on GB200

Both MFUs use the GB200 BF16 dense peak of 2.5 PFLOP/s.
Throughput averages the two arm medians for steps 7–12.
Peak memory is the maximum across ranks and the two runs for each precision.

## 4K pretraining

4,096 tokens per sequence. Global batch 64.

### 0.8B

Pending.

### 2B

Pending.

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

- **FP8+DM profile** · Nsight step 7 in job `9672780` recorded 515 ms/rank for GEMMs, 330 ms for
  GDN and elementwise work, and 162 ms for the BF16 head and loss. CUDA launch calls rose from
  9,887 to 12,002 per rank. Exposed FSDP rose from 15 to 40 ms/rank.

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
