# Dense Qwen3.5 on H200

Both MFUs use the H200 BF16 dense peak of 0.99 PFLOP/s.
Each comparison runs 12 steps in BF16/FP8/FP8/BF16 order in the same allocation.
Throughput averages the two medians for steps 7–12, with zero timed JIT
compilations on every rank. The loss gap is the largest absolute difference
at the same step across the BF16 and FP8 repeats.
Peak memory is the maximum across ranks and the two runs for each precision.

## 4K pretraining

4,096 tokens per sequence. Global batch 64.

### 0.8B

**1.132× speedup** · Max loss gap 0.0034

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 75,139 | 85,057 |
| MFU | 37.4% | 42.4% |
| TFLOP/s/GPU | 370.4 | 419.3 |
| Peak GiB, allocated / reserved | 77.90 / 80.21 | 73.61 / 76.19 |
| GPUs | 1×8 | 1×8 |
| CP degree | 1 | 1 |
| Decoder recompute | none | none |

- **BF16 recipe** — CP1, microbatch 8, 8-layer FSDP groups, retain decoder groups, recompute none, unchunked head.
- **FP8+DM recipe** — CP1, microbatch 8, 8-layer FSDP groups, retain decoder groups, recompute none, unchunked head, GDN forward CUDA graphs.

Slurm job `1690652` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

- **FP8+DM profile** — Step 7 in job `1690651` recorded 1,742 → 2,540 GPU kernels and 1,742 → 2,036 host launches per rank, including 18 FP8 CUDA graph replays. Linear GEMMs fell from 142 to 86 ms and attention fell from 39 to 26 ms. The BF16 head/CE and GDN/conv still took 78 and 77 ms in FP8, each about 21% of the step. Quantization and packing took 31 ms and GPU idle was about 12 ms in both arms.

### 2B

**1.276× speedup** · Max loss gap 0.0052

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 40,128 | 51,198 |
| MFU | 47.4% | 60.5% |
| TFLOP/s/GPU | 469.7 | 599.3 |
| Peak GiB, allocated / reserved | 59.21 / 66.54 | 93.28 / 96.41 |
| GPUs | 1×8 | 1×8 |
| CP degree | 1 | 1 |
| Decoder recompute | none | none |

- **BF16 recipe** — CP1, microbatch 4, 12-layer FSDP groups, retain decoder groups, recompute none, unchunked head.
- **FP8+DM recipe** — CP1, microbatch 8, 12-layer FSDP groups, retain decoder groups, recompute none, unchunked head.

Slurm job `1690540` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

- **FP8+DM profile** — Step 7 in job `1690541` recorded 3,670 → 2,453 GPU kernels and host launches per rank as the FP8 microbatch increased from 4 to 8. Linear GEMMs fell from 378 to 213 ms and attention fell from 41 to 27 ms. The BF16 head/CE stayed at 148 ms and represented 24% of the FP8 step. FP8 spent 81 ms in GDN/conv and 43 ms in quantization and packing. GPU idle fell from 17 to 12 ms.

### 4B

**1.300× speedup** · Max loss gap 0.0225

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 18,593 | 24,178 |
| MFU | 49.5% | 64.3% |
| TFLOP/s/GPU | 489.7 | 636.9 |
| Peak GiB, allocated / reserved | 112.12 / 128.60 | 104.88 / 122.54 |
| GPUs | 1×8 | 1×8 |
| CP degree | 1 | 1 |
| Decoder recompute | none | none |

- **BF16 recipe** — CP1, microbatch 4, 16-layer FSDP groups, retain decoder groups, recompute none, unchunked head.
- **FP8+DM recipe** — CP1, microbatch 4, 8-layer FSDP groups, retain decoder groups, recompute none, unchunked head.

Slurm job `1689459` · pith-train `d699e4fd71e4e3b699e2637db59ddbd020d81150` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

- **FP8+DM profile** — Step 7 in job `1689458` recorded 4,839 → 6,270 GPU and host launches per rank. Linear GEMMs fell from 1,012 to 602 ms and attention fell from 110 to 75 ms. FP8 still spent 197 ms in GDN/conv, 192 ms in the BF16 head and CE, and 95 ms in quantization, packing and casts. Exposed FSDP and GPU idle were 27 and 18 ms.

### 9B

**1.345× speedup** · Max loss gap 0.0061

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 10,723 | 14,427 |
| MFU | 52.8% | 71.0% |
| TFLOP/s/GPU | 522.5 | 703.0 |
| Peak GiB, allocated / reserved | 111.48 / 119.60 | 114.32 / 121.82 |
| GPUs | 1×8 | 1×8 |
| CP degree | 1 | 1 |
| Decoder recompute | none | none |

- **BF16 recipe** — CP1, microbatch 2, 4-layer FSDP groups, retain decoder groups, recompute none, unchunked head.
- **FP8+DM recipe** — CP1, microbatch 4, 8-layer FSDP groups, reshard decoder groups except final groups covering 8 layers, recompute none, unchunked head.

Slurm job `1690674` · pith-train `d699e4fd71e4e3b699e2637db59ddbd020d81150` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

- **FP8+DM profile** — Step 7 in job `1690673` recorded 9,611 → 7,841 GPU kernels and host launches per rank with FP8 at microbatch 4. Linear GEMMs fell from 2,009 to 1,203 ms and attention fell from 119 to 82 ms. The unchunked head/CE took 303 ms in FP8, down from 397 ms with 8,192-token chunks. FP8 spent 206 ms in GDN/conv and 148 ms in quantization, packing and casts. GPU idle fell from 31 to 23 ms.

### 27B

**1.314× speedup** · Max loss gap 0.0330

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 2,549 | 3,350 |
| MFU | 40.4% | 53.2% |
| TFLOP/s/GPU | 400.3 | 526.2 |
| Peak GiB, allocated / reserved | 112.60 / 124.58 | 106.17 / 118.20 |
| GPUs | 2×8 | 2×8 |
| CP degree | 1 | 1 |
| Decoder recompute | none | none |

- **BF16 recipe** — CP1, microbatch 1, 2-layer FSDP groups, reshard decoder groups except final groups covering 24 layers, recompute none, head chunks 2,048.
- **FP8+DM recipe** — CP1, microbatch 1, 2-layer FSDP groups, reshard decoder groups except final groups covering 24 layers, recompute none, head chunks 2,048.

Slurm job `1689582` · pith-train `d699e4fd71e4e3b699e2637db59ddbd020d81150` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

- **FP8+DM profile** — Step 7 in job `1689583` recorded 20,702 → 28,977 GPU and host launches per rank. Linear GEMMs fell from 4.42 to 2.92 s, attention fell from 199 to 125 ms, and exposed FSDP fell from 474 to 239 ms. FP8 spent 352 ms in quantization and packing, 299 ms in GDN/conv, and 247 ms in the BF16 head/CE. GPU idle rose from 24 to 40 ms.

## 64K context parallelism

65,536 tokens per sequence. Global batch 8.

### 0.8B

#### Zigzag ring

**1.196× speedup** · Max loss gap 0.0025

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 31,616 | 37,825 |
| MFU | 30.2% | 36.1% |
| TFLOP/s/GPU | 299.1 | 357.8 |
| Peak GiB, allocated / reserved | 66.51 / 75.58 | 63.35 / 75.80 |
| GPUs | 1×8 | 1×8 |
| CP degree | 2 | 2 |
| Decoder recompute | none | none |

- **BF16 recipe** — CP2 ring, microbatch 1, 8-layer FSDP groups, retain decoder groups, recompute none, head chunks 4,096.
- **FP8+DM recipe** — CP2 ring, microbatch 1, 8-layer FSDP groups, retain decoder groups, recompute none, head chunks 8,192.

Slurm job `1690604` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

- **FP8+DM profile** — Step 7 in job `1690605` recorded 4,615 → 7,463–7,823 GPU kernels and host launches per rank. Attention fell from 998 to 720 ms and remained 42% of the FP8 step. Linear GEMMs fell from 272 to 167 ms. FP8 spent 266 ms in GDN/conv, 216 ms in the BF16 head/CE, 58 ms in quantization and packing and 22 ms in casts and copies. Active CP NCCL fell from 129 to 126 ms, while GPU idle rose from 20 to 23 ms.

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

- **BF16 recipe** — CP2 head, microbatch 1, 8-layer FSDP groups, retain decoder groups, recompute none, head chunks 8,192.
- **FP8+DM recipe** — CP2 head, microbatch 1, 8-layer FSDP groups, retain decoder groups, recompute none, head chunks 8,192.

Slurm job `1690746` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

- **FP8+DM profile** — Step 7 in job `1690747` recorded 4,273 → 5,437 GPU kernels and host launches per rank. Attention fell from 974 to 658 ms and represented 40% of the FP8 step. Linear GEMMs fell from 272 to 167 ms. FP8 spent 270 ms in GDN/conv, 211 ms in the BF16 head/CE and 58 ms in quantization and packing. FP8 GPU idle was 22 ms. Compared with the FP8 ring profile, attention launches fell from 1,200 to 204 per rank and casts and copies fell from 22 to 2 ms.

### 2B

#### Zigzag ring

**1.240× speedup** · Max loss gap 0.0069

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 22,792 | 28,273 |
| MFU | 37.4% | 46.4% |
| TFLOP/s/GPU | 370.0 | 459.0 |
| Peak GiB, allocated / reserved | 92.00 / 106.73 | 86.59 / 97.06 |
| GPUs | 1×8 | 1×8 |
| CP degree | 2 | 2 |
| Decoder recompute | none | none |

- **BF16 recipe** — CP2 ring, microbatch 1, 12-layer FSDP groups, retain decoder groups, recompute none, head chunks 4,096.
- **FP8+DM recipe** — CP2 ring, microbatch 1, 12-layer FSDP groups, retain decoder groups, recompute none, head chunks 8,192.

Slurm job `1690581` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

- **FP8+DM profile** — Step 7 in job `1690580` recorded 4,528 → 7,593 median GPU kernels per rank. Attention fell from 1,037 to 750 ms and remained 33% of the FP8 step. Linear GEMMs fell from 713 to 416 ms. The FP8 step spent 407 ms in the BF16 head/CE, 272 ms in GDN/conv and 82 ms in quantization and packing. Exposed NCCL rose from 155 to 159 ms and FP8 GPU idle was 22 ms.

#### Head exchange

**1.257× speedup** · Max loss gap 0.0057

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 23,272 | 29,242 |
| MFU | 38.2% | 48.0% |
| TFLOP/s/GPU | 377.8 | 474.7 |
| Peak GiB, allocated / reserved | 94.63 / 107.39 | 86.17 / 99.44 |
| GPUs | 1×8 | 1×8 |
| CP degree | 2 | 2 |
| Decoder recompute | none | none |

- **BF16 recipe** — CP2 head, microbatch 1, 12-layer FSDP groups, retain decoder groups, recompute none, head chunks 8,192.
- **FP8+DM recipe** — CP2 head, microbatch 1, 12-layer FSDP groups, retain decoder groups, recompute none, head chunks 4,096.

Slurm job `1690733` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

- **FP8+DM profile** — Step 7 in job `1690734` recorded 4,186 → 5,467 median GPU kernels per rank. Attention fell from 1,021 to 701 ms and linear GEMMs fell from 719 to 419 ms. FP8 spent 411 ms in the BF16 head/CE, 281 ms in GDN/conv and 83 ms in quantization and packing. Exposed NCCL stayed at 152 ms and FP8 GPU idle was 21 ms. FP8 attention launches fell from 1,200 per rank with ring to 204 with head exchange.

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

- **BF16 recipe** — CP4 ring, microbatch 1, 8-layer FSDP groups, retain decoder groups, recompute none, head chunks 2,048.
- **FP8+DM recipe** — CP4 ring, microbatch 1, 8-layer FSDP groups, retain decoder groups, recompute none, head chunks 2,048.

Slurm job `1690041` · pith-train `ccc5b70983d2bdf6966b61887de0f35dce05748c` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

- **FP8+DM profile** — Step 7 in job `1690042` measured 12,857 → 27,080 median GPU and host launches per rank. Attention fell from 2.90 to 2.10 s and remained 40% of the FP8 step. Linear GEMMs fell from 1.90 to 1.15 s. FP8 spent 171 ms in quantization and packing and 101 ms in casts and copies. CP NCCL active time fell from 692 to 504 ms, exposed NCCL fell from 336 to 280 ms, and GPU idle rose from 38 to 53 ms.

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

- **BF16 recipe** — CP4 head, microbatch 1, 8-layer FSDP groups, retain decoder groups, recompute none, head chunks 2,048.
- **FP8+DM recipe** — CP4 head, microbatch 1, 8-layer FSDP groups, retain decoder groups, recompute none, head chunks 2,048.

Slurm job `1689596` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

- **FP8+DM profile** — Step 7 in job `1689592` recorded 11,125–11,413 → 13,732–14,020 GPU and host launches per rank. Attention fell from 2.84 to 1.93 s and remained 39% of the FP8 step. Linear GEMMs fell from 1.94 to 1.17 s. The BF16 head/CE and GDN each took 0.53 s in FP8, and quantization and packing took 0.17 s. Exposed FSDP fell from 58 to 51 ms, and GPU idle stayed below 1%.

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

- **BF16 recipe** — CP4 ring, microbatch 1, 4-layer FSDP groups, reshard decoder groups, recompute none, head chunks 2,048.
- **FP8+DM recipe** — CP4 ring, microbatch 1, 4-layer FSDP groups, reshard decoder groups, recompute none, head chunks 2,048.

Slurm job `1690044` · pith-train `ccc5b70983d2bdf6966b61887de0f35dce05748c` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

- **FP8+DM profile** — Step 7 in job `1690043` recorded 13,430–13,718 → 31,897–32,249 GPU and host launches per rank. Linear GEMMs fell from 3.92 to 2.27 s and attention fell from 3.02 to 2.20 s. FP8 spent 0.84 s in the BF16 head/CE, 0.54 s in GDN, 0.29 s in quantization and packing, and 0.11 s in casts and copies. Active CP NCCL fell from 0.81 to 0.63 s, exposed NCCL fell from 543 to 438 ms, and GPU idle rose from 50 to 84 ms.

#### Head exchange

**1.364× speedup** · Max loss gap 0.0172

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 6,956 | 9,487 |
| MFU | 42.7% | 58.3% |
| TFLOP/s/GPU | 423.0 | 576.9 |
| Peak GiB, allocated / reserved | 117.49 / 131.24 | 108.99 / 125.65 |
| GPUs | 1×8 | 1×8 |
| CP degree | 4 | 4 |
| Decoder recompute | none | none |

- **BF16 recipe** — CP4 head, microbatch 1, 4-layer FSDP groups, reshard decoder groups, recompute none, head chunks 2,048.
- **FP8+DM recipe** — CP4 head, microbatch 1, 4-layer FSDP groups, reshard decoder groups except final groups covering 8 layers, recompute none, head chunks 2,048.

Slurm job `1689572` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

- **FP8+DM profile** — Step 7 in job `1689573` measured 11,842–12,130 → 18,109–18,397 GPU and host launches per rank. Linear GEMMs fell from 3.93 to 2.26 s and attention fell from 2.87 to 1.97 s. The BF16 head/CE and GDN took 0.84 and 0.57 s in FP8, with 0.29 s in quantization and packing. Exposed FSDP fell from 122 to 112 ms, total exposed NCCL fell from 422 to 402 ms, and GPU idle rose from 47 to 52 ms.

### 27B

#### Zigzag ring

**1.419× speedup** · Max loss gap 0.1850

The largest loss gap occurred at step 12. The FP8 repeats differed by 0.2300
at that step, and the BF16 repeats differed by 0.0431. The FP8 repeats already
differed by 0.0007 in step 1 with the same initialized parameter shards. The
cause of the repeat spread is unresolved. All four runs ended below their
step-1 loss and all gradient norms remained finite.

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 1,850 | 2,626 |
| MFU | 36.1% | 51.3% |
| TFLOP/s/GPU | 357.7 | 507.7 |
| Peak GiB, allocated / reserved | 105.17 / 124.22 | 59.65 / 87.21 |
| GPUs | 2×8 | 2×8 |
| CP degree | 4 | 2 |
| Decoder recompute | 48 blocks | 64 blocks |

- **BF16 recipe** — CP4 ring, microbatch 1, 2-layer FSDP groups, reshard decoder groups, recompute 48 blocks, head chunks 2,048.
- **FP8+DM recipe** — CP2 ring, microbatch 1, 2-layer FSDP groups, reshard decoder groups, recompute 64 blocks, head chunks 2,048.

Slurm job `1690046` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

- **FP8+DM profile** — Step 7 in job `1690045` recorded 15,808–16,240 → 17,448–18,904 GPU and host launches per rank with BF16 at CP4 and FP8 at CP2. Linear GEMMs fell from 8.68 to 4.79 s and attention fell from 4.91 to 3.90 s. FP8 attention issued 4,704 median kernels per rank and remained the largest non-GEMM category. FP8 spent 1.22 s in GDN/conv, 0.53 s in the BF16 head/CE, and 0.45 s in quantization and packing. Exposed NCCL fell from 1.36 to 0.90 s and GPU idle rose from 53 to 59 ms.

#### Head exchange

**1.421× speedup** · Max loss gap 0.1588

The largest loss gap occurred at step 9. BF16 repeats differed by up to 0.0849, and the FP8 repeats had equal logged losses.

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 1,910 | 2,714 |
| MFU | 37.3% | 53.0% |
| TFLOP/s/GPU | 369.1 | 524.6 |
| Peak GiB, allocated / reserved | 112.99 / 130.82 | 98.43 / 116.36 |
| GPUs | 2×8 | 2×8 |
| CP degree | 4 | 4 |
| Decoder recompute | 46 blocks | 48 blocks |

- **BF16 recipe** — CP4 head, microbatch 1, 2-layer FSDP groups, reshard decoder groups, recompute 46 blocks, head chunks 2,048.
- **FP8+DM recipe** — CP4 head, microbatch 1, 2-layer FSDP groups, reshard decoder groups, recompute 48 blocks, head chunks 2,048.

Slurm job `1689837` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

- **FP8+DM profile** — Step 7 in job `1689835` recorded 13,846–14,274 → 19,793–20,225 GPU and host launches per rank. Linear GEMMs fell from 8.68 to 4.80 s and attention fell from 4.66 to 3.41 s. FP8 spent 1.26 s in GDN/conv, 0.53 s in the BF16 head/CE, and 0.49 s in quantization and packing. Exposed NCCL fell from 1.10 to 0.88 s and GPU idle rose from 50 to 59 ms.

## Fusion and quantization findings

### Profiled kernels

At 4K, direct SM90 Delta-Matching cut the 4B attention operator forward and
backward from 8.44 to 4.22 ms in a same-H200 comparison against the distributed
API at CP1. The 4B training step spent 27 ms per rank in fused SwiGLU quantization,
5 ms in FP8 weight packing and scales, and 5 ms in Delta-Matching producers.
At 27B those costs were 80, 167 and 10 ms. Linear GEMMs delivered the largest
end-to-end savings. GDN and the BF16 vocabulary head/CE remained substantial,
especially at 4B and 9B.

At 64K, attention was about 40% of the 4B FP8 step with either exchange. The 4B
head-exchange profile spent 53 ms in fused SwiGLU quantization, 5 ms in weight
packing and scales, and 12 ms in Delta-Matching producers. At 9B the largest
quantization categories were rowwise/transpose (130 ms), fused SwiGLU (85 ms),
and weight scales and packing (65 ms). The 9B FP8 ring profile spent 230 ms more
in attention and about 330 ms more in active CP NCCL than head exchange. GPU
idle differed by 32 ms per rank. These are kernel times in the full recipes.

### General FP8 training fusion priorities on SM90

- **Residual and RMSNorm into linear-input quantization.** Consume BF16
  residual updates `[M, H]` at hidden widths 1,024–5,120. Keep the current
  BF16 residual and FP32 RMSNorm arithmetic, then quantize the BF16-rounded
  normalized activation once for projections that share it. Emit E4M3FN in
  both the forward 1×128 and transposed 128×128 scale layouts with bitwise
  matching FP32 scales, and retain the BF16 view for projections that use it.
  [Decoder stages](https://github.com/haok1402/pith-train/blob/788c85064dbaa35912a9092a5edf30a93671991b/pithtrain/models/qwen35.py#L159),
  [linear quantization contract](https://github.com/haok1402/pith-train/blob/788c85064dbaa35912a9092a5edf30a93671991b/pithtrain/kernels/fp8_rowwise_blockwise_transpose.py#L8)
+- **GDN output RMS reduction, SiLU gate and FP8 quantization.** The existing
  gate producer already emits both FP8 layouts. On SM90 it reads a separate
  FP32 inverse-RMS result. Compute the 128-channel reduction in the producer,
  save the same inverse RMS for backward, and preserve BF16 rounding of the
  gated activation, the FP8 codes, and both scale layouts.
  [GDN gate projection](https://github.com/haok1402/pith-train/blob/788c85064dbaa35912a9092a5edf30a93671991b/pithtrain/operators/linear.py#L376)
+- **FSDP weight gather and operand layout.** The existing all-gather already
  transports FP8 weights and packs the forward and transposed layouts. On the
  resharded 27B recipe, profile consuming the gathered forward layout directly
  and emitting the transposed operand from the same pack as needed. Preserve
  the E4M3FN bytes, FP32 scales, shard padding, and per-update versioning. The
  goal is fewer full-weight reads and writes across repeated gathers.
  [FSDP gather hook](https://github.com/haok1402/pith-train/blob/788c85064dbaa35912a9092a5edf30a93671991b/pithtrain/modules/fp8_param_gather.py#L132)

### FP8 attention fusion priorities on SM90

These apply to FP8 attention generally. The specifications below use the
formats and rounding contracts for the attention path in this benchmark.

- **GQA dK/dV backward epilogue.** Fold D256 4:1 and 6:1 head groups before
  writing out BF16 `[B, Sk, Hkv, 256]`. Cover 4K batches, full 64K head exchange,
  and full and half causal or rectangular ring hops on 8K–32K token shards.
  Keep E4M3 Q/K/V/dO and their twins, FP32 scales, LSE and matched delta, and the
  existing dQ. Round each query-head contribution to BF16, perform the same
  ordered FP32 group reduction, then round to BF16 before the FP32 CP ring.
  Require bitwise equality to the pinned direct and ring reductions. Main's
  standalone 4:1 fold materializes the per-query-head gradients, and the fork's
  `2702edd` covers 8:1 and 16:1.
  [Direct backward](https://github.com/jet-ai-projects/delta-matching/blob/3cdfa31f5527b6e99f6b2c1a905d215142a29536/delta_matching/attn.py#L110),
  [SM90 ring backward](https://github.com/jet-ai-projects/delta-matching/blob/3cdfa31f5527b6e99f6b2c1a905d215142a29536/delta_matching/_cp_sm90.py#L308),
  [standalone fold](https://github.com/jet-ai-projects/delta-matching/blob/3cdfa31f5527b6e99f6b2c1a905d215142a29536/delta_matching/cute_prod.py#L155)
- **Q/K norm and partial RoPE into Q/K/V quantization.** Take BF16 BSHD D256
  projections. Preserve FP32 Q/K RMSNorm, its BF16 cast, and RoPE on the first
  64 channels with the existing rounding. Pass V directly to quantization.
  Emit matching E4M3FN codes, FP32 scales over 64 Q or 32 K/V token rows, and
  optional twins. Preserve K centering after the CP mean reduction for ring or
  the full-sequence local mean for head exchange. Require bitwise matching
  codes, scales, and twins. The existing fused RoPE producer takes prenormalized Q.
  [Qwen attention](https://github.com/haok1402/pith-train/blob/788c85064dbaa35912a9092a5edf30a93671991b/pithtrain/models/qwen35_moe.py#L288),
  [SM90 CP preparation](https://github.com/jet-ai-projects/delta-matching/blob/3cdfa31f5527b6e99f6b2c1a905d215142a29536/delta_matching/_cp_sm90.py#L51),
  [Q/K/V producer](https://github.com/jet-ai-projects/delta-matching/blob/3cdfa31f5527b6e99f6b2c1a905d215142a29536/delta_matching/producers.py#L358)
- **Attention gate gradient into dO quantization.** Take BF16 gated-output
  gradient, attention output, and gate in `[B, S, Hq, 256]`. Preserve the BF16
  rounding of `dO = dGated * sigmoid(gate)` before producing bitwise-matching
  E4M3FN dO, FP32 scales over 64 rows, and the optional pi-order twin. Keep the
  gate gradient and matched delta identical to the separate production stages.
  [Qwen attention gate](https://github.com/haok1402/pith-train/blob/788c85064dbaa35912a9092a5edf30a93671991b/pithtrain/models/qwen35_moe.py#L300),
  [dO producer](https://github.com/jet-ai-projects/delta-matching/blob/3cdfa31f5527b6e99f6b2c1a905d215142a29536/delta_matching/producers.py#L432)

### Delta-Matching backward opportunities on SM90

Delta-Matching recomputes the softmax backward correction from the same FP8
Q/K/V/dO operands used in gradient computation. Conventional FP8 attention
with the `sum(O * dO)` correction has no corresponding score-tile prepass.
The direct SM90 path already reduces the matched correction inside its first
backward pass. The D256 ring path exposes two additional opportunities.
[Direct matched correction](https://github.com/jet-ai-projects/delta-matching/blob/3cdfa31f5527b6e99f6b2c1a905d215142a29536/delta_matching/core.py#L158),
[Ring matched correction](https://github.com/jet-ai-projects/delta-matching/blob/3cdfa31f5527b6e99f6b2c1a905d215142a29536/delta_matching/_cp_ring.py#L148)

- **Delta-Matching-specific — accumulate row stats in the hop epilogue.** For the 64K
  D256 ring at CP2/4/8, write the native per-hop numerator and mass reductions
  directly into persistent FP32 `[B, Hq, Sq]` accumulators. Preserve tile and
  hop order, causal and rectangular masks, full and back-half row offsets,
  FP32 per-hop rounding, and the final clamped division. Require bitwise
  equality to the current matched correction before running the gradient pass.
  [SM90 partial reductions](https://github.com/jet-ai-projects/delta-matching/blob/3cdfa31f5527b6e99f6b2c1a905d215142a29536/delta_matching/_cp_sm90.py#L213)
- **Delta-Matching-specific — reuse prepass KV packets in the gradient pass.** Keep received E4M3FN
  K/V codes and FP32 block scales in hop order during the matched correction
  scan, within a bounded workspace, so D256 gradient computation can reuse
  them without a second KV rotation. The gradient pass still starts after the
  matched rows are finalized and still returns dK/dV through the FP32 gradient
  ring. Require bitwise equality for the matched rows and final BF16 gradients.
  [Current SM90 ring backward](https://github.com/jet-ai-projects/delta-matching/blob/3cdfa31f5527b6e99f6b2c1a905d215142a29536/delta_matching/_cp_sm90.py#L148)
