# Dense Qwen3.5 on H200

The table below compares throughput across model sizes and contexts using FP8+DM speedups over BF16.

| Model | 4K | 64K ring | 64K head |
| --- | ---: | ---: | ---: |
| 0.8B | 1.132× | 1.196× | 1.218× |
| 2B | 1.276× | 1.240× | 1.257× |
| 4B | 1.300× | 1.275× | 1.330× |
| 9B | 1.345× | 1.322× | 1.364× |
| 27B | 1.314× | 1.422× | 1.421× |

Both MFUs use the H200 BF16 dense peak of 0.99 PFLOP/s.
Throughput averages the two arm medians for steps 7–12.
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
Ring and head exchange use separate benchmark allocations.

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

**1.422× speedup** · Max loss gap 0.1666

The largest loss gap occurred at step 9. The BF16 repeats differed by up to
0.0278 and the FP8 repeats differed by up to 0.0062. All gradient norms remained
finite. The cross-precision loss gap remains larger than the repeat spread.

| Metric | BF16 | FP8+DM |
| --- | ---: | ---: |
| Tokens/s/GPU | 1,898 | 2,700 |
| MFU | 37.1% | 52.7% |
| TFLOP/s/GPU | 367.0 | 522.0 |
| Peak GiB, allocated / reserved | 80.69 / 114.64 | 89.02 / 119.79 |
| GPUs | 2×8 | 2×8 |
| CP degree | 2 | 2 |
| Decoder recompute | 60 blocks | 58 blocks |

- **BF16 recipe** — CP2 ring, microbatch 1, 2-layer FSDP groups, reshard decoder groups, recompute 60 blocks, head chunks 2,048.
- **FP8+DM recipe** — CP2 ring, microbatch 1, 2-layer FSDP groups, reshard decoder groups, recompute 58 blocks, head chunks 2,048.

Slurm job `1690803` · pith-train `788c85064dbaa35912a9092a5edf30a93671991b` · Delta-Matching `3cdfa31f5527b6e99f6b2c1a905d215142a29536`

- **FP8+DM profile** — Step 7 in job `1690804` recorded 7,371–7,416 → 17,247–18,707 GPU kernels and host launches per rank at CP2. Linear GEMMs fell from 9.25 to 4.77 s and attention fell from 4.77 to 3.81 s. Attention used 4,700 median kernels per FP8 rank and remained the largest non-GEMM cost. FP8 spent 1.20 s in GDN/conv, 0.54 s in the BF16 head/CE and 0.44 s in quantization and packing. Exposed FSDP fell from 440 to 315 ms and GPU idle rose from 31 to 59 ms.

- **Lower-memory ring recipe** — Job `1690046` used the same source commits and
  measured 1,850 → 2,626 tok/s/GPU (1.419×). The CP2 FP8 recipe recomputed all
  64 blocks and used 59.65 GiB allocated / 87.21 GiB reserved. The CP4 BF16
  recipe recomputed 48 blocks. The max BF16–FP8 gap was 0.1850 and the FP8
  repeats differed by up to 0.2300. The cause of that repeat spread is unresolved.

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

Across the 4K profiles, FP8 linear GEMM time fell by 34–44%. The vocabulary head,
GDN, and quantization still took a substantial share of the step. At 64K, attention
became one of the largest costs in both context exchanges. Profile the complete step
at the target sequence length and topology since those settings change which fusion
can save the most time.

### General FP8 training and Delta-Matching extensions

#### General FP8 training

- **Emit FP8 operands at the activation producer.** Combine pointwise work and
  quantization where they consume the same activation tile. Write the forward and
  weight-gradient layouts in one pass and share quantized inputs across projections.
  SwiGLU and the GDN gate already use this pattern. Extend it to residual and RMSNorm
  before linear projections and to the inverse-RMS reduction inside the GDN gate.
  Preserve BF16 rounding, FP8 codes, scale layouts, and FP32 weight-gradient accumulation.
  [Decoder stages](https://github.com/haok1402/pith-train/blob/788c85064dbaa35912a9092a5edf30a93671991b/pithtrain/models/qwen35.py#L159),
  [GDN gate projection](https://github.com/haok1402/pith-train/blob/788c85064dbaa35912a9092a5edf30a93671991b/pithtrain/operators/linear.py#L376),
  [scale layouts](https://github.com/haok1402/pith-train/blob/788c85064dbaa35912a9092a5edf30a93671991b/pithtrain/kernels/fp8_rowwise_blockwise_transpose.py#L8)
- **Make gathered weight layouts usable by GEMMs.** Consume the gathered forward
  layout directly where supported and combine transposition with packing for backward.
  Reuse packed operands and scales for the same weight version within the memory
  budget. Profile the recurring packing and exposed communication together when
  choosing how long to retain groups. Preserve the FP8 payload, scales, and shard padding.
  [FSDP gather hook](https://github.com/haok1402/pith-train/blob/788c85064dbaa35912a9092a5edf30a93671991b/pithtrain/modules/fp8_param_gather.py#L132)
- **Size the vocabulary head to the memory budget.** Tune chunk size jointly with
  microbatch size and FSDP retention. Chunking bounds logit workspace and can add a
  second projection in backward. Fuse the projection tiles with cross-entropy to
  reduce logit traffic while preserving BF16 rounding, loss semantics, and FP32
  weight gradients.
  [Chunked BF16 projection and loss](https://github.com/haok1402/pith-train/blob/788c85064dbaa35912a9092a5edf30a93671991b/pithtrain/operators/cross_entropy.py#L59)
- **Prioritize work that extends the step.** Use GPU idle and exposed communication
  alongside kernel and launch counts. When ring used more launches at 64K, the
  differences in GPU idle were smaller than the differences in attention time.
  Validate fusion gains with unprofiled throughput and measure the memory cost
  when choosing an exchange.

#### Delta-Matching extensions

Delta-Matching adds FP8 attention to these recipes. The producer and GQA fusions also
apply to other FP8 attention implementations. The matched backward prepass adds its
own opportunities.

- **Delta-Matching · Fuse attention input transforms with quantization.** Fold
  Q/K normalization and RoPE into the producers so intermediate tensors stay local
  to the kernel. Preserve the BF16 rounding boundary and the K centering reduction
  over the full context. For SM90 D256, match the E4M3 codes, FP32 scales over 64 Q
  or 32 K/V rows, and optional twins of the existing producer.
  [Qwen attention](https://github.com/haok1402/pith-train/blob/788c85064dbaa35912a9092a5edf30a93671991b/pithtrain/models/qwen35_moe.py#L288),
  [SM90 CP preparation](https://github.com/jet-ai-projects/delta-matching/blob/3cdfa31f5527b6e99f6b2c1a905d215142a29536/delta_matching/_cp_sm90.py#L51),
  [Q/K/V producer](https://github.com/jet-ai-projects/delta-matching/blob/3cdfa31f5527b6e99f6b2c1a905d215142a29536/delta_matching/producers.py#L358)
- **Delta-Matching · Quantize dO at its backward producer.** For gated attention,
  fuse the gate derivative that produces `dO` with its FP8 conversion. Keep the
  BF16 `dO` rounding boundary and the gate gradient. For SM90 D256, emit identical
  E4M3 dO, FP32 scales over 64 rows, and the optional pi-order twin.
  [Qwen attention gate](https://github.com/haok1402/pith-train/blob/788c85064dbaa35912a9092a5edf30a93671991b/pithtrain/models/qwen35_moe.py#L300),
  [dO producer](https://github.com/jet-ai-projects/delta-matching/blob/3cdfa31f5527b6e99f6b2c1a905d215142a29536/delta_matching/producers.py#L432)
- **Delta-Matching · Fold GQA gradients at the backward epilogue.** Reduce query
  heads sharing a KV head before writing dK/dV to avoid materializing per-query-head
  tensors. Preserve per-head BF16 rounding, ordered FP32 reduction, and final BF16
  rounding before the CP gradient ring. Validate bitwise across head ratios and
  causal and rectangular tiles. For SM90 D256, the missing end-to-end paths in these
  recipes cover 4:1 and 6:1 groups. Upstream's 4:1 standalone fold reads materialized
  per-head gradients, and the fork's `2702edd` covers 8:1 and 16:1.
  [Direct backward](https://github.com/jet-ai-projects/delta-matching/blob/3cdfa31f5527b6e99f6b2c1a905d215142a29536/delta_matching/attn.py#L110),
  [SM90 ring backward](https://github.com/jet-ai-projects/delta-matching/blob/3cdfa31f5527b6e99f6b2c1a905d215142a29536/delta_matching/_cp_sm90.py#L308)
- **Delta-Matching-specific · Fuse matched reductions and reuse KV across passes.**
  Accumulate each hop's numerator and mass directly into persistent FP32 row
  statistics. Preserve tile and hop order, masks, and clamped division. Across CP
  degrees, compare a second KV rotation with caching packets from the matched pass.
  Reuse E4M3 payloads and FP32 scales when the memory budget permits. Preserve the
  order of the two backward passes and require bitwise parity for the matched rows
  and BF16 outputs after the FP32 gradient ring.
  [Ring matched reduction](https://github.com/jet-ai-projects/delta-matching/blob/3cdfa31f5527b6e99f6b2c1a905d215142a29536/delta_matching/_cp_ring.py#L148),
  [SM90 ring backward passes](https://github.com/jet-ai-projects/delta-matching/blob/3cdfa31f5527b6e99f6b2c1a905d215142a29536/delta_matching/_cp_sm90.py#L148)
