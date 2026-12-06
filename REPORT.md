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

Pending.

## 64K context parallelism

65,536 tokens per sequence. Global batch 8.

FP8+DM ring exchanges FP8 KV. FP8+DM head exchanges BF16 Q/K/V before local Delta-Matching attention.

### 0.8B

#### Ring exchange

Pending.

#### Head exchange

Pending.

### 2B

#### Ring exchange

Pending.

#### Head exchange

Pending.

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

Pending.

#### Head exchange

Pending.

## Fusion and quantization findings

### General FP8 training

- **Fuse activation producers with FP8 quantization.** Emit E4M3 activations and native
  UE8M0 scales from SwiGLU and the Gated DeltaNet output gate. Share the quantized input
  across projections that consume the same activation. Keep FP32 weight-gradient accumulation.
- **Fuse FSDP gather packing, transposition, and scale layout.** Consume rank-major gathered
  weight slices directly and write both GEMM-ready orientations. Reuse native packed scales while
  the weight version is unchanged. The 4B 4K trace shows no standalone scale-layout kernels.
- **Keep the BF16 vocabulary head and cross-entropy on a bounded workspace.** Chunk the head at
  64K. A fused projection and loss path should preserve the BF16 projection and the existing
  cross-entropy and FP32 gradient-accumulation semantics while reducing logit traffic.
- **Use GPU idle to prioritize launch reductions.** The 9B 64K ring trace has a much larger
  FP8 launch count, with 17 ms of idle overlapping launch calls. GEMMs, attention and exposed
  communication account for more of that step.

### Delta-Matching extensions

- **Delta-Matching · Q/K normalization and RoPE into INT-scale FP8 producers.** Fuse Q/K RMSNorm
  and 64-channel partial RoPE with D256 E4M3 quantization for BSHD inputs. Emit identical codes
  and FP32 per-32-token scales, preserving the existing BF16 rounding, global per-head K center
  and Q scale. Reference the staged Qwen attention and Delta-Matching `quant_qkv`.
- **Delta-Matching · Output-gate backward into dO quantization.** Consume the BF16 projection
  gradient and gate, produce D256 E4M3 dO with FP32 per-32-token scales, and preserve the BF16
  gate gradient and the dO rounding boundary. Reference gate backward followed by
  `quant_do_delta`.
- **Delta-Matching · Native packed KV scales throughout the ring.** Let SM100 D256 pass0, KV2
  and dQ consume the alternating K/V UE8M0 words already emitted by `quant_qkv`. For BSHD
  tensors with B=1, Hkv=4 and K/V panels of 4,096–32,768 tokens, accept the int32
  `[B, Hkv, L/64]` words alongside the E4M3 payload. Require bitwise agreement with
  `unpack_kv_scales` followed by the current kernels, including matched delta and BF16
  gradients. KV2 already folds 4:1 and 6:1 GQA gradients in-kernel.
