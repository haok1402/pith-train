# Matched-recipe dense Qwen3.5 on GB200

FP8+Delta-Matching throughput relative to BF16 with the same training recipe in each pair.

| Model | 4K | 64K ring | 64K head |
| --- | ---: | ---: | ---: |
| 0.8B | Pending | 1.151× | 1.203× |
| 2B | 1.224× | 1.220× | 1.255× |
| 4B | 1.320× | Pending | Pending |
| 9B | 1.371× | 1.308× | 1.348× |
| 27B | Pending | Pending | Pending |

Each pair starts from the BF16 recipe in [the tuned report](REPORT.md). GPU count, input
sequence and global batch, microbatch size, context exchange, FSDP grouping and retention,
LM-head chunking, optimizer placement, CUDA graph policy, and decoder checkpointing are held
fixed within a pair. The precision switch selects the linear and attention kernels and
the eligible weight gather dtype. All pairs use zero decoder checkpointing. The Delta-Matching revision is
`3cdfa31f5527b6e99f6b2c1a905d215142a29536`.

Throughput is the mean of two arm medians over steps 7–12, using the BF16, FP8, FP8, BF16
order on the same GPUs. The timed steps exclude compilation and graph capture. Memory is
peak reserved GiB per GPU. Results from the tuned report are reused where the recipes
already match.

## 4K pretraining

All runs use CP1 and a global batch of 64 sequences.

### 0.8B

4 GPUs, microbatch 16, 8-layer FSDP groups kept gathered, unchunked LM head, GDN CUDA
graphs off.

### 2B

**1.224×** · 86,317 → 105,639 tokens/s/GPU · 130.53 → 123.07 GiB reserved.

4 GPUs, microbatch 8, 12-layer FSDP groups kept gathered, unchunked LM head.

Run `9680459` · pith-train `1a9d2311bc46487ac7b93fd0f39681fe0f6610b0`

### 4B

**1.320×** · 36,957 → 48,786 tokens/s/GPU · 136.93 → 139.52 GiB reserved.

4 GPUs, microbatch 4, 8-layer FSDP groups kept gathered, unchunked LM head.

Run `9689275` · pith-train `626ec71c32c07a52d34ffd58bd8444f5ee85b9ef`

### 9B

**1.371×** · 21,641 → 29,670 tokens/s/GPU · 148.02 → 145.43 GiB reserved.

4 GPUs, microbatch 2, 8-layer FSDP groups kept gathered, unchunked LM head.

Run `9673891` · pith-train `9a59cebd537d7538de45ee75b3634585d8d21a7c`

### 27B

8 GPUs, microbatch 2, 2-layer FSDP groups resharded after forward, 2,048-token LM-head
chunks, host-resident AdamW moments between steps.

## 64K context parallelism

All runs use microbatch 1 and a global batch of 8 sequences.

### 0.8B

4 GPUs, CP2, 8-layer FSDP groups kept gathered, 16,384-token LM-head chunks.

#### Ring exchange

**1.151×** · 75,372 → 86,742 tokens/s/GPU · 104.98 → 102.23 GiB reserved.

Run `9680668` · pith-train `1a9d2311bc46487ac7b93fd0f39681fe0f6610b0`

#### Head exchange

**1.203×** · 75,465 → 90,818 tokens/s/GPU · 107.25 → 101.35 GiB reserved.

Run `9681864` · pith-train `1a9d2311bc46487ac7b93fd0f39681fe0f6610b0`

### 2B

4 GPUs, CP2, 8-layer FSDP groups kept gathered, 4,096-token LM-head chunks.

#### Ring exchange

**1.220×** · 52,003 → 63,465 tokens/s/GPU · 112.41 → 109.22 GiB reserved.

Run `9680666` · pith-train `1a9d2311bc46487ac7b93fd0f39681fe0f6610b0`

#### Head exchange

**1.255×** · 53,731 → 67,447 tokens/s/GPU · 112.99 → 111.69 GiB reserved.

Run `9681544` · pith-train `1a9d2311bc46487ac7b93fd0f39681fe0f6610b0`

### 4B

4 GPUs, CP4, 8-layer FSDP groups kept gathered, 4,096-token LM-head chunks.

#### Ring exchange

Pending.

#### Head exchange

Pending.

### 9B

4 GPUs, CP4, 4-layer FSDP groups resharded after forward, final 8 layers
kept gathered, forward prefetch, 4,096-token LM-head chunks.

#### Ring exchange

**1.308×** · 15,228 → 19,912 tokens/s/GPU · 157.99 → 143.26 GiB reserved.

Run `9674903` · pith-train `49d577c5e4f58f5f9ecd720dfdad78f65cb005f6`

#### Head exchange

**1.348×** · 15,429 → 20,805 tokens/s/GPU · 153.30 → 142.31 GiB reserved.

Run `9674774` · pith-train `49d577c5e4f58f5f9ecd720dfdad78f65cb005f6`

### 27B

8 GPUs, CP8, 1-layer FSDP groups resharded after forward, 512-token LM-head
chunks, host-resident AdamW moments between steps.

Head exchange also keeps saved BF16 SwiGLU activations from the first six decoder layers
in pinned host memory in both precisions. The FP8 kernel saves its quantized intermediate
on GPU.

#### Ring exchange

Pending.

#### Head exchange

Pending.
