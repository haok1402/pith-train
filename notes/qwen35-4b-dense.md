# Dense Qwen3.5-4B BF16 on eight H200s

The recipe is stacked on PithTrain PR #152 head ee3329e. It extracts `text_config`, drops the empty `mlp_only_layers` field, and selects `Qwen3_5ForCausalLM` as in the 9B example. The trained tower has 32 layers, including 24 Gated DeltaNet and eight gated full-attention layers, hidden width 2,560, SwiGLU width 9,216, and a 248,320-token vocabulary. The input embedding and output projection share one trainable matrix. [Published Qwen3.5-4B config](https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/config.json)

PithTrain's 426 unique tensors match the published text checkpoint's names and shapes. Megatron packs some projections together, yielding 306 tensors and the same **4,205,751,296** trainable parameters. The Megatron causal BSHD estimator gives **26.340753408 GFLOP/token** at sequence length 4,096, including the output projection. MFU uses 989.4 TFLOP/s per H200.

Both trainers use BF16 compute, FP32 master weights, FP32 gradient reduction, FP32 AdamW moments, learning rate `1e-5`, weight decay 0.1, clipping at 1.0, sequence length 4,096, and global batch 64. The allocation has PP1, DP8, CP1, and EP1. Each trainer uses its own seeded initialization, synthetic token generator, and kernels. PithTrain shards the shared embedding with the root, so that weight's autograd contributions use BF16 before FP32 reduction. Megatron uses the measured 9B setup with Megatron Core `core_v0.20.0` at `685fb8bd970185e9ac3283fe32a5d6667bf4b268`, Transformer Engine 2.21.0, fused TE cross-entropy, a 40M-element communication bucket, and fused weight-gradient accumulation. Its optimizer-only strategy is `optim` with parameter-gather overlap. Full sharding uses `optim_grads_params`. Both use PyTorch 2.15.0+cu132, CUDA 13.2, and the default CUDA allocator.

## Paired results

The PithTrain benchmark runs 12 updates. All four headline runs shared one allocation and the same eight H200s. The first pair ran PithTrain then Megatron. The second ran Megatron then PithTrain. Throughput and step time average the two medians over steps 7–12. Peak allocated and reserved memory use the maxima over that window, ranks and repeats. Retry counts are maxima per rank over steps 1–6 and 7–12. [PithTrain benchmark](../benchmarks/end2end/qwen3.5-4b-seq4096-bf16/h200-1n8g/pp1-dp8-cp1-ep1/script.py)

| Trainer | Recipe | Tok/s/GPU in run order | Mean tok/s/GPU | MFU | Step s | Peak allocated / reserved GiB | Retries warm / timed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PithTrain | ZeRO-1, MB4, group 4 | 18,667 / 18,578 | 18,622 | 49.58% | 1.760 | 113.31 / 124.52 | 0 / 0 |
| Megatron-FSDP | optim, MB4 | 17,973 / 17,987 | 17,980 | 47.87% | 1.823 | 110.20 / 117.25 | 0 / 0 |

PithTrain's mean throughput was +3.57% relative to Megatron. Both averages use the trainers' logged step times. All four runs had zero setup retries.
Both trainers found retry-free configurations without activation recomputation.

## Tuning sweep

| Trainer | Recipe | Tok/s/GPU | Peak allocated / reserved GiB | Retries warm / timed | Wall s |
| --- | --- | ---: | ---: | ---: | ---: |
| PithTrain | ZeRO-1, MB4, group 4 | 18,867 | 113.31 / 124.52 | 0 / 0 | 180.8 |
| Megatron-FSDP | optim, MB4 | 18,081 | 110.20 / 117.25 | 0 / 0 | 193.9 |
| PithTrain | Full shard, MB4, group 4 | 17,821 | 93.69 / 104.55 | 0 / 0 | 75.2 |
| Megatron-FSDP | optim_grads_params, MB4 | 17,325 | 93.14 / 103.03 | 0 / 0 | 90.7 |
| PithTrain | ZeRO-1, MB2, group 4 | 18,581 | 72.01 / 79.57 | 0 / 0 | 87.7 |
| Megatron-FSDP | optim, MB2 | 17,928 | 70.57 / 76.39 | 0 / 0 | 95.4 |
| PithTrain | Full shard, MB2, group 4 | 16,438 | 52.40 / 58.96 | 0 / 0 | 73.4 |
| Megatron-FSDP | optim_grads_params, MB2 | 16,338 | 53.52 / 58.44 | 0 / 0 | 91.6 |
| PithTrain | ZeRO-1, MB1, group 4 | 17,950 | 51.38 / 58.27 | 0 / 0 | 72.6 |
| Megatron-FSDP | optim, MB1 | 17,227 | 50.74 / 53.29 | 0 / 0 | 100.4 |
| PithTrain | Full shard, MB1, group 4 | 14,394 | 31.78 / 40.85 | 0 / 0 | 78.2 |
| Megatron-FSDP | optim_grads_params, MB1 | 14,585 | 33.69 / 38.87 | 0 / 0 | 99.2 |
| PithTrain | ZeRO-1, MB8, group 4 | CUDA OOM | — | — | 58.6 |
| Megatron-FSDP | optim, MB8 | CUDA OOM | — | — | 73.8 |
| PithTrain | Full shard, MB8, group 4 | CUDA OOM | — | — | 40.6 |
| Megatron-FSDP | optim_grads_params, MB8 | CUDA OOM | — | — | 68.7 |
| PithTrain | ZeRO-1, MB4, group 1 | 18,726 | 113.30 / 123.50 | 0 / 0 | 69.3 |
| PithTrain | ZeRO-1, MB4, group 2 | 18,747 | 113.31 / 123.62 | 0 / 0 | 70.2 |
| PithTrain | ZeRO-1, MB4, group 8 | 18,765 | 113.30 / 126.12 | 0 / 0 | 73.2 |
| PithTrain | ZeRO-1, MB4, group 16 | 18,727 | 113.30 / 129.66 | 0 / 0 | 73.6 |
| PithTrain | Full shard, MB4, group 1 | 17,759 | 93.06 / 103.08 | 0 / 0 | 72.9 |
| PithTrain | Full shard, MB4, group 2 | 17,804 | 93.28 / 103.69 | 0 / 0 | 74.2 |
| PithTrain | Full shard, MB4, group 8 | 17,878 | 94.53 / 108.16 | 0 / 0 | 73.7 |
| PithTrain | Full shard, MB4, group 16 | 17,849 | 96.19 / 108.22 | 0 / 0 | 72.4 |
| PithTrain | Full shard, MB2, group 8 | 16,413 | 53.24 / 61.22 | 0 / 0 | 75.9 |

On the sweep node, the matched MB4 optimizer-only screen reached 18,867 tok/s/GPU for PithTrain and 18,081 for Megatron. The completed PithTrain repeat before the Megatron timeout reached 18,708 tok/s/GPU. All three were retry-free.

## Reduced-gradient check

The two deterministic PithTrain audit arms used micro-batch 1, one micro-batch per rank, group size 4, identical seeded shards, sequence length 4,096 and rank-specific token masking. Full sharding used immediate synchronization. ZeRO-1 retained gathered weights after forward and deferred synchronization to the last micro-batch. Each arm performed one reduce-scatter per FSDP group. SHA-256 digests of the FP32 gradients after reduction and normalization, before clipping, matched for **3,408 of 3,408 shards** across eight ranks. Logit fingerprints matched on all eight ranks.

## Allocation and startup

Job **1559565** ran on pool1-00927 under short QoS. Slurm released all eight H200s at **2026-12-02 23:38:49 PST** after **42m02s**. The sweep and parity check completed. The job stopped when the first final Megatron arm hit its 155s timeout. Rank 0 spent 106.9s importing and reached step 1 at 153.3s, leaving too little time for training.

Slurm's estimate for the pinned retry, job 1561530, was about four hours. It was cancelled before allocation. CPU job 1561586 checked both launch paths, the four ABBA commands and the staged inputs. Job **1561615** then ran the complete ABBA comparison on **pool1-00193**, with 64 CPUs, 80 GiB host RAM and an 18-minute limit. The Megatron arms each allowed 270s, including 135s for imports, 58s for setup, 52s for 12 updates and 25s for teardown and margin. Each PithTrain arm allowed 230s for the cold startup, staged shard load, device warmup and 12 updates. Slurm released all eight GPUs at **2026-12-03 00:02:01 PST** after **8m50s**.

| First launch | Imports s | Setup after imports s | First update s | Arm wall s | Sustained ≥20% s from arm start |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sweep PithTrain | 85.6 | 7.6 | 54.7 | 180.8 | 149.5 |
| Sweep Megatron-FSDP | 98.2 | 48.9 | 17.1 | 193.9 | 149.9 |
| ABBA PithTrain 1 | 88.2 | 7.5 | 42.4 | 167.5 | 140.2 |
| ABBA Megatron 1 | 101.4 | 47.3 | 17.5 | 195.8 | 162.6 |
| ABBA Megatron 2 | 22.3 | 26.0 | 12.4 | 87.8 | 49.2 |
| ABBA PithTrain 2 | 17.5 | 5.0 | 21.9 | 70.6 | 45.5 |

Phase times are medians across ranks. The first PithTrain arm overlapped the 22.1s rank-0 shard read with imports. Megatron's distributed initialization took 15.7s, followed by 28.0s before model setup, including fusion warmup. Model and optimizer setup took 2.4s. Dataset setup took 0.1s.

- PithTrain warm arms had median imports of 17.7s and post-import setup of 5.3s. Successful warm arms took 69.3–87.7s wall time.
- Megatron-FSDP warm arms had median imports of 23.4s and post-import setup of 28.2s. Successful warm arms took 87.8–100.4s wall time.
- The two parity arms spent 19.8s and 17.5s importing, then 5.0s and 4.6s in setup. Gradient copies and hashes together took 1.52s and 1.54s per rank. CPU job 1560286 measured 1.18s for hashing one prefaulted 2.10 GB rank inventory.

All eight GPUs first sustained ≥20% for three consecutive 500 ms sweeps **150.0s** after wrapper startup, about **156s** after Slurm allocation. All eight sampled at 0% together for **25.26 min**. Summing across devices gives **235.92 idle GPU-min**. Samples include launch and teardown.

The ABBA host memory peak was 52.48 GiB. Its first sustained ≥20% period across all eight GPUs began 140.6s after wrapper startup. The ABBA allocation sampled all eight at 0% together for **5.84 min** and accumulated **52.13 idle GPU-min**. Per-GPU totals are shown by allocation.

| Job | GPU | Sampled min | At 0% min | Above 0% min | At least 20% min | Peak device MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1559565 | 0 | 41.82 | 29.48 | 12.34 | 10.14 | 142,982 |
| 1559565 | 1 | 41.82 | 29.57 | 12.25 | 10.10 | 142,982 |
| 1559565 | 2 | 41.83 | 29.41 | 12.42 | 10.22 | 143,142 |
| 1559565 | 3 | 41.83 | 29.53 | 12.30 | 10.16 | 142,982 |
| 1559565 | 4 | 41.83 | 29.67 | 12.16 | 10.03 | 142,982 |
| 1559565 | 5 | 41.83 | 29.51 | 12.31 | 10.15 | 142,982 |
| 1559565 | 6 | 41.83 | 29.52 | 12.31 | 10.18 | 142,982 |
| 1559565 | 7 | 41.83 | 29.38 | 12.44 | 10.16 | 142,982 |
| 1561615 | 0 | 8.70 | 6.53 | 2.17 | 1.83 | 130,692 |
| 1561615 | 1 | 8.70 | 6.55 | 2.15 | 1.85 | 130,692 |
| 1561615 | 2 | 8.70 | 6.48 | 2.22 | 1.77 | 130,692 |
| 1561615 | 3 | 8.70 | 6.47 | 2.23 | 1.84 | 130,692 |
| 1561615 | 4 | 8.70 | 6.58 | 2.12 | 1.84 | 130,692 |
| 1561615 | 5 | 8.70 | 6.53 | 2.17 | 1.87 | 130,692 |
| 1561615 | 6 | 8.70 | 6.52 | 2.18 | 1.83 | 130,692 |
| 1561615 | 7 | 8.70 | 6.49 | 2.21 | 1.86 | 130,692 |

CPU job `1559208` compiled and imported PithTrain, checked the tied FSDP forward and backward, and staged 16,823,005,184 bytes of seeded FP32 shards. Megatron preflight `1559226` stalled during Python startup after the dataset build check and bytecode staging. Its logs could not identify the blocking call. After that job stopped, retry `1559310` imported the staged native modules and validated all eight Megatron argument sets. GPU submission `1559319` was cancelled before allocation. Job `1559415` stopped on a missing launcher argument and released all eight GPUs after seven seconds with zero GPU work. CPU launch check `1559539` then validated both launch paths, argument propagation, and the distinction between shared failures and candidate CUDA OOMs. CPU job `1561369` passed Ruff and verified the committed benchmark defaults against the selected arm. Future submissions retain the CPU launcher check.

The runner reused prebuilt dependencies, Python bytecode and shared compiled-kernel caches. Fresh CUDA workers kept allocator state independent. The initial 68-minute bound covered 30 core launches plus conditional tuning with a 12-minute repeat reserve. The limit was reduced to 54 minutes after the micro-batch sweep and ZeRO-1 group sweep. At most ten launches remained at that point, and successful warm arms had taken 69–100 seconds. The cap was reduced again to 51 minutes once the four repeats began. The allocation used 64 CPUs and 112 GiB of host RAM. The measured host memory peak was 54.84 GiB. The runner proceeded to another candidate only after successful completion or a CUDA OOM during a verified training step. Slurm warned that the account is approaching its stale-data submission threshold.
