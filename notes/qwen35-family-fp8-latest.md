# Qwen3.5 dense family on the final FP8 stack

This run used PithTrain `afa89c8` on eight H200s per comparison. The benchmark
recipes and runner are in this branch. They use the released BF16 text weights,
the same WikiText-103 shard and sample order, seed 1234, sequence length 4,096,
global batch 64, and the November 24 microbatch, FSDP group, checkpoint, cache,
and allocator settings. The sample index and offset hashes matched the reference.
[November 24 results](https://github.com/haok1402/pith-train/blob/d6c717d/notes/qwen35-family-fp8.md)

Each comparison runs in both BF16/FP8 orders. The 0.8B through 9B timing
window is updates 7–12. The 27B six-arm stack times updates 3–10 and shares
its BF16 controls between the matched and tuned variants. Rates are medians
of the two arm medians. Speedups are medians of the two paired ratios.
BF16 MFU uses the same Megatron FLOP estimate and 989.4 TFLOP/s per H200.
[Runner and recipes](../benchmarks/end2end/qwen35-family/README.md)

## Throughput

Each rate, MFU, and speedup cell gives the latest result followed by November 24.
Throughput uses tokens per second per GPU.

| Model | BF16 rate | BF16 MFU | FP8 matched rate | FP8 tuned rate | Matched speedup | Tuned speedup | Rate change BF16 / matched / tuned | Latest jobs |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 0.8B | 73,247 / 73,402 | 36.49% / 36.57% | 87,041 / 88,794 | 84,932 / 88,365 | 1.189× / 1.210× | 1.138× / 1.192× | -0.21% / -1.97% / -3.88% | `1448143` |
| 2B | 40,668 / 40,245 | 48.11% / 47.61% | 52,156 / 51,643 | 51,570 / 51,594 | 1.282× / 1.283× | 1.269× / 1.280× | +1.05% / +0.99% / -0.05% | `1447833`, `1448103` |
| 4B | 17,627 / 17,640 | 46.93% / 46.96% | 23,170 / 23,367 | 23,102 / 23,345 | 1.315× / 1.325× | 1.317× / 1.325× | -0.07% / -0.84% / -1.04% | `1448146` |
| 9B | 10,427 / 10,383 | 51.35% / 51.13% | 14,685 / 14,653 | 14,437 / 14,594 | 1.408× / 1.411× | 1.404× / 1.409× | +0.42% / +0.22% / -1.08% | `1447831`, `1448105` |
| 27B | 2,872 / 2,851 | 45.60% / 45.26% | 3,562 / 3,568 | 4,124 / 4,143 | 1.240× / 1.252× | 1.436× / 1.453× | +0.76% / -0.15% / -0.47% | `1448148` |

The 4B FP8 rates were about 1% lower on both recipes. The first latest job
measured 23,252 tok/s/GPU on matched FP8, and the replacement measured
23,170, a 0.35% cross-job spread. Operator-level attribution for this
small shift remains open.

The 9B tuned FP8 rate was 1.08% lower. Its paired BF16 control was 0.71%
lower, and the paired speedup fell by 0.37%, within the 0.93% spread of
the two latest order-specific speedups. On 27B the BF16 control gained
0.76%, while both FP8 rates moved by less than half a percent.

## Memory and loss

Memory cells use BF16 / matched / tuned order and list latest followed by
November 24. Peak memory is the maximum over timed updates and ranks. Retry
counts sum the per-update maximum across ranks and take the worse repeat.
Loss deltas compare each FP8 arm against its paired BF16 trace across every
update, including warmup. Every reported loss and pre-clip gradient norm was finite.

| Model | Allocated GiB latest (Nov 24) | Reserved GiB latest (Nov 24) | Latest retries warmup and timed | Maximum loss Δ matched / tuned latest (Nov 24) |
|---|---|---|---|---|
| 0.8B | 77.25 / 72.52 / 72.52 (77.25 / 72.52 / 72.52) | 78.34 / 73.58 / 73.58 (78.34 / 73.58 / 73.58) | 0 / 0 / 0 and 0 / 0 / 0 | 0.0280 / 0.0280 (0.0280 / 0.0280) |
| 2B | 98.41 / 91.20 / 91.52 (98.41 / 91.20 / 91.52) | 101.50 / 94.53 / 94.45 (101.50 / 94.53 / 94.45) | 0 / 0 / 0 and 0 / 0 / 0 | 0.0085 / 0.0085 (0.0084 / 0.0085) |
| 4B | 99.80 / 91.79 / 91.79 (99.80 / 91.79 / 91.79) | 105.72 / 96.00 / 96.00 (105.72 / 96.00 / 96.00) | 0 / 0 / 0 and 0 / 0 / 0 | 0.0083 / 0.0075 (0.0077 / 0.0074) |
| 9B | 123.71 / 113.96 / 112.00 (123.71 / 113.96 / 112.00) | 132.72 / 118.76 / 116.42 (132.46 / 118.76 / 116.42) | 0 / 0 / 0 and 0 / 0 / 0 | 0.0257 / 0.0257 (0.0257 / 0.0257) |
| 27B | 125.27 / 83.62 / 113.31 (125.27 / 83.62 / 113.31) | 129.60 / 88.68 / 131.90 (129.60 / 88.68 / 131.90) | 0 / 0 / 0 and 0 / 0 / 0 | 0.0314 / 0.0316 (0.0314 / 0.0316) |

Both 27B BF16 controls started at loss 1.9209 and finished at 1.7367 and
1.7368. Both matched FP8 arms finished at 1.7406, and both tuned arms
finished at 1.7409.

The largest relative pre-clip norm gap among the 0.8B–9B arms was in the
second 9B matched order at update 2. Its FP8 norm was 2.2746 and its BF16
control was 1.5481. The first-update norms were 63.7398 and 59.6902,
respectively, and the maximum cross-entropy difference remained 0.0257.

## Run provenance and resource use

The initial 9B job completed its four matched arms. A live launcher edit
interrupted it before tuned. The matched arms passed the original sample hash
and update-count checks. Its missing tuned pair ran on a separate node with
both BF16 controls local to that pair. Two 2B tuned arms that launched during
the edit window were rerun on the original 2B node. The reported 0.8B, 4B,
and 27B timings use full replacement jobs, with all compared arms together
on one node for each model. The original logs were preserved.

Each follow-up used a CPU-staged source archive and a rank-local checkpoint
pack. The CPU packer verified each row slice against safetensors. The packed
loader verified the same FSDP copy plan at launch and bulk-copied each rank's
buffer. Job `1448007` verified BF16 and FP8 loss and gradient norms on one
H200 against the original smoke. The job released after 2:09 with 4.31 GiB
peak host RSS. Each eight-GPU job below verified 11 launcher and dependency
hashes against its own pinned copy. Two initial launch checks failed on
a byte mismatch in line one of the Slurm spool script. The retried Slurm
commands ran the pinned workspace script directly. Five superseded requests
were cancelled while pending and incurred zero allocation time.

The original jobs inherited Slurm's 28 CPUs per GPU. Follow-ups requested
64 CPUs, eight GPUs, and measured RAM and wall limits. At global batch 64
the 0.8B and 2B recipes execute one microbatch of eight per rank. Changing
the rank count changes the per-rank microbatch count and FSDP work.

The table shows the first arm in each follow-up. Setup includes process
startup and distributed initialization. The first update includes JIT and
warmup. Handoff measures the last update of one arm through launch of the
next. Some follow-ups used different nodes, so loader times describe the
observed runs. Release timestamps are Slurm accounting times in Pacific time.

| Model | Original first weight load | Packed first weight load | Packed first setup / update | Handoff | Original release | Follow-up release |
|---|---:|---:|---:|---:|---|---|
| 0.8B | 3.3s | 0.5s | 54.5s / 29.1s | 6–7s | 18:54:15 | 19:16:10 |
| 2B | 9.8s | 1.4s | 39.6s / 43.5s | 7s | 18:54:13 | 19:06:17 |
| 4B | 18.2s | 2.3s | 52.7s / 31.1s | 6–8s | 18:56:46 | 19:18:58 |
| 9B | 52.2s | 4.2s | 64.8s / 34.9s | 8–9s | 18:52:20 | 19:11:52 |
| 27B | 178.6s | 9.6s | 53.4s / 41.4s | 6–9s | 19:04:30 | 19:24:25 |

### 0.8B timing phases

The six timed updates in each 0.8B arm take only a few seconds. CUDA and
distributed initialization and first-use compilation account for most of
the unmeasured time. Source staging, checkpoint slicing, and slice
verification ran on CPU before the allocation.

| Arm | Setup | Packed load | First update with JIT | Timed updates 7–12 |
|---|---:|---:|---:|---:|
| `matched/01-bf16` | 54.5s | 0.5s | 29.1s | 2.7s |
| `matched/02-fp8` | 23.8s | 0.2s | 39.2s | 2.2s |
| `matched/03-fp8` | 22.8s | 0.2s | 38.2s | 2.3s |
| `matched/04-bf16` | 23.9s | 0.1s | 21.9s | 2.6s |
| `tuned/01-bf16` | 22.9s | 0.1s | 22.9s | 2.6s |
| `tuned/02-fp8` | 23.8s | 0.2s | 39.4s | 2.3s |
| `tuned/03-fp8` | 23.9s | 0.1s | 38.8s | 2.3s |
| `tuned/04-bf16` | 23.9s | 0.1s | 22.0s | 2.6s |

### 0.8B FP8 diagnostic

The full 0.8B run measured a 3.88% tuned FP8 drop against November 24.
Its four FP8 arms used the same recipe and spanned 84,213–89,369
tok/s/GPU. Job `1448360` interleaved the November 24 code `5c67803`,
the final stack, and the final stack with only the main-gradient guard
reverted in a diagnostic copy. All six arms used the same node, rank
count, input packs, allocator, and timing window.

The two-order medians were 85,154 tok/s/GPU for November 24,
87,931 for the final stack, and 85,441 with the guard reverted.
The final stack was 3.26% faster in this comparison. November 24's two
repeats spanned 81,443–88,865 tok/s/GPU, enough to cover the original
3.88% gap. Reverting the guard lowered the median on this node. The
November 24 and final-stack loss and norm traces matched at logged
precision for all 12 updates. The diagnostic revert's largest loss difference was 0.0012.
The exact source of the arm-to-arm throughput variation remains open.
The sampled high-utilization intervals had the power cap active across
all three variants.

The one-GPU diagnostic preflight `1448316` released at 19:25:42 PT.
CPU staging prepared the weights and 457 bytecode files for each
diagnostic launch. The jobs reused the existing TorchInductor, Triton,
and DeepGEMM cache directories. Native CuTe compilation still runs
during first-use warmup. The staged source and bytecode hashes were
verified after the diagnostic.

| Arm | Import and init | Pack load | First update with JIT | Updates 2–6 | Timed updates 7–12 | Tok/s/GPU | Handoff or release |
|---|---:|---:|---:|---:|---:|---:|---:|
| `01-nov24` | 50.6s | 0.4s | 39.6s | 4.4s | 2.4s | 81,443 | 8s |
| `02-latest` | 22.8s | 0.2s | 38.6s | 4.7s | 2.2s | 87,845 | 6s |
| `03-pre-grad-guard` | 23.9s | 0.1s | 39.0s | 4.3s | 2.3s | 84,654 | 7s |
| `04-pre-grad-guard` | 23.9s | 0.1s | 38.9s | 4.2s | 2.3s | 86,228 | 7s |
| `05-latest` | 22.9s | 0.1s | 38.6s | 4.5s | 2.2s | 88,018 | 6s |
| `06-nov24` | 23.8s | 0.2s | 35.3s | 4.3s | 2.2s | 88,865 | 8s |

The allocation released at 19:35:18 PT after 8:36.
