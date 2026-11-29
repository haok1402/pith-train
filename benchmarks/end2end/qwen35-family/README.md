# Dense Qwen3.5 BF16 and FP8 on eight H200s

Use the released BF16 checkpoint for each model, the same WikiText-103 token shard as the
November 24 campaign, and CUDA 13.2. Every arm reloads the checkpoint and uses seed 1234,
sequence length 4,096, global batch 64 and FSDP2 on one node. FP8 uses the current PithTrain
blockwise linears, Delta-Matching attention, and FP32 weight-gradient path. The vocabulary
projection uses BF16. The benchmark runner restores the shared embedding and vocabulary
projection for 0.8B, 2B and 4B.

| Model | BF16 and matched FP8 | Tuned FP8 | Allocator | Timed updates |
|---|---|---|---|---|
| 0.8B | Microbatch 8, group 8, no recompute | Same | Expandable | 7–12 |
| 2B | Microbatch 8, group 8, no recompute | Group 12, 256 MiB shard cache | Default for BF16 and matched, expandable for tuned FP8 | 7–12 |
| 4B | Microbatch 4, group 16, no recompute | Same | Expandable | 7–12 |
| 9B | Microbatch 4, group 8, no recompute | Group 4 | Expandable | 7–12 |
| 27B | Microbatch 2, group 2, 12-block MLP-only tail | Microbatch 8, group 2, four-block MLP-only tail, both mixer replays, specialized MLP replay, 1 GiB shard cache | Expandable | 3–10 |

Run inside a single-node Slurm job. Point `QWEN35_TORCHRUN` at the verified environment and
optionally set `QWEN35_REVISION` to pin the checkout. Each output directory must be fresh.

```bash
runner=benchmarks/end2end/qwen35-family
bash "$runner/recipes.sh" "$size" matched "$model_dir" "$corpus_bin" "$matched_dir"
bash "$runner/recipes.sh" "$size" tuned "$model_dir" "$corpus_bin" "$tuned_dir"
python "$runner/summarize.py" "$matched_dir"
python "$runner/summarize.py" "$tuned_dir"
```

Use `27b stack` for the original six-arm order. Both FP8 recipes share the two BF16 controls.
For the smaller models each pair runs in BF16/FP8 and FP8/BF16 order, with its own BF16 controls.
`QWEN35_ARM_TIMEOUT` bounds each arm and defaults to 12 minutes. The runner checks that each
arm's sample-index and offset hashes match.

For follow-up jobs, prepare rank-local weights on a CPU allocation before requesting GPUs.
The packer streams the text tensors from the released checkpoint and checks every shard
against an independent safetensors read. Use a fresh directory on shared storage.

```bash
python "$runner/packed_weights.py" "$model_dir" "$packed_dir" --world-size 8
export QWEN35_PACKED_WEIGHTS="$packed_dir"
```

The GPU runner validates the packs against the stock FSDP copy plan and transfers one
contiguous buffer per rank. Prepare a separate one-rank pack for a one-GPU preflight.
Keep the checkpoint and pack in shared storage for the duration of the run.

Stage the exact launcher and source on the CPU allocation as well. Give every job a
fresh, immutable source directory and execute its copy of `recipes.sh`.

```bash
git archive "$revision" | tar -xf - -C "$staged_source"
git rev-parse "$revision^{commit}" > "$staged_source/.qwen35-revision"
export QWEN35_STAGED_SOURCE="$staged_source"
```

Throughput is the median of the two arm medians, and speedup is the median of the paired
ratios. The 27B runner uses the original convention of dividing tokens by median logged
step time. BF16 MFU uses Megatron's causal BSHD dense Gated DeltaNet FLOP estimate and
989.4 TFLOP/s per H200. Peak memory is the maximum across timed steps and ranks. The runner
reads each rank's PyTorch allocator counters outside the step timer, and the summary records
warmup and timed retries and compares the full loss and pre-clip gradient-norm traces.
