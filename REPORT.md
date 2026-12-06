# Dense Qwen3.5 on H200

Both MFUs use the H200 BF16 dense peak of 0.99 PFLOP/s.
Peak memory is the maximum across ranks and the two runs for each precision.

## 4K pretraining

Global batch 64.

| Model | Seq / CP, BF16 → FP8 | GPUs, BF16 → FP8 | Recompute, BF16 → FP8 | BF16 tok/s/GPU · MFU · TFLOP/s/GPU | FP8+DM tok/s/GPU · MFU · TFLOP/s/GPU | Speedup | Max loss gap | Peak GiB alloc/res, BF16 → FP8 | pith-train commit | DM commit | Node(s) | Job |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4B | 4096 / 1 → 1 | 1×8 → 1×8 | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 9B | 4096 / 1 → 1 | 1×8 → 1×8 | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 27B | 4096 / 1 → 1 | 2×8 → 2×8 | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 0.8B | 4096 / 1 → 1 | 1×8 → 1×8 | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 2B | 4096 / 1 → 1 | 1×8 → 1×8 | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |

Winning settings

- **4B** — BF16 pending. FP8+DM pending.
- **9B** — BF16 pending. FP8+DM pending.
- **27B** — BF16 pending. FP8+DM pending.
- **0.8B** — BF16 pending. FP8+DM pending.
- **2B** — BF16 pending. FP8+DM pending.

What limits FP8+DM

- **4B** — pending.
- **9B** — pending.
- **27B** — pending.
- **0.8B** — pending.
- **2B** — pending.

## 64K context parallelism

Global batch 8.

| Model | Seq / CP, BF16 → FP8 | GPUs, BF16 → FP8 | Recompute, BF16 → FP8 | BF16 tok/s/GPU · MFU · TFLOP/s/GPU | FP8+DM tok/s/GPU · MFU · TFLOP/s/GPU | Speedup | Max loss gap | Peak GiB alloc/res, BF16 → FP8 | pith-train commit | DM commit | Node(s) | Job |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4B | 65536 / pending | 1×8 → 1×8 | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 9B | 65536 / pending | 1×8 → 1×8 | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 27B | 65536 / pending | 2×8 → 2×8 | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 0.8B | 65536 / pending | 1×8 → 1×8 | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 2B | 65536 / pending | 1×8 → 1×8 | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |

Winning settings

- **4B** — BF16 pending. FP8+DM pending.
- **9B** — BF16 pending. FP8+DM pending.
- **27B** — BF16 pending. FP8+DM pending.
- **0.8B** — BF16 pending. FP8+DM pending.
- **2B** — BF16 pending. FP8+DM pending.

What limits FP8+DM

- **4B** — pending.
- **9B** — pending.
- **27B** — pending.
- **0.8B** — pending.
- **2B** — pending.

## Fusion and quantization findings

Pending.
