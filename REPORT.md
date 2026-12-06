# Dense Qwen3.5 on H200

Both MFUs use the H200 BF16 dense peak of 0.99 PFLOP/s.
Peak memory is the maximum across ranks and the two runs for each precision.

## 4K pretraining

Global batch 64.

| Model | Seq / CP, BF16 → FP8 | GPUs, BF16 → FP8 | Recompute, BF16 → FP8 | BF16 tok/s/GPU · MFU · TFLOP/s/GPU | FP8+DM tok/s/GPU · MFU · TFLOP/s/GPU | Speedup | Max loss gap | Peak GiB alloc/res, BF16 → FP8 | pith-train commit | DM commit | Job |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4B | 4096 / 1 → 1 | 1×8 → 1×8 | none → none | 18,559 · 49.4% · 488.9 | 23,126 · 61.5% · 609.2 | 1.246× | 0.0117 | 112.12/128.60 → 104.26/114.25 | `5cdbabf7143f17c4203dbb0d35eb6adc875d81e2` | `3cdfa31f5527b6e99f6b2c1a905d215142a29536` | 1689272 |
| 9B | 4096 / 1 → 1 | 1×8 → 1×8 | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 27B | 4096 / 1 → 1 | 2×8 → 2×8 | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 0.8B | 4096 / 1 → 1 | 1×8 → 1×8 | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 2B | 4096 / 1 → 1 | 1×8 → 1×8 | pending | pending | pending | pending | pending | pending | pending | pending | pending |

Winning settings

- **4B** — BF16 CP1, microbatch 4, 16-layer FSDP groups, retain decoder groups, recompute none, unchunked head. FP8+DM CP1, microbatch 4, 8-layer FSDP groups, retain decoder groups, recompute none, unchunked head.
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

| Model | Seq / CP, BF16 → FP8 | GPUs, BF16 → FP8 | Recompute, BF16 → FP8 | BF16 tok/s/GPU · MFU · TFLOP/s/GPU | FP8+DM tok/s/GPU · MFU · TFLOP/s/GPU | Speedup | Max loss gap | Peak GiB alloc/res, BF16 → FP8 | pith-train commit | DM commit | Job |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4B | 65536 / pending | 1×8 → 1×8 | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 9B | 65536 / pending | 1×8 → 1×8 | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 27B | 65536 / pending | 2×8 → 2×8 | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 0.8B | 65536 / pending | 1×8 → 1×8 | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 2B | 65536 / pending | 1×8 → 1×8 | pending | pending | pending | pending | pending | pending | pending | pending | pending |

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
