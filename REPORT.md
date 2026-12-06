# Dense Qwen3.5 on GB200

MFU uses the 2.5 PFLOP/s dense BF16 peak for both precisions.

## 4K pretraining

| Model | Seq / CP | GPUs BF16 → FP8 | Recompute BF16 → FP8 | BF16 tok/s/GPU · MFU · TFLOP/s/GPU | FP8+DM tok/s/GPU · MFU · TFLOP/s/GPU | Speedup | Max loss gap | Peak GiB alloc/res, BF16 → FP8 | pith-train commit | DM commit | Node | Job |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4B | 4096 / 1 | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 9B | 4096 / 1 | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 27B | 4096 / 1 | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 0.8B | 4096 / 1 | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 2B | 4096 / 1 | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |

### Winning settings and profile limits

- **4B** • BF16 pending • FP8+DM pending • Profile pending
- **9B** • BF16 pending • FP8+DM pending • Profile pending
- **27B** • BF16 pending • FP8+DM pending • Profile pending
- **0.8B** • BF16 pending • FP8+DM pending • Profile pending
- **2B** • BF16 pending • FP8+DM pending • Profile pending

## 64K context parallelism

| Model | Seq / CP | GPUs BF16 → FP8 | Recompute BF16 → FP8 | BF16 tok/s/GPU · MFU · TFLOP/s/GPU | FP8+DM tok/s/GPU · MFU · TFLOP/s/GPU | Speedup | Max loss gap | Peak GiB alloc/res, BF16 → FP8 | pith-train commit | DM commit | Node | Job |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4B | 65536 / pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 9B | 65536 / pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 27B | 65536 / pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 0.8B | 65536 / pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 2B | 65536 / pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |

### Winning settings and profile limits

- **4B** • BF16 pending • FP8+DM pending • Profile pending
- **9B** • BF16 pending • FP8+DM pending • Profile pending
- **27B** • BF16 pending • FP8+DM pending • Profile pending
- **0.8B** • BF16 pending • FP8+DM pending • Profile pending
- **2B** • BF16 pending • FP8+DM pending • Profile pending
