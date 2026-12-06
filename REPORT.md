# Dense Qwen3.5 on GB200

MFU uses the 2.5 PFLOP/s dense BF16 peak for both precisions.

## 4K pretraining

| Model | Seq / CP | GPUs BF16 → FP8 | Recompute BF16 → FP8 | BF16 tok/s/GPU · MFU · TFLOP/s/GPU | FP8+DM tok/s/GPU · MFU · TFLOP/s/GPU | Speedup | Max loss gap | Peak GiB alloc/res, BF16 → FP8 | pith-train commit | DM commit | Job |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4B | 4096 / 1 | 4 → 4 | none → none | 38,375 · 40.43% · 1,010.8 | 50,583 · 53.30% · 1,332.4 | 1.318× | 0.0217 | 121.52/136.93 → 120.15/141.14 | `9a59cebd537d` | `3cdfa31f5527` | `9673152` |
| 9B | 4096 / 1 | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 27B | 4096 / 1 | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 0.8B | 4096 / 1 | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 2B | 4096 / 1 | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |

### Winning settings and profile limits

- **4B** • BF16 microbatch 4, 8-layer groups, retain gathered groups, unchunked head • FP8+DM microbatch 4, 16-layer groups, retain gathered groups, unchunked head • Nsight step 7 (job 9672780) puts FP8+DM at 515 ms/rank for GEMMs, 330 ms for GDN and elementwise work, and 162 ms for the BF16 head and loss. CUDA launch calls rose from 9,887 to 12,002 per rank. Exposed FSDP rose from 15 to 40 ms/rank.
- **9B** • BF16 pending • FP8+DM pending • Profile pending
- **27B** • BF16 pending • FP8+DM pending • Profile pending
- **0.8B** • BF16 pending • FP8+DM pending • Profile pending
- **2B** • BF16 pending • FP8+DM pending • Profile pending

## 64K context parallelism

| Model | Seq / CP | GPUs BF16 → FP8 | Recompute BF16 → FP8 | BF16 tok/s/GPU · MFU · TFLOP/s/GPU | FP8+DM tok/s/GPU · MFU · TFLOP/s/GPU | Speedup | Max loss gap | Peak GiB alloc/res, BF16 → FP8 | pith-train commit | DM commit | Job |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4B | 65536 / pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 9B | 65536 / pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 27B | 65536 / pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 0.8B | 65536 / pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| 2B | 65536 / pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |

### Winning settings and profile limits

- **4B** • BF16 pending • FP8+DM pending • Profile pending
- **9B** • BF16 pending • FP8+DM pending • Profile pending
- **27B** • BF16 pending • FP8+DM pending • Profile pending
- **0.8B** • BF16 pending • FP8+DM pending • Profile pending
- **2B** • BF16 pending • FP8+DM pending • Profile pending
