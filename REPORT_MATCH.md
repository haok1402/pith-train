# Dense Qwen3.5 on H200 with matched BF16 settings

The table shows the FP8+DM throughput speedup over BF16 on the same recipe.

| Model | 4K | 64K ring | 64K head |
| --- | ---: | ---: | ---: |
| 0.8B | 1.085× | 1.200× | 1.218× |
| 2B | 1.235× | 1.237× | 1.258× |
| 4B | 1.293× | 1.275× | 1.330× |
| 9B | 1.350× | 1.322× | 1.364× |
| 27B | 1.391× | 1.409× | 1.432× |

FP8+DM fit in all 15 matched cases and reserved less memory in every case. Its highest
peak reserved memory was 123.86 GiB/GPU.

Each pair uses the BF16 recipe from the independently tuned study, including the same
microbatch, sharding, recompute, vocabulary-head chunking, and context exchange.
Both arms use the same seed, synthetic inputs, and H200 allocation.
The 0.8B 4K comparison disables GDN forward CUDA graphs in both precisions.
[BF16 recipes and source pins](https://github.com/haok1402/pith-train/blob/c2be29de557f0721c09e6097d9804482cc906639/REPORT.md)

Throughput averages the two arm medians for steps 7–12 in BF16/FP8/FP8/BF16 order.
Each completed comparison passed the timed JIT audit. Peak memory is in GiB/GPU.
Each memory pair shows allocated / reserved for BF16, followed by FP8+DM.

## 4K

| Model | BF16 → FP8+DM tok/s/GPU | BF16 → FP8+DM peak GiB/GPU | Max loss gap | Job |
| --- | ---: | ---: | ---: | ---: |
| 0.8B | 76,090 → 82,534 | 77.90 / 80.21 → 73.30 / 75.46 | 0.0039 | `1699029` |
| 2B | 41,088 → 50,744 | 59.21 / 66.54 → 55.79 / 61.15 | 0.0042 | `1699031` |
| 4B | 18,566 → 24,009 | 112.12 / 128.60 → 104.89 / 117.81 | 0.0195 | `1699022` |
| 9B | 10,750 → 14,517 | 111.48 / 119.60 → 106.93 / 114.34 | 0.0045 | `1699024` |
| 27B | 2,700 → 3,755 | 114.21 / 124.95 → 105.52 / 117.43 | 0.0448 | `1699026` |

## 64K ring

| Model | BF16 → FP8+DM tok/s/GPU | BF16 → FP8+DM peak GiB/GPU | Max loss gap | Job |
| --- | ---: | ---: | ---: | ---: |
| 0.8B | 31,674 → 38,021 | 66.51 / 75.62 → 61.45 / 71.99 | 0.0030 | `1699030` |
| 2B | 22,961 → 28,411 | 92.00 / 106.74 → 84.70 / 97.71 | 0.0071 | `1699032` |
| 4B | 9,809 → 12,507 | 105.54 / 127.97 → 97.67 / 116.03 | 0.0182 | `1690041` |
| 9B | 6,823 → 9,020 | 116.50 / 130.33 → 106.05 / 119.67 | 0.0176 | `1690044` |
| 27B | 1,882 → 2,652 | 80.69 / 114.64 → 77.23 / 108.97 | 0.1846 | `1699027` |

## 64K head

| Model | BF16 → FP8+DM tok/s/GPU | BF16 → FP8+DM peak GiB/GPU | Max loss gap | Job |
| --- | ---: | ---: | ---: | ---: |
| 0.8B | 32,594 → 39,686 | 69.15 / 77.86 → 63.81 / 76.36 | 0.0028 | `1690746` |
| 2B | 23,350 → 29,366 | 94.63 / 107.39 → 87.05 / 101.42 | 0.0066 | `1699033` |
| 4B | 9,991 → 13,290 | 106.53 / 128.88 → 100.79 / 120.38 | 0.0173 | `1689596` |
| 9B | 6,950 → 9,481 | 117.49 / 130.77 → 107.71 / 123.86 | 0.0178 | `1699025` |
| 27B | 1,898 → 2,718 | 112.99 / 130.79 → 104.44 / 122.43 | 0.1784 | `1699028` |
