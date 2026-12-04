Trace: `logs/ec2_long16/ec2_long16.jsonl`

| Concurrency | Variant | Sim makespan (s) | Sim workflow mean (s) | Sim cache hit | Hardware makespan (s) |
|---:|:---|---:|---:|---:|---:|
| 2 | CA | 69.87 ± 0.00 | 8.40 | 70.0% |  |
| 2 | GAPSHIFT | 69.77 ± 0.00 | 8.41 | 69.2% |  |
| 2 | GAPSHIFT_KV | 70.21 ± 0.00 | 8.17 | 70.0% |  |
| 2 | GAPSHIFT_HYBRID | 70.21 ± 0.00 | 8.17 | 70.0% |  |
| 2 | GAPSHIFT_HYBRID_NO_PREWARM | 69.87 ± 0.00 | 8.40 | 70.0% |  |
| 2 | GAPSHIFT_HYBRID_NO_RETURNS | 70.21 ± 0.00 | 8.17 | 70.0% |  |
| 4 | CA | 41.47 ± 0.00 | 9.63 | 67.9% |  |
| 4 | GAPSHIFT | 39.43 ± 0.00 | 9.36 | 69.2% |  |
| 4 | GAPSHIFT_KV | 43.54 ± 0.00 | 9.75 | 67.5% |  |
| 4 | GAPSHIFT_HYBRID | 41.47 ± 0.00 | 9.63 | 67.9% |  |
| 4 | GAPSHIFT_HYBRID_NO_PREWARM | 41.47 ± 0.00 | 9.63 | 67.9% |  |
| 4 | GAPSHIFT_HYBRID_NO_RETURNS | 41.47 ± 0.00 | 9.63 | 67.9% |  |
| 8 | CA | 34.98 ± 0.00 | 15.15 | 51.0% |  |
| 8 | GAPSHIFT | 34.60 ± 0.00 | 15.01 | 52.1% |  |
| 8 | GAPSHIFT_KV | 32.35 ± 0.00 | 13.50 | 65.3% |  |
| 8 | GAPSHIFT_HYBRID | 29.74 ± 0.00 | 13.07 | 66.2% |  |
| 8 | GAPSHIFT_HYBRID_NO_PREWARM | 29.74 ± 0.00 | 13.07 | 66.2% |  |
| 8 | GAPSHIFT_HYBRID_NO_RETURNS | 29.74 ± 0.00 | 13.07 | 66.2% |  |

Mean change relative to CA over 4 traces (positive = faster; makespan / workflow mean):

| Variant | c=2 | c=4 | c=8 |
|:---|---:|---:|---:|
| GAPSHIFT | +1.7% / +0.5% | +0.3% / +0.1% | +7.4% / +2.6% |
| GAPSHIFT_KV | +2.0% / +2.4% | +0.4% / +1.1% | +13.1% / +10.1% |
| GAPSHIFT_HYBRID | +1.9% / +2.3% | +1.3% / +1.5% | +16.3% / +14.2% |
| GAPSHIFT_HYBRID_NO_PREWARM | +0.0% / +0.0% | +1.3% / +1.5% | +16.3% / +14.2% |
| GAPSHIFT_HYBRID_NO_RETURNS | +1.1% / +1.4% | +1.3% / +1.5% | +16.3% / +14.2% |
