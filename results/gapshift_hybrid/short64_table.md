Trace: `logs/ec2_short64/ec2_short64.jsonl`

| Concurrency | Variant | Sim makespan (s) | Sim workflow mean (s) | Sim cache hit | Hardware makespan (s) |
|---:|:---|---:|---:|---:|---:|
| 8 | CA | 49.49 ± 0.00 | 5.89 | 71.6% |  |
| 8 | GAPSHIFT | 49.70 ± 0.00 | 6.00 | 68.9% |  |
| 8 | GAPSHIFT_KV | 48.77 ± 0.00 | 5.88 | 71.6% |  |
| 8 | GAPSHIFT_HYBRID | 48.99 ± 0.00 | 5.88 | 71.6% |  |
| 8 | GAPSHIFT_HYBRID_NO_PREWARM | 49.49 ± 0.00 | 5.89 | 71.6% |  |
| 8 | GAPSHIFT_HYBRID_NO_RETURNS | 48.99 ± 0.00 | 5.88 | 71.6% |  |
| 16 | CA | 41.35 ± 0.00 | 9.68 | 58.3% |  |
| 16 | GAPSHIFT | 39.39 ± 0.00 | 9.09 | 62.9% |  |
| 16 | GAPSHIFT_KV | 38.44 ± 0.00 | 8.88 | 66.9% |  |
| 16 | GAPSHIFT_HYBRID | 36.78 ± 0.00 | 8.38 | 70.9% |  |
| 16 | GAPSHIFT_HYBRID_NO_PREWARM | 36.80 ± 0.00 | 8.38 | 71.0% |  |
| 16 | GAPSHIFT_HYBRID_NO_RETURNS | 36.58 ± 0.00 | 8.39 | 70.5% |  |
| 32 | CA | 43.62 ± 0.00 | 18.77 | 49.0% |  |
| 32 | GAPSHIFT | 41.36 ± 0.00 | 18.53 | 48.8% |  |
| 32 | GAPSHIFT_KV | 38.22 ± 0.00 | 16.75 | 58.0% |  |
| 32 | GAPSHIFT_HYBRID | 36.41 ± 0.00 | 15.25 | 71.0% |  |
| 32 | GAPSHIFT_HYBRID_NO_PREWARM | 37.16 ± 0.00 | 15.55 | 71.6% |  |
| 32 | GAPSHIFT_HYBRID_NO_RETURNS | 36.41 ± 0.00 | 15.25 | 71.0% |  |

Mean change relative to CA over 4 traces (positive = faster; makespan / workflow mean):

| Variant | c=8 | c=16 | c=32 |
|:---|---:|---:|---:|
| GAPSHIFT | -1.0% / -1.7% | +2.4% / +2.4% | +10.0% / +3.9% |
| GAPSHIFT_KV | +0.4% / +0.0% | +1.7% / +2.3% | +12.3% / +10.0% |
| GAPSHIFT_HYBRID | +0.2% / +0.0% | +7.4% / +8.8% | +19.7% / +18.3% |
| GAPSHIFT_HYBRID_NO_PREWARM | +0.0% / +0.0% | +7.2% / +8.7% | +18.4% / +17.7% |
| GAPSHIFT_HYBRID_NO_RETURNS | +0.2% / -0.0% | +7.5% / +8.7% | +20.0% / +18.4% |
