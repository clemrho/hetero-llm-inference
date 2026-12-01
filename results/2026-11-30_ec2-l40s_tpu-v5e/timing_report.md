# EC2 L40S + TPU v5e measured experiment timings

Model: Qwen/Qwen3-4B. Source: raw request JSONL files and corresponding metadata under `logs/`.

Validated 213 runs across 12 suites: log SHA-256, trace SHA-256, workflow completion, call coverage, and prompt/output token counts. All checks passed. Foreground failed call attempts: 0. Failed workflows: 0.

Recomputed timings agree with all 213 corresponding runs in the existing summary files.

## Metric definitions and aggregation

- All timing values are seconds; lower is better.
- Makespan: last foreground completion minus first foreground arrival, matching `analysis/analyze.py`.
- Workflow: time from workflow admission/start to completion, including tool waits, but excluding time waiting for admission into the concurrency-limited worker pool.
- Request: client-observed streamed completion time, including transport, engine queueing, prefill, and decode; excludes tool waits.
- TTFT: client-observed time to the first nonempty text chunk. It is not a pure prefill or GPU compute measurement.
- For short and long suites, each cell is the arithmetic mean of the per-run statistic across three repetitions. Thus TTFT p99 is the mean of three per-run p99 values, not a percentile pooled across all requests. Quick has one repetition.
- Standard deviations, additional request/workflow percentiles, client-observed post-first-token time, throughput, cache hit rate, prewarming counts, and all individual repetitions are included in the CSV files.
- Post-first-token seconds per token in the CSV is a token-weighted client observation: sum(request latency minus TTFT) / sum(output tokens minus one). It includes streaming/network effects and is not an engine-only decode measurement.
- Successful foreground requests alone contribute to latency/cache metrics. Background prewarms are counted separately; cancelled prewarms may have consumed unmeasured compute.

## Main sweep coverage and measured duration

| Suite | Workflows/run | Calls/run | Actual prompt range | Context limit | Concurrency | Reps/config | Runs | Sum of replay wall time (min) |
|:---|---:|---:|:---|---:|:---|---:|---:|---:|
| ec2_quick12 | 12 | 48 | 2,048–10,420 | 16384 | 4, 8 | 1 | 16 | 4.43 |
| ec2_short64 | 64 | 256 | 2,048–10,574 | 16384 | 8, 16, 32 | 3 | 72 | 70.49 |
| ec2_long16 | 16 | 64 | 8,192–27,100 | 32768 | 2, 4, 8 | 3 | 72 | 73.99 |

Replay wall times exclude server startup, profiling, and between-run snapshot/analysis overhead. These are not complete session elapsed times.

## Quick: 12 workflows, one repetition

| Concurrency | Policy | Makespan (s) | Workflow mean (s) | Workflow p95 (s) | Request mean (s) | TTFT p50 (s) | TTFT p99 (s) |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 4 | GPU_ONLY | 19.91 | 6.02 | 7.95 | 1.082 | 0.264 | 1.414 |
| 4 | TPU_ONLY | 19.37 | 5.74 | 7.81 | 1.012 | 0.109 | 1.244 |
| 4 | LB | 19.53 | 5.57 | 7.44 | 0.969 | 0.311 | 1.254 |
| 4 | FF | 20.66 | 6.09 | 8.15 | 1.098 | 0.239 | 1.380 |
| 4 | CA | 19.13 | 5.40 | 7.23 | 0.925 | 0.289 | 1.285 |
| 4 | RR | 19.53 | 5.58 | 7.56 | 0.971 | 0.286 | 1.252 |
| 4 | PROFILE | 19.27 | 5.47 | 7.16 | 0.945 | 0.285 | 0.852 |
| 4 | GAPSHIFT | 17.32 | 5.15 | 6.54 | 0.865 | 0.188 | 0.830 |
| 8 | GPU_ONLY | 14.78 | 7.75 | 10.60 | 1.513 | 0.285 | 2.329 |
| 8 | TPU_ONLY | 15.57 | 8.52 | 12.08 | 1.707 | 0.159 | 2.098 |
| 8 | LB | 13.85 | 6.54 | 9.22 | 1.212 | 0.330 | 1.882 |
| 8 | FF | 13.50 | 6.68 | 8.86 | 1.247 | 0.323 | 1.452 |
| 8 | CA | 12.55 | 5.92 | 7.71 | 1.056 | 0.251 | 1.730 |
| 8 | RR | 14.83 | 6.90 | 9.25 | 1.300 | 0.327 | 1.946 |
| 8 | PROFILE | 12.70 | 6.48 | 8.34 | 1.197 | 0.331 | 1.252 |
| 8 | GAPSHIFT | 13.07 | 6.36 | 8.33 | 1.165 | 0.300 | 1.245 |

## Short: 64 workflows, three repetitions

| Concurrency | Policy | Makespan (s) | Workflow mean (s) | Workflow p95 (s) | Request mean (s) | TTFT p50 (s) | TTFT p99 (s) |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 8 | GPU_ONLY | 62.53 | 7.54 | 12.21 | 1.513 | 0.281 | 2.701 |
| 8 | TPU_ONLY | 85.29 | 10.44 | 22.64 | 2.237 | 0.321 | 2.603 |
| 8 | LB | 55.06 | 6.64 | 9.96 | 1.289 | 0.312 | 1.557 |
| 8 | FF | 54.56 | 6.56 | 10.25 | 1.267 | 0.304 | 1.468 |
| 8 | CA | 47.35 | 5.66 | 8.57 | 1.043 | 0.216 | 1.322 |
| 8 | RR | 56.32 | 6.78 | 11.67 | 1.323 | 0.288 | 1.421 |
| 8 | PROFILE | 53.01 | 6.36 | 9.75 | 1.217 | 0.254 | 1.407 |
| 8 | GAPSHIFT | 53.63 | 6.42 | 9.77 | 1.231 | 0.263 | 1.408 |
| 16 | GPU_ONLY | 52.56 | 12.32 | 20.05 | 2.708 | 1.232 | 6.031 |
| 16 | TPU_ONLY | 113.68 | 27.52 | 43.72 | 6.509 | 3.645 | 7.123 |
| 16 | LB | 43.11 | 10.02 | 17.86 | 2.133 | 0.442 | 2.864 |
| 16 | FF | 54.58 | 12.84 | 23.99 | 2.837 | 0.733 | 5.153 |
| 16 | CA | 37.54 | 8.69 | 18.28 | 1.800 | 0.290 | 2.849 |
| 16 | RR | 56.59 | 13.29 | 24.64 | 2.951 | 0.715 | 5.211 |
| 16 | PROFILE | 49.69 | 11.72 | 21.13 | 2.556 | 0.579 | 4.657 |
| 16 | GAPSHIFT | 52.92 | 12.43 | 23.85 | 2.734 | 0.628 | 4.302 |
| 32 | GPU_ONLY | 62.60 | 28.79 | 45.34 | 6.825 | 4.871 | 11.468 |
| 32 | TPU_ONLY | 113.68 | 51.87 | 78.97 | 12.594 | 11.491 | 14.275 |
| 32 | LB | 42.64 | 18.83 | 32.16 | 4.336 | 2.149 | 6.202 |
| 32 | FF | 58.51 | 25.31 | 46.42 | 5.954 | 0.807 | 12.035 |
| 32 | CA | 44.55 | 17.30 | 39.07 | 3.952 | 1.529 | 5.874 |
| 32 | RR | 59.56 | 25.56 | 45.76 | 6.018 | 2.727 | 11.940 |
| 32 | PROFILE | 50.33 | 21.87 | 41.72 | 5.094 | 1.565 | 11.152 |
| 32 | GAPSHIFT | 49.46 | 21.48 | 40.61 | 4.997 | 1.342 | 10.532 |

## Long: 16 workflows, three repetitions

| Concurrency | Policy | Makespan (s) | Workflow mean (s) | Workflow p95 (s) | Request mean (s) | TTFT p50 (s) | TTFT p99 (s) |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 2 | GPU_ONLY | 85.77 | 10.25 | 14.85 | 1.590 | 0.720 | 1.862 |
| 2 | TPU_ONLY | 77.71 | 9.32 | 13.72 | 1.358 | 0.384 | 1.795 |
| 2 | LB | 80.37 | 9.48 | 12.82 | 1.398 | 0.679 | 1.939 |
| 2 | FF | 85.44 | 10.20 | 14.74 | 1.578 | 0.711 | 1.827 |
| 2 | CA | 76.12 | 9.13 | 13.32 | 1.311 | 0.646 | 1.503 |
| 2 | RR | 82.81 | 9.80 | 13.25 | 1.476 | 0.779 | 2.069 |
| 2 | PROFILE | 72.97 | 8.80 | 12.83 | 1.228 | 0.575 | 1.649 |
| 2 | GAPSHIFT | 72.19 | 8.80 | 12.91 | 1.227 | 0.520 | 1.630 |
| 4 | GPU_ONLY | 58.06 | 13.18 | 19.49 | 2.321 | 0.863 | 3.874 |
| 4 | TPU_ONLY | 84.64 | 19.94 | 31.95 | 4.012 | 2.232 | 5.707 |
| 4 | LB | 50.93 | 11.52 | 16.17 | 1.908 | 0.853 | 2.675 |
| 4 | FF | 58.50 | 13.23 | 19.37 | 2.336 | 0.884 | 3.699 |
| 4 | CA | 44.96 | 9.96 | 14.24 | 1.516 | 0.650 | 2.022 |
| 4 | RR | 50.22 | 11.52 | 17.30 | 1.908 | 0.875 | 2.569 |
| 4 | PROFILE | 46.35 | 10.41 | 15.06 | 1.630 | 0.699 | 2.146 |
| 4 | GAPSHIFT | 45.62 | 10.38 | 15.06 | 1.621 | 0.728 | 1.886 |
| 8 | GPU_ONLY | 45.01 | 19.15 | 28.76 | 3.814 | 1.213 | 6.827 |
| 8 | TPU_ONLY | 98.33 | 44.74 | 64.00 | 10.212 | 7.997 | 13.209 |
| 8 | LB | 40.89 | 17.68 | 26.73 | 3.449 | 1.628 | 4.802 |
| 8 | FF | 39.82 | 17.36 | 25.15 | 3.368 | 1.313 | 5.510 |
| 8 | CA | 36.61 | 15.33 | 23.83 | 2.859 | 0.999 | 4.144 |
| 8 | RR | 55.13 | 22.08 | 35.06 | 4.548 | 1.849 | 9.939 |
| 8 | PROFILE | 46.32 | 19.49 | 32.89 | 3.900 | 1.483 | 7.667 |
| 8 | GAPSHIFT | 44.95 | 20.00 | 36.05 | 4.026 | 1.306 | 8.836 |

## Makespan variability across repetitions

| Suite | Concurrency | Policy | Makespan mean ± sample SD (s) |
|:---|---:|:---|---:|
| ec2_short64 | 8 | GPU_ONLY | 62.53 ± 0.15 |
| ec2_short64 | 8 | TPU_ONLY | 85.29 ± 0.73 |
| ec2_short64 | 8 | LB | 55.06 ± 0.49 |
| ec2_short64 | 8 | FF | 54.56 ± 0.21 |
| ec2_short64 | 8 | CA | 47.35 ± 0.30 |
| ec2_short64 | 8 | RR | 56.32 ± 0.79 |
| ec2_short64 | 8 | PROFILE | 53.01 ± 0.82 |
| ec2_short64 | 8 | GAPSHIFT | 53.63 ± 0.75 |
| ec2_short64 | 16 | GPU_ONLY | 52.56 ± 0.46 |
| ec2_short64 | 16 | TPU_ONLY | 113.68 ± 0.10 |
| ec2_short64 | 16 | LB | 43.11 ± 0.67 |
| ec2_short64 | 16 | FF | 54.58 ± 0.56 |
| ec2_short64 | 16 | CA | 37.54 ± 0.91 |
| ec2_short64 | 16 | RR | 56.59 ± 1.91 |
| ec2_short64 | 16 | PROFILE | 49.69 ± 2.55 |
| ec2_short64 | 16 | GAPSHIFT | 52.92 ± 1.07 |
| ec2_short64 | 32 | GPU_ONLY | 62.60 ± 1.18 |
| ec2_short64 | 32 | TPU_ONLY | 113.68 ± 0.19 |
| ec2_short64 | 32 | LB | 42.64 ± 0.39 |
| ec2_short64 | 32 | FF | 58.51 ± 0.21 |
| ec2_short64 | 32 | CA | 44.55 ± 1.28 |
| ec2_short64 | 32 | RR | 59.56 ± 1.41 |
| ec2_short64 | 32 | PROFILE | 50.33 ± 1.92 |
| ec2_short64 | 32 | GAPSHIFT | 49.46 ± 0.91 |
| ec2_long16 | 2 | GPU_ONLY | 85.77 ± 3.44 |
| ec2_long16 | 2 | TPU_ONLY | 77.71 ± 0.02 |
| ec2_long16 | 2 | LB | 80.37 ± 2.73 |
| ec2_long16 | 2 | FF | 85.44 ± 3.51 |
| ec2_long16 | 2 | CA | 76.12 ± 5.42 |
| ec2_long16 | 2 | RR | 82.81 ± 0.57 |
| ec2_long16 | 2 | PROFILE | 72.97 ± 0.27 |
| ec2_long16 | 2 | GAPSHIFT | 72.19 ± 0.75 |
| ec2_long16 | 4 | GPU_ONLY | 58.06 ± 0.30 |
| ec2_long16 | 4 | TPU_ONLY | 84.64 ± 2.57 |
| ec2_long16 | 4 | LB | 50.93 ± 0.45 |
| ec2_long16 | 4 | FF | 58.50 ± 0.15 |
| ec2_long16 | 4 | CA | 44.96 ± 0.93 |
| ec2_long16 | 4 | RR | 50.22 ± 1.99 |
| ec2_long16 | 4 | PROFILE | 46.35 ± 0.72 |
| ec2_long16 | 4 | GAPSHIFT | 45.62 ± 0.44 |
| ec2_long16 | 8 | GPU_ONLY | 45.01 ± 0.55 |
| ec2_long16 | 8 | TPU_ONLY | 98.33 ± 0.69 |
| ec2_long16 | 8 | LB | 40.89 ± 0.42 |
| ec2_long16 | 8 | FF | 39.82 ± 0.22 |
| ec2_long16 | 8 | CA | 36.61 ± 0.90 |
| ec2_long16 | 8 | RR | 55.13 ± 2.04 |
| ec2_long16 | 8 | PROFILE | 46.32 ± 4.63 |
| ec2_long16 | 8 | GAPSHIFT | 44.95 ± 0.86 |

## GapShift comparison against CA and PROFILE

Positive reduction means GapShift is faster. Negative means slower.

| Suite | Concurrency | Makespan reduction vs CA | Makespan reduction vs PROFILE | GapShift prewarms completed/attempted |
|:---|---:|---:|---:|---:|
| ec2_quick12 | 4 | +9.4% | +10.1% | 1/1 |
| ec2_quick12 | 8 | -4.1% | -3.0% | 2/2 |
| ec2_short64 | 8 | -13.3% | -1.2% | 3/4 |
| ec2_short64 | 16 | -41.0% | -6.5% | 3/5 |
| ec2_short64 | 32 | -11.0% | +1.7% | 3/3 |
| ec2_long16 | 2 | +5.2% | +1.1% | 8/8 |
| ec2_long16 | 4 | -1.5% | +1.6% | 11/13 |
| ec2_long16 | 8 | -22.8% | +3.0% | 5/5 |

## Optional ablations

These ablations use the SHORT trace with 16 workflows / 64 calls at concurrency 8 and a 32768 serving limit. They are not the growing-context long16 workload. Three repetitions per row.

| Suite | Policy | Makespan (s) | Workflow mean (s) | Workflow p95 (s) | Request mean (s) | TTFT p50 (s) | TTFT p99 (s) | Prewarms completed/attempted |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| ec2_fixed_home_32768 | GAPSHIFT | 13.96 | 5.90 | 7.88 | 1.066 | 0.264 | 1.246 | 7/8 |
| ec2_full_prefix_32768 | GAPSHIFT | 15.69 | 6.46 | 8.29 | 1.206 | 0.317 | 1.246 | 3/3 |
| ec2_gap_32768_0 | CA | 10.64 | 4.55 | 5.86 | 1.138 | 0.236 | 1.243 | 0/0 |
| ec2_gap_32768_0 | PROFILE | 12.24 | 5.36 | 7.02 | 1.341 | 0.311 | 1.268 | 0/0 |
| ec2_gap_32768_0 | GAPSHIFT | 12.88 | 5.35 | 7.17 | 1.337 | 0.333 | 1.358 | 0/0 |
| ec2_gap_32768_0.25 | CA | 11.35 | 4.90 | 6.30 | 1.123 | 0.258 | 1.243 | 0/0 |
| ec2_gap_32768_0.25 | PROFILE | 13.58 | 5.79 | 7.34 | 1.344 | 0.370 | 1.351 | 0/0 |
| ec2_gap_32768_0.25 | GAPSHIFT | 13.36 | 5.79 | 7.50 | 1.345 | 0.350 | 1.302 | 0/0 |
| ec2_gap_32768_1 | CA | 13.71 | 5.77 | 7.42 | 1.035 | 0.208 | 1.244 | 0/0 |
| ec2_gap_32768_1 | PROFILE | 15.85 | 6.54 | 8.72 | 1.226 | 0.313 | 1.335 | 0/0 |
| ec2_gap_32768_1 | GAPSHIFT | 15.71 | 6.49 | 8.29 | 1.213 | 0.283 | 1.345 | 1/2 |
| ec2_gap_32768_4 | CA | 26.00 | 10.25 | 13.33 | 0.929 | 0.232 | 1.243 | 0/0 |
| ec2_gap_32768_4 | PROFILE | 26.10 | 10.55 | 13.82 | 1.004 | 0.243 | 1.319 | 0/0 |
| ec2_gap_32768_4 | GAPSHIFT | 26.40 | 10.78 | 14.46 | 1.062 | 0.281 | 1.331 | 9/9 |
| ec2_no_prewarm_32768 | GAPSHIFT | 16.22 | 6.65 | 8.76 | 1.253 | 0.312 | 1.509 | 0/0 |
| ec2_oracle_32768 | GAPSHIFT | 15.63 | 6.34 | 8.40 | 1.175 | 0.286 | 1.301 | 8/8 |

## Smoke test

| Concurrency | Policy | Makespan (s) | Workflow mean (s) | Workflow p95 (s) | Request mean (s) | TTFT p50 (s) | TTFT p99 (s) |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 2 | GPU_ONLY | 12.01 | 5.71 | 8.35 | 0.978 | 0.342 | 1.191 |
| 2 | TPU_ONLY | 10.73 | 5.02 | 7.44 | 0.805 | 0.095 | 1.028 |
| 2 | CA | 10.12 | 5.05 | 6.44 | 0.812 | 0.228 | 0.710 |
| 2 | PROFILE | 11.03 | 4.92 | 7.83 | 0.781 | 0.121 | 0.649 |
| 2 | GAPSHIFT | 10.12 | 4.82 | 6.89 | 0.756 | 0.110 | 0.698 |

## Interpretation and limits

- CA has the lowest mean makespan at short concurrency 8 and 16 and at long concurrency 4 and 8; LB has the lowest short concurrency-32 makespan. CA still has the lowest short concurrency-32 mean workflow latency.
- GapShift has the lowest mean makespan at long concurrency 2, 5.2% lower than CA and 1.1% lower than PROFILE. Its long concurrency-4/8 makespans are 1.5%/22.8% higher than CA.
- GapShift is not a consistent winner on these traces. The quick concurrency-4 win has only one repetition, and the long concurrency-2 CA run has substantial variability; these data alone do not establish statistical significance.
- Compared with PROFILE, GapShift changes short makespan by +1.2%, +6.5%, and -1.7% at concurrency 8/16/32; long makespan is lower by approximately 1.1%, 1.6%, and 3.0% at concurrency 2/4/8.
- GapShift main-suite prewarming is sparse: 3/3 quick, 9/12 short, and 24/26 long attempts completed. Cancelled work is not fully measurable from these logs.
- Main 32K profiles include the requested 16384 anchor on both devices. Quick/short use a different profile collected at 16K. Their measured persistent GPU connection probes were approximately 114 ms (quick/short) versus 59 ms (long), so differences between suites cannot be attributed to context length alone.
- No engine-only queue, pure prefill, or per-token interarrival distributions are fabricated: the request logs provide client TTFT, total completion time, token counts, and workflow events.

## Files

- [All individual runs](per_run_timings.csv)
- [All policy/concurrency aggregates](aggregate_timings.csv)

Main sweeps: 160 runs, 23,808 foreground calls, 148.91 minutes of summed replay wall time.
All saved runs including ablations and smoke: 213 runs, 26,960 foreground calls, 162.78 minutes of summed replay wall time.
