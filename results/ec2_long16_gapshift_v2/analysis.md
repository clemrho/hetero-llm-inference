# ec2_long16_gapshift_v2: verified results

All 75 current runs completed: five variants × concurrency 2/4/8 × five repetitions; 4,800 successful foreground calls. All current runs have 16 completed workflows, 64 calls, zero failed call attempts, matching log hashes, identical trace/source hashes, and correct prompt/output counts. Recomputed timing metrics match summary.json.

Two original attempts were archived and replaced. Their failures remain part of the reliability record and are not included as extra repetitions in the replacement-run timing table.

## Timing results

All times are seconds. Makespan shows mean ± sample standard deviation over five runs. Other cells are means of per-run statistics, including per-run percentiles. Workflow latency includes tool waits; TTFT and request latency are client-observed.

| Concurrency | Variant | Makespan mean ± SD | Workflow mean | Workflow p95 | Request mean | TTFT p50 | TTFT p99 | Cache hit |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 2 | CA | 71.41 ± 1.50 | 8.63 | 11.77 | 1.184 | 0.485 | 1.386 | 70.0% |
| 2 | LB | 77.08 ± 1.13 | 9.05 | 11.88 | 1.291 | 0.512 | 1.695 | 56.4% |
| 2 | PROFILE | 72.71 ± 1.62 | 8.71 | 12.16 | 1.204 | 0.476 | 1.389 | 67.1% |
| 2 | GapShift legacy | 72.04 ± 2.15 | 8.57 | 12.21 | 1.170 | 0.452 | 1.390 | 68.7% |
| 2 | GapShift v2 | 69.32 ± 0.30 | 8.49 | 12.09 | 1.148 | 0.455 | 1.383 | 70.0% |
| 4 | CA | 42.51 ± 0.83 | 9.47 | 13.35 | 1.395 | 0.508 | 1.987 | 69.9% |
| 4 | LB | 50.45 ± 0.34 | 11.42 | 16.85 | 1.882 | 0.841 | 2.568 | 45.3% |
| 4 | PROFILE | 42.30 ± 0.51 | 9.49 | 13.26 | 1.399 | 0.511 | 1.804 | 68.4% |
| 4 | GapShift legacy | 42.38 ± 0.26 | 9.57 | 13.13 | 1.419 | 0.520 | 1.804 | 68.2% |
| 4 | GapShift v2 | 45.78 ± 0.92 | 10.32 | 15.72 | 1.606 | 0.538 | 2.298 | 65.0% |
| 8 | CA | 34.07 ± 1.10 | 14.49 | 22.32 | 2.649 | 0.822 | 4.012 | 59.4% |
| 8 | LB | 39.62 ± 1.20 | 16.74 | 26.26 | 3.212 | 1.289 | 5.064 | 42.1% |
| 8 | PROFILE | 44.71 ± 2.08 | 18.81 | 32.49 | 3.730 | 1.403 | 7.115 | 38.4% |
| 8 | GapShift legacy | 44.81 ± 2.97 | 18.89 | 32.11 | 3.750 | 1.417 | 6.819 | 38.9% |
| 8 | GapShift v2 | 38.13 ± 1.83 | 16.74 | 25.05 | 3.213 | 0.834 | 3.960 | 60.9% |

## New GapShift makespan changes

Positive reduction means the new controller is faster. Negative reduction means slower.

| Concurrency | vs CA | vs LB | vs PROFILE | vs legacy GapShift |
|---:|---:|---:|---:|---:|
| 2 | +2.9% | +10.1% | +4.7% | +3.8% |
| 4 | -7.7% | +9.3% | -8.2% | -8.0% |
| 8 | -11.9% | +3.8% | +14.7% | +14.9% |

## Cache and placement diagnosis

- At concurrency 8, legacy GapShift has 66 false cache-hit predictions out of 205 positive predictions; v2 has 1 out of 207. Overall cache-hit ratio rises from 38.9% to 60.9%.
- The TPU-specific hit ratio rises from 11.9% to 58.6%. Its mean request latency falls from 5.71 s to 1.64 s. These statistics are pooled across requests on each device, unlike the mean-of-run percentiles above.
- At concurrency 8, GPU request share rises from 52.5% (legacy) to 69.4% (v2); CA sends 59.1% to GPU. Mean GPU request latency is 1.98 s for legacy, 3.91 s for v2, and 2.26 s for CA. This is consistent with a bottleneck moving to the GPU, although request mixes differ and these observations are not a controlled causal ablation.
- At concurrency 4, v2 logs 20 capacity/health moves and 4 sustained-cost moves across 240 continuation requests, with no foreground/backend error events in the selected runs. CA keeps affinity and retains more cached tokens (69.9% versus 65.0%). This suggests the hard capacity gate is too conservative in this load regime.
- V2 completes 29 of 34 prewarm attempts across the 15 runs; five are cancelled. Cancellation does not establish zero engine work.
- The new controller beats LB at all three concurrency levels and legacy at 2 and 8, but is not the strongest overall policy. CA remains the best observed mean makespan at concurrency 8; CA and PROFILE are close at concurrency 4.
- Next hypothesis to evaluate: soften capacity-triggered migration at moderate load while retaining cache-confidence feedback, and penalize GPU queue pressure more strongly. No routing code was changed for this analysis.

## Archived attempts and reliability

| Attempt | Completed workflows | Failed workflows | Failed call attempts | Original makespan (s) |
|:---|---:|---:|---:|---:|
| PROFILE_c2_r3 | 16 | 0 | 1 | 641.94 |
| LB_c4_r4 | 12 | 4 | 9 | 46.26 |

PROFILE_c2_r3 had one GPU ReadTimeout and completed via retry. LB_c4_r4 had nine GPU transport errors (two incomplete chunked responses and seven ReadErrors), leaving four failed workflows. Both archived after-run snapshots also show failed GPU /v1/models, /version and /metrics requests. This supports a GPU-path/backend availability incident; these logs do not distinguish an SSH transport fault from a server-side failure.

All 77 attempts should remain available. Report the replacement-run timings together with these incidents; the absence of errors in the final 75 selected runs is not an error-free history.

## Provenance

- Trace SHA-256: `f60b693f859d0d7f5550ac6d859b24f1b0a2e8f4233722f7589ab716eb3d4918`
- Controller source SHA-256: `81ec081476860fe6b0de1df040ce4aaaf4f9cad6842ceba140c86a31c0e6bbe8`
- Profile SHA-256: `5bd0c40861ab50f2fd9fc43b029fd077a961301881668abea744a05b6c63f560`
- Summed replay wall time for the selected 75 runs: 65.62 minutes (excludes server startup, profiling, failed archived attempts and between-run overhead).

## Data files

- [Per-configuration timings](timings.csv)
- [Individual runs](runs.csv)
- [Device breakdown](per_device.csv)
- [Archived attempt diagnostics](archived_attempts.csv)
