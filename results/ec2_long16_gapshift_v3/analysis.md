# GapShift v3: current results and next changes

All durations are seconds. Main results use 16 workflows / 64 calls per run; tables show means across repetitions and sample standard deviations.

Validated **106 completed runs**, 1,696 workflows and 6,784 foreground calls against completion metadata and log hashes. Completed runs have zero failed foreground attempts. The main matrix contains 72 runs (eight policies × three concurrency levels × three repetitions). Gap scales 0, 0.25 and 1 have nine runs each. Scale 4 has seven completed runs; CA c8 r2 contains 54 successful call events and 10 workflow completions but no completion metadata; PROFILE c8 r2 is absent. Scale 4 is provisional and excluded from balanced comparisons.

All completed runs share source `820f8543491565f877e791f757df72f496dbbc43c738ec569395dbc7da88b3f2` and one profile family after removing runtime capacity fields. Stored summaries exactly match recomputed timing/cache metrics. The long trace is byte-identical to the previous long16 trace; the refreshed serving/profile setup makes within-v3 comparisons the appropriate primary evidence.

## Main comparison against CA

| Concurrency | CA makespan | v3 makespan | Makespan reduction | CA / v3 workflow p95 | CA / v3 median TTFT |
|---|---:|---:|---:|---:|---:|
| 2 | 69.57 ± 0.09 | 69.31 ± 0.03 | 0.37% | 12.14 / 11.81 | 0.463 / 0.464 |
| 4 | 42.48 ± 0.57 | 42.35 ± 0.19 | 0.30% | 13.58 / 12.95 | 0.512 / 0.465 |
| 8 | 34.64 ± 0.64 | 33.61 ± 0.47 | 2.96% | 22.97 / 20.58 | 0.723 / 1.050 |

At c8, workflow p95 is 10.4% lower, while median TTFT is 45.2% higher. These are distinct tradeoffs. V3 beats CA in all three c8 repetitions; the paired makespan differences are 1.131, 1.117, 0.828 seconds. A paired t interval over these three repetition blocks is [0.600, 1.450] seconds at 95%; this is conditional evidence for this trace/setup, not a generalization guarantee. At c4 the paired difference interval crosses zero. Each per-run workflow p95 is based on only 16 workflows.

## All baselines

| Policy | c2 makespan | c4 makespan | c8 makespan |
|---|---:|---:|---:|
| GPU_ONLY | 80.62 ± 0.79 | 53.84 ± 0.07 | 42.13 ± 0.92 |
| TPU_ONLY | 77.69 ± 0.00 | 82.11 ± 0.00 | 98.91 ± 0.45 |
| LB | 77.25 ± 0.03 | 49.97 ± 0.71 | 40.65 ± 2.16 |
| FF | 80.69 ± 0.18 | 53.66 ± 0.36 | 40.17 ± 0.69 |
| RR | 76.84 ± 0.71 | 48.30 ± 0.07 | 50.44 ± 4.99 |
| PROFILE | 70.16 ± 1.01 | 42.92 ± 0.60 | 40.61 ± 2.74 |
| CA | 69.57 ± 0.09 | 42.48 ± 0.57 | 34.64 ± 0.64 |
| GAPSHIFT | 69.31 ± 0.03 | 42.35 ± 0.19 | 33.61 ± 0.47 |

CA already achieves 99.3% of the previous-prompt reuse reference at c4 (cache-hit ratio 69.56% versus v3 69.74%). At c8 the aggregate cache-hit ratios are 58.79% and 59.15%. There is little additional prefix reuse to obtain at low load; placement and congestion matter more. About 53.1% of v3 c8 aggregate request time occurs after the first token. This client-observed phase includes decode and streaming overhead, and cannot be removed merely by hiding prefill during a tool gap.

## Gap ablations

These use the short-context trace (2K/8K initial contexts), rather than the long-context trace. The gap-scale matrices share their own trace and profile. Comparing their seconds directly with the long-context matrix would combine different workloads.

| Gap scale | CA makespan | v3 makespan | v3 reduction |
|---|---:|---:|---:|
| 0 | 10.06 ± 0.00 | 10.59 ± 0.41 | -5.35% |
| 0.25 | 10.97 ± 0.18 | 11.41 ± 0.74 | -3.95% |
| 1 | 13.98 ± 0.01 | 14.14 ± 0.56 | -1.13% |

The zero-gap slowdown shows that placement/migration also needs work; it cannot be explained by background pre-warming. A zero-gap workload is a useful guard against regression.

## Where v3 is still losing opportunity

| Main-matrix concurrency | Prewarm attempts | Completed | Next-call cache use | Any later cache use | Unknown/cancelled work |
|---|---:|---:|---:|---:|---:|
| 2 | 0 | 0 | 0 | 0 | 0 |
| 4 | 9 | 7 | 3 | 3 | 2 |
| 8 | 7 | 5 | 1 | 2 | 2 |

Cache-use counts are observational, not causal measurements of saved time. Cancelled work is unknown; completed-token totals are lower bounds on actual compute.

1. **Future return traffic is missing from the load model.** `_cost(after_s=...)` only considers requests already in `pending`. Tool-waiting workflows are absent. All four completed, unused c4 copies targeted an idle TPU; by the next call it had one or two other returning requests. At c8, three of the four completed copies unused by the next call saw three or four new returning requests on their target during the gap. This directly motivates forecasting returns rather than assuming an idle destination stays available.

2. **The first-growth forecast is too small.** The default is 512 tokens; actual first growth on the long trace ranges from 1,562 to 3,001 tokens (mean 2,358.75). Pool completed growth observations across similar workflows rather than requiring every new workflow to relearn from the same 512-token prior. Actual future trace sizes must remain unavailable to routing.

3. **High-load cost estimates are inaccurate.** At c8, pooled v3 mean absolute percentage errors are 38.6% for GPU first calls, 43.5% for TPU first calls, 31.1% for GPU continuations, and 38.6% for TPU continuations. TPU first-call mean prediction is 2.35s versus 4.27s observed. The model is strongest at low load; idle profiles plus one contention multiplier miss burst queueing and different prefill/decode behavior.

4. **TPU capacity is a real constraint.** The measured TPU budget is based on 50,880 tokens versus 214,528 GPU tokens in these runs. At c8, 78 of 144 gap decisions reject background copies for destination KV pressure. Increasing the budget blindly risks reviving eviction and congestion. Optimize which workflows retain TPU space using expected reuse, prefix growth and return timing; preserve the soft foreground fallback.

## Recommended next method

**First priority: plan all known tool returns together.** Maintain a per-workflow calendar of estimated return time, uncertainty, home, known prefix and growth forecast. Use historical gap/growth observations and the current request only. Add expected returning work to the destination load at the proposed next-call time. Choose initial homes and handoffs using expected reuse benefit per KV token and congestion over several likely calls, with an explicit cost for rebuilding a prefix. Existing v3 affinity remains the fallback when predictions are uncertain.

**Second priority: schedule useful copies close to their expected use.** Keep eligible pre-warm candidates in a global queue, revisit them when foreground work completes or another tool returns, and launch near the latest safe start time derived from the estimated gap and rebuild-time uncertainty. Require the destination advantage to persist across updates. Keep cancellation, hard background capacity and token-work limits. Simply enabling more copies is poorly supported by the current utilization data.

**Third priority: improve the load model.** Add a small set of concurrent profile probes (one, two and four requests; cold and partial-cache cases), model queue/prefill/decode separately, and update class-specific residuals online. Record uncertainty and require predicted savings to exceed it. These are hypotheses to test, not measured speedups.

## Evaluation to make a stronger claim

Use CA, preserved v3, v3 with pre-warming disabled, and the proposed controller on the same trace/profile/server settings with randomized order. Start with c4/c8 and at least five repetitions; include a separate trace seed or real workflow trace for validation. Then ablate the return calendar and delayed-copy scheduler independently. Report makespan, workflow p95, TTFT, cache reuse, copy utilization, failed attempts and measured/unknown extra work. Keep the zero-gap case. The uploaded v3 results contain no v3 no-prewarm or v3 oracle matrix, so they do not yet establish the causal contribution of pre-warming.

The current evidence supports a modest makespan gain at c8 and a larger workflow-tail gain. A 10–20% overall speedup remains a target to validate. Longer tool gaps alone do not establish it; the provisional gap×4 data are still close to CA.

Reproduce the derived tables with `python results/ec2_long16_gapshift_v3/analyze_results.py`. This script changes only derived files beside itself. Routing code and raw logs are untouched.
