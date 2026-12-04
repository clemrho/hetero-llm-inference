# Combined GapShift: simulator validation

**These are simulation estimates, not new EC2/TPU measurements.**

Evaluated the frozen hybrid implementation in 144 deterministic virtual-time runs: six variants, three concurrency levels, and four trace seeds per shape. The existing hardware trace and seed 1 were used during design; seeds 2–3 were held out until the controller rules were fixed. No failed workflows occurred. The prior 95 unit/integration tests pass.

Both shapes use the same 32K profile and simulator settings: GPU capacity 214,528 tokens, TPU capacity 50,880, 64-token blocks, GPU max_num_seqs 8. Other engine defaults and source/profile/trace hashes are embedded in each summary. Each seed is simulated once; variation is across traces, not repeated noisy hardware samples.

## Average makespan reduction versus CA

Values are the arithmetic mean of each trace’s relative reduction; positive is faster.

| Workload | c | v3 | GapShift-KV | Hybrid | Hybrid versus GapShift-KV |
|---|---:|---:|---:|---:|---:|
| long16 | 2 | +1.7% | +2.0% | +1.9% | -0.2% |
| long16 | 4 | +0.3% | +0.4% | +1.3% | +0.9% |
| long16 | 8 | +7.4% | +13.1% | +16.3% | +3.8% |
| short64 | 8 | -1.0% | +0.4% | +0.2% | -0.1% |
| short64 | 16 | +2.4% | +1.7% | +7.4% | +5.6% |
| short64 | 32 | +10.0% | +12.3% | +19.7% | +8.5% |

## Held-out seeds 2–3 only

| Workload | c | GapShift-KV versus CA | Hybrid versus CA | Hybrid versus GapShift-KV |
|---|---:|---:|---:|---:|
| long16 | 4 | +3.3% | +2.7% | -0.6% |
| long16 | 8 | +15.7% | +17.5% | +2.5% |
| short64 | 16 | +0.6% | +6.4% | +5.6% |
| short64 | 32 | +13.4% | +22.3% | +10.2% |

## Ablations

| Workload | c | Full hybrid versus CA | Without pre-warming | Without return forecast |
|---|---:|---:|---:|---:|
| long16 | 2 | +1.9% | +0.0% | +1.1% |
| long16 | 4 | +1.3% | +1.3% | +1.3% |
| long16 | 8 | +16.3% | +16.3% | +16.3% |
| short64 | 8 | +0.2% | +0.0% | +0.2% |
| short64 | 16 | +7.4% | +7.2% | +7.5% |
| short64 | 32 | +19.7% | +18.4% | +20.0% |

The main demonstrated gains come from capacity-aware admission before dispatch, pooled growth and guarded gap-time moves. At long16 c8, disabling pre-warming gives identical makespan on all four traces; the gain there cannot be attributed to hiding copies. Pre-warming improves the average short64 c32 result by about 1.3 percentage points of CA makespan. The return forecast has small/mixed effects in these traces. These ablations remain available for the hardware comparison.

The hybrid loses to original GapShift-KV in 5 of its 24 individual trace/concurrency cases; the improvements are averages rather than guarantees. For example, long16 seed 3 c8 is 32.34s hybrid versus 31.50s GapShift-KV. On the original long16 c4 trace, hybrid is 41.47s versus CA 41.47s and GapShift-KV 43.54s.

The simulator does not implement vLLM’s exact scheduler, TPU kernels or tunnel jitter. The existing 8–16% GapShift-KV hardware gains remain separate evidence. No combined-policy hardware or collected HotpotQA result is claimed.

## Files and reproduction

- `runs.csv`: all 144 runs, design/validation split, times, relative changes and background work.
- `long16_summary.json`, `short64_summary.json`: simulator summaries with source, profile, trace and simulator hashes.
- `long16_table.md`, `short64_table.md`: simulator tables for the original traces and all-seed aggregates.
- `simulation_logs.zip`: all 144 raw JSONL simulation logs, organized by workload, trace and variant.

Run the following twice, using the appropriate trace list and concurrency levels:

```bash
python scripts/sim_compare.py \
  --trace logs/ec2_long16/ec2_long16.jsonl traces/sim/long16_s1.jsonl traces/sim/long16_s2.jsonl traces/sim/long16_s3.jsonl \
  --profiles logs/profiles_32768.json \
  --gpu capacity_tokens=214528 --tpu capacity_tokens=50880 \
  --concurrency 2 4 8 --reps 1 \
  --variants CA GAPSHIFT GAPSHIFT_KV GAPSHIFT_HYBRID GAPSHIFT_HYBRID_NO_PREWARM GAPSHIFT_HYBRID_NO_RETURNS \
  --out logs/sim_hybrid_long16
```

For short64, use `logs/ec2_short64/ec2_short64.jsonl` and `traces/sim/short64_s{1,2,3}.jsonl`, concurrency `8 16 32`, and a distinct output directory. Hardware commands are in `docs/gapshift_hybrid.md`.
