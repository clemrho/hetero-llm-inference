# 2026-12-02: GapShift-KV on EC2 L40S + Colab TPU v5e

Hardware comparison of CA, KVA, GapShift-KV with cold moves, and GapShift-KV
([design](../../docs/gapshift_kv.md)). All variants ran interleaved in one session
on the same servers with `scripts/compare_gapshift.py`, three repetitions each.
There were 48 runs and no failed workflows.

## Setup

| Item | Value |
|---|---|
| Model | Qwen/Qwen3-4B, bfloat16, prefix caching, `max_model_len` 32768 on both devices |
| GPU | EC2 g6e.xlarge (L40S), vLLM with `MAX_NUM_SEQS=8`, KV capacity 214,528 tokens |
| TPU | TPU v5e-1 (vLLM 0.32.0), KV capacity 50,880 tokens |
| Router | On the TPU host; GPU through an SSH tunnel, median keep-alive probe 116 ms |
| Profiles | `logs/profiles_32768.json`, collected on the same EC2 server on Dec 2 |
| Traces | `logs/ec2_long16/ec2_long16.jsonl` (c = 4, 8), `logs/ec2_short64/ec2_short64.jsonl` (c = 16, 32) |
| Logs | `logs/ec2_long16_kv/`, `logs/ec2_short64_kv/` (per-run JSONL, metadata, engine metrics, `summary.json`) |

The short64 trace also ran at 32k `max_model_len`, so that both servers kept a
single configuration. Its prompts reach 10.6k tokens. TPU KV capacity differs by
less than 0.1% between the 16k and 32k settings.

## Results

Makespan in seconds, mean ± standard deviation over three runs. Changes are
relative to CA, and positive means faster.

| Load | CA | KVA | GapShift-KV (cold moves) | GapShift-KV | Makespan | Workflow mean | Workflow p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| long16 c=4 | 43.4 ± 1.1 | 43.0 ± 0.5 | 46.4 ± 1.2 | 44.6 ± 0.7 | −2.8% | −4.3% | −13.3% |
| long16 c=8 | 34.9 ± 0.6 | 33.5 ± 1.0 | 33.1 ± 1.7 | **31.7 ± 0.2** | **+9.2%** | +7.6% | +2.8% |
| short64 c=16 | 38.4 ± 1.7 | 36.7 ± 0.2 | 35.9 ± 0.8 | **35.3 ± 0.7** | **+8.2%** | +8.7% | +26.8% |
| short64 c=32 | 43.0 ± 1.2 | 37.8 ± 0.3 | 35.5 ± 0.3 | **35.9 ± 0.2** | **+16.4%** | +11.7% | +28.2% |

![Makespan](makespan.png)

The TPU's cache is where the gain comes from. Values below are per-device foreground
calls over all three repetitions (`per_device.csv`):

| Load | Variant | TPU calls | TPU cache hit | TPU request mean (s) | GPU cache hit | GPU request mean (s) |
|---|---|---:|---:|---:|---:|---:|
| long16 c=8 | CA | 78 | 41% | 3.43 | 70% | 2.17 |
| long16 c=8 | GapShift-KV | 82 | 67% | 1.66 | 70% | 2.96 |
| short64 c=32 | CA | 274 | 7% | 6.24 | 71% | 2.69 |
| short64 c=32 | GapShift-KV | 347 | 41% | 2.72 | 69% | 4.05 |

![TPU cache hit and latency](tpu_cache.png)

**Moves and rebuild work**, totals over three runs:

| Load | Relieve moves | Balance moves | Rebuilds completed / started | Rebuilt prefill tokens |
|---|---:|---:|---:|---:|
| long16 c=4 | 6 | 2 | 3 / 8 | 24,877 |
| long16 c=8 | 7 | 2 | 5 / 9 | 43,752 |
| short64 c=16 | 20 | 1 | 3 / 21 | 12,288 |
| short64 c=32 | 48 | 7 | 5 / 51 | 16,457 |

Rebuilt tokens are under 1% of the foreground prompt tokens. No rebuild request
failed; unfinished rebuilds were cancelled when the tool returned.

## Findings

- **High load.** GapShift-KV is 8–16% faster than CA in makespan and 8–12% faster in
  mean workflow time. Workflow p95 falls by 27–28% on short64. Run-to-run spread is
  small next to these differences: the largest GapShift-KV standard deviation is
  0.7 s.
- **Mechanism.** Under CA the TPU holds more workflows than its 51k-token cache can
  keep. The GPU's cache is never the problem (69–75% hit for CA and GapShift-KV). GapShift-KV
  moves load off the TPU when its projected footprint exceeds the budget, which
  restores TPU reuse. The GPU absorbs the moved work: its per-request latency rises,
  but the total falls.
- **What each part contributes.**
  - Capacity-aware placement alone (KVA) gives 4–12% at the three high-load settings.
  - Gap-time moves add the rest.
  - Rebuilding the prefix during the gap helps on long16 c=8 (31.7 s vs 33.1 s for
    cold moves), where tool waits are 0.5–2 s.
  - On short64 the waits are 0.2–0.8 s and the GPU runs at most 8 sequences, so most
    rebuilds were cancelled; cold and rebuilt moves perform the same.
- **Low load (long16 c=4).** GapShift-KV is 2.8% slower than CA, and cold moves are
  6.9% slower. Few workflows exceed the TPU budget at this load, so relieve moves
  mostly shift work to the slower GPU path. The simulator predicted this regression
  on this trace (43.5 s vs 41.5 s simulated).
- **Comparison with GapShift v3** (`logs/ec2_long16_v3`, a separate session on the
  same server): v3 was +0.4%, +0.3% and +3.0% versus CA at long16 c = 2, 4, 8.
  GapShift-KV's long16 c=8 gain (+9.2%) is about three times larger.

## Simulator check

`scripts/sim_compare.py` predicted these outcomes before the hardware runs, on the
same traces:

| Load | Predicted makespan change vs CA | Measured |
|---|---:|---:|
| long16 c=4 | −5.0% | −2.8% |
| long16 c=8 | +7.5% | +9.2% |
| short64 c=16 | +8.3% | +8.2% |
| short64 c=32 | +12.2% | +16.4% |

The predicted changes come from the per-trace rows of
[`results/2026-12-01_sim_kv_affinity`](../2026-12-01_sim_kv_affinity/). The
simulator ran the trace once, at the older 16k TPU and GPU settings for short64.

## Reproduce

```bash
python scripts/compare_gapshift.py --trace logs/ec2_long16/ec2_long16.jsonl --profiles logs/profiles_32768.json \
    --variants CA KVA GAPSHIFT_KV GAPSHIFT_KV_COLD --concurrency 4 8 --reps 3 --out logs/ec2_long16_kv
python scripts/compare_gapshift.py --trace logs/ec2_short64/ec2_short64.jsonl --profiles logs/profiles_32768.json \
    --variants CA KVA GAPSHIFT_KV GAPSHIFT_KV_COLD --concurrency 16 32 --reps 3 --out logs/ec2_short64_kv
python analysis/plot_kv_comparison.py --runs long16=logs/ec2_long16_kv short64=logs/ec2_short64_kv \
    --out results/2026-12-02_ec2_gapshift_kv
```

## Limits

- **Small samples.** Three repetitions per configuration, on one synthetic trace per
  shape. p95 values come from 16 or 64 workflows per run.
- **One serving configuration.** GPU `MAX_NUM_SEQS=8` with the GPU behind an SSH
  tunnel. A larger GPU batch limit or a co-located router changes the balance for
  every policy.
- **No HotpotQA trace yet.** Real-workflow traces have not been replayed.
- **v3 comparison.** The v3 numbers come from a different session and are not
  interleaved with these runs.
