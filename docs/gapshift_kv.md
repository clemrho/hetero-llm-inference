# GapShift-KV: capacity-aware affinity with gap-time migration

## Why the earlier controllers lose to CA

The EC2 sweeps (`logs/ec2_long16`, `logs/ec2_short64`) show that the binding
constraint is the TPU's prefix-cache capacity, not the accuracy of latency
predictions. The engines report 50,880–50,912 KV tokens on the TPU v5e and
210,944–213,504 on the L40S. A long16 workflow reaches 27k tokens; a short64
workflow reaches 10.6k.

Per-device breakdown of the hardware runs (`analysis/kv_diagnosis.py`, all
repetitions; full tables in
[`results/2026-12-01_sim_kv_affinity`](../results/2026-12-01_sim_kv_affinity/)):

| Run | Device | Calls | Request mean (s) | Cache hit |
|---|---|---:|---:|---:|
| long16, c=8, CA | GPU / TPU | 112 / 80 | 2.41 / 3.49 | 70% / 39% |
| long16, c=8, PROFILE | GPU / TPU | 104 / 88 | 2.05 / 6.08 | 62% / **9%** |
| long16, c=8, GapShift (Nov 29) | GPU / TPU | 107 / 85 | 1.90 / 6.70 | 66% / **7%** |
| short64, c=32, CA | GPU / TPU | 492 / 276 | 2.58 / 6.39 | 71% / **8%** |
| short64, c=32, PROFILE | GPU / TPU | 455 / 313 | 2.24 / 9.25 | 55% / **4%** |

- When it hits its cache, the TPU is the faster device from the router's point
  of view: on short64 its TTFT is about 0.1 s versus 0.25 s for the GPU, which
  sits behind the SSH tunnel.
- CA assigns homes by in-flight count without looking at KV. At high load it
  places more workflows on the TPU than its cache holds, so continuations there
  lose their prefixes.
- PROFILE and the earlier GapShift runs in the table favour the TPU by request
  latency; those runs reach only 4–9% TPU cache hit. V3 adds memory pressure and
  interference costs and should be evaluated separately from those older runs.

The optional [hybrid controller](gapshift_hybrid.md) preserves these KV policies
as controls and combines capacity admission with v3 cost and uncertainty checks.

## Controller

Implemented in [`router/kv_affinity.py`](../router/kv_affinity.py) and selected
with `--policy KVA` or `--policy GAPSHIFT_KV`.

**Footprint accounting.** Each active workflow carries a projected next-step KV
footprint:

> current prompt + output + growth learned from its completed steps + next output

The prior growth estimate is shared across workflows. Device capacity comes from
the engine's `vllm:cache_config_info`; replay saves it in the run metadata. The
budget is `kv_budget_fraction` × capacity (default 0.9).

**First placement (KVA).** Among the devices whose projected total plus the new
workflow fits the budget, choose the one with the fewest in-flight requests,
which is CA's rule; ties go to the GPU. If no device fits, choose the device with
the lowest relative overcommit.

**Continuations.** Strict affinity. A home changes only through a gap-time move
or a backend failure.

**Gap-time moves (GAPSHIFT_KV).** These are decided when a workflow starts a tool
wait, from history only:

| Trigger | Condition | Outcome if the rebuild has not finished when the tool returns |
|---|---|---|
| relieve | Home's projected footprint exceeds its budget, and the destination has room | Move anyway: staying evicts other workflows' prefixes |
| balance | Home has at least `kv_balance_margin + 1` more workflows than the destination, the destination has room, and the predicted rebuild fits the predicted gap | Stay |

How a move is carried out:
- The known prefix is rebuilt on the destination with a 1-token request while the
  tool runs. If the tool returns first, the rebuild is cancelled; blocks the engine
  already computed remain cached.
- At most `kv_max_prewarms` rebuilds run at once (default 2).
- `--kv_cold_moves` makes the same decisions without rebuilding (ablation).

The design guarantees that GapShift-KV never makes a cold migration on the critical
path to chase a latency estimate. The only foreground cost it can add is a relieve
move whose rebuild did not finish. KVA alone is CA restricted by measured capacity.

## Calibrated simulator

Hardware time is limited, so the controller was developed against
[`replay/sim_vllm.py`](../replay/sim_vllm.py). It is an engine model with:
- block-level prefix caching and LRU eviction;
- the measured KV capacity and block size;
- continuous batching with `max_num_seqs` (8 on the GPU, matching `serve.sh`) and
  a per-step token budget;
- a client-path delay that includes request upload over the tunnel.

Its constants are fitted to `logs/profiles_*.json`. Simulated cold TTFT is within
15% of the profile at every length, and within 9% from 8k tokens up (16k: 1.38 s
simulated vs 1.43 s measured on the GPU; 1.28 s vs 1.27 s on the TPU).

[`scripts/sim_compare.py`](../scripts/sim_compare.py) runs the unchanged router,
replay worker loop and analysis against two simulated engines in virtual time. A
60-second replay takes under a second of CPU.

**Validation against hardware** (same traces, makespan in seconds, simulation /
hardware):

| Suite | c | CA | LB | PROFILE | TPU_ONLY |
|---|---:|---:|---:|---:|---:|
| long16 | 4 | 41.5 / 45.0 | 48.9 / 50.9 | 42.8 / 46.4 | 91.3 / 84.6 |
| long16 | 8 | 35.0 / 36.6 | 42.4 / 40.9 | 47.1 / 46.3 | 100.1 / 98.3 |
| short64 | 16 | 41.4 / 37.5 | 45.7 / 43.1 | 55.9 / 49.7 | 123.3 / 113.7 |
| short64 | 32 | 43.6 / 44.6 | 47.0 / 42.6 | 55.0 / 50.3 | 123.5 / 113.7 |

The simulator reproduces the ordering of the baselines and the PROFILE and
TPU_ONLY collapse at high load. One ordering it misses: at short64 c=32 it ranks CA
ahead of LB, the opposite of hardware.

It does not model vLLM's exact scheduler, TPU-specific kernels, or tunnel jitter.
All simulated numbers are estimates for design decisions, not results.

## Simulated comparison

Over four traces of each shape: the hardware trace plus seeds 1–3 in `traces/sim/`.
Mean change relative to CA, makespan / workflow mean; positive means faster.

| Variant | long16 c=2 | c=4 | c=8 | short64 c=8 | c=16 | c=32 |
|:---|---:|---:|---:|---:|---:|---:|
| PROFILE | +1.3 / +0.6 | −13.5 / −16.7 | −19.0 / −26.2 | −15.2 / −15.2 | −38.0 / −40.5 | −12.6 / −15.5 |
| GapShift v3 | +1.6 / +0.4 | +0.3 / +0.1 | +5.8 / +2.4 | −1.5 / −1.1 | +2.4 / +1.5 | +10.3 / +4.3 |
| KVA | 0.0 / 0.0 | +1.3 / +1.5 | +12.9 / +6.7 | 0.0 / 0.0 | +1.5 / +2.3 | +6.1 / +1.7 |
| GapShift-KV, cold moves | +1.2 / +1.4 | +0.6 / +0.9 | +9.0 / +8.1 | +0.3 / +0.1 | +2.9 / +3.1 | +12.8 / +10.0 |
| **GapShift-KV** | +2.0 / +2.4 | +0.4 / +1.1 | **+13.1 / +10.1** | +0.3 / −0.1 | +2.5 / +2.7 | **+12.7 / +10.0** |

- **Low load.** With few workflows everything fits in KV, and GapShift-KV is CA,
  within ±2%.
- **High load.** KVA alone removes most of the TPU thrashing at long16 c=8. Gap-time
  moves add the workflow-latency gain and the short64 c=32 gain.
- **Rebuild versus cold moves.** Rebuilding the prefix during the gap helps when
  gaps are long enough (long16, 0.5–2 s tool waits). With short64's 0.2–0.8 s waits
  and a GPU limited to 8 running sequences, relieve rebuilds rarely start before the
  tool returns, so they behave like cold moves.
- **A trace where it loses.** On the hardware long16 trace at c=4, GapShift-KV is
  slower than CA (43.5 s vs 41.5 s). That run made two relieve moves, whose rebuilds
  were cancelled, and one balance move. Averaged over four traces the difference is
  +0.4%.

## Hardware results (Dec 2)

[`results/2026-12-02_ec2_gapshift_kv`](../results/2026-12-02_ec2_gapshift_kv/):
EC2 L40S plus TPU v5e, three interleaved repetitions per configuration, no failed
workflows. Makespan change relative to CA (positive means faster):

| Variant | long16 c=4 | long16 c=8 | short64 c=16 | short64 c=32 |
|:---|---:|---:|---:|---:|
| KVA | +0.9% | +4.0% | +4.5% | +12.1% |
| GapShift-KV, cold moves | −6.9% | +5.2% | +6.6% | +17.5% |
| **GapShift-KV** | −2.8% | **+9.2%** | **+8.2%** | **+16.4%** |

- **Where the gain comes from.** TPU cache hit rises from 41% to 67% (long16 c=8) and
  from 7% to 41% (short64 c=32). TPU request latency falls from 3.4 s to 1.7 s and from
  6.2 s to 2.7 s.
- **Tail latency.** Workflow p95 falls by 27–28% on short64.
- **Low load.** At long16 c=4 relieve moves cost more than they save, as the simulator
  predicted for this trace.

## Running it on hardware

Use the existing servers, tunnel and profiles. These commands use the comparison
runner's randomized interleaving:

```bash
python scripts/compare_gapshift.py \
  --trace logs/ec2_long16/ec2_long16.jsonl --profiles logs/profiles_32768.json \
  --variants CA KVA GAPSHIFT_KV GAPSHIFT_KV_COLD --concurrency 4 8 --reps 3 \
  --out logs/ec2_long16_kv

python scripts/compare_gapshift.py \
  --trace logs/ec2_short64/ec2_short64.jsonl --profiles logs/profiles_16384.json \
  --variants CA KVA GAPSHIFT_KV GAPSHIFT_KV_COLD --concurrency 16 32 --reps 3 \
  --out logs/ec2_short64_kv
```

The Dec 2 runs used the 32k servers and `logs/profiles_32768.json` for both traces.
That keeps one serving configuration throughout; short64 prompts reach 10.6k tokens. The four variants at two concurrency levels
and three repetitions come to 24 runs, roughly 25 minutes for long16 and 30 minutes
for short64.

Report:
- makespan, workflow mean and p95, TTFT;
- cache hit per device (`analysis/kv_diagnosis.py`);
- the number of moves by trigger (`gap_decisions` in the summary);
- rebuilt prefill tokens (`prewarm_uncached_tokens`).

## Simulator commands

```bash
python scripts/sim_compare.py \
  --trace logs/ec2_long16/ec2_long16.jsonl traces/sim/long16_s1.jsonl traces/sim/long16_s2.jsonl traces/sim/long16_s3.jsonl \
  --profiles logs/profiles_32768.json --concurrency 2 4 8 --reps 1 \
  --variants CA LB PROFILE GAPSHIFT KVA GAPSHIFT_KV_COLD GAPSHIFT_KV \
  --hardware logs/ec2_long16/summary.json --out logs/sim_long16

python scripts/sim_compare.py \
  --trace logs/ec2_short64/ec2_short64.jsonl traces/sim/short64_s1.jsonl traces/sim/short64_s2.jsonl traces/sim/short64_s3.jsonl \
  --profiles logs/profiles_16384.json --max_model_len 16384 \
  --gpu capacity_tokens=213504 --tpu capacity_tokens=50912 block=32 \
  --concurrency 8 16 32 --reps 1 \
  --variants CA LB PROFILE GAPSHIFT KVA GAPSHIFT_KV_COLD GAPSHIFT_KV \
  --hardware logs/ec2_short64/summary.json --out logs/sim_short64
```

The simulator is deterministic for a given trace, so `--reps 1` is enough there;
variation comes from the trace seeds. The `traces/sim/` files come from
`traces/gen_synthetic.py` with the long16 and short64 parameters and `--seed 1|2|3`.

## Limits

- Footprints are client-side estimates. Other clients, block rounding and the
  engine's own eviction order can differ.
- Growth is learned from completed steps only. The first steps of a run use the
  shared prior (`--growth_tokens`).
- KV capacity is the TPU's binding constraint at these model and memory settings.
  On hardware with more memory per device, KVA reduces to CA.
- Raising the GPU's `MAX_NUM_SEQS` above 8 changes the load balance for every
  policy. Hardware comparisons should keep one serving configuration per table.
