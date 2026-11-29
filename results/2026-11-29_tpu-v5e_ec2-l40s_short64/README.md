# 2026-11-29 · TPU v5e + EC2 L40S · all policies incl. PROFILE / GAPSHIFT (Keyi)

First run with the profile-based router and GapShift, on branch `keyi/ec2-gapshift` (commit 60eda16).
Raw output: [short64_output.txt](short64_output.txt), [quick12_output.txt](quick12_output.txt),
[profile_output.txt](profile_output.txt).

## Setup

- Router + vLLM-TPU 0.34.0 on a TPU v5e-1 runtime; GPU = EC2 L40S reached over SSH tunnel.
- Qwen3-4B, bf16, `max_model_len` 16384, prefix caching on both; GPU `max_num_seqs` 8.
- Trace: 64 synthetic workflows, 3 or 5 steps, initial context 2048 or 8192 (max ~10.6k),
  **tool wait 0.2–0.8 s**, output 20–60 tokens. Concurrency 8 / 16 / 32, 3 reps.
- GapShift defaults at the time: `max_prewarms=1`, `prewarm_max_inflight=1`, no cache capacities,
  `queue_parallelism=1` on both devices.

## Profile (unloaded, from the router's location)

| n | GPU cold | GPU warm | TPU cold | TPU warm |
|---|---|---|---|---|
| 1024 | 0.226 | 0.192 | 0.058 | 0.022 |
| 4096 | 0.357 | 0.227 | 0.227 | 0.027 |
| 8192 | 0.575 | 0.310 | 0.510 | 0.033 |
| 16128 | 1.581 | 0.563 | 1.250 | 0.045 |

GPU numbers include the ~114 ms Colab→EC2 round trip (probe median 113.9 ms; TPU 1 ms).
Unloaded, the local TPU is faster than the remote GPU at every length.

## Results (mean of 3 reps)

| conc | policy | makespan (s) | wf mean (s) | TTFT p99 (s) | cache hit | wf switched | prewarms done/tried |
|---|---|---|---|---|---|---|---|
| 8 | **CA** | **47.4** | **5.66** | 1.32 | 71.7% | 0 | – |
| 8 | PROFILE | 53.0 | 6.36 | 1.41 | 58.7% | 36 | – |
| 8 | GAPSHIFT | 53.6 | 6.42 | 1.41 | 57.8% | 38 | 0/1 (total) |
| 8 | LB | 55.1 | 6.64 | 1.56 | 49.9% | 51 | – |
| 8 | GPU_ONLY | 62.5 | 7.54 | 2.70 | 71.6% | 0 | – |
| 8 | TPU_ONLY | 85.3 | 10.44 | 2.60 | 45.9% | 0 | – |
| 16 | **CA** | **37.5** | **8.69** | 2.85 | 61.0% | 0 | – |
| 16 | LB | 43.1 | 10.02 | 2.86 | 44.7% | 46 | – |
| 16 | PROFILE | 49.7 | 11.72 | 4.66 | 39.9% | 45 | – |
| 16 | GAPSHIFT | 52.9 | 12.43 | 4.30 | 36.1% | 44 | 1/2 (total) |
| 16 | GPU_ONLY | 52.6 | 12.32 | 6.03 | 71.6% | 0 | – |
| 16 | TPU_ONLY | 113.7 | 27.52 | 7.12 | 4.1% | 0 | – |
| 32 | LB | **42.6** | 18.83 | 6.20 | 38.4% | 50 | – |
| 32 | CA | 44.6 | **17.30** | 5.87 | 46.6% | 0 | – |
| 32 | GAPSHIFT | 49.5 | 21.48 | 10.53 | 34.7% | 46 | 0/0 |
| 32 | PROFILE | 50.3 | 21.87 | 11.15 | 33.2% | 50 | – |
| 32 | GPU_ONLY | 62.6 | 28.79 | 11.47 | 58.7% | 0 | – |
| 32 | TPU_ONLY | 113.7 | 51.87 | 14.28 | 2.8% | 0 | – |

## Why GapShift did not help here

1. **It almost never pre-warmed** (3 attempts in 9 runs × 256 calls), so GAPSHIFT ≈ PROFILE.
   - `prewarm_max_inflight=1`: a destination with more than one request in flight was skipped.
     At concurrency ≥ 8 both devices nearly always have more.
   - Tool waits of 0.2–0.8 s: the conservative gap estimate (mean − 1 std ≈ 0.3 s) is shorter than
     any GPU rebuild (≥ 0.23 s at 1k tokens, 0.36 s at 4k, mostly network + queue), so most
     candidates fail "rebuild fits in the gap".
2. **PROFILE itself loses to CA**: it moves 36–50 of 64 workflows and gives up 13–25 points of hit rate.
   - `queue_parallelism=1`: the queue model treats each engine as serial, so a few in-flight requests
     look like seconds of queue and push workflows to the other device.
   - No cache capacity: TPU_ONLY at concurrency 16 has a 4% hit rate (v5e KV cache thrashes), but the
     router's cache table still believes TPU holds every prefix for 30 s, and TPU warm cost in the
     profile is only 0.02–0.045 s, so it keeps sending work to TPU and missing.
3. The unloaded profile says TPU is faster, but under load TPU saturates first (TPU_ONLY makespan is
   flat at ~114 s from c16). The cost model only sees the unloaded speed.

Fixes on branch `yanze/gapshift-opt`: see [docs/gapshift.md](../../docs/gapshift.md#changes-after-the-first-ec2-run-2026-11-29).
