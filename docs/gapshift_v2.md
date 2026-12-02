# Capacity-aware GapShift

This documents v2, now selected with `--gapshift_v2`. The latest default is
[benefit-aware v3](gapshift_v3.md). To reproduce the v1/v2 comparison below, add
`--variants CA LB PROFILE GAPSHIFT_LEGACY GAPSHIFT_V2` to its command. Current
comparison defaults include v3 and v2 instead of v2 and the original controller.

The November 29–30 logs show that the original controller frequently predicted
TPU cache hits that did not occur. In long16 at concurrency 8, 48/57 TPU requests
with a predicted nonzero prefix returned zero cached tokens. Reported 32K KV
capacities were 50,880 TPU tokens versus 210,944 GPU tokens. These are observations
from the saved experiment, not constants used by the controller.

The new default `GAPSHIFT` implements the following changes. PROFILE, CA, LB,
FF, RR, PS and single-device rules retain their existing routing implementations.
Use `--legacy_gapshift` to select the original GapShift algorithm for comparison.

## Placement and memory

1. Discover capacity and block size from `vllm:cache_config_info` in `/metrics`.
   The profiler saves them; replay refreshes capacity from live engine snapshots
   for the new controller. Effective capacities are embedded in run metadata.
2. Reserve a block-rounded workflow budget: current prompt, requested output,
   and next growth estimated from completed steps (512-token prior initially).
3. Retain the lease during tool waits. Candidate placements must fit a default
   90% capacity budget, including other workflows and staged destination copies.
4. Preserve the current home unless memory/health requires moving or the saving
   exceeds `margin + max(migration_min_s, migration_relative_gain * home_cost)`.
   Defaults are 0.05 seconds, 0.15 seconds and 0.15. These are configurable
   heuristics, not measured universal optima.
5. If both devices exceed their budget, choose the smaller relative overrun,
   then estimated latency. This explicit `capacity_fallback` avoids deadlock.

Leases are controller estimates, not engine-side cache pins. The engine may
still evict a prefix. Unknown capacity disables that device's capacity gate;
there is no hardware-specific guess. Profiler capacity flags remain available
when engine metadata is unavailable. External clients can consume untracked KV.

## Latency and cache feedback

The original reservation model approximates a serial queue with one lane by
default. The new controller applies an online contention model to profile service:

`estimated_latency = profile_service * (latency_bias + contention_slope * outstanding_requests)`

Initial bias is 1 and contention slope is 0.25. Completed foreground requests
update these using an EWMA of weight 0.2. Training concurrency is the time-weighted
number of other active requests over the request's lifetime. Background requests
contribute to contention but do not train the foreground model. Gap predictions
discount requests expected to finish before the gap ends; overdue requests remain
visible until their actual response completes.

When token usage is available, training uses profile service for the actual cache
hit, so a miss is not charged again as contention. A separate cache-confidence
estimate learns from actual versus predicted cached tokens; routing blends warm
and cold costs accordingly. All feedback comes from this run's completed requests,
not future trace steps or saved test results. This is an adaptive approximation,
not a calibrated engine scheduler.

## Prewarming

Existing full/partial known-prefix actions, history-only gap estimates, work/token
budgets, cancellation and backoff remain. The new controller additionally requires
room for the estimated destination request, reserves its lease before issuing
background work, and charges an eviction penalty near the destination's budget.
The new load ceiling is four outstanding requests (`--background_max_inflight`),
instead of the legacy one-request ceiling. A candidate must still fit its gap and
capacity budget. Its score also charges estimated aggregate delay to outstanding
requests, using learned contention and estimated rebuild overlap. This permits
spare batch capacity to be used without treating every busy engine as idle.
The interference weight defaults to 1; it is an approximation, not a guarantee
of foreground priority. `--background_max_inflight 0` restricts work to idle targets.

A completed prewarm creates a candidate copy; it does not change the home. Only
a successful foreground call commits placement and releases the other lease.
A warmed candidate uses the smaller arrival switching margin, but placement
still checks current load, capacity and estimated residency. Failed/cancelled
actions roll back the target lease and retain their work charge.

## Run a controlled comparison

Run on the TPU/router host with both servers healthy, matching model/context,
and the SSH tunnel open. Controller-only changes do not require server restarts.
The comparison runner defaults MODEL/GPU_URL/TPU_URL to the saved profile values;
explicit terminal environment settings take precedence and must match the profile.

```bash
cd ~/hetero-llm-inference
python scripts/compare_gapshift.py \
  --trace logs/ec2_long16/ec2_long16.jsonl \
  --profiles logs/profiles_32768.json \
  --concurrency 2 4 8 --reps 5 \
  --out logs/ec2_long16_gapshift_v2
```

This runs CA, LB, PROFILE, original GapShift and new GapShift in reproducibly
randomized order within each repetition: 75 runs. Both controllers use the current
revision, with the original algorithm explicitly selected. Existing traces and
logs are preserved. The notebook's new sweeps use `_v2` directories.

For every main baseline, append:

```bash
--variants GPU_ONLY TPU_ONLY LB FF CA RR PROFILE GAPSHIFT_LEGACY GAPSHIFT
```

For a smaller first check, use `--concurrency 4 8 --reps 3` and a fresh output
directory. For short64, use `logs/ec2_short64/ec2_short64.jsonl`, concurrency
8/16/32 and profiles matching current server settings. A new comparison directory
is required when source, profile, trace or plan changes.

Optional variants `GAPSHIFT_NO_PREWARM` and `GAPSHIFT_FIXED_HOME` retain the other
new components. Disabling prewarming is no longer equivalent to PROFILE.
`--dry_run` prints the plan without contacting servers or writing results.

Each successful run checkpoints `summary.json`; `comparison.json` records the
plan, seed and trace/profile/source hashes. Analysis labels `gapshift_variant`
as `legacy` or `capacity`, preserves distinct aggregation groups, and reports
cache-prediction misses and placement reasons. Per-run latency and prewarm work
remain separate.

The saved diagnostics motivate this implementation; they do not measure its
speed. Local protocol/admission tests use mocked HTTP backends. Establish gains
with repeated hardware measurements of makespan, workflow latency, TTFT, failures
and added prefill work.
