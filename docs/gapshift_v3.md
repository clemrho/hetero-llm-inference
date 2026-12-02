# Benefit-aware GapShift (v3)

V2's completed long16 comparison reduced legacy makespan at concurrency 8 but
remained slower than CA: 38.13 vs 34.07 seconds. At concurrency 4 it took 45.78
seconds versus CA's 42.51 seconds. Nineteen of its 20 capacity-triggered moves at
concurrency 4 selected a destination with worse predicted request latency. All
34 such moves at concurrency 8 did so. Hard admission removed the cached home
even when its latency prediction was better.

V3 changes that decision rule. These observations motivate the implementation;
they do not measure v3 performance.

## Known footprint versus growth forecast

Each workflow keeps separate block-rounded counts for its current prompt/output
and its next-growth forecast. Tool gaps retain both. Speculative future growth
is not treated as memory already occupied. A partial prewarm accounts for the
known prefix it actually requested while retaining its destination forecast.
Failures, cancellations and workflow completion release or restore both counts.

These remain controller estimates, not engine-side cache pins. Other clients,
cache block rounding and eviction can differ from the estimates.

## Soft foreground pressure and affinity

A request must individually fit the measured device capacity. Aggregate known
overcommit adds a prefill-cost penalty rather than excluding a healthy cached
home. The penalty uses current sizes and actual capacity, not a sum of forecast
growth reservations. Optional background copies still require admission headroom.
Cache-residency accounting uses the actual capacity; a 90% background budget is
not an eviction threshold for an already cached foreground prefix.

Placement also prices the estimated extra latency imposed on outstanding requests
using the learned contention slope and expected overlap. This system objective
is separate from the request's own latency prediction: it does not inflate finish
reservations or train the latency estimator as though externality were measured.

An unwarmed move from a cached home must clear the existing absolute/relative
margin plus half the destination's estimated known-prefix rebuild work. Completed
warmed copies retain the smaller switching margin and arrival-time load checks.
There is no hard foreground exclusion based solely on aggregate KV pressure.
Device failure or an individually oversized request may still require moving.

Pressure/interference costs are heuristics, not guarantees of global optimality.
Defaults are 1.0 for `--kv_pressure_weight` and `--placement_interference_weight`,
and 0.5 for `--cold_migration_weight`. Zero isolates the corresponding component
in an ablation. The router uses current-run history and profiles, never saved
benchmark timings, future trace steps, or actual future tool durations.

## Version selection

| Selection | Controller | Analysis label |
|---|---|---|
| `--policy GAPSHIFT` | v3, soft pressure and interference-aware placement | `balanced` |
| `--policy GAPSHIFT --gapshift_v2` | preserved v2, hard capacity admission | `capacity` |
| `--policy GAPSHIFT --legacy_gapshift` | original profile-based controller | `legacy` |

CA/LB/FF/RR/PROFILE and single-device routing rules are unchanged. Controller
settings and source hashes remain embedded in every run. Comparison defaults
are now CA, LB, PROFILE, GAPSHIFT_V2 and GAPSHIFT; GAPSHIFT_LEGACY remains optional.

## Focused comparison

On the TPU/router host, use the existing healthy 32K servers, tunnel and profile:

```bash
cd ~/hetero-llm-inference
RUN_DIR="logs/ec2_long16_gapshift_v3_$(date -u +%Y%m%d_%H%M%SZ)_$$"
mkdir -p "$RUN_DIR"
set -o pipefail
python -u scripts/compare_gapshift.py \
  --trace logs/ec2_long16/ec2_long16.jsonl \
  --profiles logs/profiles_32768.json \
  --variants CA GAPSHIFT_V2 GAPSHIFT \
  --concurrency 2 4 8 --reps 5 \
  --out "$RUN_DIR" 2>&1 | tee -a "$RUN_DIR/console.log"
```

This interleaves 45 configurations. The UTC timestamp separates independent
batches, and `console.log` retains terminal output alongside the JSONL results.
To resume the same comparison, set `RUN_DIR` to its original directory instead
of generating a new timestamp; matching completed configurations are skipped.
An incomplete configuration still requires archiving before retrying.
Omitting `--out` also selects a timestamped directory automatically.

Changes to the controller, source or comparison plan invalidate old resume
markers; choose a new directory for those changes. Keep the completed
v2 logs and archived failures unchanged. Notebook sweeps append a shared UTC
`RUN_ID` to `_v3` names and their profiles; server/tunnel logs are dated per launch.
Controller-only changes do not require model-server restarts. Regenerate profiles
if model, serving parameters or client network path changes.

Evaluate makespan, workflow latency, TTFT, cache reuse, device distribution,
foreground failures and added prefill work. Retain interrupted attempts in the
reliability record. Use the existing trace for regression, then repeat the same
variant matrix on another trace seed to check generalization. Real accelerator
measurements are required to establish whether v3 beats CA.
