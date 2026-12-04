# GapShift hybrid: combine KV admission and v3 cost checks

The `hannah/hotpotqa-traces` branch contains two distinct additions: a HotpotQA
ReAct trace collector and a KV-aware scheduler. `GAPSHIFT_HYBRID` combines the
scheduler with v3. It accepts the existing synthetic and HotpotQA trace format.
`GAPSHIFT`, `KVA` and `GAPSHIFT_KV` remain separate controls with their existing
decision rules.

Implementation: `router/hybrid.py`, called by the shared router/replay path.

## Admission and history

- Use Hannah's measured KV budgets and least-in-flight first placement among
  devices with room during bootstrap and under higher workflow occupancy.
  After service observations exist, low-occupancy placement uses measured
  path/congestion cost among feasible homes. `--hybrid_ca_placement` preserves
  the original placement rule. Learn prompt growth per workflow and share completed growth
  observations with new workflows.
- Reserve the block-rounded projected footprint **before sending a request**.
  KVA's original accounting updates when a call completes, so simultaneous first
  calls can all see space that other outstanding calls will occupy. The hybrid
  uses v3's transactional reservations to cover that first wave.
- Keep current footprint and forecast growth separate. Physical capacity and
  blocks come from backend metrics/profile metadata; the code contains no L40S
  or TPU capacity constants.
- Keep a healthy home for foreground continuations. Migration is decided during
  tool gaps; a fresh foreground latency estimate alone does not trigger a cold move.

## Gap moves

Hannah's controller moves whenever the projected home exceeds its budget, even
when the rebuild is cancelled. That helps under cache thrashing but regresses on
the low-load long16 hardware run. The hybrid applies v3's cost and interference
estimates before making such a commitment:

1. Forecast overflow alone is insufficient for a forced relief move. Known
   occupancy must exceed actual capacity to earn a cache-relief credit.
2. Estimate avoided peer rebuild work as the sum of each peer's profiled cold/warm
   prefill difference, weighted by `min(1, overflow / moved_footprint)`. A small
   overcommit receives a small credit rather than assuming every peer will miss.
3. Compare destination cost plus rebuild/interference work with staying plus the
   relief credit. Require the existing migration margin and an online absolute
   prediction-error allowance. Balancing moves also require Hannah's workflow
   imbalance condition, unless the projected home is over budget.
4. Consider measured full and partial prefix lengths, with at most a 1-token
   generation. Charge the token budget before scheduling. Skip a rebuild when
   predicted duration plus observed prediction error cannot fit the predicted gap.
5. At actual tool return, cancel an unfinished rebuild and recheck health, KV
   headroom and benefit. Optional moves require a completed/reusable copy. A cold
   relief move can still proceed when actual pressure remains and the estimated
   avoided peer work covers the added destination cost.

The source allocation remains available for rollback while the destination is
reserved. Planned departures are excluded from future demand so concurrent gaps
do not all try to relieve the same overflow. A rejected, failed or interrupted
move restores its provisional destination reservation. Completed foreground
calls and workflow completion release obsolete allocations.

## Returning tool traffic

The planner tracks expected return times and uncertainty for workflows currently
waiting on tools, using completed gap observations. It adds their expected load
to gap-time destination scores. It retains KVA's first-placement rule rather
than changing initial homes to chase this uncertain timing prediction.

`--hybrid_return_weight 0` disables that forecast. Current simulation ablations
show small and mixed effects from this term; it is not the demonstrated source
of the large high-load gain. Admission and selective migration account for most
of the improvement. The no-prewarm control also matches the hybrid's long16 c8
makespan in these simulations, so those gains must not be attributed to hiding
rebuilds alone.

The planner never reads future trace steps, `steps_planned`, actual future tool
duration, answer correctness or the next prompt. `--gap_mode oracle` is rejected
for this policy. Cancelled prefill work is retained in the charged budget and
reported as unmeasured rather than counted as free.

## Hardware comparison

Run on the TPU/router host after syncing this branch. The existing healthy 32K
servers and profiles can be reused when their settings/client path match.
Use a new dated output directory for this code revision.

```bash
cd ~/hetero-llm-inference
RUN_ID="$(date -u +%Y%m%d_%H%M%SZ)_$$"
RUN_DIR="logs/ec2_long16_hybrid_${RUN_ID}"
mkdir -p "$RUN_DIR"
set -o pipefail
python -u scripts/compare_gapshift.py \
  --trace logs/ec2_long16/ec2_long16.jsonl \
  --profiles logs/profiles_32768.json \
  --variants CA GAPSHIFT GAPSHIFT_KV GAPSHIFT_HYBRID GAPSHIFT_HYBRID_NO_PREWARM \
  --concurrency 4 8 --reps 5 \
  --out "$RUN_DIR" 2>&1 | tee -a "$RUN_DIR/console.log"
```

This is 50 interleaved configurations. Repeat with the short64 trace,
`--concurrency 16 32`, and a separate output directory. Keep the 32K serving
configuration and the same profile for both traces when reproducing the
comparison. `GAPSHIFT_HYBRID_NO_RETURNS` isolates the return forecast; `KVA` is
also available as an admission-only control. Matching completed runs can resume
with their original directory; partial runs still require archiving before retry.

## HotpotQA

The collector records real ReAct step counts, lengths and tool timings. Replay
reconstructs token-ID prefixes; it measures serving performance, while answer
accuracy belongs to collection metadata. No collected HotpotQA trace is present
in this checkout, so no HotpotQA speedup or accuracy result is claimed.

With a ready matching model endpoint, collect a trace locally on the TPU host:

```bash
python -m pip install datasets
RUN_ID="$(date -u +%Y%m%d_%H%M%SZ)_$$"
TRACE="traces/hotpotqa_wiki_${RUN_ID}.jsonl"
python traces/collect_hotpotqa.py --llm_url http://127.0.0.1:8000 \
  --model Qwen/Qwen3-4B --max_model_len 32768 --tool wiki --n 50 --out "$TRACE"
```

Profile the trace's full token range from the router location while both servers
are idle. Real QA prompts can start below the old 1K minimum; a grid such as
`256 512 1024 2048 4096 8192 16384 32512` covers a broader range for 32K servers.
Then pass that trace and profile to the same comparison command. `--tool context`
uses near-zero local tool timings; retain that limitation when interpreting its
gap results.

## Validation

The [audit](gapshift_audit.md) corrects simulator eviction order and streaming
return delay, and adds observed copy-use feedback and timing-error margins.
Use fresh simulation results for this revision. The original figures below
used the earlier model. Raw results of the separate cloud evaluation were not
transferred to this Mac checkout.

The existing tests plus hybrid transaction, cancellation, capacity, forecasting
and replay cases pass. The calibrated simulator was evaluated on the existing
long16/short64 traces and three additional seeds per shape. Seeds 2–3 were held
out from hybrid design. Full numbers, ablations, hashes and raw simulation logs
are in `results/gapshift_hybrid/`.

The simulator approximates the engines and tunnel. Hardware measurements are
required to establish the combined policy's actual speedup. Gains are not
uniform: original GapShift-KV wins some individual simulated configurations.
