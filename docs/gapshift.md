# GapShift implementation

The starting design comes from Section 3.4 of `11868_report.pdf` and Section 3.5
of the Markdown midterm report. Each backend hosts a full model replica. A
pre-warm rebuilds a known prefix through an ordinary one-token completion;
it does not transfer KV tensors or separate prefill from decode.

The current controller adds partial-prefix actions, arrival-time rechecking,
shared gap estimates and limits on redundant prefill. These are implementation
extensions that still require evaluation on the real EC2/TPU pair.

## Routing and pre-warming

PROFILE chooses each foreground request by predicted queue + cached-prefill +
decode cost. GAPSHIFT uses the same decision at arrival, with a margin that
preserves affinity when the predicted saving is small. A successful pre-warm
creates another possible cached placement; it does not force the next request
onto a destination whose load has changed. `--no_arrival_recheck` restores a
fixed home between successful pre-warms for a separate ablation.

At a tool gap, GapShift considers each alternative device and several lengths
of the already-known prompt. Candidates include the full prefix, measured
profile lengths and intermediate fractions of the uncached tail. It chooses
the lowest predicted next-call cost among feasible actions, not necessarily
the largest prefix. `--full_prefix_only` restricts it to the original full
prefix action. A partial rebuild can fit a gap that cannot hide the full prefill.

For a candidate destination and prefix length:

1. Estimate completion time of a one-token rebuild, including the current queue.
2. Require it to fit both the estimated tool gap and the pre-warm timeout.
3. Estimate next-call cost with the rebuilt prefix, including predicted queue,
   remaining prefill and decode on the destination.
4. Add a small penalty for redundant prefill work. The default weight is 0.1;
   it is a tunable objective weight, not a measured performance constant.
5. Require this score plus the decision margin to beat the **best direct route**
   without pre-warming. Comparing only with the home device would overstate the
   value of warming when ordinary adaptive routing can already move cheaply.

Copies believed to hold the entire known prompt are reused at request arrival
without another pre-warm. Busy destinations, recent failures, estimated capacity,
concurrent pre-warms and the token budget also constrain admission. The budget
charges estimated uncached tokens at issue time and retains the charge after a
cancellation because actual partial engine work is unknown. Its default ratio
is 1.0 against cumulative foreground uncached tokens; tighter ratios are available
for throughput-sensitive runs. This is a token estimate, not a bound on GPU time.

A completed background request releases its concurrency slot immediately, while
the associated tool can still be running. A successful rebuild updates the
preferred home; arrival-time routing then rechecks all eligible devices. Failed
or unfinished pre-warms retain the previous home and start a cooldown. Observed
transport failures, HTTP 429 and server errors also temporarily exclude a backend
from adaptive foreground placement. If every backend is excluded, requests can
still attempt service rather than waiting indefinitely.

## Information available to the policy

Only a slice of the previous prompt is sent during a gap. Tool observations
and future synthetic token IDs are unavailable to the policy. The initial gap
prior is configurable. Completed gaps update a shared exponentially weighted
history, so new workflows can learn from earlier workflows, then their own
history is used after two observations. The estimate subtracts a multiple of
observed variability to avoid repeatedly assuming a long gap. This is a
conservative heuristic, not a statistical confidence guarantee; mixed tool
classes may need separate histories in future work.

Prompt growth uses previous completed steps; output length uses the preceding
request. Actual tool duration ends the simulated tool but is not an input to
its current decision. `--gap_mode oracle` explicitly reveals the next request's
sizes and actual gap as a labelled ablation. `--gap_scale` changes the workload,
not the initial prior. Tool observations are recorded before cancellation cleanup
so network cleanup does not inflate the learned gap duration.

An unfinished request is cancelled at tool return. Client cancellation does not
prove that the engine performed no work or released resources immediately. Those
attempts remain explicit in the logs and compute totals remain lower bounds.

## Cost model and limitations

`scripts/profile_backends.py` measures cold, near-warm and 25/50/75% cached
requests across total context lengths, along with decode seconds per token.
Partial-cache probes use fresh prefixes and separately prime only the requested
prefix. The engine-reported cached length is the interpolation anchor, rather
than the requested fraction. This matters when cache blocks round the hit down.

The router interpolates across cached fractions and total lengths instead of
assuming a straight line between cold and almost-fully-cached requests. Older
cold/warm profiles remain readable. Pass `--cache_fractions` with no values to
collect the original two anchors. These are unloaded measurements, not an exact
model of batching or contention. Re-profile from the router's actual location
when network paths, model, serving settings or the measured range change.

Queue reservations count earlier queued work once. A request that outlives its
predicted finish remains visible through a backlog floor until its response
actually finishes. `queue_parallelism` is an explicit calibration parameter,
not automatically vLLM's `max_num_seqs`; batched requests share compute.

Exact cache residency remains unobserved. Optional capacities bound an LRU
placement estimate and TTL limits stale reuse assumptions. A rebuilt prefix may
still be evicted before use. Raw engine metrics and actual `cached_tokens` must
be inspected when evaluating eviction and interference. Future size estimates
outside the profile grid use endpoint values; foreground trace sizes must be
covered by the grid. Every run embeds the profile and controller settings.

## Comparison and ablations

The primary comparison is GPU_ONLY, TPU_ONLY, CA, PROFILE and GAPSHIFT on the
same trace shapes and concurrency, with fresh prefix salts and repeated runs.
LB/FF/RR and the official PS session router provide additional references.
The single-device controls test whether using both devices is beneficial at all.

Disabling pre-warms (`--max_prewarms 0`) leaves the same request-time adaptive
rule as PROFILE. Other ablations vary gap scale, margin, token budget,
full-prefix versus partial-prefix actions, fixed home versus arrival rechecking,
and estimated versus oracle information. Controller-only ablations do not
rerun unchanged baselines in `scripts/run_experiments.sh`.

Report workflow latency, makespan, TTFT, failures and throughput together with
pre-warm attempts, completed requests, uncached tokens, charged tokens and
unknown partial work. Foreground latency/cache metrics exclude background calls.
A higher hit rate alone does not establish a faster or more efficient system.
No EC2/GapShift performance result is claimed by these code changes.

## Changes after the first EC2 run (2026-11-29)

The first full run ([results](../results/2026-11-29_tpu-v5e_ec2-l40s_short64/README.md)) showed
GAPSHIFT ≈ PROFILE, both behind CA. Causes and changes:

| Problem seen | Change | Flag to get the old behavior |
|---|---|---|
| Only 3 pre-warms in 9 runs: a destination with >1 request in flight was skipped, and at most 1 pre-warm ran globally | `prewarm_max_inflight` 1 → 8, `max_prewarms` 1 → 4; rejected gaps now log `destination_busy` / `exceeds_cache_capacity` | `--prewarm_max_inflight 1 --max_prewarms 1` |
| Queue model treated each engine as serial (`queue_parallelism=1`), so a few in-flight requests looked like seconds of queue | `profile_backends.py` measures effective parallelism (8 concurrent requests vs one) and stores it as `queue_parallelism` | `--gpu_parallelism 1 --tpu_parallelism 1` when profiling |
| Router believed TPU kept every prefix for 30 s while v5e's small KV cache thrashed (TPU_ONLY hit rate 4% at c16) | Notebook passes KV capacities from the startup logs; the router also learns capacity online: a predicted hit that returns as a miss lowers the estimate (`capacity_update` events) | none (only tightens the model) |
| PROFILE piled new workflows onto the unloaded-faster TPU and evicted the others' prefixes | Eviction cost: placing a prefix on a full cache adds the cold-minus-warm prefill of the LRU prefixes of other live workflows it would evict; also added to the pre-warm score | `--eviction_weight 0` |
| Tool waits of 0.2–0.8 s are shorter than any GPU rebuild (≥ 0.23 s incl. network), so "rebuild fits in the gap" almost never held | New `GAPS` workload (tool waits 1–4 s) in the notebook; the short trace stays as the low-gap case | – |

On the local mock servers (toy timings, direction check only) PROFILE/GAPSHIFT hit rate went from
29.9% to 42.8% and TPU share from 51 to 36 of 64 calls; CA was 52.7%. Real-hardware numbers pending.
