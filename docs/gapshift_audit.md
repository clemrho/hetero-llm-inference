# GapShift audit: local recovery

The initial implementation was committed in a temporary cloud checkout:

- Path: `/workspace/scratch/c0b99c1f10c2/hetero-llm-inference`
- Branch: `keyi/gapshift-audit-20261204`
- Commit: `6347d12e80b2d5bc3c2e4b633727e984d64c42a9`

That branch was not pushed. Automatic approval review rejected publication
without explicit authorization. The cloud environment is currently unavailable,
so its commit and raw simulation artifacts have not been transferred to this
Mac repository. The code fixes were reapplied here as working-tree changes on
`keyi/ec2-gapshift`, based on local commit `8f57d7b`. This is a local recovery,
not an import of the original Git commit or its experiment archives.

## Recovered code fixes

- The comparison defaults and notebook include `GAPSHIFT_HYBRID`. The existing
  v4 hardware summary ran the balanced v3 controller, not the hybrid.
- Prewarm usefulness is learned from the newly cached fraction consumed by
  the next call. Missing cache metadata remains unknown. Unused copies increase
  the price of future speculative work.
- Successful foreground and prewarm calls update the same timing-error
  estimate. Rebuild feasibility and savings include that uncertainty.
- V3 shares completed prompt-growth observations across workflows. The hybrid
  uses measured-cost placement at low occupancy after calibration, retaining
  capacity-aware load balancing during bootstrap and at higher occupancy.
- The simulator now frees cached blocks in reverse order, preserving a leading
  prefix under partial eviction, as described in the official
  [vLLM cache design](https://docs.vllm.ai/en/stable/design/prefix_caching/#free).
- Every streamed token receives the response-path delay. Previously, only the
  first token received that delay, underestimating multi-token request time.
- Simulation capacity/block size comes from measured profiles unless explicitly
  overridden. Effective engine settings are included in results.
- Notebook setup preserves the current branch, checks package metadata without
  opening a competing TPU client, and creates timestamped experiment folders.

## Local validation

```bash
python -m unittest discover -s tests
```

The regression cases cover copy reuse and eviction, missing usage metadata,
shared growth, capacity admission, placement ablations, streaming token arrival
times, simulator settings, notebook defaults, and workload-hash calibration.

The earlier cloud evaluation completed 288 simulated runs. Those raw outputs
are not available in this checkout and have not been rerun as part of this local
recovery. Simulation estimates must not be reported as hardware measurements.

Audit an existing hardware summary without initializing an accelerator:

```bash
python scripts/audit_gapshift.py --hardware logs/ec2_long16_v4/summary.json
```

Run a fresh hardware comparison on the TPU/router host with healthy existing
model servers and tunnel:

```bash
python -u scripts/compare_gapshift.py \
  --trace logs/ec2_long16_v4/ec2_long16_v4.jsonl \
  --profiles logs/profiles_32768.json \
  --variants CA GAPSHIFT GAPSHIFT_KV GAPSHIFT_HYBRID GAPSHIFT_HYBRID_NO_PREWARM \
  --concurrency 4 8 --reps 5
```

The runner chooses a new timestamped output directory by default. The
`GAPSHIFT_HYBRID_CA_PLACEMENT` ablation preserves the old initial-placement rule.
