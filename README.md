# hetero-llm-inference

Routing agent workflows across heterogeneous accelerators with vLLM.
CMU 11-868 LLM Systems · Yanze, Keyi, Hannah.

The current deployment is **Colab TPU v5e + AWS EC2 L40S**. Each device serves a
full model replica with prefix caching. Growing workflow prompts create a trade-off
between cache locality and load. **GapShift** uses tool-call gaps to rebuild a
known prefix on a better destination before the next call arrives.

- [EC2 setup and complete experiment commands](scripts/ec2/README.md)
- [Colab TPU + EC2 notebook](scripts/colab/tpu_ec2.ipynb)
- [GapShift design, cost model and ablations](docs/gapshift.md)
- [Midterm report](docs/midterm_report.md), [plan](docs/PLAN.md), [historical results](results/README.md)

The November 3 results and midterm report describe PSC experiments. The completed
EC2 v2 comparison motivates [benefit-aware GapShift v3](docs/gapshift_v3.md), which
softens memory admission and prices placement interference. V2 remains available
for comparison; v3 needs fresh hardware measurements before claiming a speedup.

A per-device breakdown of the EC2 runs shows that the TPU's prefix-cache capacity
(about 51k tokens versus 211k on the L40S) is what limits CA, PROFILE and GapShift
at high load. [GapShift-KV](docs/gapshift_kv.md) assigns homes within measured KV
capacity and moves workflows only during tool gaps. In a simulator calibrated to
the EC2 profiles it is within ±2% of CA at low load and 10–13% faster at the
highest load; hardware runs are pending.

## Deployment

The router runs in Colab next to the TPU server on port 8000. Colab opens an SSH
tunnel from local port 8001 directly to the EC2 GPU server's loopback port 8000.
PSC's login node and Slurm jobs are no longer needed for this path.

1. On the EC2 instance, run `bash scripts/ec2/setup.sh`, then
   `bash scripts/ec2/serve.sh` inside tmux. Defaults: Qwen3-4B, bfloat16,
   16384 maximum sequence length, prefix caching, cached-token reporting.
2. Open `scripts/colab/tpu_ec2.ipynb` in Colab with a TPU v5e runtime. Set the
   branch containing these changes, the matching model/length, and EC2 connection
   details. Run the backend checks and collect profiles from Colab.
3. Replay the comparison matrix. Full commands and expected outputs are in the
   [EC2 guide](scripts/ec2/README.md).

The router uses `TPU_URL`, `GPU_URL` (`A100_URL` remains an alias), `PS_URL` and
`MODEL`. Server settings are environment variables; deployment code has no fixed
instance address, username or private-key path.

## Policies

| Policy | Rule |
|---|---|
| LB | Least in-flight requests; ties prefer `gpu` |
| FF | `gpu` until four requests are in flight, then spill to `tpu` |
| CA | First request by LB, then keep the workflow on that device |
| RR | Alternate devices using a global request counter |
| PS | Forward to the official vLLM Production Stack session router |
| GPU_ONLY | Run every call on EC2 L40S as a single-device control |
| TPU_ONLY | Run every call on TPU v5e as a single-device control |
| PROFILE | Choose by measured queue, cached-prefill and decode cost; no pre-warming |
| GAPSHIFT | Preserve affinity, price soft KV pressure and foreground interference, and selectively pre-warm known prefixes |
| KVA | CA's first-placement rule restricted to devices whose measured KV capacity holds the projected workflow footprints; strict affinity afterwards |
| GAPSHIFT_KV | KVA plus moves decided only during tool gaps (relieve an over-budget home, or rebalance), rebuilding the known prefix on the destination before the next call |

`PROFILE`, `GAPSHIFT`, `KVA` and `GAPSHIFT_KV` require measured JSON profiles. GapShift limits concurrent
and cumulative background work, learns gap durations from completed workflows,
and reuses existing cached copies. Unfinished pre-warms are cancelled at tool
return and receive a cooldown. Predictions use observed history; `--gap_mode
oracle` is an explicit separate ablation. See the method notes for the cost model
and limits. Hardware measurements are required to establish a speedup.

## Layout

| Path | Purpose |
|---|---|
| `router/` | Baselines, GapShift, GapShift-KV (`kv_affinity.py`), empirical cost model, shared streaming measurements |
| `scripts/ec2/` | Dedicated GPU environment, model server, direct SSH tunnel, run guide |
| `scripts/colab/tpu_ec2.ipynb` | TPU server, EC2 connection, profiles, repeated sweeps and ablations |
| `scripts/profile_backends.py` | Cold, partial-cache and warm TTFT/decode profiles on the actual client path |
| `scripts/run_experiments.sh` | Comparison matrix and optional ablations |
| `scripts/compare_gapshift.py` | Interleaved comparison of v3, preserved v2/original GapShift and unchanged baselines |
| `replay/` | Validated token-exact trace replay, metadata, engine metrics, mock backend, calibrated engine simulator (`sim_vllm.py`) |
| `scripts/sim_compare.py` | Same router and replay code against simulated engines in virtual time, with hardware comparison |
| `analysis/analyze.py` | Workflow latency, TTFT, cache reuse, throughput, failures and pre-warm overhead |
| `analysis/kv_diagnosis.py` | Per-device cache hit, latency and overlapping load for saved runs |
| `tests/` | Protocol, routing, cancellation and profile-to-analysis integration tests |
| `baselines/prodstack/` | External official session-routing baseline |
| `traces/` | Synthetic traces and the common format for measured workflows |
| `scripts/psc/` | Historical PSC deployment, retained for reproduction |
| `results/`, `docs/` | Historical experiments, reports and current design notes |

## Local checks

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q tests
DRY_RUN=1 bash scripts/ec2/serve.sh
```

Tests use an in-process HTTP transport and do not require accelerator access.
Hardware work still needed: compare GapShift-KV and v3 on the existing short/long
traces ([commands](docs/gapshift_kv.md#running-it-on-hardware)), and collect/replay
real QA-derived traces (`traces/collect_hotpotqa.py`).
