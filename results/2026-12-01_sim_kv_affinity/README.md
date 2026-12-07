# 2026-12-01: KV diagnosis of the EC2 runs and simulated GapShift-KV comparison

Design and method: [docs/gapshift_kv.md](../../docs/gapshift_kv.md).

**The simulated numbers in this folder are not hardware measurements.** They come
from `replay/sim_vllm.py`, an engine model calibrated to `logs/profiles_*.json`, run
in virtual time by `scripts/sim_compare.py`. Hardware runs are needed before any
claim of a speedup.

## Files

| File | Content |
|---|---|
| `hardware_device_breakdown_long16.csv` | Hardware long16 runs (all policies and repetitions): calls, request latency, TTFT, cache hit and overlapping requests, per device |
| `hardware_device_breakdown_short64.csv` | Same for short64 |
| `sim_long16.md`, `sim_short64.md` | Simulated tables: the hardware trace with hardware makespans for the baselines, and the mean change relative to CA over four traces |
| `sim_runs_long16.json`, `sim_runs_short64.json` | Per-run simulated metrics, including move decisions and rebuild work |

## Commands

```bash
python analysis/kv_diagnosis.py --csv hardware_device_breakdown_long16.csv "logs/ec2_long16/ec2_long16/*.jsonl"
python analysis/kv_diagnosis.py --csv hardware_device_breakdown_short64.csv "logs/ec2_short64/ec2_short64/*.jsonl"
```

The simulator commands are in [docs/gapshift_kv.md](../../docs/gapshift_kv.md#simulator-commands).
In the hardware logs, `GAPSHIFT` refers to the controller version current at the
time of each sweep. The simulated `GAPSHIFT` is v3, so the simulated tables leave
hardware GapShift cells empty.
