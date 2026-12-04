"""Trace replay against the calibrated engine simulator, in virtual time.

The router, replay worker loop and analysis are the same code used on hardware;
only the HTTP transport is replaced by replay/sim_vllm.py engines and the clock is
virtual, so a 60-second replay finishes in a few CPU seconds. Results are
simulation estimates for design iteration, not measurements.

    python scripts/sim_compare.py --trace logs/ec2_long16/ec2_long16.jsonl \\
        --profiles logs/profiles_32768.json --concurrency 2 4 8 --reps 3 \\
        --variants CA LB PROFILE GAPSHIFT KVA GAPSHIFT_KV --out logs/sim_long16

    # compare against the hardware summary of the same trace
    python scripts/sim_compare.py ... --hardware logs/ec2_long16/summary.json

    # several traces of the same shape: adds a table of changes relative to CA
    python scripts/sim_compare.py --trace t1.jsonl t2.jsonl t3.jsonl ...
"""
import argparse
import asyncio
import copy
import hashlib
import io
import json
import random
import selectors
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.analyze import summarize  # noqa: E402
from replay import sim_vllm  # noqa: E402
from replay.replay import load_trace, run_workflow, source_digest  # noqa: E402
import router.router as router_mod  # noqa: E402

EPOCH = 1.8e9


class _VirtualSelector:
    """Never block: an idle wait advances the virtual clock instead."""

    def __init__(self, selector, loop):
        self._selector, self._loop = selector, loop

    def select(self, timeout=None):
        events = self._selector.select(0)
        if not events:
            if timeout is None:
                raise RuntimeError("virtual-time deadlock: no timers and no ready callbacks")
            self._loop.clock += max(0.0, timeout)
        return events

    def __getattr__(self, name):
        return getattr(self._selector, name)


class VirtualTimeLoop(asyncio.SelectorEventLoop):
    def __init__(self):
        self.clock = 0.0
        super().__init__(selectors.DefaultSelector())
        self._selector = _VirtualSelector(self._selector, self)

    def time(self):
        return self.clock


def run_virtual(coro):
    loop = VirtualTimeLoop()
    saved = time.time, time.monotonic, time.perf_counter
    time.monotonic = time.perf_counter = lambda: loop.clock
    time.time = lambda: EPOCH + loop.clock
    try:
        return loop.run_until_complete(coro)
    finally:
        try:
            pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(asyncio.wait(pending))
            loop.run_until_complete(loop.shutdown_asyncgens())
        finally:
            time.time, time.monotonic, time.perf_counter = saved
            loop.close()


# Variant -> (router policy, GapConfig overrides).
VARIANTS = {
    "GPU_ONLY": ("GPU_ONLY", {}), "TPU_ONLY": ("TPU_ONLY", {}), "LB": ("LB", {}),
    "FF": ("FF", {}), "CA": ("CA", {}), "RR": ("RR", {}), "PROFILE": ("PROFILE", {}),
    "GAPSHIFT": ("GAPSHIFT", {}),
    "GAPSHIFT_V2": ("GAPSHIFT", {"balanced": False}),
    "GAPSHIFT_LEGACY": ("GAPSHIFT", {"enhanced": False}),
}
if "KVA" in router_mod.POLICIES:
    VARIANTS.update({
        "KVA": ("KVA", {}),
        "GAPSHIFT_KV": ("GAPSHIFT_KV", {}),
        "GAPSHIFT_KV_COLD": ("GAPSHIFT_KV", {"kv_cold_moves": True, "max_prewarms": 0}),
        "GAPSHIFT_HYBRID": ("GAPSHIFT_HYBRID", {}),
        "GAPSHIFT_HYBRID_NO_PREWARM": ("GAPSHIFT_HYBRID", {"max_prewarms": 0}),
        "GAPSHIFT_HYBRID_NO_RETURNS": ("GAPSHIFT_HYBRID", {"hybrid_return_weight": 0}),
        "GAPSHIFT_HYBRID_CA_PLACEMENT": ("GAPSHIFT_HYBRID", {"hybrid_cost_placement": False}),
    })


def engine_args(dev, overrides, device=None):
    a = sim_vllm.parse(["--device", dev])
    if device:
        capacity, block = router_mod.capacity_from_profile(device)
        if capacity is not None:
            a.capacity_tokens, a.block = capacity, block
    for key, value in overrides.items():
        setattr(a, key, value)
    return a


async def one_run(wfs, variant, conc, rep, a, out_dir):
    policy, extra = VARIANTS[variant]
    profile = copy.deepcopy(a.profile_data) if a.profile_data else None
    urls = {dev: (profile["backends"][dev]["url"] if profile else f"http://127.0.0.1:{8001 if dev == 'gpu' else 8000}")
            for dev in ("gpu", "tpu")}
    engines = {}
    for dev in ("gpu", "tpu"):
        sim_args = engine_args(dev, {**a.sim_overrides.get(dev, {}), "max_model_len": a.max_model_len},
                               profile['backends'][dev] if profile else None)
        engines[urls[dev]] = sim_vllm.Engine(sim_args)
        if profile:
            device = profile["backends"][dev]
            device["runtime_cache_capacity_tokens"] = sim_args.capacity_tokens
            device["runtime_cache_block_tokens"] = sim_args.block
    loops = [asyncio.create_task(eng.loop()) for eng in engines.values()]
    client = httpx.AsyncClient(transport=sim_vllm.SimTransport(engines), timeout=None)
    log_path = out_dir / variant.lower() / f"{policy}_c{conc}_r{rep}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.unlink(missing_ok=True)
    config = replace(a.gap_config, **extra)
    router = router_mod.Router(policy, str(log_path), profiles=profile, gap_config=config,
                               backends={dev: urls[dev] for dev in ("gpu", "tpu")}, client=client)
    queue = list(wfs)
    progress = {"done": 0, "failed": 0}
    errors = io.StringIO()
    salt = f"{variant}-{conc}-{rep}-{a.seed}"

    async def worker():
        while queue:
            await run_workflow(router, queue.pop(0), salt, errors, progress, "estimated", 1)

    try:
        await asyncio.gather(*(worker() for _ in range(conc)))
    finally:
        await router.close()
        for task in loops:
            task.cancel()
        await asyncio.gather(*loops, return_exceptions=True)
    result = summarize(log_path)
    result.update(variant=variant, concurrency=conc, rep=rep, failed=progress["failed"],
                  engine_config={dev: vars(engines[url].a) for dev, url in urls.items()},
                  evicted_blocks={u: e.stats["evicted_blocks"] for u, e in engines.items()})
    return result


def hardware_makespans(path):
    data = json.loads(Path(path).read_text())
    out = defaultdict(list)
    for run in data.get("runs", []):
        key = (run.get("comparison_variant") or run.get("policy"), run.get("concurrency"))
        if key[0].startswith("GAPSHIFT"):
            continue  # controller versions changed between hardware sweeps; compare by name only for baselines
        out[key].append(run["makespan_s"])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", nargs="+", required=True)
    ap.add_argument("--profiles")
    ap.add_argument("--variants", nargs="+", default=["CA", "LB", "PROFILE", "GAPSHIFT"], choices=sorted(VARIANTS))
    ap.add_argument("--concurrency", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_model_len", type=int, default=32768)
    ap.add_argument("--gpu", nargs="*", default=[], metavar="KEY=VALUE", help="simulator overrides, e.g. capacity_tokens=213504")
    ap.add_argument("--tpu", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--hardware", nargs="*", default=[], help="hardware summary.json files for the same trace")
    ap.add_argument("--out", default="logs/sim")
    a = ap.parse_args()

    def kv(items):
        out = {}
        for item in items:
            key, value = item.split("=", 1)
            out[key] = type(sim_vllm.DEFAULTS["gpu"][key])(float(value) if "." in value or "e" in value else int(value))
        return out

    a.sim_overrides = {"gpu": kv(a.gpu), "tpu": kv(a.tpu)}
    a.profile_data = json.loads(Path(a.profiles).read_text()) if a.profiles else None
    a.gap_config = router_mod.GapConfig()
    traces = {path: load_trace(path) for path in a.trace}
    out_dir = Path(a.out)
    hw = defaultdict(list)
    for path in a.hardware:
        for key, values in hardware_makespans(path).items():
            hw[key] += values
    results = []
    plan = [(t, rep, c, v) for t in a.trace for rep in range(a.reps) for c in a.concurrency for v in a.variants]
    random.Random(a.seed).shuffle(plan)
    for i, (trace, rep, conc, variant) in enumerate(plan, 1):
        t0 = time.time()
        run_dir = out_dir / Path(trace).stem if len(a.trace) > 1 else out_dir
        res = run_virtual(one_run(traces[trace], variant, conc, rep, a, run_dir))
        res["trace"] = trace
        results.append(res)
        print(f"[{i}/{len(plan)}] {Path(trace).stem} {variant:16s} c={conc:<3d} r={rep} "
              f"makespan {res['makespan_s']:7.2f}s hit {res['cache_hit']:.2f} ({time.time() - t0:.1f}s cpu)", flush=True)
    rows = defaultdict(list)
    for r in results:
        if r["trace"] == a.trace[0]:
            rows[(r["variant"], r["concurrency"])].append(r)
    lines = [f"Trace: `{a.trace[0]}`", "",
             "| Concurrency | Variant | Sim makespan (s) | Sim workflow mean (s) | Sim cache hit | Hardware makespan (s) |",
             "|---:|:---|---:|---:|---:|---:|"]
    for conc in a.concurrency:
        for variant in a.variants:
            rs = rows[(variant, conc)]
            ms = [r["makespan_s"] for r in rs]
            sd = statistics.stdev(ms) if len(ms) > 1 else 0.0
            wf = statistics.mean(r["wf_mean_s"] for r in rs)
            hit = statistics.mean(r["cache_hit"] for r in rs)
            hv = hw.get((variant, conc))
            hw_text = f"{statistics.mean(hv):.2f}" if hv else ""
            lines.append(f"| {conc} | {variant} | {statistics.mean(ms):.2f} ± {sd:.2f} | {wf:.2f} | {hit:.1%} | {hw_text} |")
    if len(a.trace) > 1 and "CA" in a.variants:
        lines += ["", f"Mean change relative to CA over {len(a.trace)} traces "
                  "(positive = faster; makespan / workflow mean):", "",
                  "| Variant | " + " | ".join(f"c={c}" for c in a.concurrency) + " |",
                  "|:---|" + "---:|" * len(a.concurrency)]
        by = defaultdict(list)
        for r in results:
            by[(r["trace"], r["variant"], r["concurrency"])].append(r)

        def mean(trace, variant, conc, key):
            return statistics.mean(r[key] for r in by[(trace, variant, conc)])

        for variant in a.variants:
            if variant == "CA":
                continue
            cells = []
            for conc in a.concurrency:
                change = [[(mean(t, "CA", conc, k) - mean(t, variant, conc, k)) / mean(t, "CA", conc, k)
                           for t in a.trace] for k in ("makespan_s", "wf_mean_s")]
                cells.append(f"{100 * statistics.mean(change[0]):+.1f}% / {100 * statistics.mean(change[1]):+.1f}%")
            lines.append(f"| {variant} | " + " | ".join(cells) + " |")
    table = "\n".join(lines)
    print(table)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sim_summary.json").write_text(json.dumps({"runs": results, "trace": a.trace,
        "sim_overrides": a.sim_overrides, "variants": a.variants,
        "metadata": {"kind": "simulation", "source_sha256": source_digest(),
            "simulator_sha256": hashlib.sha256(Path(sim_vllm.__file__).read_bytes()).hexdigest(),
            "comparison_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "trace_sha256": {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in a.trace},
            "profile_sha256": hashlib.sha256(Path(a.profiles).read_bytes()).hexdigest() if a.profiles else None,
            "max_model_len": a.max_model_len, "seed": a.seed, "gap_config": asdict(a.gap_config),
            "engine_defaults": sim_vllm.DEFAULTS}}, indent=2, default=str))
    (out_dir / "sim_table.md").write_text(table + "\n")


if __name__ == "__main__":
    main()
