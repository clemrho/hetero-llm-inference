"""Per-device cache reuse and load for saved runs: where prefix caching breaks down.

    python analysis/kv_diagnosis.py "logs/ec2_long16/ec2_long16/*_c8_r*.jsonl"
    python analysis/kv_diagnosis.py --csv out.csv "logs/ec2_short64/ec2_short64/*.jsonl"

For every policy, concurrency and device: successful foreground calls, mean request
latency and TTFT, token-weighted cache hit ratio, and the mean number of other
requests in flight on the same device during each request.
"""
import argparse
import csv
import glob
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path


def runs(patterns):
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            match = re.match(r"(.+)_c(\d+)_r(\d+)\.jsonl$", Path(path).name)
            if match:
                policy = match.group(1)
                # compare_gapshift.py layout: <out>/<variant>/<trace>/<POLICY>_c*_r*.jsonl
                variant = Path(path).parent.parent.name.upper()
                if variant.startswith(policy) and variant != policy:
                    policy = variant
                yield path, policy, int(match.group(2))


def device_rows(path):
    calls = [json.loads(line) for line in open(path) if line.strip()]
    calls = [r for r in calls if r.get("kind", "call") == "call" and r.get("status", "ok") == "ok"
             and r.get("t_send") is not None and r.get("t_done") is not None]
    by_dev = defaultdict(list)
    for r in calls:
        by_dev[r["dev"]].append(r)
    for dev, group in by_dev.items():
        for r in group:
            # Overlap: requests on the same device whose lifetime intersects this one.
            r["_overlap"] = sum(1 for x in group if x is not r and x["t_send"] < r["t_done"] and x["t_done"] > r["t_send"])
    return by_dev


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("patterns", nargs="+")
    ap.add_argument("--csv")
    a = ap.parse_args()
    table = defaultdict(list)
    for path, policy, conc in runs(a.patterns):
        for dev, group in device_rows(path).items():
            table[(policy, conc, dev)].extend(group)
    rows = []
    for (policy, conc, dev), group in sorted(table.items()):
        prompt = sum(r.get("prompt_tokens") or 0 for r in group)
        cached = sum(r.get("cached_tokens") or 0 for r in group)
        rows.append({
            "policy": policy, "concurrency": conc, "device": dev, "calls": len(group),
            "request_mean_s": statistics.mean(r["latency_s"] for r in group if r.get("latency_s") is not None),
            "ttft_mean_s": statistics.mean(r["ttft_s"] for r in group if r.get("ttft_s") is not None),
            "cache_hit": cached / prompt if prompt else float("nan"),
            "mean_overlapping_requests": statistics.mean(r["_overlap"] for r in group),
            "mean_prompt_tokens": prompt / len(group),
        })
    print(f"{'policy':16}{'c':>4}{'dev':>5}{'calls':>7}{'req_s':>8}{'ttft_s':>8}{'hit':>7}{'overlap':>9}{'prompt':>9}")
    for r in rows:
        print(f"{r['policy']:16}{r['concurrency']:>4}{r['device']:>5}{r['calls']:>7}{r['request_mean_s']:>8.2f}"
              f"{r['ttft_mean_s']:>8.2f}{r['cache_hit']:>7.2f}{r['mean_overlapping_requests']:>9.1f}"
              f"{r['mean_prompt_tokens']:>9.0f}")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
