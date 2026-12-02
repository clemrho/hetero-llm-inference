"""Figures and tables for the CA / KVA / GapShift-KV hardware comparison.

    python analysis/plot_kv_comparison.py \\
        --runs long16=logs/ec2_long16_kv short64=logs/ec2_short64_kv \\
        --out results/2026-12-02_ec2_gapshift_kv

Writes makespan.png, tpu_cache.png, timings.csv and per_device.csv. Each run
directory is a compare_gapshift.py output (summary.json plus per-variant logs).
"""
import argparse
import csv
import json
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

VARIANTS = ["CA", "KVA", "GAPSHIFT_KV_COLD", "GAPSHIFT_KV"]
LABELS = {"CA": "CA", "KVA": "KVA", "GAPSHIFT_KV_COLD": "GapShift-KV (cold moves)",
          "GAPSHIFT_KV": "GapShift-KV"}
COLORS = {"CA": "#257de0", "KVA": "#f47230", "GAPSHIFT_KV_COLD": "#00b894", "GAPSHIFT_KV": "#f2a600"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def load(suite, folder):
    rows = defaultdict(list)
    for run in json.loads((Path(folder) / "summary.json").read_text())["runs"]:
        variant = run.get("comparison_variant") or run["policy"]
        rows[(suite, run["concurrency"], variant)].append(run)
    return rows


def device_rows(folder):
    script = Path(__file__).with_name("kv_diagnosis.py")
    trace = next(Path(folder).glob("ca/*")).name
    tmp = Path(folder) / ".per_device.csv"
    subprocess.run([sys.executable, str(script), "--csv", str(tmp), f"{folder}/*/{trace}/*_r*.jsonl"],
                   check=True, stdout=subprocess.DEVNULL)
    with tmp.open() as f:
        out = list(csv.DictReader(f))
    tmp.unlink()
    return out


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def grouped_bars(ax, groups, values, errors, ylabel, annotate=None):
    width = 0.8 / len(VARIANTS)
    for i, variant in enumerate(VARIANTS):
        xs = [g + (i - (len(VARIANTS) - 1) / 2) * width for g in range(len(groups))]
        ax.bar(xs, values[variant], width * 0.92, yerr=errors.get(variant), color=COLORS[variant],
               label=LABELS[variant], error_kw={"elinewidth": 1, "ecolor": MUTED, "capsize": 2})
        if annotate and variant in annotate:
            for x, v, text in zip(xs, values[variant], annotate[variant]):
                ax.text(x, v * 1.02 + (max(errors.get(variant) or [0]) if errors else 0), text,
                        ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, color=TEXT)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    style(ax)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, metavar="SUITE=DIR")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, devices, settings = {}, [], []
    for item in a.runs:
        suite, folder = item.split("=", 1)
        loaded = load(suite, folder)
        rows.update(loaded)
        settings += sorted({(s, c) for s, c, _ in loaded}, key=lambda k: k[1])
        devices += [dict(r, suite=suite) for r in device_rows(folder)]

    with (out / "timings.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["suite", "concurrency", "variant", "reps", "makespan_mean_s", "makespan_std_s",
                         "wf_mean_s", "wf_p95_s", "ttft_p50_s", "ttft_p99_s", "cache_hit",
                         "makespan_change_vs_ca", "wf_mean_change_vs_ca", "wf_p95_change_vs_ca",
                         "prewarm_attempts", "prewarm_completed"])
        for suite, conc in settings:
            base = rows[(suite, conc, "CA")]
            for variant in VARIANTS:
                rs = rows[(suite, conc, variant)]
                mean = lambda key, group=rs: statistics.mean(r[key] for r in group)
                change = lambda key: (mean(key, base) - mean(key)) / mean(key, base)
                writer.writerow([suite, conc, variant, len(rs), f"{mean('makespan_s'):.3f}",
                                 f"{statistics.stdev(r['makespan_s'] for r in rs):.3f}",
                                 f"{mean('wf_mean_s'):.3f}", f"{mean('wf_p95_s'):.3f}",
                                 f"{mean('ttft_p50_s'):.3f}", f"{mean('ttft_p99_s'):.3f}",
                                 f"{mean('cache_hit'):.3f}", f"{change('makespan_s'):+.3f}",
                                 f"{change('wf_mean_s'):+.3f}", f"{change('wf_p95_s'):+.3f}",
                                 sum(r.get("prewarm_attempts") or 0 for r in rs),
                                 sum(r.get("prewarm_completed") or 0 for r in rs)])
    with (out / "per_device.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["suite"] + [k for k in devices[0] if k != "suite"])
        writer.writeheader()
        writer.writerows(devices)

    groups = [f"{s} c={c}" for s, c in settings]
    values, errors, notes = {}, {}, {}
    for variant in VARIANTS:
        ms = [[r["makespan_s"] for r in rows[(s, c, variant)]] for s, c in settings]
        values[variant] = [statistics.mean(m) for m in ms]
        errors[variant] = [statistics.stdev(m) for m in ms]
    notes["GAPSHIFT_KV"] = [f"{100 * (b - v) / b:+.0f}%" for b, v in zip(values["CA"], values["GAPSHIFT_KV"])]
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=200)
    grouped_bars(ax, groups, values, errors, "Makespan (s), mean ± std of 3 runs", notes)
    ax.set_title("Makespan on EC2 L40S + TPU v5e (label: GapShift-KV makespan reduction vs CA)", loc="left", fontsize=11, color=TEXT)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1),
              labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(out / "makespan.png")
    plt.close(fig)

    by = {(d["suite"], int(d["concurrency"]), d["policy"], d["device"]): d for d in devices}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), dpi=200)
    for ax, key, label in ((axes[0], "cache_hit", "TPU prefix-cache hit ratio"),
                           (axes[1], "request_mean_s", "TPU request latency, mean (s)")):
        vals = {v: [float(by[(s, c, v, "tpu")][key]) for s, c in settings] for v in VARIANTS}
        grouped_bars(ax, groups, vals, {}, label)
        ax.set_title(label, loc="left", fontsize=10, color=TEXT)
        ax.tick_params(axis="x", labelsize=8)
    axes[0].set_ylim(0, 1)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, ncol=4, loc="lower center", labelcolor=TEXT)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / "tpu_cache.png")
    plt.close(fig)
    print(f"wrote {out}/makespan.png, tpu_cache.png, timings.csv, per_device.csv")


if __name__ == "__main__":
    main()
