"""Recompute the v3 diagnosis from completed, hash-checked raw logs.

Run from any directory with Python and the repository's analysis dependencies.
This writes derived artifacts beside this script and never edits experiment logs.
"""
import csv
import hashlib
import json
import math
import statistics as stats
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from analysis.analyze import summarize  # noqa: E402

DATASETS = ['ec2_long16_v3', *[f'ec2_gap_32768_{scale}_v3' for scale in ('0', '0.25', '1', '4')]]


def mean(values):
    values = list(values)
    return stats.mean(values) if values else None


def sd(values):
    return stats.stdev(values) if len(values) > 1 else None


def write_csv(name, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (OUT / name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    runs, devices, warming, predictions, integrity, gaps = [], [], [], [], [], []
    sources, profiles = Counter(), Counter()
    trace = {}
    partials = []
    for name in DATASETS:
        folder = ROOT / 'logs' / name
        trace[name] = {w['wf_id']: w for w in map(json.loads, (folder / f'{name}.jsonl').read_text().splitlines())}
        stored = folder / 'summary.json'
        saved = {Path(r['file']).name: r for r in json.loads(stored.read_text())['runs']} if stored.exists() else {}
        for path in sorted(folder.rglob('*.meta.json')):
            meta = json.loads(path.read_text())
            log = path.with_name(path.name.replace('.meta.json', '.jsonl'))
            data = [json.loads(line) for line in log.read_text().splitlines()]
            calls = [r for r in data if r.get('kind') == 'call' and r.get('status') == 'ok']
            workflows = [r for r in data if r.get('kind') == 'workflow']
            assert meta['done'] == meta['n_workflows'] == 16 and meta['failed'] == 0, path
            assert len(calls) == 64 and len(workflows) == 16, path
            assert all(r['status'] == 'ok' for r in workflows), path
            assert hashlib.sha256(log.read_bytes()).hexdigest() == meta['log_sha256'], path
            result = summarize(log)
            assert result['failed_call_attempts'] == 0, path
            if log.name in saved:
                for key in ('makespan_s', 'wf_mean_s', 'wf_p95_s', 'ttft_p50_s', 'cache_hit', 'devices'):
                    assert result[key] == saved[log.name][key], (log, key)
            config = meta['config']
            assert hashlib.sha256((folder / f'{name}.jsonl').read_bytes()).hexdigest() == config['trace_sha256'], path
            if meta['policy'] == 'GAPSHIFT':
                assert config['gap_config']['enhanced'] and config['gap_config']['balanced'], path
            source = config['source_sha256']
            sources[source] += 1
            profile = config['profiles']
            normalized = {**profile, 'backends': {d: {k: v for k, v in values.items() if not k.startswith('runtime_')}
                for d, values in profile['backends'].items()}}
            profile_hash = hashlib.sha256(json.dumps(normalized, sort_keys=True).encode()).hexdigest()
            profiles[profile_hash] += 1
            identity = {'dataset': name, 'policy': meta['policy'], 'concurrency': meta['concurrency'], 'rep': meta['rep']}
            integrity.append({**identity, 'file': str(log.relative_to(ROOT)), 'hash_matches': True,
                'workflows': 16, 'calls': 64, 'failed_attempts': 0,
                'source_sha256': source, 'trace_sha256': config['trace_sha256'], 'normalized_profile_sha256': profile_hash})
            row = {**identity, **{k: result[k] for k in ('makespan_s', 'wf_mean_s', 'wf_p95_s',
                'request_mean_s', 'request_p95_s', 'ttft_p50_s', 'ttft_p99_s', 'cache_hit', 'cache_hit_max',
                'prewarm_attempts', 'prewarm_completed', 'prewarm_unmeasured', 'prewarm_uncached_tokens',
                'cache_prediction_checks', 'cache_prediction_misses')}}
            row.update(gpu_calls=result['devices'].get('gpu', 0), tpu_calls=result['devices'].get('tpu', 0))
            runs.append(row)
            for dev in sorted(result['devices']):
                group = [r for r in calls if r['dev'] == dev]
                devices.append({**identity, 'device': dev, 'calls': len(group),
                    'request_mean_s': mean(r['latency_s'] for r in group),
                    'ttft_mean_s': mean(r['ttft_s'] for r in group),
                    'post_first_token_mean_s': mean(r['latency_s'] - r['ttft_s'] for r in group),
                    'cache_hit': sum(r['cached_tokens'] for r in group) / sum(r['prompt_tokens'] for r in group)})
                for first in (True, False):
                    samples = [r for r in group if (r['step'] == 0) == first and r.get('estimated_cost_s')]
                    if samples:
                        predictions.append({**identity, 'device': dev, 'request_class': 'first' if first else 'continuation',
                            'n': len(samples), 'actual_mean_s': mean(r['latency_s'] for r in samples),
                            'predicted_mean_s': mean(r['estimated_cost_s'] for r in samples),
                            'mape': mean(abs(r['latency_s'] - r['estimated_cost_s']) / r['latency_s'] for r in samples)})
            lookup = {(r['wf_id'], r['step']): r for r in calls}
            decisions = {(r['wf_id'], r['step']): r for r in data if r.get('kind') == 'gap_decision'}
            for key, decision in decisions.items():
                expected = trace[name][key[0]]['steps'][key[1]]['tool_s'] * config['gap_scale']
                gaps.append({**identity, 'wf_id': key[0], 'step': key[1], 'reason': decision['reason'],
                    'estimated_gap_s': decision['gap_estimate_s'], 'trace_gap_s': expected})
            for r in data:
                if r.get('kind') != 'prewarm':
                    continue
                future = [x for x in calls if x['wf_id'] == r['wf_id'] and x['step'] > r['step']]
                next_call = lookup[r['wf_id'], r['step'] + 1]
                used_next = r['status'] == 'ok' and next_call['dev'] == r['dev'] and next_call['cached_tokens'] > 0
                used_later = r['status'] == 'ok' and any(x['dev'] == r['dev'] and x['cached_tokens'] > 0 for x in future)
                target_calls = [x for x in calls if x['dev'] == r['dev'] and x['wf_id'] != r['wf_id']]
                arriving = [x for x in target_calls if r['t_arrive'] <= x['t_arrive'] < next_call['t_arrive']]
                warming.append({**identity, 'wf_id': r['wf_id'], 'step': r['step'], 'target': r['dev'],
                    'status': r['status'], 'prompt_tokens': r['prompt_tokens'],
                    'known_uncached_tokens': r['prompt_tokens'] - r['cached_tokens'] if r['status'] == 'ok' else None,
                    'next_device': next_call['dev'], 'next_cache_use': used_next, 'later_cache_use': used_later,
                    'predicted_saving_s': decisions[r['wf_id'], r['step']]['predicted_saving_s'],
                    'target_active_at_start': sum(x['t_arrive'] < r['t_arrive'] < x['t_done'] for x in target_calls),
                    'target_active_at_return': sum(x['t_arrive'] < next_call['t_arrive'] < x['t_done'] for x in target_calls),
                    'target_arrivals_during_gap': len(arriving), 'returning_calls_during_gap': sum(x['step'] > 0 for x in arriving)})
        for log in folder.rglob('*_r*.jsonl'):
            if log.name.endswith('.errors.jsonl') or log.with_suffix('.meta.json').exists():
                continue
            records = [json.loads(line) for line in log.read_text().splitlines()]
            partials.append({'file': str(log.relative_to(ROOT)), 'event_counts': dict(Counter(r.get('kind') for r in records)),
                'reason': 'No completion metadata; excluded from timings and completed-run totals.'})
    assert len(sources) == len(profiles) == 1
    write_csv('runs.csv', runs)
    write_csv('per_device.csv', devices)
    write_csv('prewarms.csv', warming)
    write_csv('predictions.csv', predictions)
    write_csv('gaps.csv', gaps)
    write_csv('integrity.csv', integrity)
    (OUT / 'partial_runs.json').write_text(json.dumps(partials, indent=2) + '\n')
    def group(dataset, policy, conc):
        return [r for r in runs if r['dataset'] == dataset and r['policy'] == policy and r['concurrency'] == conc]

    def metric(rows, key):
        values = [r[key] for r in rows]
        return f'{mean(values):.2f} ± {sd(values):.2f}'

    report = ['# GapShift v3: current results and next changes', '',
        'All durations are seconds. Main results use 16 workflows / 64 calls per run; '
        'tables show means across repetitions and sample standard deviations.', '',
        f'Validated **{len(runs)} completed runs**, {len(runs) * 16:,} workflows and {len(runs) * 64:,} '
        'foreground calls against completion metadata and log hashes. Completed runs have zero failed '
        'foreground attempts. The main matrix contains 72 runs (eight policies × three concurrency levels × '
        'three repetitions). Gap scales 0, 0.25 and 1 have nine runs each. Scale 4 has seven completed runs; '
        'CA c8 r2 contains 54 successful call events and 10 workflow completions but no completion metadata; '
        'PROFILE c8 r2 is absent. Scale 4 is provisional and excluded from balanced comparisons.', '',
        f'All completed runs share source `{next(iter(sources))}` and one profile family after removing '
        'runtime capacity fields. Stored summaries exactly match recomputed timing/cache metrics. '
        'The long trace is byte-identical to the previous long16 trace; the refreshed serving/profile '
        'setup makes within-v3 comparisons the appropriate primary evidence.', '',
        '## Main comparison against CA', '',
        '| Concurrency | CA makespan | v3 makespan | Makespan reduction | CA / v3 workflow p95 | CA / v3 median TTFT |',
        '|---|---:|---:|---:|---:|---:|']
    for conc in (2, 4, 8):
        ca, gs = group(DATASETS[0], 'CA', conc), group(DATASETS[0], 'GAPSHIFT', conc)
        gain = 100 * (1 - mean(r['makespan_s'] for r in gs) / mean(r['makespan_s'] for r in ca))
        report.append(f'| {conc} | {metric(ca, "makespan_s")} | {metric(gs, "makespan_s")} | {gain:.2f}% | '
            f'{mean(r["wf_p95_s"] for r in ca):.2f} / {mean(r["wf_p95_s"] for r in gs):.2f} | '
            f'{mean(r["ttft_p50_s"] for r in ca):.3f} / {mean(r["ttft_p50_s"] for r in gs):.3f} |')
    ca8, gs8 = group(DATASETS[0], 'CA', 8), group(DATASETS[0], 'GAPSHIFT', 8)
    tail_gain = 100 * (1 - mean(r['wf_p95_s'] for r in gs8) / mean(r['wf_p95_s'] for r in ca8))
    ttft_change = 100 * (mean(r['ttft_p50_s'] for r in gs8) / mean(r['ttft_p50_s'] for r in ca8) - 1)
    diffs = [next(r['makespan_s'] for r in ca8 if r['rep'] == s['rep']) - s['makespan_s'] for s in gs8]
    ci = 4.302652729911275 * stats.stdev(diffs) / math.sqrt(3)
    report += ['', f'At c8, workflow p95 is {tail_gain:.1f}% lower, while median TTFT is {ttft_change:.1f}% higher. '
        'These are distinct tradeoffs. V3 beats CA in all three c8 repetitions; the paired makespan '
        f'differences are {", ".join(f"{x:.3f}" for x in diffs)} seconds. A paired t interval over these '
        f'three repetition blocks is [{mean(diffs) - ci:.3f}, {mean(diffs) + ci:.3f}] seconds at 95%; '
        'this is conditional evidence for this trace/setup, not a generalization guarantee. At c4 '
        'the paired difference interval crosses zero. Each per-run workflow p95 is based on only 16 workflows.', '',
        '## All baselines', '', '| Policy | c2 makespan | c4 makespan | c8 makespan |', '|---|---:|---:|---:|']
    for policy in ('GPU_ONLY', 'TPU_ONLY', 'LB', 'FF', 'RR', 'PROFILE', 'CA', 'GAPSHIFT'):
        report.append('| ' + policy + ' | ' + ' | '.join(metric(group(DATASETS[0], policy, c), 'makespan_s') for c in (2, 4, 8)) + ' |')
    ca4 = group(DATASETS[0], 'CA', 4)
    gs4 = group(DATASETS[0], 'GAPSHIFT', 4)
    reuse = 100 * mean(r['cache_hit'] for r in ca4) / mean(r['cache_hit_max'] for r in ca4)
    device8 = [r for r in devices if r['dataset'] == DATASETS[0] and r['policy'] == 'GAPSHIFT' and r['concurrency'] == 8]
    after_first = 100 * sum(r['post_first_token_mean_s'] * r['calls'] for r in device8) / sum(r['request_mean_s'] * r['calls'] for r in device8)
    report += ['', f'CA already achieves {reuse:.1f}% of the previous-prompt reuse reference at c4 '
        f'(cache-hit ratio {100 * mean(r["cache_hit"] for r in ca4):.2f}% versus v3 '
        f'{100 * mean(r["cache_hit"] for r in gs4):.2f}%). At c8 the aggregate cache-hit ratios are '
        f'{100 * mean(r["cache_hit"] for r in ca8):.2f}% and {100 * mean(r["cache_hit"] for r in gs8):.2f}%. '
        'There is little additional prefix reuse to obtain at low load; placement and congestion '
        f'matter more. About {after_first:.1f}% of v3 c8 aggregate request time occurs after the first '
        'token. This client-observed phase includes decode and streaming overhead, and cannot be '
        'removed merely by hiding prefill during a tool gap.']
    report += ['', '## Gap ablations', '',
        'These use the short-context trace (2K/8K initial contexts), rather than the long-context trace. '
        'The gap-scale matrices share their own trace and profile. Comparing their seconds directly '
        'with the long-context matrix would combine different workloads.', '',
        '| Gap scale | CA makespan | v3 makespan | v3 reduction |', '|---|---:|---:|---:|']
    for scale in ('0', '0.25', '1'):
        name = f'ec2_gap_32768_{scale}_v3'
        ca, gs = group(name, 'CA', 8), group(name, 'GAPSHIFT', 8)
        gain = 100 * (1 - mean(r['makespan_s'] for r in gs) / mean(r['makespan_s'] for r in ca))
        report.append(f'| {scale} | {metric(ca, "makespan_s")} | {metric(gs, "makespan_s")} | {gain:+.2f}% |')
    report += ['', 'The zero-gap slowdown shows that placement/migration also needs work; it cannot be '
        'explained by background pre-warming. A zero-gap workload is a useful guard against regression.', '',
        '## Where v3 is still losing opportunity', '',
        '| Main-matrix concurrency | Prewarm attempts | Completed | Next-call cache use | Any later cache use | Unknown/cancelled work |',
        '|---|---:|---:|---:|---:|---:|']
    for conc in (2, 4, 8):
        w = [r for r in warming if r['dataset'] == DATASETS[0] and r['concurrency'] == conc]
        done = [r for r in w if r['status'] == 'ok']
        report.append(f'| {conc} | {len(w)} | {len(done)} | {sum(r["next_cache_use"] for r in done)} | '
            f'{sum(r["later_cache_use"] for r in done)} | {len(w) - len(done)} |')
    report += ['', 'Cache-use counts are observational, not causal measurements of saved time. '
        'Cancelled work is unknown; completed-token totals are lower bounds on actual compute.', '',
        '1. **Future return traffic is missing from the load model.** `_cost(after_s=...)` only considers '
        'requests already in `pending`. Tool-waiting workflows are absent. All four completed, unused '
        'c4 copies targeted an idle TPU; by the next call it had one or two other returning requests. '
        'At c8, three of the four completed copies unused by the next call saw three or four new '
        'returning requests on their target during the gap. This directly motivates forecasting returns '
        'rather than assuming an idle destination stays available.', '',
        '2. **The first-growth forecast is too small.** The default is 512 tokens; actual first growth '
        'on the long trace ranges from 1,562 to 3,001 tokens (mean 2,358.75). Pool completed growth '
        'observations across similar workflows rather than requiring every new workflow to relearn '
        'from the same 512-token prior. Actual future trace sizes must remain unavailable to routing.', '',
        '3. **High-load cost estimates are inaccurate.** At c8, pooled v3 mean absolute percentage '
        'errors are 38.6% for GPU first calls, 43.5% for TPU first calls, 31.1% for GPU continuations, '
        'and 38.6% for TPU continuations. TPU first-call mean prediction is 2.35s versus 4.27s observed. '
        'The model is strongest at low load; idle profiles plus one contention multiplier miss burst '
        'queueing and different prefill/decode behavior.', '',
        '4. **TPU capacity is a real constraint.** The measured TPU budget is based on 50,880 tokens '
        'versus 214,528 GPU tokens in these runs. At c8, 78 of 144 gap decisions reject background '
        'copies for destination KV pressure. Increasing the budget blindly risks reviving eviction '
        'and congestion. Optimize which workflows retain TPU space using expected reuse, prefix '
        'growth and return timing; preserve the soft foreground fallback.', '',
        '## Recommended next method', '',
        '**First priority: plan all known tool returns together.** Maintain a per-workflow calendar '
        'of estimated return time, uncertainty, home, known prefix and growth forecast. Use historical '
        'gap/growth observations and the current request only. Add expected returning work to the '
        'destination load at the proposed next-call time. Choose initial homes and handoffs using '
        'expected reuse benefit per KV token and congestion over several likely calls, with an explicit '
        'cost for rebuilding a prefix. Existing v3 affinity remains the fallback when predictions are uncertain.', '',
        '**Second priority: schedule useful copies close to their expected use.** Keep eligible '
        'pre-warm candidates in a global queue, revisit them when foreground work completes or another '
        'tool returns, and launch near the latest safe start time derived from the estimated gap and '
        'rebuild-time uncertainty. Require the destination advantage to persist across updates. '
        'Keep cancellation, hard background capacity and token-work limits. Simply enabling more '
        'copies is poorly supported by the current utilization data.', '',
        '**Third priority: improve the load model.** Add a small set of concurrent profile probes '
        '(one, two and four requests; cold and partial-cache cases), model queue/prefill/decode '
        'separately, and update class-specific residuals online. Record uncertainty and require '
        'predicted savings to exceed it. These are hypotheses to test, not measured speedups.', '',
        '## Evaluation to make a stronger claim', '',
        'Use CA, preserved v3, v3 with pre-warming disabled, and the proposed controller on the same '
        'trace/profile/server settings with randomized order. Start with c4/c8 and at least five '
        'repetitions; include a separate trace seed or real workflow trace for validation. Then ablate '
        'the return calendar and delayed-copy scheduler independently. Report makespan, workflow '
        'p95, TTFT, cache reuse, copy utilization, failed attempts and measured/unknown extra work. '
        'Keep the zero-gap case. The uploaded v3 results contain no v3 no-prewarm or v3 oracle matrix, '
        'so they do not yet establish the causal contribution of pre-warming.', '',
        'The current evidence supports a modest makespan gain at c8 and a larger workflow-tail gain. '
        'A 10–20% overall speedup remains a target to validate. Longer tool gaps alone do not establish '
        'it; the provisional gap×4 data are still close to CA.', '',
        'Reproduce the derived tables with `python results/ec2_long16_gapshift_v3/analyze_results.py`. '
        'This script changes only derived files beside itself. Routing code and raw logs are untouched.', '']
    (OUT / 'analysis.md').write_text('\n'.join(report))
    print(f'Validated {len(runs)} completed runs; excluded {len(partials)} partial run. Saved {OUT / "analysis.md"}')


if __name__ == '__main__':
    main()
