"""Audit actual policies, prewarm reuse and same-trace simulator calibration."""
import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def audit(hardware, simulation=None):
    runs = hardware['runs']
    grouped = defaultdict(list)
    for run in runs:
        grouped[(run.get('comparison_variant') or run['policy'], run['concurrency'])].append(run)
    rows = []
    for (variant, concurrency), group in sorted(grouped.items()):
        rows.append(dict(variant=variant, concurrency=concurrency, repetitions=len(group),
            makespan_s=statistics.mean(r['makespan_s'] for r in group),
            workflow_p95_s=statistics.mean(r['wf_p95_s'] for r in group),
            cache_hit=statistics.mean(r['cache_hit'] for r in group),
            failed_runs=sum(bool(r.get('run_failed')) for r in group),
            prewarm_attempts=sum(r.get('prewarm_attempts', 0) for r in group),
            prewarm_completed=sum(r.get('prewarm_completed', 0) for r in group),
            prewarm_followed_by_hit=sum(r.get('prewarm_followed_by_hit', 0) for r in group),
            prewarm_unmeasured=sum(r.get('prewarm_unmeasured', 0) for r in group)))
    policies = sorted({r['policy'] for r in runs})
    result = dict(runs=len(runs), policies=policies,
        hybrid_present='GAPSHIFT_HYBRID' in policies,
        failed_workflows=sum(r.get('wf_failed', 0) for r in runs),
        failed_call_attempts=sum(r.get('failed_call_attempts', 0) for r in runs),
        rows=rows, calibration=[], notes=[])
    if not result['hybrid_present']:
        result['notes'].append('This batch did not run GAPSHIFT_HYBRID; its timings do not measure the combined method.')
    if any(r.get('prewarm_unmeasured', 0) for r in runs):
        result['notes'].append('Cancelled/failed prewarms have unknown compute cost; successful-prefill totals are lower bounds.')
    if simulation is not None:
        metadata = simulation.get('metadata', {})
        if metadata.get('kind') != 'simulation':
            raise ValueError('Expected explicitly labelled simulation metadata')
        hashes = metadata.get('trace_sha256', {})
        hardware_hashes = {r.get('config', {}).get('trace_sha256') for r in runs} - {None}
        matched = [r for r in simulation['runs'] if hashes.get(r['trace']) in hardware_hashes]
        if not matched:
            raise ValueError('No matching trace SHA-256; refusing to compare different workloads')
        # Controller code changed. Use unchanged CA as the calibration control.
        for row in (r for r in rows if r['variant'] == 'CA'):
            sims = [r for r in matched if r['variant'] == 'CA' and r['concurrency'] == row['concurrency']]
            if not sims:
                continue
            predicted = statistics.mean(r['makespan_s'] for r in sims)
            hit = statistics.mean(r['cache_hit'] for r in sims)
            result['calibration'].append(dict(concurrency=row['concurrency'],
                hardware_makespan_s=row['makespan_s'], simulated_makespan_s=predicted,
                makespan_error_percent=100 * (predicted / row['makespan_s'] - 1),
                hardware_cache_hit=row['cache_hit'], simulated_cache_hit=hit,
                cache_hit_error_pp=100 * (hit - row['cache_hit'])))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hardware', type=Path, required=True)
    parser.add_argument('--simulation', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    result = audit(json.loads(args.hardware.read_text()),
        json.loads(args.simulation.read_text()) if args.simulation else None)
    text = json.dumps(result, indent=2) + '\n'
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    else:
        print(text, end='')


if __name__ == '__main__':
    main()
