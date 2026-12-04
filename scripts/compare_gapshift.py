"""Randomized same-trace comparison; run on the TPU/router host.

Historical logs are preserved. Both GapShift implementations run from this code
revision, with separate output directories and explicit controller metadata.
"""
import argparse
import hashlib
import json
import os
import random
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ('GPU_ONLY', 'TPU_ONLY', 'LB', 'FF', 'CA', 'RR', 'PROFILE',
            'GAPSHIFT_LEGACY', 'GAPSHIFT_V2', 'GAPSHIFT', 'GAPSHIFT_NO_PREWARM', 'GAPSHIFT_FIXED_HOME',
            'KVA', 'GAPSHIFT_KV', 'GAPSHIFT_KV_COLD', 'GAPSHIFT_HYBRID', 'GAPSHIFT_HYBRID_NO_PREWARM',
            'GAPSHIFT_HYBRID_NO_RETURNS', 'GAPSHIFT_HYBRID_CA_PLACEMENT')
KV_VARIANTS = {'KVA': 'KVA', 'GAPSHIFT_KV': 'GAPSHIFT_KV', 'GAPSHIFT_KV_COLD': 'GAPSHIFT_KV',
    'GAPSHIFT_HYBRID': 'GAPSHIFT_HYBRID', 'GAPSHIFT_HYBRID_NO_PREWARM': 'GAPSHIFT_HYBRID',
    'GAPSHIFT_HYBRID_NO_RETURNS': 'GAPSHIFT_HYBRID',
    'GAPSHIFT_HYBRID_CA_PLACEMENT': 'GAPSHIFT_HYBRID'}


def router_policy(variant):
    if variant in KV_VARIANTS:
        return KV_VARIANTS[variant]
    return 'GAPSHIFT' if variant.startswith('GAPSHIFT') else variant


def experiment_plan(variants, concurrency, reps, seed):
    plan = []
    for rep in range(reps):
        jobs = [(rep, c, variant) for c in concurrency for variant in variants]
        random.Random(seed + rep).shuffle(jobs)
        plan.extend(jobs)
    return plan


def command(a, rep, conc, variant):
    policy = router_policy(variant)
    cmd = [sys.executable, str(ROOT / 'replay/replay.py'), '--trace', str(a.trace),
           '--profiles', str(a.profiles), '--policy', policy, '--concurrency', str(conc),
           '--rep', str(rep), '--log_dir', str(a.out / variant.lower()),
           '--shuffle_seed', str(a.seed)]
    if variant == 'GAPSHIFT_LEGACY':
        cmd.append('--legacy_gapshift')
    elif variant == 'GAPSHIFT_V2':
        cmd.append('--gapshift_v2')
    elif variant == 'GAPSHIFT_NO_PREWARM':
        cmd += ['--max_prewarms', '0']
    elif variant == 'GAPSHIFT_FIXED_HOME':
        cmd.append('--no_arrival_recheck')
    elif variant == 'GAPSHIFT_KV_COLD':
        cmd.append('--kv_cold_moves')
    elif variant == 'GAPSHIFT_HYBRID_NO_PREWARM':
        cmd += ['--max_prewarms', '0']
    elif variant == 'GAPSHIFT_HYBRID_NO_RETURNS':
        cmd += ['--hybrid_return_weight', '0']
    elif variant == 'GAPSHIFT_HYBRID_CA_PLACEMENT':
        cmd.append('--hybrid_ca_placement')
    return cmd


def environment(profile):
    env = os.environ.copy()
    if not env.get('MODEL'):
        env['MODEL'] = profile['model']
    for dev, key in [('gpu', 'GPU_URL'), ('tpu', 'TPU_URL')]:
        if not env.get(key) and not (dev == 'gpu' and env.get('A100_URL')):
            url = profile['backends'].get(dev, {}).get('url')
            if url:
                env[key] = url
    return env


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--trace', type=Path, required=True)
    ap.add_argument('--profiles', type=Path, required=True)
    ap.add_argument('--out', type=Path, default=Path('logs') / ('gapshift_hybrid_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ')))
    ap.add_argument('--concurrency', type=int, nargs='+', default=[2, 4, 8])
    ap.add_argument('--reps', type=int, default=5)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--variants', nargs='+', choices=VARIANTS, default=['CA', 'GAPSHIFT', 'GAPSHIFT_KV', 'GAPSHIFT_HYBRID'])
    ap.add_argument('--dry_run', action='store_true', help='print the full plan without sending requests or writing results')
    a = ap.parse_args()
    if a.reps < 1 or min(a.concurrency) < 1:
        ap.error('concurrency and repetitions must be positive')
    if len(set(a.variants)) != len(a.variants) or len(set(a.concurrency)) != len(a.concurrency):
        ap.error('variants and concurrency values must be unique')
    a.trace, a.profiles, a.out = a.trace.resolve(), a.profiles.resolve(), a.out.resolve()
    plan = experiment_plan(a.variants, a.concurrency, a.reps, a.seed)
    profile = json.loads(a.profiles.read_text())
    env = environment(profile)
    print(f'{len(plan)} runs; variants={a.variants}; output={a.out}', flush=True)
    if a.dry_run:
        for job in plan:
            print(shlex.join(command(a, *job)))
        return
    sys.path.insert(0, str(ROOT))
    from analysis.analyze import aggregate, json_safe, summarize
    from replay.replay import load_trace, source_digest
    wfs = load_trace(a.trace)
    from router.profiles import Profiles
    backends = {'gpu': env.get('GPU_URL') or env.get('A100_URL') or 'http://localhost:8001',
                'tpu': env.get('TPU_URL') or 'http://localhost:8000'}
    Profiles(profile, env['MODEL'], backends).validate_lengths([
        s['prompt_tokens'] for w in wfs for s in w['steps']])
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = {
        'trace': str(a.trace), 'trace_sha256': hashlib.sha256(a.trace.read_bytes()).hexdigest(),
        'profile_sha256': hashlib.sha256(a.profiles.read_bytes()).hexdigest(),
        'source_sha256': source_digest(), 'model': env['MODEL'], 'backends': backends, 'seed': a.seed,
        'comparison_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'plan': [dict(rep=r, concurrency=c, variant=v) for r, c, v in plan],
    }
    manifest_path = a.out / 'comparison.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise SystemExit('Comparison settings changed; use a new --out directory.')
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    summaries = []
    for i, (rep, conc, variant) in enumerate(plan, 1):
        print(f'[{i}/{len(plan)}] {variant} c={conc} rep={rep}', flush=True)
        subprocess.run(command(a, rep, conc, variant), cwd=ROOT, env=env, check=True)
        policy = router_policy(variant)
        path = a.out / variant.lower() / a.trace.stem / f'{policy}_c{conc}_r{rep}.jsonl'
        result = summarize(path)
        if result is None or result.get('run_failed'):
            raise RuntimeError(f'Unsuccessful run: {path}')
        result['comparison_variant'] = variant
        summaries.append(result)
        # Checkpoint after every successful run; include no failed-run timings.
        out = {'runs': summaries, 'aggregate': aggregate(summaries)}
        temporary = a.out / 'summary.json.tmp'
        temporary.write_text(json.dumps(json_safe(out), indent=2))
        temporary.replace(a.out / 'summary.json')
    print(f'Saved {a.out / "summary.json"}', flush=True)


if __name__ == '__main__':
    main()
