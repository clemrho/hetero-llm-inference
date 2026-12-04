"""Profiler -> replay -> analysis integration, using the real streaming client.

MockTransport avoids network listeners, so the suite also runs in restricted
development environments. It exercises HTTP messages, not accelerator timing.
"""
import asyncio
import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from test_routing import BACKENDS, MODEL, FakeBackends, profiles
from analysis.analyze import aggregate, summarize
from replay.replay import load_trace, run_one
from router.profiles import Profiles
from router.router import GapConfig, POLICIES
from scripts.profile_backends import profile
from scripts.compare_gapshift import command, experiment_plan
import scripts.compare_gapshift as comparison


class API(FakeBackends):
    async def handle(self, request):
        if request.method == "GET":
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [{"id": MODEL, "max_model_len": 1024}]})
            if request.url.path == "/version":
                return httpx.Response(200, json={"version": "mock"})
            return httpx.Response(200, text="vllm:prefix_cache_hits 0\n")
        return await super().handle(request)


class PipelineTests(unittest.IsolatedAsyncioTestCase):
    async def test_comparison_randomizes_and_keeps_controller_variants_separate(self):
        variants = ['CA', 'GAPSHIFT_LEGACY', 'GAPSHIFT']
        plan = experiment_plan(variants, [2, 4], 3, 2026)
        self.assertEqual(len(plan), 18)
        self.assertEqual(len(set(plan)), 18)
        self.assertEqual(plan, experiment_plan(variants, [2, 4], 3, 2026))
        self.assertNotEqual(plan, experiment_plan(variants, [2, 4], 3, 2027))
        settings = SimpleNamespace(trace=Path('/tmp/t.jsonl'), profiles=Path('/tmp/p.json'), out=Path('/tmp/comparison'), seed=2026)
        old, new = command(settings, 0, 2, 'GAPSHIFT_LEGACY'), command(settings, 0, 2, 'GAPSHIFT')
        self.assertIn('--legacy_gapshift', old)
        self.assertNotIn('--legacy_gapshift', new)
        self.assertNotEqual(old[old.index('--log_dir') + 1], new[new.index('--log_dir') + 1])
        v2 = command(settings, 0, 2, 'GAPSHIFT_V2')
        self.assertIn('--gapshift_v2', v2)
        self.assertNotIn('--legacy_gapshift', v2)
        self.assertNotEqual(v2[v2.index('--log_dir') + 1], new[new.index('--log_dir') + 1])
        measured = profiles()
        measured['backends']['gpu']['url'] = 'http://127.0.0.1:8001'
        measured['backends']['tpu']['url'] = 'http://127.0.0.1:8000'
        with patch.dict('os.environ', {}, clear=True):
            env = comparison.environment(measured)
            self.assertEqual(env['MODEL'], MODEL)
            self.assertEqual(env['GPU_URL'], 'http://127.0.0.1:8001')
            self.assertEqual(env['TPU_URL'], 'http://127.0.0.1:8000')
        with patch.dict('os.environ', {'MODEL': 'explicit', 'GPU_URL': 'http://different'}, clear=True):
            env = comparison.environment(measured)
            self.assertEqual(env['MODEL'], 'explicit')
            self.assertEqual(env['GPU_URL'], 'http://different')

    async def test_comparison_runner_writes_distinct_resumable_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            trace, prof = tmp / 'trace.jsonl', tmp / 'profiles.json'
            trace.write_text(json.dumps({'wf_id': 'w', 'steps': [
                {'prompt_tokens': 64, 'output_tokens': 2, 'tool_s': 0}]}))
            prof.write_text(json.dumps(profiles()))
            fake = API()
            original_client = httpx.AsyncClient

            def client(*args, **kwargs):
                kwargs['transport'] = httpx.MockTransport(fake.handle)
                return original_client(*args, **kwargs)

            def replay(cmd, **kwargs):
                get = lambda key: cmd[cmd.index(key) + 1]
                config = GapConfig(enhanced='--legacy_gapshift' not in cmd, balanced='--gapshift_v2' not in cmd,
                    max_prewarms=int(get('--max_prewarms')) if '--max_prewarms' in cmd else 1,
                    hybrid_return_weight=float(get('--hybrid_return_weight')) if '--hybrid_return_weight' in cmd else 1)
                settings = SimpleNamespace(trace=get('--trace'), profiles=get('--profiles'),
                    log_dir=get('--log_dir'), mode='closed', gap_mode='estimated', gap_scale=1,
                    gap_config=config, profile_data=json.loads(prof.read_text()),
                    limit=None, ff_threshold=4, timeout_s=600, overwrite=False, shuffle_seed=2026)
                success = asyncio.run(run_one(settings, load_trace(trace), get('--policy'),
                    int(get('--concurrency')), int(get('--rep'))))
                if not success:
                    raise subprocess.CalledProcessError(1, cmd)
                return subprocess.CompletedProcess(cmd, 0)

            args = ['compare_gapshift.py', '--trace', str(trace), '--profiles', str(prof),
                    '--out', str(tmp / 'compare'), '--concurrency', '1', '--reps', '1',
                    '--variants', 'CA', 'GAPSHIFT_LEGACY', 'GAPSHIFT_V2', 'GAPSHIFT', 'KVA',
                    'GAPSHIFT_KV', 'GAPSHIFT_HYBRID', 'GAPSHIFT_HYBRID_NO_PREWARM', 'GAPSHIFT_HYBRID_NO_RETURNS']
            with patch.object(sys, 'argv', args), patch('httpx.AsyncClient', client), \
                    patch('replay.replay.router_mod.MODEL', MODEL), \
                    patch('replay.replay.router_mod.BACKENDS', BACKENDS), \
                    patch('scripts.compare_gapshift.subprocess.run', replay):
                await asyncio.to_thread(comparison.main)
                summary = json.loads((tmp / 'compare/summary.json').read_text())
                self.assertEqual(len(summary['aggregate']), 9)
                self.assertEqual({r.get('gapshift_variant') for r in summary['runs'] if r['policy']=='GAPSHIFT'}, {'balanced', 'capacity', 'legacy'})
                first_logs = sorted((tmp / 'compare').glob('*/*/*_r*.jsonl'))
                hashes = [p.read_bytes() for p in first_logs]
                await asyncio.to_thread(comparison.main)
                self.assertEqual(hashes, [p.read_bytes() for p in first_logs])

    async def test_profile_and_all_policies_then_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            fake = API()
            original_client = httpx.AsyncClient

            def client(*args, **kwargs):
                kwargs["transport"] = httpx.MockTransport(fake.handle)
                return original_client(*args, **kwargs)

            a = SimpleNamespace(out=str(tmp / "profiles.json"), lengths=[64, 128, 256],
                output_tokens=4, suffix_tokens=16, reps=2, warmup_reps=1, timeout_s=10,
                gpu_cache_tokens=512, tpu_cache_tokens=512)
            with patch("httpx.AsyncClient", client), patch("scripts.profile_backends.MODEL", MODEL), \
                    patch("scripts.profile_backends.BACKENDS", BACKENDS), \
                    patch("replay.replay.router_mod.MODEL", MODEL), patch("replay.replay.router_mod.BACKENDS", BACKENDS):
                await profile(a)
                measured = json.loads(Path(a.out).read_text())
                self.assertEqual(len(measured["backends"]["gpu"]["samples"]), 6)
                Profiles(measured, MODEL, BACKENDS).validate_lengths([64, 128, 256])
                trace = tmp / "trace.jsonl"
                trace.write_text("\n".join(json.dumps({"wf_id": f"w{i}", "steps": [
                    {"prompt_tokens": 64, "output_tokens": 2, "tool_s": 0.001},
                    {"prompt_tokens": 80, "output_tokens": 2, "tool_s": 0.001},
                    {"prompt_tokens": 96, "output_tokens": 2, "tool_s": 0}]
                }) for i in range(3)))
                wfs = load_trace(trace)
                settings = SimpleNamespace(trace=str(trace), log_dir=str(tmp / "logs"),
                    mode="closed", gap_mode="estimated", gap_scale=1, gap_config=GapConfig(),
                    limit=None, profile_data=measured, ff_threshold=4, timeout_s=10, overwrite=False)
                summaries = []
                for policy in POLICIES:
                    self.assertTrue(await run_one(settings, wfs, policy, 2, 0))
                    path = tmp / "logs" / "trace" / f"{policy}_c2_r0.jsonl"
                    s = summarize(path)
                    self.assertEqual(s["calls"], 9)
                    self.assertEqual(s["wf_completed"], 3)
                    self.assertEqual(s["failed_call_attempts"], 0)
                    if policy in ("PROFILE", "GAPSHIFT"):
                        events = [json.loads(line) for line in path.read_text().splitlines()]
                        self.assertEqual(sum(e.get("kind") == "route_decision" for e in events), 9)
                    self.assertTrue(path.with_suffix(".metrics.json").exists())
                    summaries.append(s)
                self.assertEqual(len(aggregate(summaries)), len(POLICIES))
                enhanced = next(s for s in summaries if s['policy'] == 'GAPSHIFT')
                self.assertEqual(enhanced['gapshift_variant'], 'balanced')
                settings.log_dir = str(tmp / 'legacy')
                settings.gap_config = replace(settings.gap_config, enhanced=False)
                self.assertTrue(await run_one(settings, wfs, 'GAPSHIFT', 2, 0))
                legacy = summarize(tmp / 'legacy' / 'trace' / 'GAPSHIFT_c2_r0.jsonl')
                self.assertEqual(legacy['gapshift_variant'], 'legacy')
                self.assertEqual(len(aggregate([enhanced, legacy])), 2)
                settings.log_dir = str(tmp / 'logs')
                settings.gap_config = replace(settings.gap_config, enhanced=True)
                self.assertTrue(await run_one(settings, wfs, "CA", 2, 0))
                ca_log = tmp / "logs" / "trace" / "CA_c2_r0.jsonl"
                original_log = ca_log.read_text()
                ca_log.write_text(original_log + "\n")
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    await run_one(settings, wfs, "CA", 2, 0)
                ca_log.write_text(original_log)
                (tmp / "logs" / "trace" / "CA_c2_r0.meta.json").unlink()
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    await run_one(settings, wfs, "CA", 2, 0)

    async def test_live_capacity_is_recorded_for_gapshift_without_mutating_profiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            fake = API()
            original_client = httpx.AsyncClient

            async def handler(request):
                if request.url.path == '/metrics':
                    return httpx.Response(200, text='vllm:cache_config_info{block_size="16",kv_cache_size_tokens="256"} 1\n')
                return await fake.handle(request)

            def client(*args, **kwargs):
                kwargs['transport'] = httpx.MockTransport(handler)
                return original_client(*args, **kwargs)

            a = SimpleNamespace(out=str(tmp / 'profiles.json'), lengths=[64, 128],
                output_tokens=4, suffix_tokens=16, reps=1, warmup_reps=0, timeout_s=10,
                gpu_cache_tokens=None, tpu_cache_tokens=None)
            with patch('httpx.AsyncClient', client), patch('scripts.profile_backends.MODEL', MODEL), \
                    patch('scripts.profile_backends.BACKENDS', BACKENDS), \
                    patch('replay.replay.router_mod.MODEL', MODEL), patch('replay.replay.router_mod.BACKENDS', BACKENDS):
                await profile(a)
                measured = json.loads(Path(a.out).read_text())
                self.assertEqual(measured['backends']['tpu']['cache_capacity_tokens'], 256)
                self.assertEqual(measured['backends']['tpu']['cache_block_tokens'], 16)
                # Emulate an old profile with no explicit capacity, collected on
                # an engine whose memory configuration has since changed.
                for device in measured['backends'].values():
                    device['cache_capacity_tokens'] = None
                    device.pop('/metrics')
                trace = tmp / 'trace.jsonl'
                trace.write_text(json.dumps({'wf_id': 'w', 'steps': [
                    {'prompt_tokens': 64, 'output_tokens': 2, 'tool_s': 0}]}))
                settings = SimpleNamespace(trace=str(trace), log_dir=str(tmp / 'logs'), mode='closed',
                    gap_mode='estimated', gap_scale=1, gap_config=GapConfig(growth_tokens=16),
                    limit=None, profile_data=measured, ff_threshold=4, timeout_s=10, overwrite=False)
                self.assertTrue(await run_one(settings, load_trace(trace), 'GAPSHIFT', 1, 0))
                meta = json.loads((tmp / 'logs/trace/GAPSHIFT_c1_r0.meta.json').read_text())
                device = meta['config']['profiles']['backends']['tpu']
                self.assertEqual(device['runtime_cache_capacity_tokens'], 256)
                self.assertEqual(device['runtime_cache_block_tokens'], 16)
                self.assertNotIn('runtime_cache_capacity_tokens', measured['backends']['tpu'])

    async def test_invalid_trace_is_rejected_before_requests(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            path.write_text(json.dumps({"wf_id": "bad", "steps": []}))
            with self.assertRaisesRegex(ValueError, "no steps"):
                load_trace(path)


if __name__ == "__main__":
    unittest.main()
