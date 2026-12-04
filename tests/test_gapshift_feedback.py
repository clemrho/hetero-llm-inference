"""Hardware-audit regressions: copy reuse, admission and simulator fidelity."""
import asyncio
import contextlib
import io
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from test_routing import BACKENDS, MODEL, FakeBackends, Stream, profiles
from router.router import GapConfig, Router
from replay import sim_vllm
from scripts.audit_gapshift import audit
from scripts.compare_gapshift import command
from scripts.sim_compare import engine_args, run_virtual


class FeedbackTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.routers = []

    async def asyncTearDown(self):
        for router in self.routers:
            await router.close()
        self.tmp.cleanup()

    def make(self, policy='GAPSHIFT', *, data=None, fake=None, **options):
        fake = fake or FakeBackends()
        router = Router(policy, Path(self.tmp.name) / f'{len(self.routers)}.jsonl',
            profiles=data or profiles(), model=MODEL, backends=BACKENDS,
            gap_config=GapConfig(**options),
            client=httpx.AsyncClient(transport=httpx.MockTransport(fake.handle)))
        router.log.close()
        router.log = io.StringIO()
        self.routers.append(router)
        return router, fake

    def faster_tpu(self):
        data = profiles()
        for point in data['backends']['gpu']['points']:
            point['cold_ttft_s'], point['warm_ttft_s'] = 0.08, 0.05
        return data

    async def test_hybrid_uses_measured_cost_after_capacity_admission(self):
        router, _ = self.make('GAPSHIFT_HYBRID', data=self.faster_tpu(), growth_tokens=0)
        self.assertEqual(router.pick('bootstrap', 64, 2), 'gpu')
        router.placement.samples['gpu'] = 2
        self.assertEqual(router.pick('new', 64, 2), 'tpu')
        self.assertEqual(router.route_reason, 'hybrid_cost_placement')
        router.kv.budget['tpu'] = 60
        self.assertEqual(router.pick('other', 64, 2), 'gpu')

    async def test_original_first_placement_remains_an_explicit_ablation(self):
        router, _ = self.make('GAPSHIFT_HYBRID', data=self.faster_tpu(),
                              growth_tokens=0, hybrid_cost_placement=False)
        self.assertEqual(router.pick('new', 64, 2), 'gpu')
        self.assertEqual(router.route_reason, 'kv_first_placement')

    async def test_busy_admission_keeps_capacity_aware_load_balancing(self):
        router, _ = self.make('GAPSHIFT_HYBRID', data=self.faster_tpu(), growth_tokens=0)
        router.placement.samples['gpu'] = 2
        for wf in ('a', 'b'):
            router._lease('gpu', wf, 64, 2)
        self.assertEqual(router.pick('new', 64, 2), 'gpu')
        self.assertEqual(router.route_reason, 'kv_first_placement')

    async def test_v3_first_gap_uses_completed_shared_growth(self):
        router, _ = self.make(growth_tokens=16)
        await router.call('observed', 0, list(range(64)), 2)
        await router.call('observed', 1, list(range(120)), 2)
        self.assertAlmostEqual(router.shared_growth, 24)
        await router.call('new', 0, list(range(64)), 2)
        self.assertEqual(router._footprint('gpu', 'new', 64, 2), 90)
        _, decision = router._gap_decision('new', list(range(64)), None)
        self.assertEqual(decision['next_prompt_estimate'], 88)

    async def test_unused_completed_copy_reduces_utility(self):
        router, _ = self.make(growth_tokens=0)
        await router._request('tpu', 'w', 0, list(range(64)), 1, 'prewarm')
        with patch.object(router, 'pick', return_value='gpu'):
            await router.call('w', 1, list(range(80)), 2)
        self.assertAlmostEqual(router.prewarm_usefulness['tpu'], 0.8)
        self.assertNotIn('w', router.prewarm_pending)

    async def test_consumed_copy_keeps_utility(self):
        router, _ = self.make(growth_tokens=0)
        await router._request('tpu', 'w', 0, list(range(64)), 1, 'prewarm')
        with patch.object(router, 'pick', return_value='tpu'):
            await router.call('w', 1, list(range(80)), 2)
        self.assertEqual(router.prewarm_usefulness['tpu'], 1)

    async def test_old_prefix_does_not_credit_newly_evicted_copy(self):
        router, fake = self.make(growth_tokens=0)
        await router._request('tpu', 'w', 0, list(range(32)), 1, 'prewarm')
        await router._request('tpu', 'w', 0, list(range(64)), 1, 'prewarm')
        fake.prefixes['tpu'] = [list(range(32))]
        with patch.object(router, 'pick', return_value='tpu'):
            await router.call('w', 1, list(range(80)), 2)
        self.assertAlmostEqual(router.prewarm_usefulness['tpu'], 0.8)

    async def test_unknown_cache_usage_does_not_train_failure(self):
        class NoUsage(FakeBackends):
            async def handle(self, request):
                if json.loads(request.content)['max_tokens'] == 1:
                    return await super().handle(request)
                return httpx.Response(200, stream=Stream([
                    {'choices': [{'text': 'x'}]},
                    {'choices': [], 'usage': {'prompt_tokens': 80, 'completion_tokens': 2}}, '[DONE]']))
        router, _ = self.make(growth_tokens=0, fake=NoUsage())
        await router._request('tpu', 'w', 0, list(range(64)), 1, 'prewarm')
        with patch.object(router, 'pick', return_value='tpu'):
            await router.call('w', 1, list(range(80)), 2)
        self.assertEqual(router.prewarm_usefulness['tpu'], 1)

    async def test_prewarm_updates_shared_prediction_error(self):
        router, _ = self.make('GAPSHIFT_HYBRID', growth_tokens=0)
        await router._request('tpu', 'w', 0, list(range(64)), 1, 'prewarm')
        self.assertGreater(router.prediction_error_s['tpu'], 0)
        self.assertIs(router.kv.error_s, router.prediction_error_s)
        router.finish_workflow('w')
        self.assertNotIn('w', router.prewarm_pending)


class SimulatorTests(unittest.TestCase):
    def test_every_streamed_token_pays_response_delay(self):
        async def scenario():
            engine = sim_vllm.Engine(engine_args('gpu', dict(capacity_tokens=1024, block=16,
                rtt_s=0.2, upload_s_per_token=0, step_s=0.01,
                prefill_s_per_token=0, attention_s=0, decode_s_per_seq=0, decode_s_per_ctx=0)))
            task = asyncio.create_task(engine.loop())
            times = []
            try:
                async for chunk in sim_vllm.sse(engine, {'prompt': list(range(64)), 'max_tokens': 3}):
                    if b'"text": "x"' in chunk:
                        times.append(time.monotonic())
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            return times
        times = run_virtual(scenario())
        self.assertEqual(len(times), 3)
        for actual, expected in zip(times, (0.21, 0.22, 0.23)):
            self.assertAlmostEqual(actual, expected)

    def test_eviction_preserves_leading_prefix(self):
        engine = sim_vllm.Engine(engine_args('tpu', {'capacity_tokens': 96, 'block': 16}))
        ids = list(range(64))
        first = sim_vllm.Request(ids, 1)
        self.assertTrue(engine.try_admit(first))
        engine.register(first, 0, 64)
        engine.release(first)
        self.assertEqual(list(engine.lru), list(reversed(first.hashes)))
        other = sim_vllm.Request(list(range(1000, 1032)), 1)
        self.assertTrue(engine.try_admit(other))
        self.assertNotIn(first.hashes[-1], engine.lru)
        self.assertIn(first.hashes[0], engine.lru)
        engine.release(other)
        again = sim_vllm.Request(ids, 1)
        self.assertTrue(engine.try_admit(again))
        self.assertEqual(again.cached, 48)
        engine.release(again)
        self.assertEqual(engine.anonymous, 0)

    def test_measured_capacity_and_explicit_overrides(self):
        device = {'cache_capacity_tokens': 123456, 'cache_block_tokens': 32}
        args = engine_args('gpu', {}, device)
        self.assertEqual((args.capacity_tokens, args.block), (123456, 32))
        args = engine_args('gpu', {'capacity_tokens': 8192, 'block': 64}, device)
        self.assertEqual((args.capacity_tokens, args.block), (8192, 64))
        self.assertEqual(device['cache_capacity_tokens'], 123456)

    def test_hardware_runner_exposes_placement_ablation(self):
        args = SimpleNamespace(trace=Path('/tmp/t.jsonl'), profiles=Path('/tmp/p.json'),
                               out=Path('/tmp/compare'), seed=2026)
        cmd = command(args, 0, 4, 'GAPSHIFT_HYBRID_CA_PLACEMENT')
        self.assertIn('--hybrid_ca_placement', cmd)
        self.assertEqual(cmd[cmd.index('--policy') + 1], 'GAPSHIFT_HYBRID')


class NotebookWorkflowTests(unittest.TestCase):
    def test_default_sweep_runs_hybrid_and_preserves_batches(self):
        root = Path(__file__).resolve().parents[1]
        notebook = json.loads((root / 'scripts/colab/tpu_ec2.ipynb').read_text())
        source = next(''.join(c['source']) for c in notebook['cells']
                      if c['cell_type'] == 'code' and 'def run_experiment' in ''.join(c['source']))
        with tempfile.TemporaryDirectory() as directory:
            commands = []
            def run(args, **kwargs):
                commands.append(args)
                if args[1] == 'traces/gen_synthetic.py':
                    Path(args[args.index('--out') + 1]).write_text('{}\n')
                elif args[1] == 'replay/replay.py':
                    batch = Path(args[args.index('--log_dir') + 1])
                    trace = Path(args[args.index('--trace') + 1])
                    (batch / trace.stem).mkdir()
                    (batch / trace.stem / 'CA_c2_r0.jsonl').write_text('{}\n')
                elif 'stdout' in kwargs:
                    kwargs['stdout'].write('{}\n')
            namespace = dict(Path=Path, REPO=directory, MODEL=MODEL, MAX_LEN=32768,
                PROFILE_PATH='unused', SAVE_TO_DRIVE=False, sys=sys, run=run,
                served=lambda port: {'id': MODEL, 'max_model_len': 32768})
            exec(compile(source, 'notebook-helper', 'exec'), namespace)
            with contextlib.redirect_stdout(io.StringIO()):
                first = namespace['run_experiment']('long', [])
                sentinel = first / 'keep.txt'
                sentinel.write_text('original')
                second = namespace['run_experiment']('long', [])
            self.assertNotEqual(first, second)
            self.assertEqual(sentinel.read_text(), 'original')
            sweeps = [args for args in commands if args[1] == 'replay/replay.py']
            self.assertEqual(len(sweeps), 2)
            self.assertTrue(all('GAPSHIFT_HYBRID' in args for args in sweeps))


class AuditTests(unittest.TestCase):
    def hardware(self):
        return {'runs': [dict(policy='CA', concurrency=2, makespan_s=10,
            wf_p95_s=4, cache_hit=0.5, config={'trace_sha256': 'same'})]}

    def simulation(self, trace_hash='same'):
        return dict(metadata={'kind': 'simulation', 'trace_sha256': {'trace': trace_hash}},
            runs=[dict(trace='trace', variant='CA', concurrency=2, makespan_s=9, cache_hit=0.6)])

    def test_audit_identifies_missing_hybrid(self):
        result = audit(self.hardware())
        self.assertFalse(result['hybrid_present'])
        self.assertIn('did not run GAPSHIFT_HYBRID', result['notes'][0])

    def test_calibration_compares_latency_and_cache(self):
        row = audit(self.hardware(), self.simulation())['calibration'][0]
        self.assertAlmostEqual(row['makespan_error_percent'], -10)
        self.assertAlmostEqual(row['cache_hit_error_pp'], 10)

    def test_calibration_rejects_different_workloads(self):
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            audit(self.hardware(), self.simulation('different'))


if __name__ == '__main__':
    unittest.main()
