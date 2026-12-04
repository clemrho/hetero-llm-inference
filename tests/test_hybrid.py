"""Transactional budgets, history-only decisions and hybrid replay coverage."""
import asyncio
import io
import json
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import httpx

from test_routing import BACKENDS, MODEL, FakeBackends, profiles
from router.router import GapConfig, Router
from scripts import sim_compare


class HybridTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.routers = []

    async def asyncTearDown(self):
        for router in self.routers:
            await router.close()
        self.tmp.cleanup()

    def make(self, fake=None, **settings):
        fake = fake or FakeBackends()
        config = replace(GapConfig(growth_tokens=0, margin_s=0,
            migration_min_s=0, migration_relative_gain=0), **settings)
        router = Router('GAPSHIFT_HYBRID', Path(self.tmp.name) / f'{len(self.routers)}.jsonl',
            profiles=profiles(), gap_config=config, backends=BACKENDS, model=MODEL,
            client=httpx.AsyncClient(transport=httpx.MockTransport(fake.handle)))
        router.log.close()
        router.log = io.StringIO()
        self.routers.append(router)
        return router, fake

    def seed(self, router, wf, dev, n=64, forecast=None):
        router.home[wf] = router.kv.home[wf] = dev
        router.previous_lengths[wf], router.last_output[wf] = n, 2
        router.kv.growth[wf] = 0
        router.kv.footprint[wf] = router.kv.project(wf, n, 2)
        router._remember(dev, wf, n)
        router._lease(dev, wf, n, 2, forecast=forecast)

    def optional_move(self, router):
        for wf in ('a', 'b', 'c'):
            self.seed(router, wf, 'gpu')
        router.foreground_uncached_tokens = 512

    async def test_first_wave_reserves_before_responses_complete(self):
        router, _ = self.make(fake=FakeBackends(tpu_delay=10))
        router.placement.capacities['tpu'] = router.kv.capacity['tpu'] = 180
        router.kv.budget['tpu'] = 162
        router.inflight['gpu'] = 4
        first = asyncio.create_task(router.call('a', 0, list(range(128)), 2))
        try:
            await asyncio.sleep(0)
            self.assertIn('a', router.placement.leases['tpu'])
            self.assertEqual(router.pick('b', 128, 2), 'gpu')
        finally:
            first.cancel()
            await asyncio.gather(first, return_exceptions=True)
        self.assertFalse(router.placement.leases['tpu'])
        self.assertFalse(router.placement.current_tokens['tpu'])

    async def test_failed_foreground_restores_both_budgets(self):
        router, _ = self.make(fake=FakeBackends(fail_tpu=True))
        router.inflight['gpu'] = 4
        with self.assertRaises(httpx.HTTPStatusError):
            await router.call('a', 0, list(range(64)), 2)
        self.assertFalse(router.placement.leases['tpu'])
        self.assertFalse(router.placement.current_tokens['tpu'])
        self.assertNotIn('a', router.kv.home)

    async def test_individual_request_capacity_is_respected(self):
        router, _ = self.make()
        router.placement.capacities['tpu'] = router.kv.capacity['tpu'] = 80
        router.kv.budget['tpu'] = 72
        router.inflight['gpu'] = 4
        self.assertEqual(router.pick('a', 128, 2), 'gpu')

    async def test_shared_growth_is_learned_only_after_a_completed_call(self):
        router, _ = self.make()
        await router.call('a', 0, list(range(64)), 2)
        self.assertEqual(router.kv.shared_growth, 0)
        await router.call('a', 1, list(range(120)), 2)
        self.assertAlmostEqual(router.kv.shared_growth, 11.2)
        self.assertAlmostEqual(router.kv.project('new', 64, 2), 79.2)
        router.finish_workflow('a')
        self.assertFalse(router.placement.leases['gpu'])

    async def test_forecast_only_overcommit_does_not_force_a_slow_cold_move(self):
        router, _ = self.make()
        router.placement.capacities['tpu'] = router.kv.capacity['tpu'] = 200
        router.kv.budget['tpu'] = 180
        for wf in ('a', 'b'):
            self.seed(router, wf, 'tpu', forecast=100)
        self.assertGreater(router.kv.pressure('tpu'), 1)
        self.assertLess(router.kv.actual_pressure('tpu'), 1)
        target, decision = router.kv.plan('a', 64, 0.01)
        self.assertIsNone(target)
        self.assertFalse(decision['urgent'])
        await router.tool_gap('a', 0, list(range(64)), 0.001)
        self.assertEqual(router.kv.home['a'], 'tpu')

    async def test_real_pressure_can_relieve_without_a_hopeless_copy(self):
        router, fake = self.make()
        router.placement.capacities['tpu'] = router.kv.capacity['tpu'] = 80
        router.kv.budget['tpu'] = 72
        for wf in ('a', 'b'):
            self.seed(router, wf, 'tpu')
        await router.tool_gap('a', 0, list(range(64)), 0.001)
        self.assertEqual(router.kv.home['a'], 'gpu')
        self.assertNotIn('a', router.placement.leases['tpu'])
        self.assertFalse(fake.requests)
        result = await router.call('a', 1, list(range(80)), 2)
        self.assertEqual(result['dev'], 'gpu')

    async def test_failed_rebuild_keeps_source_even_under_pressure(self):
        router, _ = self.make(fake=FakeBackends(fail_tpu=True))
        router.placement.capacities['gpu'] = router.kv.capacity['gpu'] = 80
        router.kv.budget['gpu'] = 72
        for wf in ('a', 'b'):
            self.seed(router, wf, 'gpu')
        router.foreground_uncached_tokens = 512
        await router.tool_gap('a', 0, list(range(64)), 0.02)
        self.assertEqual(router.kv.home['a'], 'gpu')
        self.assertNotIn('a', router.placement.leases['tpu'])
        self.assertGreater(router.backend_failed_until['tpu'], time.monotonic())

    async def test_completed_copy_is_reused_and_source_budget_released(self):
        router, _ = self.make(partial_prewarm=False)
        self.optional_move(router)
        await router.tool_gap('a', 0, list(range(64)), 0.02)
        self.assertEqual(router.kv.home['a'], 'tpu')
        self.assertNotIn('a', router.placement.leases['gpu'])
        result = await router.call('a', 1, list(range(80)), 2)
        self.assertEqual((result['dev'], result['cached_tokens']), ('tpu', 64))
        router.finish_workflow('a')
        self.assertNotIn('a', router.placement.current_tokens['tpu'])

    async def test_incomplete_optional_copy_restores_source_and_retains_charge(self):
        router, _ = self.make(fake=FakeBackends(tpu_delay=10))
        self.optional_move(router)
        await router.tool_gap('a', 0, list(range(64)), 0.001)
        self.assertEqual(router.kv.home['a'], 'gpu')
        self.assertNotIn('a', router.placement.leases['tpu'])
        self.assertNotIn('a', router.placement.current_tokens['tpu'])
        self.assertGreater(router.prewarm_charged_tokens, 0)
        self.assertFalse(router.prewarms)

    async def test_arrival_recheck_rejects_a_newly_busy_destination(self):
        router, _ = self.make()
        self.optional_move(router)
        release = asyncio.Event()
        real_sleep = asyncio.sleep

        async def gated_sleep(delay):
            if delay == 0.2:
                await release.wait()
            else:
                await real_sleep(delay)

        with patch('router.hybrid.asyncio.sleep', new=gated_sleep):
            tool = asyncio.create_task(router.tool_gap('a', 0, list(range(64)), 0.2))
            try:
                await real_sleep(0)
                await asyncio.gather(*router.prewarms)
                self.assertGreater(router.cached('tpu', 'a', 64), 0)
                for i in range(8):
                    router.pending['tpu'][i] = time.monotonic() + 0.1
                    router.pending_service['tpu'][i] = 1
            finally:
                release.set()
                await tool
        self.assertEqual(router.kv.home['a'], 'gpu')
        self.assertNotIn('a', router.placement.leases['tpu'])

    async def test_parent_cancellation_cleans_calendar_and_provisional_copy(self):
        router, _ = self.make(fake=FakeBackends(tpu_delay=10))
        self.optional_move(router)
        tool = asyncio.create_task(router.tool_gap('a', 0, list(range(64)), 10))
        await asyncio.sleep(0)
        self.assertIn('a', router.placement.leases['tpu'])
        tool.cancel()
        await asyncio.gather(tool, return_exceptions=True)
        self.assertNotIn('a', router.kv.returns)
        self.assertNotIn('a', router.placement.leases['tpu'])
        self.assertFalse(router.prewarms)
        self.assertEqual(router.kv.home['a'], 'gpu')

    async def test_destination_growth_invalidates_a_previously_admitted_move(self):
        test = self
        router = None

        class GrowingPeer(FakeBackends):
            async def handle(self, request):
                if request.url.host == 'tpu':
                    # An already homed workflow grows while this copy runs.
                    test.seed(router, 'peer', 'tpu', 448)
                return await super().handle(request)

        router, _ = self.make(fake=GrowingPeer())
        self.optional_move(router)
        self.seed(router, 'peer', 'tpu')
        await router.tool_gap('a', 0, list(range(64)), 0.02)
        self.assertGreater(router.cached('tpu', 'a', 64), 0)
        self.assertEqual(router.kv.home['a'], 'gpu')
        self.assertNotIn('a', router.placement.leases['tpu'])

    async def test_return_forecast_can_be_disabled_without_changing_timing_reservations(self):
        router, _ = self.make()
        self.seed(router, 'waiting', 'tpu')
        router.kv.returns['waiting'] = (time.monotonic() + 0.01, 0.1)
        forecast = router.kv.score('tpu', 'new', 64, 2)
        self.assertGreater(forecast, router._score('tpu', 'new', 64, 2))
        router.config.hybrid_return_weight = 0
        self.assertEqual(router.kv.score('tpu', 'new', 64, 2), router._score('tpu', 'new', 64, 2))
        self.assertFalse(router.pending['tpu'])

    async def test_actual_tool_duration_is_not_given_to_the_planner(self):
        observed = []
        for duration in (0.001, 0.003):
            router, _ = self.make(gap_estimate_s=0.7)
            self.seed(router, 'a', 'gpu')
            original = router.kv.plan

            def plan(wf, known, estimate):
                observed.append(estimate)
                return original(wf, known, estimate)

            with patch.object(router.kv, 'plan', side_effect=plan):
                await router.tool_gap('a', 0, list(range(64)), duration)
        self.assertEqual(observed, [0.7, 0.7])

    async def test_uncertainty_blocks_a_marginal_copy(self):
        router, _ = self.make()
        self.optional_move(router)
        self.assertEqual(router.kv.plan('a', 64, 1)[0], 'tpu')
        router.kv.error_s['tpu'] = 2
        self.assertIsNone(router.kv.plan('a', 64, 1)[0])

    async def test_oracle_arguments_are_explicitly_rejected(self):
        router, _ = self.make()
        self.seed(router, 'a', 'gpu')
        with self.assertRaisesRegex(ValueError, 'history'):
            await router.tool_gap('a', 0, list(range(64)), 0.001,
                oracle={'gap_s': 9, 'prompt_tokens': 256, 'output_tokens': 10})

    async def test_partial_copy_respects_token_budget_and_known_prefix(self):
        router, fake = self.make()
        router.placement.capacities['gpu'] = router.kv.capacity['gpu'] = 2048
        router.kv.budget['gpu'] = 1843.2
        for wf in ('a', 'b', 'c'):
            self.seed(router, wf, 'gpu', n=256)
        router.foreground_uncached_tokens = 128
        for key in ('busy1', 'busy2'):
            router.pending['gpu'][key] = time.monotonic() + 1.5
            router.pending_service['gpu'][key] = 1
        await router.tool_gap('a', 0, list(range(256)), 0.02)
        self.assertEqual(len(fake.requests), 1)
        target, body = fake.requests[0]
        self.assertEqual(target, 'tpu')
        self.assertLessEqual(len(body['prompt']), 128)
        self.assertEqual(body['prompt'], list(range(len(body['prompt']))))
        self.assertEqual(body['max_tokens'], 1)
        self.assertLessEqual(router.prewarm_charged_tokens, 128)


class HybridReplayTests(unittest.TestCase):
    def test_virtual_replay_accepts_hotpotqa_metadata_without_using_future_fields(self):
        # This is a protocol fixture, not a collected HotpotQA accuracy result.
        trace = [{'wf_id': f'qa{i}', 'source': 'hotpotqa-wiki', 'question': 'fixture',
            'steps': [{'prompt_tokens': 1024 + 512 * k, 'output_tokens': 8,
                       'tool_s': 0.3 if k < 2 else 0, 'action': 'search' if k < 2 else 'finish'}
                      for k in range(3)]} for i in range(6)]
        profile = json.loads((Path(__file__).resolve().parents[1] / 'logs/profiles_32768.json').read_text())

        class Args:
            profile_data = profile
            sim_overrides = {'gpu': {}, 'tpu': {'capacity_tokens': 4096}}
            max_model_len = 32768
            seed = 0
            gap_config = GapConfig()

        with tempfile.TemporaryDirectory() as directory:
            for variant in ('GAPSHIFT_HYBRID', 'GAPSHIFT_HYBRID_NO_PREWARM', 'GAPSHIFT_HYBRID_NO_RETURNS'):
                result = sim_compare.run_virtual(sim_compare.one_run(trace, variant, 4, 0, Args, Path(directory)))
                self.assertEqual((result['wf_completed'], result['failed'], result['calls']), (6, 0, 18))


if __name__ == '__main__':
    unittest.main()
