"""Deterministic protocol/policy tests; fake timings are never experiment results."""
import asyncio
import io
import json
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from unittest.mock import patch
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.analyze import summarize  # noqa: E402
from router.router import GapConfig, Router  # noqa: E402
from router.profiles import Profiles  # noqa: E402
from router.transport import completion  # noqa: E402
from router.placement import cache_parameters  # noqa: E402

MODEL = "test-model"
BACKENDS = {"gpu": "http://gpu", "tpu": "http://tpu"}


def profiles():
    return {"version": 1, "model": MODEL, "backends": {
        dev: {"points": [{"prompt_tokens": n, "cold_ttft_s": cold, "warm_ttft_s": warm,
                           "warm_cached_tokens": n - 16, "decode_s_per_token": 0.001}
                          for n in (64, 256)], "cache_capacity_tokens": 512}
        for dev, cold, warm in (("gpu", 0.02, 0.015), ("tpu", 0.04, 0.001))}}


class Stream(httpx.AsyncByteStream):
    def __init__(self, events, delay=0):
        self.events, self.delay = events, delay

    async def __aiter__(self):
        for event in self.events:
            if self.delay:
                await asyncio.sleep(self.delay)
            yield f"data: {json.dumps(event) if isinstance(event, dict) else event}\n\n".encode()


class FakeBackends:
    def __init__(self, tpu_delay=0, fail_tpu=False):
        self.requests, self.prefixes = [], {}
        self.tpu_delay, self.fail_tpu = tpu_delay, fail_tpu

    async def handle(self, request):
        body = json.loads(request.content)
        dev, prompt = request.url.host, body["prompt"]
        self.requests.append((dev, body))
        if dev == "tpu" and self.fail_tpu:
            return httpx.Response(503)
        cached = 0
        for old in self.prefixes.get(dev, []):
            common = 0
            for a, b in zip(prompt, old):
                if a != b:
                    break
                common += 1
            cached = max(cached, common // 16 * 16)
        self.prefixes.setdefault(dev, []).append(prompt)
        events = [{"choices": [{"text": ""}]}, {"choices": [{"text": "x"}]},
                  {"choices": [], "usage": {"prompt_tokens": len(prompt), "completion_tokens": body["max_tokens"],
                   "prompt_tokens_details": {"cached_tokens": cached}}}, "[DONE]"]
        return httpx.Response(200, stream=Stream(events, self.tpu_delay if dev == "tpu" else 0))


class RoutingTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "run.jsonl"
        self.routers = []

    async def asyncTearDown(self):
        for router in self.routers:
            await router.close()
        self.tmp.cleanup()

    def router(self, policy="GAPSHIFT", fake=None, enhanced=False, balanced=False, **kwargs):
        fake = fake or FakeBackends()
        client = httpx.AsyncClient(transport=httpx.MockTransport(fake.handle))
        # Keep the original controller regression cases explicit; enhanced-mode
        # invariants and protocol behavior are exercised below.
        config = kwargs.pop('gap_config', GapConfig())
        kwargs['gap_config'] = replace(config, enhanced=enhanced, balanced=balanced)
        router = Router(policy, self.path, profiles=profiles(), backends=BACKENDS, model=MODEL,
                        client=client, **kwargs)
        # Unit scheduling tests must not depend on filesystem flush latency.
        # Real JSONL writes/hashes are covered by test_pipeline.py.
        router.log.close()
        router.log = io.StringIO()
        self.routers.append(router)
        return router, fake

    def records(self):
        return [json.loads(line) for router in self.routers for line in router.log.getvalue().splitlines()]

    def summary(self):
        self.path.write_text(''.join(router.log.getvalue() for router in self.routers))
        return summarize(self.path)

    def balanced_router(self, **kwargs):
        kwargs.setdefault('gap_config', GapConfig(growth_tokens=16, margin_s=0))
        return self.router(enhanced=True, balanced=True, **kwargs)

    async def test_baseline_rules(self):
        for policy in ("LB", "FF", "CA", "RR", "PS"):
            router, _ = self.router(policy)
            self.assertEqual(router.pick("w"), "ps" if policy == "PS" else "gpu")
            router.inflight["gpu"] = 4
            if policy in ("LB", "FF", "RR"):
                self.assertEqual(router.pick("w"), "tpu")
            if policy == "CA":
                self.assertEqual(router.pick("w"), "gpu")

    async def test_profile_moves_without_prewarm(self):
        router, fake = self.router("PROFILE")
        await router.call("w", 0, list(range(64)), 2)
        router.pending["gpu"]["other"] = time.monotonic() + 1
        await router.call("w", 1, list(range(80)), 2)
        self.assertEqual([d for d, _ in fake.requests], ["gpu", "tpu"])
        self.assertFalse(any(r["kind"] == "prewarm" for r in self.records()))

    async def test_successful_prewarm_reuses_only_known_prefix(self):
        router, fake = self.router(gap_config=GapConfig(margin_s=0, growth_tokens=16))
        await router.call("w", 0, list(range(64)), 2)
        router.pending["gpu"]["other"] = time.monotonic() + 1
        await router.tool_gap("w", 0, list(range(64)), 0.02)
        self.assertEqual(router.home["w"], "tpu")
        self.assertEqual(fake.requests[1][1]["prompt"], list(range(64)))
        self.assertEqual(fake.requests[1][1]["max_tokens"], 1)
        result = await router.call("w", 1, list(range(80)), 2)
        self.assertEqual(result["cached_tokens"], 64)
        summary = self.summary()
        self.assertEqual(summary["calls"], 2)
        self.assertEqual(summary["prewarm_completed"], 1)
        self.assertEqual(summary["prewarm_uncached_tokens"], 64)
        self.assertEqual(summary["prewarm_followed_by_hit"], 1)

    async def test_unfinished_prewarm_keeps_home_and_releases_reservation(self):
        router, _ = self.router(fake=FakeBackends(tpu_delay=10),
                                gap_config=GapConfig(margin_s=0, growth_tokens=16))
        await router.call("w", 0, list(range(64)), 2)
        router.pending["gpu"]["other"] = time.monotonic() + 1
        # Finish well before the first backend chunk, with enough scheduling
        # tolerance for a busy development host.
        await asyncio.wait_for(router.tool_gap("w", 0, list(range(64)), 0.01), timeout=2)
        self.assertEqual(router.home["w"], "gpu")
        self.assertEqual(router.inflight["tpu"], 0)
        self.assertFalse(router.pending["tpu"])
        self.assertEqual(self.summary()["prewarm_unmeasured"], 1)

    async def test_failed_prewarm_does_not_fail_workflow(self):
        router, _ = self.router(fake=FakeBackends(fail_tpu=True),
                                gap_config=GapConfig(margin_s=0, growth_tokens=16))
        await router.call("w", 0, list(range(64)), 2)
        router.pending["gpu"]["other"] = time.monotonic() + 1
        await router.tool_gap("w", 0, list(range(64)), 0.01)
        self.assertEqual(router.home["w"], "gpu")
        self.assertTrue(any(r["kind"] == "prewarm_failure" for r in self.records()))
        await router.call("w", 1, list(range(80)), 2)

    async def test_prewarm_timeout_keeps_home(self):
        router, _ = self.router(fake=FakeBackends(tpu_delay=10), gap_config=GapConfig(
            margin_s=0, growth_tokens=16, prewarm_timeout_s=0.05))
        await router.call("w", 0, list(range(64)), 2)
        router.pending["gpu"]["other"] = time.monotonic() + 1
        # Separate the request timeout from tool completion so this checks the
        # timeout path even when the development host briefly stalls.
        await router.tool_gap("w", 0, list(range(64)), 1.0)
        self.assertEqual(router.home["w"], "gpu")
        self.assertEqual(router.inflight["tpu"], 0)
        self.assertTrue(any(r["kind"] == "prewarm_failure" and "TimeoutError" in r["error"]
                            for r in self.records()))

    async def test_foreground_error_is_logged_and_compute_is_incomplete(self):
        router, _ = self.router("LB", fake=FakeBackends(fail_tpu=True))
        await router.call("w", 0, list(range(64)), 2)
        router.inflight["gpu"] = 4
        with self.assertRaises(httpx.HTTPStatusError):
            await router.call("w", 1, list(range(80)), 2)
        self.assertEqual(router.inflight["tpu"], 0)
        s = self.summary()
        self.assertEqual(s["failed_call_attempts"], 1)
        self.assertFalse(s["compute_accounting_complete"])

    async def test_global_prewarm_budget_and_no_prewarm_ablation(self):
        router, fake = self.router(gap_config=GapConfig(margin_s=0, growth_tokens=16))
        router.home.update(a="gpu", b="gpu")
        router.foreground_uncached_tokens = 128
        router.pending["gpu"]["other"] = time.monotonic() + 1
        await asyncio.gather(*(router.tool_gap(w, 0, list(range(64)), 0.01) for w in ("a", "b")))
        self.assertEqual(len(fake.requests), 1)
        router.config.max_prewarms = 0
        await router.tool_gap("b", 0, list(range(64)), 0.01)
        self.assertEqual(len(fake.requests), 1)

    async def test_no_oracle_leak_and_zero_gap(self):
        router, fake = self.router(gap_config=GapConfig(margin_s=0, growth_tokens=16, gap_estimate_s=0.7))
        router.home["w"] = "gpu"
        router.pending["gpu"]["other"] = time.monotonic() + 1
        _, decision = router._gap_decision("w", list(range(64)), None)
        self.assertEqual(decision["gap_estimate_s"], 0.7)
        self.assertEqual(decision["next_prompt_estimate"], 80)
        dev, decision = router._gap_decision("w", list(range(64)),
            {"gap_s": 0, "prompt_tokens": 160, "output_tokens": 5})
        self.assertIsNone(dev)
        await router.tool_gap("w", 0, list(range(64)), 0)
        self.assertFalse(fake.requests)

    async def test_short_predicted_gap_and_busy_destination_do_not_prewarm(self):
        router, fake = self.router(gap_config=GapConfig(margin_s=0, gap_estimate_s=0.001))
        router.home["w"] = "gpu"
        router.foreground_uncached_tokens = 64
        router.pending["gpu"]["other"] = time.monotonic() + 1
        dev, decision = router._gap_decision("w", list(range(64)), None)
        self.assertIsNone(dev)
        self.assertEqual(decision["reason"], "gap_too_short")
        router.inflight["tpu"] = 2
        dev, decision = router._gap_decision("w", list(range(64)), None)
        self.assertIsNone(dev)
        self.assertEqual(decision["reason"], "destination_busy_or_capacity")
        router.inflight["tpu"] = 0
        router.profiles.devices["tpu"]["cache_capacity_tokens"] = 32
        self.assertIsNone(router._gap_decision("w", list(range(64)), None)[0])

    async def test_capacity_and_ttl_are_conservative_estimates(self):
        router, _ = self.router()
        router._remember("gpu", "a", 256)
        router._remember("gpu", "b", 256)
        router._remember("gpu", "c", 256)
        self.assertEqual(router.cached("gpu", "a", 256), 0)
        router.config.cache_ttl_s = 0
        self.assertEqual(router.cached("gpu", "c", 256), 0)

    async def test_queue_reservations_do_not_double_count(self):
        router, _ = self.router()
        now = time.monotonic()
        router.pending["gpu"] = {"a": now + 1, "b": now + 2, "c": now + 3}
        self.assertAlmostEqual(router._queue("gpu"), 3, delta=0.05)
        self.assertAlmostEqual(router._queue("gpu", after_s=2), 1, delta=0.05)

    async def test_ttft_ignores_empty_choice_event(self):
        fake = FakeBackends(tpu_delay=0.01)
        client = httpx.AsyncClient(transport=httpx.MockTransport(fake.handle))
        async with client:
            rec = await completion(client, "http://tpu", MODEL, [1] * 64, 1, "w")
        self.assertGreater(rec["ttft_s"], 0.018)

    async def test_truncated_stream_is_failure(self):
        async def handler(request):
            return httpx.Response(200, stream=Stream([{"choices": [{"text": "x"}]}]))
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with self.assertRaisesRegex(RuntimeError, "incomplete"):
                await completion(client, "http://gpu", MODEL, [1], 1, "w")

    async def test_profiles_match_model_and_lengths(self):
        with self.assertRaises(ValueError):
            Profiles(profiles(), "wrong-model", BACKENDS)
        profile = Profiles(profiles(), MODEL, BACKENDS)
        with self.assertRaisesRegex(ValueError, "Re-profile"):
            profile.validate_lengths([64, 512])
        self.assertLess(profile.service("gpu", 128, 100, 1), profile.service("gpu", 128, 0, 1))
        self.assertGreater(profile.service("gpu", 128, 0, 4), profile.service("gpu", 128, 0, 1))
        data = profiles()
        data["backends"]["gpu"]["url"] = "http://another-path"
        with self.assertRaisesRegex(ValueError, "different URL"):
            Profiles(data, MODEL, BACKENDS)

    async def test_rechecks_destination_after_prewarm_load_changes(self):
        router, _ = self.router(gap_config=GapConfig(margin_s=0, growth_tokens=16))
        await router.call("w", 0, list(range(64)), 2)
        router.pending["gpu"]["other"] = time.monotonic() + 1
        await router.tool_gap("w", 0, list(range(64)), 0.01)
        self.assertEqual(router.home["w"], "tpu")
        router.pending["gpu"].clear()
        router.pending["tpu"]["new_load"] = time.monotonic() + 5
        result = await router.call("w", 1, list(range(80)), 2)
        self.assertEqual(result["dev"], "gpu")
        self.assertEqual(result["cached_tokens"], 64)
        router.home["w"] = "tpu"
        router.config.arrival_recheck = False
        self.assertEqual(router.pick("w", 80, 2), "tpu")

    async def test_cached_destination_copy_is_used_without_another_prewarm(self):
        router, fake = self.router(gap_config=GapConfig(margin_s=0))
        router.home["w"] = "gpu"
        router._remember("tpu", "w", 64)
        dev, decision = router._gap_decision("w", list(range(64)), None)
        self.assertIsNone(dev)
        self.assertEqual(decision["reason"], "prefix_already_cached")
        self.assertEqual(router.pick("w", 80, 2), "tpu")
        self.assertFalse(fake.requests)

    async def test_prewarm_must_beat_best_direct_route(self):
        router, _ = self.router(gap_config=GapConfig(margin_s=0))
        data = profiles()
        for point in data["backends"]["tpu"]["points"]:
            point["cold_ttft_s"] = point["warm_ttft_s"] = 0.001
        router.profiles = Profiles(data, MODEL, BACKENDS)
        router.home["w"] = "gpu"
        router.foreground_uncached_tokens = 64
        router.pending["gpu"]["busy"] = time.monotonic() + 5
        dev, decision = router._gap_decision("w", list(range(64)), None)
        self.assertIsNone(dev)
        self.assertEqual(decision["baseline_dev"], "tpu")
        self.assertEqual(decision["reason"], "no_predicted_saving")

    async def test_cancelled_prewarm_keeps_charge_and_backs_off(self):
        router, _ = self.router(fake=FakeBackends(tpu_delay=0.1),
                                gap_config=GapConfig(margin_s=0, growth_tokens=16))
        await router.call("w", 0, list(range(64)), 2)
        router.pending["gpu"]["busy"] = time.monotonic() + 2
        await router.tool_gap("w", 0, list(range(64)), 0.005)
        self.assertEqual(router.prewarm_charged_tokens, 64)
        dev, decision = router._gap_decision("w", list(range(64)), None)
        self.assertIsNone(dev)
        self.assertEqual(decision["reason"], "prewarm_cooldown")

    async def test_shared_history_learns_short_gaps_for_new_workflows(self):
        router, _ = self.router("PROFILE")
        await router.tool_gap("old", 0, list(range(64)), 0.005)
        router.finish_workflow("old")
        router.home["new"] = "gpu"
        router.foreground_uncached_tokens = 64
        _, decision = router._gap_decision("new", list(range(64)), None)
        self.assertLess(decision["gap_estimate_s"], 0.03)
        router.shared_gaps.observe(0.8)
        prediction = router.shared_gaps.predict(1, uncertainty=1)
        self.assertLess(prediction, router.shared_gaps.mean)
        self.assertGreaterEqual(prediction, 0)

    async def test_partial_prewarm_fits_gap_when_full_prefix_does_not(self):
        router, fake = self.router(gap_config=GapConfig(margin_s=0, growth_tokens=0, gap_estimate_s=0.04))
        data = profiles()
        for point in data["backends"]["gpu"]["points"]:
            point["cold_ttft_s"], point["warm_ttft_s"] = 1, 0.3
        data["backends"]["tpu"]["points"][0].update(cold_ttft_s=0.01, warm_ttft_s=0.005)
        data["backends"]["tpu"]["points"][1].update(cold_ttft_s=0.12, warm_ttft_s=0.01)
        router.profiles = Profiles(data, MODEL, BACKENDS)
        router.home["w"] = "gpu"
        router._remember("gpu", "w", 256)
        router.foreground_uncached_tokens = 256
        dev, decision = router._gap_decision("w", list(range(256)), None)
        self.assertEqual(dev, "tpu")
        self.assertLess(decision["prewarm_tokens"], 256)
        self.assertLessEqual(decision["prewarm_estimate_s"], 0.04)
        router.config.partial_prewarm = False
        self.assertIsNone(router._gap_decision("w", list(range(256)), None)[0])
        router.config.partial_prewarm = True
        await router.tool_gap("w", 0, list(range(256)), 0.01)
        self.assertLess(len(fake.requests[0][1]["prompt"]), 256)
        self.assertEqual(fake.requests[0][1]["prompt"], list(range(decision["prewarm_tokens"])))

    async def test_partial_prewarm_obeys_token_budget(self):
        router, _ = self.router(gap_config=GapConfig(margin_s=0, growth_tokens=0))
        router.home["w"] = "gpu"
        router.pending["gpu"]["busy"] = time.monotonic() + 5
        router.foreground_uncached_tokens = 64
        dev, decision = router._gap_decision("w", list(range(256)), None)
        self.assertEqual(dev, "tpu")
        self.assertLessEqual(decision["charged_tokens"], 64)
        router.foreground_uncached_tokens = 0
        self.assertIsNone(router._gap_decision("w", list(range(256)), None)[0])

    async def test_completed_prewarm_frees_slot_before_tool_returns(self):
        router, fake = self.router(gap_config=GapConfig(margin_s=0, growth_tokens=16))
        router.home.update(a="gpu", b="gpu")
        router.foreground_uncached_tokens = 128
        router.pending["gpu"]["busy"] = time.monotonic() + 5
        # Hold tool returns explicitly: the invariant concerns completion order,
        # not whether the host schedules both tasks within a 50 ms window.
        real_sleep = asyncio.sleep
        tools = {0.05: asyncio.Event(), 0.005: asyncio.Event()}

        async def tool_sleep(delay):
            if delay in tools:
                await tools[delay].wait()
            else:
                await real_sleep(delay)

        tasks = []
        with patch("router.router.asyncio.sleep", new=tool_sleep):
            try:
                for wf, prompt, duration in (("a", list(range(64)), 0.05),
                                              ("b", list(range(100, 164)), 0.005)):
                    tasks.append(asyncio.create_task(router.tool_gap(wf, 0, prompt, duration)))
                    await real_sleep(0)  # Run the gap until it waits for its tool.
                    self.assertEqual(len(router.prewarms), 1)
                    await asyncio.gather(*router.prewarms)
                    self.assertFalse(router.prewarms)
                    self.assertFalse(tasks[-1].done())
                    self.assertEqual(router.home[wf], "tpu")
                self.assertEqual(len(fake.requests), 2)
            finally:
                for tool in tools.values():
                    tool.set()
                await asyncio.gather(*tasks, return_exceptions=True)

    async def test_overdue_request_remains_visible_as_backlog(self):
        router, _ = self.router()
        router.pending["gpu"]["late"] = time.monotonic() - 1
        self.assertGreater(router._queue("gpu"), 0)
        router.pending["gpu"].clear()
        self.assertEqual(router._queue("gpu"), 0)

    async def test_partial_cache_profiles_capture_nonlinear_cost(self):
        data = profiles()
        for dev in data["backends"]:
            data["backends"][dev]["points"] = [{
                "prompt_tokens": n, "cold_ttft_s": scale, "warm_ttft_s": 0.1 * scale,
                "warm_cached_tokens": n - 16, "decode_s_per_token": 0.01,
                "partial_points": [{"cached_tokens": n / 2, "ttft_s": 0.9 * scale,
                                    "decode_s_per_token": 0.01}]} for n, scale in [(128, 1), (256, 2)]]
        profile = Profiles(data, MODEL, BACKENDS)
        self.assertAlmostEqual(profile.service("gpu", 128, 64, 1), 0.9)
        self.assertAlmostEqual(profile.service("gpu", 192, 96, 1), 1.35)

    async def test_cumulative_token_budget_limits_redundant_prefill(self):
        router, _ = self.router(gap_config=GapConfig(margin_s=0, partial_prewarm=False))
        router.home["w"] = "gpu"
        router.pending["gpu"]["busy"] = time.monotonic() + 2
        router.foreground_uncached_tokens = 64
        router.prewarm_charged_tokens = 64
        dev, decision = router._gap_decision("w", list(range(64)), None)
        self.assertIsNone(dev)
        self.assertEqual(decision["reason"], "prewarm_token_budget")

    async def test_no_prewarm_matches_profile_at_request_arrival(self):
        adaptive, _ = self.router("PROFILE")
        gapshift, _ = self.router(gap_config=GapConfig(max_prewarms=0))
        for router in (adaptive, gapshift):
            router.home["w"] = "gpu"
            router._remember("gpu", "w", 64)
            router._remember("tpu", "w", 64)
        self.assertEqual(gapshift.pick("w", 80, 2), adaptive.pick("w", 80, 2))
        self.assertEqual(gapshift.pick("w", 80, 2), "gpu")

    async def test_single_device_controls_ignore_load(self):
        for policy, dev in [("GPU_ONLY", "gpu"), ("TPU_ONLY", "tpu")]:
            router, _ = self.router(policy)
            router.inflight[dev] = 100
            self.assertEqual(router.pick("w"), dev)

    async def test_capacity_metadata_parses_real_engine_labels(self):
        text = ('vllm:cache_config_info{block_size="64",engine="0",'
                'kv_cache_size_tokens="50880",num_gpu_blocks="795",'
                'user_specified_block_size="False"} 1.0\n')
        self.assertEqual(cache_parameters(text), (50880, 64))
        self.assertEqual(cache_parameters({'http_status': 404}), (None, 1))
        self.assertEqual(cache_parameters('vllm:cache_config_info{block_size="32",num_gpu_blocks="10"} 1'), (320, 32))

    async def test_enhanced_holds_capacity_during_tools(self):
        router, _ = self.router(enhanced=True, gap_config=GapConfig(growth_tokens=16))
        router.placement.capacities['tpu'] = 160
        router.placement.capacities['gpu'] = 1024
        router.home['old'] = 'tpu'
        router.placement.reserve('tpu', 'old', 128)
        router._remember('tpu', 'old', 128)
        self.assertEqual(router.inflight['tpu'], 0)
        # A recent owner consumes its lease even while no request is running.
        self.assertEqual(router.pick('new', 64, 2), 'gpu')
        router.finish_workflow('old')
        self.assertEqual(router.placement.used('tpu'), 0)

    async def test_enhanced_keeps_affinity_for_small_predicted_gain(self):
        router, _ = self.router(enhanced=True, gap_config=GapConfig(growth_tokens=16))
        router.home['w'] = 'gpu'
        router._remember('gpu', 'w', 64)
        router._remember('tpu', 'w', 64)
        self.assertLess(router._cost('tpu', 'w', 80, 2), router._cost('gpu', 'w', 80, 2))
        self.assertEqual(router.pick('w', 80, 2), 'gpu')
        self.assertEqual(router.route_reason, 'preserve_affinity')

    async def test_enhanced_capacity_pressure_overrides_affinity(self):
        router, _ = self.router(enhanced=True, gap_config=GapConfig(growth_tokens=16))
        router.home['w'] = 'tpu'
        router._remember('tpu', 'w', 64)
        router.placement.capacities['tpu'] = 100
        router.placement.reserve('tpu', 'other', 64)
        self.assertEqual(router.pick('w', 80, 2), 'gpu')
        self.assertEqual(router.route_reason, 'capacity_or_health_move')

    async def test_enhanced_all_full_falls_back_without_deadlock(self):
        router, _ = self.router(enhanced=True, gap_config=GapConfig(growth_tokens=16))
        router.placement.capacities.update(gpu=100, tpu=100)
        router.placement.reserve('gpu', 'a', 100)
        router.placement.reserve('tpu', 'b', 200)
        self.assertEqual(router.pick('w', 64, 2), 'gpu')
        self.assertEqual(router.route_reason, 'capacity_fallback')

    async def test_enhanced_reserves_before_the_first_response(self):
        router, _ = self.router(enhanced=True, fake=FakeBackends(tpu_delay=0.01),
            gap_config=GapConfig(growth_tokens=16))
        router.placement.capacities['tpu'] = 100
        router.home['first'] = 'tpu'
        task = asyncio.create_task(router.call('first', 0, list(range(64)), 2))
        for _ in range(100):
            if router.inflight['tpu']:
                break
            await asyncio.sleep(0)
        self.assertGreater(router.placement.used('tpu'), 0)
        self.assertEqual(router.pick('second', 64, 2), 'gpu')
        await task

    async def test_enhanced_prewarm_is_a_copy_until_foreground_commits(self):
        router, fake = self.router(enhanced=True,
            gap_config=GapConfig(margin_s=0, growth_tokens=16))
        await router.call('w', 0, list(range(64)), 2)
        router.pending['gpu']['other'] = time.monotonic() + 2
        await router.tool_gap('w', 0, list(range(64)), 0.01)
        self.assertEqual(router.home['w'], 'gpu')
        self.assertEqual(router.warmed_targets['w'], 'tpu')
        self.assertGreater(router.placement.used('tpu'), 0)
        self.assertEqual(fake.requests[-1][1]['prompt'], list(range(64)))
        self.assertEqual(fake.requests[-1][1]['max_tokens'], 1)
        result = await router.call('w', 1, list(range(80)), 2)
        self.assertEqual(result['dev'], 'tpu')
        self.assertEqual(result['cached_tokens'], 64)
        self.assertNotIn('w', router.placement.leases['gpu'])
        self.assertIn('w', router.placement.leases['tpu'])
        router.finish_workflow('w')
        self.assertFalse(any('w' in d for d in router.placement.leases.values()))

    async def test_enhanced_cancelled_prewarm_releases_target_lease(self):
        router, _ = self.router(enhanced=True, fake=FakeBackends(tpu_delay=0.1),
            gap_config=GapConfig(margin_s=0, growth_tokens=16))
        await router.call('w', 0, list(range(64)), 2)
        router.pending['gpu']['other'] = time.monotonic() + 2
        await router.tool_gap('w', 0, list(range(64)), 0.005)
        self.assertEqual(router.home['w'], 'gpu')
        self.assertNotIn('w', router.placement.leases['tpu'])
        self.assertIn('w', router.placement.leases['gpu'])
        self.assertFalse(router.placement.active['tpu'])
        self.assertEqual(router.prewarm_charged_tokens, 64)

    async def test_enhanced_failed_call_rolls_back_admission(self):
        router, _ = self.router(enhanced=True, fake=FakeBackends(fail_tpu=True),
            gap_config=GapConfig(growth_tokens=16))
        router.home['w'] = 'tpu'
        with self.assertRaises(httpx.HTTPStatusError):
            await router.call('w', 0, list(range(64)), 2)
        self.assertEqual(router.placement.used('tpu'), 0)
        self.assertFalse(router.placement.active['tpu'])

    async def test_enhanced_cache_misses_reduce_cache_confidence(self):
        router, _ = self.router(enhanced=True, gap_config=GapConfig(growth_tokens=16))
        router._remember('tpu', 'w', 128)
        before = router._cost('tpu', 'w', 160, 2)
        router.placement.observe_hit('tpu', 128, 0)
        self.assertLess(router.placement.hit_confidence['tpu'], 1)
        self.assertGreater(router._cost('tpu', 'w', 160, 2), before)
        # Cached-token reporting is unavailable on some engines: don't fabricate
        # either a miss or a hit when no measurement is available.
        confidence = router.placement.hit_confidence['tpu']
        router.placement.observe_hit('tpu', 128, None)
        self.assertEqual(router.placement.hit_confidence['tpu'], confidence)

    async def test_enhanced_learns_time_weighted_contention(self):
        router, _ = self.router(enhanced=True, gap_config=GapConfig(growth_tokens=16))
        placement = router.placement
        placement.last_tick['gpu'] = 100
        with patch('router.placement.time.monotonic', return_value=100):
            placement.begin('gpu', 'a', 1, 'call')
            placement.begin('gpu', 'b', 1, 'call')
        with patch('router.placement.time.monotonic', return_value=102):
            placement.end('gpu', 'a', {'latency_s': 2})
            placement.end('gpu', 'b')
        self.assertGreater(placement.slope['gpu'], 0.25)
        self.assertEqual(placement.samples['gpu'], 1)

    async def test_enhanced_prewarm_rejects_future_kv_overflow(self):
        router, _ = self.router(enhanced=True,
            gap_config=GapConfig(margin_s=0, growth_tokens=16))
        router.home['w'] = 'gpu'
        router.foreground_uncached_tokens = 64
        router.placement.capacities['tpu'] = 100
        router.placement.reserve('tpu', 'other', 64)
        dev, decision = router._gap_decision('w', list(range(64)), None)
        self.assertIsNone(dev)
        self.assertEqual(decision['reason'], 'destination_kv_pressure')

    async def test_enhanced_does_not_serialize_batched_requests(self):
        router, _ = self.router(enhanced=True, gap_config=GapConfig(growth_tokens=16))
        for i in range(8):
            router.pending['gpu'][i] = time.monotonic() + 10 * (i + 1)
        cost = router._cost('gpu', 'w', 64, 2)
        self.assertLess(cost, 1)
        self.assertGreater(cost, router.profiles.service('gpu', 64, 0, 2))

    async def test_runtime_capacity_takes_precedence_over_old_profile(self):
        router, _ = self.router(enhanced=True)
        from router.placement import capacity_from_profile
        self.assertEqual(capacity_from_profile({
            'cache_capacity_tokens': 500,
            'runtime_cache_capacity_tokens': 100, 'runtime_cache_block_tokens': 32}), (100, 32))

    async def test_enhanced_task_cancelled_before_start_does_not_leak_a_lease(self):
        router, _ = self.router(enhanced=True,
            gap_config=GapConfig(margin_s=0, growth_tokens=16))
        await router.call('w', 0, list(range(64)), 2)
        router.pending['gpu']['other'] = time.monotonic() + 2
        real_create = asyncio.create_task

        def cancelled_task(coro):
            task = real_create(coro)
            task.cancel()
            return task

        with patch('router.router.asyncio.create_task', cancelled_task):
            await router.tool_gap('w', 0, list(range(64)), 0.005)
        self.assertNotIn('w', router.placement.leases['tpu'])
        self.assertEqual(router.home['w'], 'gpu')
        self.assertEqual(router.prewarm_charged_tokens, 64)

    async def test_enhanced_respects_actual_gap_without_using_it_as_prediction(self):
        router, _ = self.router(enhanced=True,
            gap_config=GapConfig(margin_s=0, growth_tokens=16, gap_estimate_s=0.7))
        await router.call('w', 0, list(range(64)), 2)
        await router.tool_gap('w', 0, list(range(64)), 0.002)
        decisions = [r for r in self.records() if r['kind'] == 'gap_decision']
        self.assertEqual(decisions[0]['gap_estimate_s'], 0.7)
        self.assertEqual(decisions[0]['next_prompt_estimate'], 80)
        self.assertFalse(decisions[0]['oracle'])

    async def test_enhanced_can_move_when_learned_congestion_outweighs_affinity(self):
        router, _ = self.router(enhanced=True, gap_config=GapConfig(growth_tokens=16))
        router.home['w'] = 'gpu'
        router._remember('gpu', 'w', 64)
        router.placement.slope['gpu'] = 2
        for i in range(10):
            router.pending['gpu'][i] = time.monotonic() + 10
        self.assertEqual(router.pick('w', 80, 2), 'tpu')
        self.assertEqual(router.route_reason, 'sustained_cost_move')

    async def test_enhanced_fixed_home_can_commit_a_completed_warm_copy(self):
        router, _ = self.router(enhanced=True,
            gap_config=GapConfig(margin_s=0, growth_tokens=16, arrival_recheck=False))
        await router.call('w', 0, list(range(64)), 2)
        router.pending['gpu']['other'] = time.monotonic() + 2
        await router.tool_gap('w', 0, list(range(64)), 0.005)
        self.assertEqual(router.home['w'], 'gpu')
        self.assertEqual(router.warmed_targets['w'], 'tpu')
        result = await router.call('w', 1, list(range(80)), 2)
        self.assertEqual(result['dev'], 'tpu')
        self.assertEqual(result['cached_tokens'], 64)

    async def test_cache_miss_does_not_also_train_as_idle_slowdown(self):
        router, _ = self.router(enhanced=True)
        placement = router.placement
        placement.last_tick['tpu'] = 100
        with patch('router.placement.time.monotonic', return_value=100):
            placement.begin('tpu', 'a', 0.001, 'call')
        with patch('router.placement.time.monotonic', return_value=100.04):
            placement.end('tpu', 'a', {'latency_s': 0.04}, observed_base_s=0.04)
        self.assertEqual(placement.bias['tpu'], 1)

    async def test_enhanced_prewarm_can_use_spare_batch_capacity(self):
        router, _ = self.router(enhanced=True,
            gap_config=GapConfig(margin_s=0, growth_tokens=16))
        router.home['w'] = 'gpu'
        router._remember('gpu', 'w', 64)
        router.foreground_uncached_tokens = 64
        router.inflight['tpu'] = 2
        for i in range(2):
            router.pending['tpu'][i] = time.monotonic() + 0.1
            router.pending_service['tpu'][i] = 0.001
        dev, decision = router._gap_decision('w', list(range(64)), None)
        self.assertEqual(dev, 'tpu')
        self.assertEqual(decision['reason'], 'prewarm')
        router.config.background_max_inflight = 0
        self.assertIsNone(router._gap_decision('w', list(range(64)), None)[0])

    async def test_enhanced_prewarm_prices_foreground_interference(self):
        router, _ = self.router(enhanced=True,
            gap_config=GapConfig(margin_s=0, growth_tokens=16))
        router.home['w'] = 'gpu'
        router._remember('gpu', 'w', 64)
        router.foreground_uncached_tokens = 64
        router.inflight['tpu'] = 2
        for i in range(2):
            router.pending['tpu'][i] = time.monotonic() + 0.1
            router.pending_service['tpu'][i] = 1
        self.assertIsNone(router._gap_decision('w', list(range(64)), None)[0])
        router.config.background_interference_weight = 0
        self.assertEqual(router._gap_decision('w', list(range(64)), None)[0], 'tpu')

    async def test_balanced_forecast_overcommit_does_not_force_a_slower_move(self):
        router, _ = self.balanced_router()
        router.home['w'] = 'tpu'
        router._remember('tpu', 'w', 128)
        placement = router.placement
        placement.capacities['tpu'] = 200
        placement.reserve('tpu', 'w', 200, current=128)
        placement.reserve('tpu', 'other', 160, current=32)
        self.assertGreater(placement.used('tpu'), placement.budget('tpu'))
        self.assertLess(placement.current_used('tpu'), placement.capacities['tpu'])
        self.assertEqual(router.pick('w', 128, 2), 'tpu')
        self.assertEqual(router.route_reason, 'balanced_affinity')
        # The frozen v2 controller still uses its original hard admission rule.
        old, _ = self.router(enhanced=True, gap_config=GapConfig(growth_tokens=16))
        old.home['w'] = 'tpu'
        old._remember('tpu', 'w', 128)
        old.placement.capacities['tpu'] = 200
        old.placement.reserve('tpu', 'w', 200)
        old.placement.reserve('tpu', 'other', 160)
        self.assertEqual(old.pick('w', 128, 2), 'gpu')

    async def test_balanced_individual_request_still_must_fit(self):
        router, _ = self.balanced_router()
        router.home['w'] = 'tpu'
        router._remember('tpu', 'w', 64)
        router.placement.capacities['tpu'] = 80
        self.assertEqual(router.pick('w', 128, 2), 'gpu')
        self.assertEqual(router.route_reason, 'health_or_request_size_move')

    async def test_balanced_can_use_soft_overcommit_instead_of_overloading_gpu(self):
        router, _ = self.balanced_router()
        router.placement.capacities['tpu'] = 200
        router.placement.reserve('tpu', 'other', 200, current=176)
        for i in range(20):
            router.pending['gpu'][i] = time.monotonic() + 10
        self.assertFalse(router.placement.fits('tpu', 'w', 66))
        self.assertTrue(router.placement.request_fits('tpu', 66))
        self.assertEqual(router.pick('w', 64, 2), 'tpu')

    async def test_balanced_prices_delay_to_existing_requests(self):
        router, _ = self.balanced_router()
        for i in range(2):
            router.pending['gpu'][i] = time.monotonic() + 0.1
            router.pending_service['gpu'][i] = 1
        self.assertLess(router._cost('gpu', 'w', 64, 2), router._cost('tpu', 'w', 64, 2))
        self.assertGreater(router._score('gpu', 'w', 64, 2), router._score('tpu', 'w', 64, 2))
        self.assertEqual(router.pick('w', 64, 2), 'tpu')
        router.config.placement_interference_weight = 0
        self.assertEqual(router.pick('w', 64, 2), 'gpu')

    async def test_balanced_cold_migration_requires_rebuild_margin(self):
        router, _ = self.balanced_router(gap_config=GapConfig(growth_tokens=16, margin_s=0,
            migration_min_s=0, migration_relative_gain=0, placement_interference_weight=0))
        router.home['w'] = 'gpu'
        router.previous_lengths['w'] = 64
        router._remember('gpu', 'w', 64)
        for i in range(10):
            router.pending['gpu'][i] = time.monotonic() + 10
        self.assertEqual(router.pick('w', 80, 2), 'gpu')
        router.config.cold_migration_weight = 0
        self.assertEqual(router.pick('w', 80, 2), 'tpu')

    async def test_balanced_tracks_known_and_forecast_tokens_separately(self):
        router, _ = self.balanced_router()
        await router.call('w', 0, list(range(64)), 2)
        self.assertEqual(router.placement.current_used('gpu'), 66)
        self.assertEqual(router.placement.used('gpu'), 82)
        await router.call('w', 1, list(range(80)), 2)
        self.assertEqual(router.placement.current_used('gpu'), 82)
        self.assertEqual(router.placement.used('gpu'), 98)
        router.finish_workflow('w')
        self.assertEqual(router.placement.current_used('gpu'), 0)
        self.assertEqual(router.placement.used('gpu'), 0)

    async def test_balanced_cache_estimate_uses_real_capacity_not_headroom(self):
        router, _ = self.balanced_router()
        router.placement.capacities['tpu'] = 128
        router._remember('tpu', 'a', 64)
        router._remember('tpu', 'b', 64)
        self.assertEqual(router.cached('tpu', 'a', 64), 64)
        router._remember('tpu', 'c', 64)
        self.assertEqual(router.cached('tpu', 'a', 64), 0)

    async def test_balanced_background_copy_still_requires_headroom(self):
        router, _ = self.balanced_router()
        router.home['w'] = 'gpu'
        router.foreground_uncached_tokens = 64
        router.placement.capacities['tpu'] = 200
        router.placement.reserve('tpu', 'other', 200, current=176)
        dev, decision = router._gap_decision('w', list(range(64)), None)
        self.assertIsNone(dev)
        self.assertEqual(decision['reason'], 'destination_kv_pressure')

    async def test_balanced_warm_copy_commits_and_releases_both_source_budgets(self):
        router, fake = self.balanced_router()
        await router.call('w', 0, list(range(64)), 2)
        router.pending['gpu']['other'] = time.monotonic() + 2
        await router.tool_gap('w', 0, list(range(64)), 0.01)
        self.assertEqual(router.home['w'], 'gpu')
        self.assertEqual(router.warmed_targets['w'], 'tpu')
        self.assertEqual(router.placement.current_tokens['tpu']['w'], 65)
        self.assertEqual(fake.requests[-1][1]['prompt'], list(range(64)))
        self.assertEqual(fake.requests[-1][1]['max_tokens'], 1)
        result = await router.call('w', 1, list(range(80)), 2)
        self.assertEqual(result['dev'], 'tpu')
        self.assertEqual(result['cached_tokens'], 64)
        self.assertNotIn('w', router.placement.current_tokens['gpu'])
        self.assertNotIn('w', router.placement.leases['gpu'])

    async def test_balanced_failed_call_restores_known_and_forecast_budgets(self):
        router, _ = self.balanced_router(fake=FakeBackends(fail_tpu=True))
        router.home['w'] = 'tpu'
        with self.assertRaises(httpx.HTTPStatusError):
            await router.call('w', 0, list(range(64)), 2)
        self.assertFalse(router.placement.current_tokens['tpu'])
        self.assertFalse(router.placement.leases['tpu'])

    async def test_balanced_cancelled_copy_restores_known_and_forecast_budgets(self):
        router, _ = self.balanced_router(fake=FakeBackends(tpu_delay=0.1))
        await router.call('w', 0, list(range(64)), 2)
        router.pending['gpu']['other'] = time.monotonic() + 2
        await router.tool_gap('w', 0, list(range(64)), 0.005)
        self.assertFalse(router.placement.current_tokens['tpu'])
        self.assertFalse(router.placement.leases['tpu'])
        self.assertEqual(router.placement.current_tokens['gpu']['w'], 66)
        self.assertEqual(router.prewarm_charged_tokens, 64)

    async def test_balanced_system_score_does_not_extend_latency_reservations(self):
        router, _ = self.balanced_router()
        router.home['w'] = 'gpu'
        for i in range(2):
            router.pending['gpu'][i] = time.monotonic() + 0.1
            router.pending_service['gpu'][i] = 1
        result = await router.call('w', 0, list(range(64)), 2)
        self.assertEqual(result['dev'], 'gpu')
        route = next(r for r in self.records() if r['kind']=='route_decision')
        self.assertGreater(route['scores_s']['gpu'], result['estimated_cost_s'])

    async def test_balanced_gap_prediction_uses_history_not_actual_tool_duration(self):
        router, _ = self.balanced_router(gap_config=GapConfig(margin_s=0, growth_tokens=16, gap_estimate_s=0.7))
        await router.call('w', 0, list(range(64)), 2)
        await router.tool_gap('w', 0, list(range(64)), 0.002)
        decision = next(r for r in self.records() if r['kind']=='gap_decision')
        self.assertEqual(decision['gap_estimate_s'], 0.7)
        self.assertEqual(decision['next_prompt_estimate'], 80)
        self.assertFalse(decision['oracle'])


if __name__ == "__main__":
    unittest.main()
