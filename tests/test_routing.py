"""Deterministic protocol/policy tests; fake timings are never experiment results."""
import asyncio
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.analyze import summarize  # noqa: E402
from router.router import GapConfig, Router  # noqa: E402
from router.profiles import Profiles  # noqa: E402
from router.transport import completion  # noqa: E402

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

    def router(self, policy="GAPSHIFT", fake=None, **kwargs):
        fake = fake or FakeBackends()
        client = httpx.AsyncClient(transport=httpx.MockTransport(fake.handle))
        router = Router(policy, self.path, profiles=profiles(), backends=BACKENDS, model=MODEL,
                        client=client, **kwargs)
        self.routers.append(router)
        return router, fake

    def records(self):
        return [json.loads(line) for line in self.path.read_text().splitlines()]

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
        summary = summarize(self.path)
        self.assertEqual(summary["calls"], 2)
        self.assertEqual(summary["prewarm_completed"], 1)
        self.assertEqual(summary["prewarm_uncached_tokens"], 64)
        self.assertEqual(summary["prewarm_followed_by_hit"], 1)

    async def test_unfinished_prewarm_keeps_home_and_releases_reservation(self):
        router, _ = self.router(fake=FakeBackends(tpu_delay=0.1),
                                gap_config=GapConfig(margin_s=0, growth_tokens=16))
        await router.call("w", 0, list(range(64)), 2)
        router.pending["gpu"]["other"] = time.monotonic() + 1
        start = time.monotonic()
        await router.tool_gap("w", 0, list(range(64)), 0.01)
        self.assertLess(time.monotonic() - start, 0.1)
        self.assertEqual(router.home["w"], "gpu")
        self.assertEqual(router.inflight["tpu"], 0)
        self.assertFalse(router.pending["tpu"])
        self.assertEqual(summarize(self.path)["prewarm_unmeasured"], 1)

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
        router, _ = self.router(fake=FakeBackends(tpu_delay=0.03), gap_config=GapConfig(
            margin_s=0, growth_tokens=16, prewarm_timeout_s=0.05))
        await router.call("w", 0, list(range(64)), 2)
        router.pending["gpu"]["other"] = time.monotonic() + 1
        await router.tool_gap("w", 0, list(range(64)), 0.08)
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
        s = summarize(self.path)
        self.assertEqual(s["failed_call_attempts"], 1)
        self.assertFalse(s["compute_accounting_complete"])

    async def test_global_prewarm_budget_and_no_prewarm_ablation(self):
        router, fake = self.router(gap_config=GapConfig(margin_s=0, growth_tokens=16, max_prewarms=1))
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
        router.inflight["tpu"] = 9
        dev, decision = router._gap_decision("w", list(range(64)), None)
        self.assertIsNone(dev)
        self.assertEqual(decision["reason"], "destination_busy")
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

    async def test_cached_tokens_feedback_learns_capacity(self):
        router, _ = self.router()
        router.profiles.devices["tpu"]["cache_capacity_tokens"] = None
        for wf in ("a", "b", "c"):
            router._remember("tpu", wf, 300)
        # Predicted a 300-token hit on "a" but the engine had evicted it.
        router._learn_capacity("tpu", "a", 320, 300, 0)
        self.assertEqual(router.learned_capacity["tpu"], 810)
        router._remember("tpu", "d", 300)
        self.assertEqual(router.cached("tpu", "a", 300), 0)  # LRU entry dropped
        self.assertEqual(router.cached("tpu", "d", 300), 300)
        # A confirmed hit with more resident tokens raises the estimate again.
        router.learned_capacity["tpu"] = 500
        router._learn_capacity("tpu", "d", 320, 300, 300)
        self.assertEqual(router.learned_capacity["tpu"], router._resident_tokens("tpu"))

    async def test_eviction_penalty_counts_other_live_prefixes(self):
        router, _ = self.router()  # capacity 512 in the test profile
        router._remember("tpu", "a", 256)
        router._remember("tpu", "b", 200)
        router.home.update(a="tpu", b="tpu")
        self.assertEqual(router._eviction_penalty("tpu", "c", 32), 0)  # 488 <= 512
        evict_a = router.profiles.service("tpu", 256, 0, 1) - router.profiles.service("tpu", 256, 256, 1)
        self.assertAlmostEqual(router._eviction_penalty("tpu", "c", 64), evict_a)  # LRU "a" goes
        router.finish_workflow("a")
        router._remember("tpu", "b", 200)
        self.assertGreater(router._eviction_penalty("tpu", "c", 400), 0)
        self.assertEqual(GapConfig(eviction_weight=0).eviction_weight, 0)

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
        first = asyncio.create_task(router.tool_gap("a", 0, list(range(64)), 0.05))
        for _ in range(50):
            if router.home["a"] == "tpu":
                break
            await asyncio.sleep(0.001)
        self.assertFalse(first.done())
        self.assertFalse(router.prewarms)
        await router.tool_gap("b", 0, list(range(100, 164)), 0.005)
        await first
        self.assertEqual(len(fake.requests), 2)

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


if __name__ == "__main__":
    unittest.main()
