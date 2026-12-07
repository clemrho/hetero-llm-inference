"""KVA / GapShift-KV decisions, simulator accounting and a virtual-time replay."""
import asyncio
import json
import random
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from replay import sim_vllm  # noqa: E402
from router.kv_affinity import KVAffinity  # noqa: E402
from router.router import GapConfig  # noqa: E402
from scripts import sim_compare  # noqa: E402

DEVICES = ("gpu", "tpu")


def controller(**overrides):
    config = replace(GapConfig(), growth_tokens=0, kv_budget_fraction=1.0, **overrides)
    return KVAffinity(DEVICES, {"gpu": 10000, "tpu": 2000}, config, ["gpu", "tpu"])


def place(kv, wf, n, dev_load, output=10):
    dev = kv.pick(wf, n, output, list(DEVICES), lambda d: dev_load[d])
    kv.observe_call(wf, dev, n, output, None)
    return dev


class KVAffinityTests(unittest.TestCase):
    def test_first_placement_prefers_less_loaded_device_with_room(self):
        kv = controller()
        self.assertEqual(place(kv, "a", 1500, {"gpu": 3, "tpu": 0}), "tpu")
        # The TPU is idle but its remaining KV cannot hold another 1500-token prefix.
        self.assertEqual(place(kv, "b", 1500, {"gpu": 3, "tpu": 0}), "gpu")
        self.assertEqual(kv.reason, "kv_first_placement")

    def test_continuations_keep_their_home(self):
        kv = controller()
        place(kv, "a", 1000, {"gpu": 0, "tpu": 1})
        self.assertEqual(kv.pick("a", 1400, 10, list(DEVICES), lambda d: 0), "gpu")
        self.assertEqual(kv.reason, "kv_affinity")

    def test_overcommit_falls_back_to_lowest_relative_pressure(self):
        kv = controller()
        place(kv, "a", 9000, {"gpu": 0, "tpu": 1})
        place(kv, "b", 1800, {"gpu": 1, "tpu": 0})
        self.assertEqual(place(kv, "c", 5000, {"gpu": 0, "tpu": 0}), "gpu")
        self.assertEqual(kv.reason, "kv_overcommit_fallback")

    def test_relieve_moves_an_overflowing_home_even_without_rebuild_time(self):
        kv = controller()
        place(kv, "a", 1200, {"gpu": 1, "tpu": 0})
        place(kv, "b", 700, {"gpu": 1, "tpu": 0})
        kv.observe_call("a", "tpu", 1600, 10, 1200)   # grows past the TPU budget
        target, trigger = kv.gap_decision("a", 1600, list(DEVICES), lambda d, n: 99.0, 0.1)
        self.assertEqual((target, trigger), ("gpu", "relieve"))
        kv.begin_move("a", target, trigger)
        kv.end_move("a", completed=False)
        self.assertEqual(kv.pick("a", 2000, 10, list(DEVICES), lambda d: 0), "gpu")
        self.assertEqual(kv.reason, "gap_move_relieve")

    def test_balance_needs_imbalance_and_a_rebuild_that_fits_the_gap(self):
        kv = controller()
        for wf in "abc":
            place(kv, wf, 500, {"gpu": 0, "tpu": 9})
        self.assertEqual(kv.gap_decision("a", 500, list(DEVICES), lambda d, n: 2.0, 1.0),
                         (None, "gap_too_short"))
        self.assertEqual(kv.gap_decision("a", 500, list(DEVICES), lambda d, n: 0.2, 1.0),
                         ("tpu", "balance"))
        kv.release("c")
        kv.release("b")
        self.assertEqual(kv.gap_decision("a", 500, list(DEVICES), lambda d, n: 0.2, 1.0),
                         (None, "balanced_enough"))

    def test_unfinished_balance_rebuild_is_rolled_back_unless_cold_moves(self):
        for cold, expected in ((False, "gpu"), (True, "tpu")):
            kv = controller(kv_cold_moves=cold)
            for wf in "abc":
                place(kv, wf, 500, {"gpu": 0, "tpu": 9})
            kv.begin_move("a", "tpu", "balance")
            self.assertEqual(kv.workflows("tpu"), 1)
            kv.end_move("a", completed=False)
            self.assertEqual(kv.pick("a", 600, 10, list(DEVICES), lambda d: 0), expected)


def engine(capacity=4096, block=16, **overrides):
    args = sim_vllm.parse(["--device", "tpu", "--capacity_tokens", str(capacity), "--block", str(block)])
    for key, value in overrides.items():
        setattr(args, key, value)
    return sim_vllm.Engine(args)


def check_accounting(test, eng):
    test.assertGreaterEqual(eng.anonymous, 0)
    test.assertLessEqual(len(eng.ref) + eng.anonymous + len(eng.lru), eng.total_blocks)
    test.assertFalse(set(eng.ref) & set(eng.lru))


async def collect(eng, ids, max_tokens=4):
    body = {"prompt": ids, "max_tokens": max_tokens, "stream_options": {"include_usage": True}}
    chunks = [json.loads(d[6:]) for d in [x.decode().strip() async for x in sim_vllm.sse(eng, body)]
              if d.startswith("data: {")]
    return chunks[-1]["usage"]


class SimulatorTests(unittest.TestCase):
    def test_prefix_reuse_and_capacity_eviction(self):
        async def scenario():
            eng = engine(rtt_s=0.0)
            loop = asyncio.create_task(eng.loop())
            ids = list(range(1000, 1000 + 1024))
            first = await collect(eng, ids)
            again = await collect(eng, ids + list(range(5000, 5100)))
            for k in range(4):       # unrelated prompts push the prefix out of the pool
                await collect(eng, [7 * k + 100000 + i for i in range(1500)])
            evicted = await collect(eng, ids)
            check_accounting(self, eng)
            self.assertEqual((len(eng.running), eng.anonymous, len(eng.ref)), (0, 0, 0))
            loop.cancel()
            return first, again, evicted

        first, again, evicted = asyncio.run(scenario())
        self.assertEqual(first["prompt_tokens_details"]["cached_tokens"], 0)
        self.assertEqual(again["prompt_tokens_details"]["cached_tokens"], 1024)
        self.assertEqual(evicted["prompt_tokens_details"]["cached_tokens"], 0)

    def test_abort_keeps_computed_blocks(self):
        async def scenario():
            eng = engine(rtt_s=0.0, max_num_batched_tokens=256, prefill_s_per_token=1e-3)
            loop = asyncio.create_task(eng.loop())
            ids = list(range(2000, 2000 + 2048))
            agen = sim_vllm.sse(eng, {"prompt": ids, "max_tokens": 1})
            task = asyncio.create_task(agen.__anext__())
            await asyncio.sleep(0.6)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await agen.aclose()
            usage = await collect(eng, ids)
            check_accounting(self, eng)
            loop.cancel()
            return usage["prompt_tokens_details"]["cached_tokens"]

        cached = asyncio.run(scenario())
        self.assertGreater(cached, 0)
        self.assertLess(cached, 2048)

    def test_random_concurrent_load_keeps_block_accounting_consistent(self):
        async def scenario():
            eng = engine(capacity=2048, rtt_s=0.0, step_s=0.0001, prefill_s_per_token=1e-6)
            loop = asyncio.create_task(eng.loop())
            rng = random.Random(4)
            bases = [[rng.randrange(1000, 150000) for _ in range(1200)] for _ in range(5)]
            jobs = [collect(eng, rng.choice(bases)[:rng.randrange(100, 1200)], rng.randrange(1, 8))
                    for _ in range(60)]
            await asyncio.gather(*jobs)
            check_accounting(self, eng)
            self.assertEqual((eng.anonymous, len(eng.ref), len(eng.running)), (0, 0, 0))
            loop.cancel()

        asyncio.run(scenario())


class VirtualReplayTests(unittest.TestCase):
    def test_kv_policies_complete_a_trace_in_virtual_time(self):
        trace = [{"wf_id": f"w{i}", "steps": [
            {"prompt_tokens": 4096 + 1024 * k, "output_tokens": 8, "tool_s": 0.5 if k < 2 else 0.0}
            for k in range(3)]} for i in range(6)]
        profile = json.loads((ROOT / "logs/profiles_32768.json").read_text())

        class Args:
            profile_data = profile
            sim_overrides = {"gpu": {}, "tpu": {"capacity_tokens": 12288}}
            max_model_len = 32768
            seed = 0
            gap_config = GapConfig()

        with tempfile.TemporaryDirectory() as tmp:
            before = time.time
            for variant in ("CA", "KVA", "GAPSHIFT_KV", "GAPSHIFT_KV_COLD"):
                result = sim_compare.run_virtual(sim_compare.one_run(trace, variant, 4, 0, Args, Path(tmp)))
                self.assertEqual((result["wf_completed"], result["failed"], result["calls"]), (6, 0, 18))
            self.assertIs(time.time, before)


if __name__ == "__main__":
    unittest.main()
