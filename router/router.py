"""Client-side workflow router for TPU v5e + EC2 L40S replicas.

LB / FF / CA / RR / PS preserve the baseline rules. PROFILE routes by measured
queue + cached-prefill + decode cost. GAPSHIFT rebuilds known prefixes during
tool gaps. The public call(wf_id, step, prompt, max_tokens) interface is unchanged.
"""
import argparse
import asyncio
import contextlib
import json
import math
import os
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx

try:
    from .prediction import GapHistory
    from .profiles import Profiles
    from .transport import completion
except ImportError:  # python router/router.py, or replay's historical module import
    from prediction import GapHistory
    from profiles import Profiles
    from transport import completion

BACKENDS = {
    "gpu": os.environ.get("GPU_URL") or os.environ.get("A100_URL") or "http://localhost:8001",
    "tpu": os.environ.get("TPU_URL", "http://localhost:8000"),
}
PS_URL = os.environ.get("PS_URL", "http://localhost:8080")
FAST = "gpu"  # fixed baseline preference, not a measured device ranking
MODEL = os.environ.get("MODEL", "Qwen/Qwen3-4B")
POLICIES = ("LB", "FF", "CA", "RR", "PS", "GPU_ONLY", "TPU_ONLY", "PROFILE", "GAPSHIFT")


@dataclass
class GapConfig:
    margin_s: float = 0.05
    gap_estimate_s: float = 1.0
    growth_tokens: int = 512
    output_tokens: int = 32
    # Up to 4 concurrent pre-warms. A destination may have up to 8 requests in
    # flight; its queue is already part of the rebuild-time constraint, so the
    # old limit (1) blocked almost every pre-warm at concurrency >= 8.
    max_prewarms: int = 4
    prewarm_max_inflight: int = 8
    prewarm_timeout_s: float = 5.0
    cache_ttl_s: float = 30.0
    arrival_recheck: bool = True
    gap_uncertainty: float = 1.0
    prewarm_work_weight: float = 0.1
    prewarm_token_ratio: float = 1.0
    prewarm_failure_cooldown_s: float = 2.0
    queue_overdue_s: float = 0.01
    partial_prewarm: bool = True
    # Weight of the eviction cost: placing a prefix on a full cache evicts other
    # active workflows' prefixes (LRU), which they must recompute later. 0 disables.
    eviction_weight: float = 1.0

    def __post_init__(self):
        for key, value in asdict(self).items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
        if self.output_tokens < 1 or self.prewarm_timeout_s <= 0:
            raise ValueError("output_tokens and prewarm_timeout_s must be positive")


class Router:
    def __init__(self, policy, log_path, ff_threshold=4, *, profiles=None, gap_config=None,
                 backends=None, model=None, timeout_s=600, client=None):
        policy = policy.upper()
        if policy not in POLICIES:
            raise ValueError(f"unknown policy {policy}")
        if ff_threshold < 1:
            raise ValueError("ff_threshold must be positive")
        self.policy, self.ff_threshold = policy, ff_threshold
        self.backends = dict(BACKENDS if backends is None else backends)
        self.model = model or MODEL
        self.config = gap_config or GapConfig()
        self.profiles = Profiles(profiles, self.model, self.backends) if policy in ("PROFILE", "GAPSHIFT") else None
        self.inflight = {k: 0 for k in self.backends}
        self.pending = {k: {} for k in self.backends}
        self.pending_service = {k: {} for k in self.backends}
        self.residency = {k: OrderedDict() for k in self.backends}
        # Cache capacity learned online from cached_tokens feedback (None = unknown).
        self.learned_capacity = {k: None for k in self.backends}
        self.home, self.previous_lengths, self.growth = {}, {}, {}
        self.last_output, self.gap_history = {}, {}
        self.shared_gaps = GapHistory()
        self.foreground_uncached_tokens = 0
        self.prewarm_charged_tokens = 0
        self.prewarm_blocked_until = {d: 0.0 for d in self.backends}
        self.backend_failed_until = {d: 0.0 for d in self.backends}
        self.rr = 0
        self.prewarms = set()
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        self.log = open(log_path, "a")
        self.client = client or httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=30))

    def event(self, **record):
        self.log.write(json.dumps({"policy": self.policy, **record}) + "\n")
        self.log.flush()

    def _least_loaded(self):
        return min(self.inflight, key=lambda k: (self.inflight[k], k != FAST))

    def cached(self, dev, wf_id, n):
        entry = self.residency[dev].get(wf_id)
        if entry is None or time.monotonic() - entry[1] > self.config.cache_ttl_s:
            return 0
        return min(n, entry[0])

    def _capacity(self, dev):
        """Smallest known KV capacity: profile value and/or online estimate."""
        known = [c for c in (self.profiles.devices[dev].get("cache_capacity_tokens") if self.profiles else None,
                             self.learned_capacity.get(dev)) if c is not None]
        return min(known) if known else None

    def _resident_tokens(self, dev):
        now = time.monotonic()
        return sum(n for n, t in self.residency[dev].values() if now - t <= self.config.cache_ttl_s)

    def _learn_capacity(self, dev, wf_id, n, predicted, actual):
        """Correct the cache model with the engine's real cached_tokens.

        A predicted hit that comes back as a miss means the engine evicted it while
        the table held `resident` tokens, so the real capacity is below that. A hit
        with more resident tokens than the estimate means the estimate was too low.
        """
        if predicted < 256 or actual is None:
            return
        resident = self._resident_tokens(dev)
        old = self.learned_capacity[dev]
        if actual < 0.5 * predicted:
            new = max(n, int(0.9 * resident))
            if old is None or new < old:
                self.learned_capacity[dev] = new
        elif actual >= 0.9 * predicted and old is not None and resident > old:
            self.learned_capacity[dev] = resident
        if self.learned_capacity[dev] != old:
            self.event(kind="capacity_update", dev=dev, wf_id=wf_id, predicted_cached=predicted,
                       actual_cached=actual, resident_tokens=resident, old=old,
                       new=self.learned_capacity[dev])

    def _eviction_penalty(self, dev, wf_id, n):
        """Recompute cost this placement pushes onto other active workflows.

        If the device's modelled cache cannot hold `n` more tokens, the LRU prefixes
        of other live workflows are evicted; each one's next call pays cold instead
        of warm prefill. Unknown capacity -> no penalty.
        """
        capacity = self._capacity(dev)
        if capacity is None or self.config.eviction_weight == 0:
            return 0.0
        now = time.monotonic()
        others = [(w, tokens) for w, (tokens, t) in self.residency[dev].items()
                  if w != wf_id and w in self.home and now - t <= self.config.cache_ttl_s]
        need = sum(tokens for _, tokens in others) + n - capacity
        penalty = 0.0
        for _, tokens in others:  # OrderedDict order = least recently used first
            if need <= 0:
                break
            penalty += max(0.0, self.profiles.service(dev, tokens, 0, 1) -
                           self.profiles.service(dev, tokens, tokens, 1))
            need -= tokens
        return self.config.eviction_weight * penalty

    def _arrival_cost(self, dev, wf_id, n, output):
        cost = self._cost(dev, wf_id, n, output)
        if self.cached(dev, wf_id, n) < n:
            cost += self._eviction_penalty(dev, wf_id, n)
        return cost

    def _remember(self, dev, wf_id, n):
        cache = self.residency[dev]
        cache[wf_id] = (n, time.monotonic())
        cache.move_to_end(wf_id)
        capacity = self._capacity(dev) if self.profiles else None
        if capacity is not None:
            while cache and sum(v[0] for v in cache.values()) > capacity:
                cache.popitem(last=False)

    def _queue(self, dev, after_s=0):
        now = time.monotonic() + after_s
        # Client-side approximation, not vLLM's internal queue. Pre-warms share the
        # reservations; queue_parallelism is an explicit calibration parameter.
        ends = sorted(self.pending[dev].values())
        lanes = int(self.profiles.devices[dev].get("queue_parallelism", 1))
        # Reservations already include preceding queue time. Summing them would
        # count that work repeatedly and grow the estimate exponentially.
        predicted = max(0.0, ends[-lanes] - now) if len(ends) >= lanes else 0.0
        # A missed finish-time prediction does not mean the engine became idle.
        # Keep a small backlog floor until the outstanding response really ends.
        overdue = [key for key, end in self.pending[dev].items() if end <= time.monotonic()]
        floor = sum(max(self.config.queue_overdue_s,
                        0.25 * self.pending_service[dev].get(key, 0)) for key in overdue) / lanes
        return max(predicted, floor - after_s, 0.0)

    def _cost(self, dev, wf_id, n, output, *, after_s=0, cached=None):
        c = self.cached(dev, wf_id, n) if cached is None else cached
        entry = self.residency[dev].get(wf_id)
        if cached is None and entry and time.monotonic() + after_s - entry[1] > self.config.cache_ttl_s:
            c = 0
        return self._queue(dev, after_s) + self.profiles.service(dev, n, c, output)

    def pick(self, wf_id, n=None, output=None):
        if self.policy in ("GPU_ONLY", "TPU_ONLY"):
            return "gpu" if self.policy == "GPU_ONLY" else "tpu"
        if self.policy == "LB":
            return self._least_loaded()
        if self.policy == "FF":
            if self.inflight[FAST] < self.ff_threshold:
                return FAST
            others = [k for k in self.backends if k != FAST]
            return min(others, key=lambda k: self.inflight[k]) if others else FAST
        if self.policy == "RR":
            names = list(self.backends)
            self.rr += 1
            return names[(self.rr - 1) % len(names)]
        if self.policy == "CA":
            if wf_id not in self.home:
                self.home[wf_id] = self._least_loaded()
            return self.home[wf_id]
        if self.profiles:
            healthy = [d for d in self.backends if time.monotonic() >= self.backend_failed_until[d]]
            eligible = healthy or list(self.backends)
            costs = {d: self._arrival_cost(d, wf_id, n, output) for d in eligible}
            best = min(costs, key=lambda d: (costs[d], d != FAST))
            home = self.home.get(wf_id)
            fixed_home = self.policy == "GAPSHIFT" and not self.config.arrival_recheck
            if home in costs and (fixed_home or costs[home] <= costs[best] + self.config.margin_s):
                return home
            return best
        return "ps"

    async def _request(self, dev, wf_id, step, prompt, max_tokens, kind, **extra):
        t_arrive = time.time()
        url = PS_URL if dev == "ps" else self.backends[dev]
        n = len(prompt) if isinstance(prompt, list) else None
        reservation = object()
        estimated_cache = self.cached(dev, wf_id, n) if self.profiles else None
        estimate = self._cost(dev, wf_id, n, max_tokens) if self.profiles else None
        if dev in self.inflight:
            self.inflight[dev] += 1
            if estimate is not None:
                self.pending[dev][reservation] = time.monotonic() + estimate
                self.pending_service[dev][reservation] = self.profiles.service(dev, n, estimated_cache, max_tokens)
        base = dict(kind=kind, wf_id=wf_id, step=step, dev=dev, t_arrive=t_arrive,
                    prompt_tokens=n, requested_output_tokens=max_tokens,
                    estimated_cached_tokens=estimated_cache, estimated_cost_s=estimate, **extra)
        try:
            result = await completion(self.client, url, self.model, prompt, max_tokens, wf_id)
            rec = {**base, **result, "status": "ok"}
            if self.profiles:
                if kind == "call" and estimated_cache:
                    self._learn_capacity(dev, wf_id, n, estimated_cache, result.get("cached_tokens"))
                self._remember(dev, wf_id, result["prompt_tokens"] or n)
                self.backend_failed_until[dev] = 0.0
            self.event(**rec)
            return rec
        except BaseException as error:
            unavailable = isinstance(error, httpx.TransportError) or (
                isinstance(error, httpx.HTTPStatusError) and
                (error.response.status_code >= 500 or error.response.status_code == 429))
            if self.profiles and unavailable:
                self.backend_failed_until[dev] = time.monotonic() + self.config.prewarm_failure_cooldown_s
            self.event(**base, t_done=time.time(), status="cancelled" if isinstance(error, asyncio.CancelledError) else "error",
                       error=f"{type(error).__name__}: {error}"[:500])
            raise
        finally:
            if dev in self.inflight:
                self.inflight[dev] -= 1
                self.pending[dev].pop(reservation, None)
                self.pending_service[dev].pop(reservation, None)

    async def call(self, wf_id, step, prompt, max_tokens):
        if self.profiles and not isinstance(prompt, list):
            raise ValueError("profile-based policies require token-ID prompts with exact lengths")
        n = len(prompt)
        dev = self.pick(wf_id, n, max_tokens)
        if self.profiles:
            costs = {d: self._arrival_cost(d, wf_id, n, max_tokens) for d in self.backends}
            self.event(kind="route_decision", wf_id=wf_id, step=step, home=self.home.get(wf_id),
                       selected=dev, costs_s=costs, arrival_recheck=self.config.arrival_recheck)
        rec = await self._request(dev, wf_id, step, prompt, max_tokens, "call")
        if self.profiles:
            count = rec.get("prompt_tokens") or n
            self.foreground_uncached_tokens += max(0, count - (rec.get("cached_tokens") or 0))
        self.home[wf_id] = dev
        if wf_id in self.previous_lengths:
            growth = max(0, n - self.previous_lengths[wf_id])
            self.growth[wf_id] = 0.5 * growth + 0.5 * self.growth.get(wf_id, growth)
        self.previous_lengths[wf_id], self.last_output[wf_id] = n, max_tokens
        return rec

    def _gap_decision(self, wf_id, prompt, oracle):
        h = self.home[wf_id]
        own_history = self.gap_history.get(wf_id)
        history = own_history if own_history and own_history.count >= 2 else self.shared_gaps
        gap = history.predict(self.config.gap_estimate_s, self.config.gap_uncertainty)
        n = len(prompt) + round(self.growth.get(wf_id, self.config.growth_tokens))
        out = self.last_output.get(wf_id, self.config.output_tokens)
        if oracle is not None:
            gap, n, out = oracle["gap_s"], oracle["prompt_tokens"], oracle["output_tokens"]
        stay = self._cost(h, wf_id, n, out, after_s=gap)
        direct_costs = {d: self._cost(d, wf_id, n, out, after_s=gap) for d in self.backends
                        if time.monotonic() >= self.backend_failed_until[d]}
        if not direct_costs:
            direct_costs = {h: stay}
        baseline_dev = min(direct_costs, key=direct_costs.get) if self.config.arrival_recheck or h not in direct_costs else h
        direct = direct_costs[baseline_dev]
        candidates = []
        rejected = []
        for dev in self.backends:
            if dev == h:
                continue
            if self.inflight[dev] > self.config.prewarm_max_inflight:
                rejected.append("destination_busy")
                continue
            if dev not in direct_costs:
                rejected.append("backend_unavailable")
                continue
            if time.monotonic() < self.prewarm_blocked_until[dev]:
                rejected.append("prewarm_cooldown")
                continue
            capacity = self._capacity(dev)
            if capacity is not None and len(prompt) > capacity:
                rejected.append("exceeds_cache_capacity")
                continue
            cached = self.cached(dev, wf_id, len(prompt))
            if cached >= len(prompt):
                rejected.append("prefix_already_cached")
                continue
            available = self.foreground_uncached_tokens * self.config.prewarm_token_ratio - self.prewarm_charged_tokens
            lengths = {len(prompt)}
            if self.config.partial_prewarm:
                minimum = self.profiles.devices[dev]["points"][0]["prompt_tokens"]
                lengths.update(int(p["prompt_tokens"]) for p in self.profiles.devices[dev]["points"]
                               if minimum <= p["prompt_tokens"] < len(prompt))
                lengths.update(int(cached + (len(prompt) - cached) * f) for f in (0.25, 0.5, 0.75)
                               if cached + (len(prompt) - cached) * f >= minimum)
            for length in sorted(lengths):
                uncached = max(0, length - cached)
                if uncached <= 0:
                    continue
                if uncached > available:
                    rejected.append("prewarm_token_budget")
                    continue
                rebuild = self._cost(dev, wf_id, length, 1)
                if gap <= 0 or rebuild > min(gap, self.config.prewarm_timeout_s):
                    rejected.append("gap_too_short")
                    continue
                warm = self._cost(dev, wf_id, n, out, after_s=gap, cached=length)
                extra_work = max(0.0, self.profiles.service(dev, length, min(cached, length), 1) -
                                 self.profiles.service(dev, length, length, 1))
                penalty = (self.config.prewarm_work_weight * extra_work +
                           self._eviction_penalty(dev, wf_id, length))
                candidates.append((warm + penalty, dev, rebuild, uncached, penalty, length))
        if not candidates:
            return None, {"reason": rejected[0] if rejected else "destination_busy_or_capacity",
                          "stay_s": stay, "direct_s": direct, "baseline_dev": baseline_dev,
                          "gap_estimate_s": gap, "next_prompt_estimate": n}
        move, dev, rebuild, uncached, penalty, length = min(candidates)
        useful = move + self.config.margin_s < direct
        return dev if useful else None, {
            "reason": "prewarm" if useful else "no_predicted_saving", "home": h,
            "target": dev, "stay_s": stay, "move_s": move, "prewarm_estimate_s": rebuild,
            "gap_estimate_s": gap, "next_prompt_estimate": n, "next_output_estimate": out,
            "direct_s": direct, "baseline_dev": baseline_dev, "work_penalty_s": penalty,
            "predicted_saving_s": direct - move, "charged_tokens": uncached,
            "prewarm_tokens": length, "partial": length < len(prompt),
        }

    async def tool_gap(self, wf_id, step, prompt, duration_s, *, oracle=None):
        """Wait for a tool concurrently with pre-warm of ONLY the known prompt.

        Actual duration finishes the simulated tool; it never predicts a move unless
        oracle is provided. Unfinished pre-warms are cancelled when the tool returns.
        """
        started = time.monotonic()
        task = None
        if self.policy == "GAPSHIFT" and duration_s > 0:
            dev, decision = self._gap_decision(wf_id, prompt, oracle)
            if len(self.prewarms) >= self.config.max_prewarms:
                dev, decision["reason"] = None, "prewarm_budget"
            self.event(kind="gap_decision", wf_id=wf_id, step=step, oracle=oracle is not None, **decision)
            if dev is not None:
                # Charge once before scheduling, so concurrent gaps cannot all spend
                # the same budget. Retain charges on cancellation: partial work is unknown.
                self.prewarm_charged_tokens += decision["charged_tokens"]
                async def prewarm():
                    try:
                        await asyncio.wait_for(self._request(dev, wf_id, step,
                                               prompt[:decision["prewarm_tokens"]], 1, "prewarm",
                                               charged_uncached_tokens=decision["charged_tokens"],
                                               partial=decision["partial"]),
                                               timeout=self.config.prewarm_timeout_s)
                        self.home[wf_id] = dev  # commit only after a successful response
                        self.prewarm_blocked_until[dev] = 0.0
                    except asyncio.CancelledError:
                        self.prewarm_blocked_until[dev] = time.monotonic() + self.config.prewarm_failure_cooldown_s
                        raise
                    except Exception as error:
                        self.prewarm_blocked_until[dev] = time.monotonic() + self.config.prewarm_failure_cooldown_s
                        self.event(kind="prewarm_failure", wf_id=wf_id, step=step,
                                   dev=dev, error=f"{type(error).__name__}: {error}"[:500])
                task = asyncio.create_task(prewarm())
                self.prewarms.add(task)
                task.add_done_callback(self.prewarms.discard)
        try:
            await asyncio.sleep(max(0, duration_s))
        finally:
            observed = time.monotonic() - started
            if task is not None:
                if not task.done():
                    task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
                self.prewarms.discard(task)
            self.gap_history.setdefault(wf_id, GapHistory()).observe(observed)
            self.shared_gaps.observe(observed)

    def finish_workflow(self, wf_id):
        for mapping in (self.home, self.previous_lengths, self.growth, self.last_output, self.gap_history):
            mapping.pop(wf_id, None)
        if self.profiles:
            for dev, cache in self.residency.items():
                if self._capacity(dev) is None:
                    cache.pop(wf_id, None)

    async def close(self):
        for task in self.prewarms:
            task.cancel()
        await asyncio.gather(*self.prewarms, return_exceptions=True)
        self.prewarms.clear()
        await self.client.aclose()
        self.log.close()


async def synthetic_workflow(router, wf_id, run_tag, steps=5, ctx=2000, add=500, tool_s=1.0, out=32):
    prompt = f"[{run_tag} {wf_id}] " + "hello " * ctx
    for s in range(steps):
        await router.call(wf_id, s, prompt, max_tokens=out)
        if s + 1 < steps:
            await router.tool_gap(wf_id, s, prompt, tool_s)
            prompt += f" [obs {s}] " + "obs " * add


async def main(policy, n_wf):
    if policy in ("PROFILE", "GAPSHIFT"):
        raise ValueError("Use replay/replay.py --profiles for token-exact profile-based experiments")
    router = Router(policy, f"logs/log_{policy}_{n_wf}.jsonl")
    t0 = time.time()
    try:
        await asyncio.gather(*(synthetic_workflow(router, f"wf{i}", str(time.time_ns())) for i in range(n_wf)))
        print(f"{policy} n_wf={n_wf}: {time.time() - t0:.1f}s total")
    finally:
        await router.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="LB", choices=POLICIES)
    ap.add_argument("--n_wf", type=int, default=4)
    a = ap.parse_args()
    asyncio.run(main(a.policy, a.n_wf))
