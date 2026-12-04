"""Client-side workflow router for TPU v5e + EC2 L40S replicas.

LB / FF / CA / RR / PS preserve the baseline rules. PROFILE routes by measured
queue + cached-prefill + decode cost. GAPSHIFT rebuilds known prefixes during
tool gaps. KVA and GAPSHIFT_KV assign homes within measured KV capacity and move
workflows only during tool gaps (router/kv_affinity.py). GAPSHIFT_HYBRID combines
that admission with v3 costs, uncertainty and bounded copies (router/hybrid.py).
The public call(wf_id, step, prompt, max_tokens) interface is unchanged.
"""
import argparse
import asyncio
import contextlib
import json
import math
import os
import time
from collections import Counter, OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx

if __package__:
    from .balanced import BalancedPlacement
    from .hybrid import HybridAffinity, tool_gap as hybrid_tool_gap
    from .kv_affinity import KVAffinity
    from .placement import Placement, capacity_from_profile
    from .prediction import GapHistory
    from .profiles import Profiles
    from .transport import completion
else:  # python router/router.py, or replay's historical module import
    from balanced import BalancedPlacement
    from hybrid import HybridAffinity, tool_gap as hybrid_tool_gap
    from kv_affinity import KVAffinity
    from placement import Placement, capacity_from_profile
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
POLICIES = ("LB", "FF", "CA", "RR", "PS", "GPU_ONLY", "TPU_ONLY", "PROFILE", "GAPSHIFT",
            "KVA", "GAPSHIFT_KV", "GAPSHIFT_HYBRID")
PROFILE_POLICIES = ("PROFILE", "GAPSHIFT", "KVA", "GAPSHIFT_KV", "GAPSHIFT_HYBRID")
KV_POLICIES = ("KVA", "GAPSHIFT_KV", "GAPSHIFT_HYBRID")


@dataclass
class GapConfig:
    margin_s: float = 0.05
    gap_estimate_s: float = 1.0
    growth_tokens: int = 512
    output_tokens: int = 32
    max_prewarms: int = 1
    prewarm_max_inflight: int = 1
    prewarm_timeout_s: float = 5.0
    cache_ttl_s: float = 30.0
    arrival_recheck: bool = True
    gap_uncertainty: float = 1.0
    prewarm_work_weight: float = 0.1
    prewarm_token_ratio: float = 1.0
    prewarm_failure_cooldown_s: float = 2.0
    queue_overdue_s: float = 0.01
    partial_prewarm: bool = True
    enhanced: bool = True
    kv_budget_fraction: float = 0.9
    migration_min_s: float = 0.15
    migration_relative_gain: float = 0.15
    online_alpha: float = 0.2
    background_max_inflight: int = 4
    background_interference_weight: float = 1.0
    balanced: bool = True
    placement_interference_weight: float = 1.0
    kv_pressure_weight: float = 1.0
    cold_migration_weight: float = 0.5
    kv_balance_margin: float = 1.0
    kv_cold_moves: bool = False
    kv_max_prewarms: int = 2
    hybrid_return_weight: float = 1.0
    hybrid_cost_placement: bool = True

    def __post_init__(self):
        for key, value in asdict(self).items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
        if self.output_tokens < 1 or self.prewarm_timeout_s <= 0:
            raise ValueError("output_tokens and prewarm_timeout_s must be positive")
        if not 0 < self.kv_budget_fraction <= 1 or not 0 < self.online_alpha <= 1:
            raise ValueError("kv_budget_fraction and online_alpha must be in (0, 1]")
        if self.migration_relative_gain > 1:
            raise ValueError("migration_relative_gain must be at most 1")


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
        self.prediction_error_s = {dev: 0.0 for dev in self.backends}
        self.prewarm_usefulness = {dev: 1.0 for dev in self.backends}
        self.prewarm_pending = {}
        self.profiles = Profiles(profiles, self.model, self.backends) if policy in PROFILE_POLICIES else None
        placement_type = BalancedPlacement if self.config.balanced or policy == 'GAPSHIFT_HYBRID' else Placement
        self.placement = placement_type(self.profiles.devices, self.config) if (
            (policy == "GAPSHIFT" and self.config.enhanced) or policy == 'GAPSHIFT_HYBRID') else None
        self.kv = None
        if policy in KV_POLICIES:
            capacities = {d: capacity_from_profile(self.profiles.devices[d])[0] for d in self.backends}
            prefer = sorted(self.backends, key=lambda d: d != FAST)
            self.kv = (HybridAffinity(self.backends, capacities, self.config, prefer, self.placement, self)
                       if policy == 'GAPSHIFT_HYBRID' else KVAffinity(self.backends, capacities, self.config, prefer))
        self.inflight = {k: 0 for k in self.backends}
        self.pending = {k: {} for k in self.backends}
        self.pending_service = {k: {} for k in self.backends}
        self.residency = {k: OrderedDict() for k in self.backends}
        self.home, self.previous_lengths, self.growth = {}, {}, {}
        self.shared_growth = float(self.config.growth_tokens)
        self.last_output, self.gap_history = {}, {}
        self.shared_gaps = GapHistory()
        self.foreground_uncached_tokens = 0
        self.prewarm_charged_tokens = 0
        self.prewarm_blocked_until = {d: 0.0 for d in self.backends}
        self.backend_failed_until = {d: 0.0 for d in self.backends}
        self.rr = 0
        self.warmed_targets = {}
        self.route_reason = None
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

    def _remember(self, dev, wf_id, n):
        cache = self.residency[dev]
        cache[wf_id] = (n, time.monotonic())
        cache.move_to_end(wf_id)
        capacity = self.placement.budget(dev) if self.placement else (
            self.profiles.devices[dev].get("cache_capacity_tokens") if self.profiles else None)
        if self.balanced:
            capacity = self.placement.capacities[dev]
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
        service = self.profiles.service(dev, n, c, output)
        if self.placement:
            if cached is None and c:
                confidence = self.placement.hit_confidence[dev]
                service = confidence * service + (1 - confidence) * self.profiles.service(dev, n, 0, output)
            return self.placement.predict(dev, service, self.pending[dev].values(), after_s)
        return self._queue(dev, after_s) + service

    def _footprint(self, dev, wf_id, n, output):
        if self.policy == 'GAPSHIFT_HYBRID':
            growth = self.kv.growth.get(wf_id, self.kv.shared_growth) + output
            return self.placement.footprint(dev, n, output, round(growth))
        prior = self.shared_growth if self.balanced else self.config.growth_tokens
        return self.placement.footprint(dev, n, output, round(self.growth.get(wf_id, prior)))

    @property
    def balanced(self):
        return isinstance(self.placement, BalancedPlacement)

    def _lease(self, dev, wf_id, n, output, *, commit=False, forecast=None):
        fn = self.placement.commit if commit else self.placement.reserve
        size = self._footprint(dev, wf_id, n, output) if forecast is None else forecast
        kwargs = {'current': self.placement.footprint(dev, n, output)} if self.balanced else {}
        return fn(dev, wf_id, size, **kwargs)

    def _score(self, dev, wf_id, n, output, *, after_s=0, cached=None):
        own = self._cost(dev, wf_id, n, output, after_s=after_s, cached=cached)
        if not self.balanced:
            return own
        size = self.placement.footprint(dev, n, output)
        pressure = max(0.0, self.placement.pressure(dev, wf_id, size) - 1)
        prefill = self.profiles.service(dev, n, 0, 1)
        harm = self.placement.interference(dev, self.pending_service[dev],
            self.pending[dev], own, after_s)
        return own + self.config.kv_pressure_weight * pressure * prefill + (
            self.config.placement_interference_weight * harm)

    def _pick_balanced(self, wf_id, n, output):
        healthy = [d for d in self.backends if time.monotonic() >= self.backend_failed_until[d]]
        eligible = healthy or list(self.backends)
        physical = [d for d in eligible if self.placement.request_fits(d,
            self.placement.footprint(d, n, output))]
        candidates = physical or eligible
        scores = {d: self._score(d, wf_id, n, output) for d in candidates}
        best = min(candidates, key=lambda d: (scores[d], d != FAST))
        home = self.home.get(wf_id)
        if home not in candidates:
            self.route_reason = 'balanced_initial' if home is None else 'health_or_request_size_move'
            return best
        warmed = self.warmed_targets.get(wf_id)
        if not self.config.arrival_recheck:
            if warmed in candidates and self.cached(warmed, wf_id, n):
                self.route_reason = 'fixed_warmed_move'
                return warmed
            self.route_reason = 'fixed_home'
            return home
        if best != home:
            threshold = self.config.margin_s + max(self.config.migration_min_s,
                self.config.migration_relative_gain * scores[home])
            if warmed == best and self.cached(best, wf_id, n):
                threshold = self.config.margin_s
            elif self.cached(home, wf_id, n):
                known = min(n, self.previous_lengths.get(wf_id, n))
                target_cached = self.cached(best, wf_id, known)
                rebuild = self.profiles.service(best, known, target_cached, 1)
                fully_warm = self.profiles.service(best, known, known, 1)
                threshold += self.config.cold_migration_weight * max(0.0, rebuild - fully_warm)
            if scores[home] - scores[best] > threshold:
                self.route_reason = 'balanced_warmed_move' if warmed == best else 'balanced_cost_move'
                return best
        # Aggregate forecast overcommit alone is not a reason to cold-migrate a
        # healthy cached workflow onto a destination predicted to be slower.
        self.route_reason = 'balanced_affinity'
        return home

    def _pick_placement(self, wf_id, n, output):
        healthy = [d for d in self.backends if time.monotonic() >= self.backend_failed_until[d]]
        eligible = healthy or list(self.backends)
        costs = {d: self._cost(d, wf_id, n, output) for d in eligible}
        footprint = {d: self._footprint(d, wf_id, n, output) for d in eligible}
        admitted = [d for d in eligible if self.placement.fits(d, wf_id, footprint[d])]
        home = self.home.get(wf_id)
        if not self.config.arrival_recheck and home in eligible:
            warmed = self.warmed_targets.get(wf_id)
            if warmed in admitted and self.cached(warmed, wf_id, n):
                self.route_reason = 'fixed_warmed_move'
                return warmed
            self.route_reason = "fixed_home"
            return home
        if not admitted:
            # Admission is a routing constraint, never a deadlock: if both devices
            # are full, choose the smaller budget overrun and log the fallback.
            self.route_reason = "capacity_fallback"
            return min(eligible, key=lambda d: (self.placement.pressure(d, wf_id, footprint[d]), costs[d]))
        best = min(admitted, key=lambda d: (costs[d], d != FAST))
        if home not in admitted:
            self.route_reason = "initial_placement" if home is None else "capacity_or_health_move"
            return best
        if best != home:
            threshold = self.config.margin_s + max(self.config.migration_min_s,
                self.config.migration_relative_gain * costs[home])
            if self.warmed_targets.get(wf_id) == best and self.cached(best, wf_id, n):
                threshold = self.config.margin_s
            if costs[home] - costs[best] > threshold:
                self.route_reason = "warmed_copy_move" if self.warmed_targets.get(wf_id) == best else "sustained_cost_move"
                return best
        self.route_reason = "preserve_affinity"
        return home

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
        if self.kv:
            healthy = [d for d in self.backends if time.monotonic() >= self.backend_failed_until[d]]
            if self.policy == 'GAPSHIFT_HYBRID':
                healthy = [d for d in healthy if self.placement.request_fits(d,
                    self.placement.footprint(d, n, output))] or healthy
            dev = self.kv.pick(wf_id, n, output, healthy or list(self.backends),
                               lambda d: self.inflight[d])
            self.route_reason = self.kv.reason
            return dev
        if self.placement:
            if self.balanced:
                return self._pick_balanced(wf_id, n, output)
            return self._pick_placement(wf_id, n, output)
        if self.profiles:
            healthy = [d for d in self.backends if time.monotonic() >= self.backend_failed_until[d]]
            eligible = healthy or list(self.backends)
            costs = {d: self._cost(d, wf_id, n, output) for d in eligible}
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
        previous_lease = None
        result = None
        if self.placement:
            if kind == "call":
                previous_lease = self._lease(dev, wf_id, n, max_tokens)
            self.placement.begin(dev, reservation,
                self.profiles.service(dev, n, estimated_cache, max_tokens), kind)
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
                if self.placement and kind == "call":
                    self.placement.observe_hit(dev, estimated_cache, result.get("cached_tokens"))
                    self._lease(dev, wf_id, n, max_tokens, commit=True)
                self._remember(dev, wf_id, result["prompt_tokens"] or n)
                self.backend_failed_until[dev] = 0.0
            if self.balanced:
                # Measure the complete client path, including prewarm requests.
                error = abs(result['latency_s'] - estimate)
                self.prediction_error_s[dev] += self.config.online_alpha * (
                    error - self.prediction_error_s[dev])
                if kind == 'prewarm':
                    self.prewarm_pending[wf_id] = (dev, step + 1, n, estimated_cache or 0)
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
            if self.placement:
                observed_base = self.profiles.service(dev, n, result['cached_tokens'], max_tokens) if (
                    result is not None and result.get('cached_tokens') is not None) else None
                self.placement.end(dev, reservation, result, observed_base)
                if result is None and kind == "call":
                    self.placement.rollback(dev, wf_id, previous_lease)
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
            costs = {d: self._cost(d, wf_id, n, max_tokens) for d in self.backends}
            details = {"reason": self.route_reason, "placement": self.placement.snapshot(),
                "footprint_tokens": {d: self._footprint(d, wf_id, n, max_tokens) for d in self.backends}} if self.placement else {}
            if self.balanced:
                details['scores_s'] = {d: self._score(d, wf_id, n, max_tokens) for d in self.backends}
            if self.kv:
                details.update(reason=self.route_reason, kv=self.kv.snapshot())
            self.event(kind="route_decision", wf_id=wf_id, step=step, home=self.home.get(wf_id),
                       selected=dev, costs_s=costs, arrival_recheck=self.config.arrival_recheck, **details)
        rec = await self._request(dev, wf_id, step, prompt, max_tokens, "call")
        if self.kv:
            self.kv.observe_call(wf_id, dev, n, max_tokens, self.previous_lengths.get(wf_id))
        copy = self.prewarm_pending.pop(wf_id, None)
        if copy is not None:
            target, next_step, copied, before = copy
            actual = rec.get('cached_tokens')
            same_call = step == next_step and dev == target
            reuse = (min(1.0, max(0, actual - before) / max(1, copied - before))
                     if same_call and actual is not None else None if same_call else 0.0)
            if reuse is not None:
                self.prewarm_usefulness[target] += self.config.online_alpha * (
                    reuse - self.prewarm_usefulness[target])
            self.event(kind='prewarm_reuse', wf_id=wf_id, step=step, dev=target,
                       used=reuse is not None and reuse > 0, reused_fraction=reuse, copied_tokens=copied,
                       usefulness=self.prewarm_usefulness[target])
        if self.profiles:
            count = rec.get("prompt_tokens") or n
            self.foreground_uncached_tokens += max(0, count - (rec.get("cached_tokens") or 0))
        self.home[wf_id] = dev
        if wf_id in self.previous_lengths:
            growth = max(0, n - self.previous_lengths[wf_id])
            self.growth[wf_id] = 0.5 * growth + 0.5 * self.growth.get(wf_id, growth)
            self.shared_growth += self.config.online_alpha * (growth - self.shared_growth)
        self.previous_lengths[wf_id], self.last_output[wf_id] = n, max_tokens
        if self.placement:
            self._lease(dev, wf_id, n, max_tokens, commit=True)
            self.warmed_targets.pop(wf_id, None)
        return rec

    def _gap_decision(self, wf_id, prompt, oracle):
        h = self.home[wf_id]
        own_history = self.gap_history.get(wf_id)
        history = own_history if own_history and own_history.count >= 2 else self.shared_gaps
        gap = history.predict(self.config.gap_estimate_s, self.config.gap_uncertainty)
        prior = self.shared_growth if self.balanced else self.config.growth_tokens
        n = len(prompt) + round(self.growth.get(wf_id, prior))
        out = self.last_output.get(wf_id, self.config.output_tokens)
        if oracle is not None:
            gap, n, out = oracle["gap_s"], oracle["prompt_tokens"], oracle["output_tokens"]
        cost = self._score if self.balanced else self._cost
        stay = cost(h, wf_id, n, out, after_s=gap)
        direct_costs = {d: cost(d, wf_id, n, out, after_s=gap) for d in self.backends
                        if time.monotonic() >= self.backend_failed_until[d]}
        if self.placement and self.config.arrival_recheck:
            admitted = {d: cost for d, cost in direct_costs.items()
                        if (self.placement.request_fits(d, self.placement.footprint(d, n, out)) if self.balanced
                            else self.placement.fits(d, wf_id, self.placement.footprint(d, n, out)))}
            if admitted:
                direct_costs = admitted
        if not direct_costs:
            direct_costs = {h: stay}
        baseline_dev = min(direct_costs, key=direct_costs.get) if self.config.arrival_recheck or h not in direct_costs else h
        direct = direct_costs[baseline_dev]
        candidates = []
        rejected = []
        for dev in self.backends:
            if dev == h:
                continue
            background_limit = self.config.background_max_inflight if self.placement else self.config.prewarm_max_inflight
            if self.inflight[dev] > background_limit:
                if self.placement:
                    rejected.append('destination_busy')
                continue
            if time.monotonic() < self.backend_failed_until[dev]:
                rejected.append("backend_unavailable")
                continue
            if time.monotonic() < self.prewarm_blocked_until[dev]:
                rejected.append("prewarm_cooldown")
                continue
            capacity = self.profiles.devices[dev].get("cache_capacity_tokens")
            if self.placement:
                capacity = self.placement.budget(dev)
                future_size = self.placement.footprint(dev, n, out)
                if not self.placement.fits(dev, wf_id, future_size):
                    rejected.append("destination_kv_pressure")
                    continue
            if capacity is not None and len(prompt) > capacity:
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
                if self.balanced:
                    rebuild += self.prediction_error_s[dev]
                if gap <= 0 or rebuild > min(gap, self.config.prewarm_timeout_s):
                    rejected.append("gap_too_short")
                    continue
                warm = cost(dev, wf_id, n, out, after_s=gap, cached=length)
                extra_work = max(0.0, self.profiles.service(dev, length, min(cached, length), 1) -
                                 self.profiles.service(dev, length, length, 1))
                penalty = self.config.prewarm_work_weight * extra_work
                if self.balanced:
                    penalty += (1 - self.prewarm_usefulness[dev]) * extra_work
                if self.placement:
                    # A copy occupying a near-full destination can evict another
                    # workflow's useful prefix. Charge that externality as well.
                    pressure = self.placement.pressure(dev, wf_id, future_size)
                    penalty += max(0.0, pressure - 0.75) * extra_work
                    # Estimate the aggregate slowdown imposed on outstanding
                    # foreground work by adding one background request. The
                    # overlap fraction limits the charge for a short rebuild.
                    foreground_work = sum(self.pending_service[dev].values())
                    overlap = min(1.0, rebuild / max(gap, 1e-9))
                    penalty += self.config.background_interference_weight * (
                        self.placement.slope[dev] * foreground_work * overlap)
                candidates.append((warm + penalty, dev, rebuild, uncached, penalty, length))
        if not candidates:
            return None, {"reason": rejected[0] if rejected else "destination_busy_or_capacity",
                          "stay_s": stay, "direct_s": direct, "baseline_dev": baseline_dev,
                          "gap_estimate_s": gap, "next_prompt_estimate": n,
                          **({'rejections': dict(Counter(rejected))} if self.placement else {})}
        move, dev, rebuild, uncached, penalty, length = min(candidates)
        uncertainty = max(self.prediction_error_s[h], self.prediction_error_s[dev]) if self.balanced else 0.0
        useful = move + self.config.margin_s + uncertainty < direct
        return dev if useful else None, {
            "reason": "prewarm" if useful else "no_predicted_saving", "home": h,
            "target": dev, "stay_s": stay, "move_s": move, "prewarm_estimate_s": rebuild,
            "gap_estimate_s": gap, "next_prompt_estimate": n, "next_output_estimate": out,
            "direct_s": direct, "baseline_dev": baseline_dev, "work_penalty_s": penalty,
            "predicted_saving_s": direct - move, "charged_tokens": uncached,
            "prediction_error_s": uncertainty, "prewarm_usefulness": self.prewarm_usefulness[dev],
            "prewarm_tokens": length, "partial": length < len(prompt),
            **({"destination_lease_tokens": self.placement.footprint(dev, n, out)} if self.placement else {}),
        }

    async def tool_gap(self, wf_id, step, prompt, duration_s, *, oracle=None):
        """Wait for a tool concurrently with pre-warm of ONLY the known prompt.

        Actual duration finishes the simulated tool; it never predicts a move unless
        oracle is provided. Unfinished pre-warms are cancelled when the tool returns.
        """
        if self.policy == 'GAPSHIFT_HYBRID':
            if oracle is not None:
                raise ValueError('GAPSHIFT_HYBRID uses history only; select estimated gap mode')
            await hybrid_tool_gap(self, wf_id, step, prompt, duration_s)
            return
        if self.kv is not None:
            await self._kv_tool_gap(wf_id, step, prompt, duration_s)
            return
        started = time.monotonic()
        task = None
        prewarm_completed = False
        if self.policy == "GAPSHIFT" and duration_s > 0:
            dev, decision = self._gap_decision(wf_id, prompt, oracle)
            if len(self.prewarms) >= self.config.max_prewarms and (dev is not None or not self.placement):
                dev, decision["reason"] = None, "prewarm_budget"
            self.event(kind="gap_decision", wf_id=wf_id, step=step, oracle=oracle is not None, **decision)
            if dev is not None:
                # Charge once before scheduling, so concurrent gaps cannot all spend
                # the same budget. Retain charges on cancellation: partial work is unknown.
                self.prewarm_charged_tokens += decision["charged_tokens"]
                previous_lease = self._lease(dev, wf_id, decision['prewarm_tokens'], 1,
                    forecast=decision['destination_lease_tokens']) if self.placement else None
                async def prewarm():
                    nonlocal prewarm_completed
                    try:
                        await asyncio.wait_for(self._request(dev, wf_id, step,
                                               prompt[:decision["prewarm_tokens"]], 1, "prewarm",
                                               charged_uncached_tokens=decision["charged_tokens"],
                                               partial=decision["partial"]),
                                               timeout=self.config.prewarm_timeout_s)
                        prewarm_completed = True
                        if self.placement:
                            # Keep the source as home until foreground placement
                            # chooses the new copy. Partial warming isn't a move.
                            self.warmed_targets[wf_id] = dev
                        else:
                            self.home[wf_id] = dev
                        self.prewarm_blocked_until[dev] = 0.0
                    except asyncio.CancelledError:
                        self.prewarm_blocked_until[dev] = time.monotonic() + self.config.prewarm_failure_cooldown_s
                        raise
                    except Exception as error:
                        self.prewarm_blocked_until[dev] = time.monotonic() + self.config.prewarm_failure_cooldown_s
                        self.event(kind="prewarm_failure", wf_id=wf_id, step=step,
                                   dev=dev, error=f"{type(error).__name__}: {error}"[:500])
                    finally:
                        if self.placement and not prewarm_completed:
                            self.placement.rollback(dev, wf_id, previous_lease)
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
                # A task cancelled before its coroutine starts never enters its
                # inner finally block. Release that provisional lease here too.
                if self.placement and not prewarm_completed:
                    self.placement.rollback(dev, wf_id, previous_lease)
            self.gap_history.setdefault(wf_id, GapHistory()).observe(observed)
            self.shared_gaps.observe(observed)
            if self.placement:
                # Refresh the admission budget using only completed-step history.
                home = self.home.get(wf_id)
                if home is not None:
                    self._lease(home, wf_id, len(prompt),
                        self.last_output.get(wf_id, self.config.output_tokens))

    async def _kv_tool_gap(self, wf_id, step, prompt, duration_s):
        """GAPSHIFT_KV: decide a move from history only, rebuild the known prefix meanwhile."""
        started = time.monotonic()
        task, done = None, {"ok": False}
        if self.policy == "GAPSHIFT_KV" and duration_s > 0:
            own = self.gap_history.get(wf_id)
            history = own if own and own.count >= 2 else self.shared_gaps
            gap = history.predict(self.config.gap_estimate_s, self.config.gap_uncertainty)
            healthy = [d for d in self.backends if time.monotonic() >= self.backend_failed_until[d]]
            target, trigger = self.kv.gap_decision(
                wf_id, len(prompt), healthy,
                lambda d, length: self._cost(d, wf_id, length, 1), gap)
            prewarm = (target is not None and not self.config.kv_cold_moves and
                       self.cached(target, wf_id, len(prompt)) < len(prompt) and
                       len(self.prewarms) < self.config.kv_max_prewarms)
            self.event(kind="gap_decision", wf_id=wf_id, step=step, oracle=False,
                       reason=trigger if target is None else f"move_{trigger}", home=self.kv.home.get(wf_id),
                       target=target, gap_estimate_s=gap, prewarm=prewarm,
                       prewarm_tokens=len(prompt) if prewarm else 0, kv=self.kv.snapshot())
            if target is not None:
                self.kv.begin_move(wf_id, target, trigger)
            if prewarm:
                uncached = len(prompt) - self.cached(target, wf_id, len(prompt))
                self.prewarm_charged_tokens += uncached

                async def rebuild():
                    try:
                        await self._request(target, wf_id, step, prompt, 1, "prewarm",
                                            charged_uncached_tokens=uncached, partial=False)
                        done["ok"] = True
                    except asyncio.CancelledError:
                        raise
                    except Exception as error:
                        self.event(kind="prewarm_failure", wf_id=wf_id, step=step, dev=target,
                                   error=f"{type(error).__name__}: {error}"[:500])

                task = asyncio.create_task(rebuild())
                self.prewarms.add(task)
                task.add_done_callback(self.prewarms.discard)
            elif target is not None and self.cached(target, wf_id, len(prompt)) >= len(prompt):
                done["ok"] = True
        try:
            await asyncio.sleep(max(0, duration_s))
        finally:
            if task is not None:
                if not task.done():
                    # Computed blocks stay in the destination's prefix cache after an abort.
                    task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
                self.prewarms.discard(task)
            if self.policy == "GAPSHIFT_KV":
                self.kv.end_move(wf_id, done["ok"])
            observed = time.monotonic() - started
            self.gap_history.setdefault(wf_id, GapHistory()).observe(observed)
            self.shared_gaps.observe(observed)

    def finish_workflow(self, wf_id):
        if self.kv:
            self.kv.release(wf_id)
        if self.placement:
            self.placement.release(wf_id)
        self.warmed_targets.pop(wf_id, None)
        self.prewarm_pending.pop(wf_id, None)
        for mapping in (self.home, self.previous_lengths, self.growth, self.last_output, self.gap_history):
            mapping.pop(wf_id, None)
        if self.profiles:
            for dev, cache in self.residency.items():
                if self.profiles.devices[dev].get("cache_capacity_tokens") is None:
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
    if policy in PROFILE_POLICIES:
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
