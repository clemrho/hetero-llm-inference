"""History-only placement estimates for GapShift.

Leases reserve room for a workflow while its tool runs. They are a controller
budget, not engine-side cache pins. No future trace step is visible here.
"""
import math
import re
import time
from dataclasses import dataclass


def cache_parameters(metrics):
    """Read capacity/block size from the serving engine's Prometheus metadata."""
    if not isinstance(metrics, str):
        return None, 1
    capacities, blocks = [], []
    for line in metrics.splitlines():
        if not line.startswith('vllm:cache_config_info{'):
            continue
        labels = dict(re.findall(r'(?:\{|,)([a-zA-Z_][a-zA-Z_0-9]*)="([^"\\]*)"', line))
        try:
            block = int(labels.get('block_size', '1'))
            capacity = int(labels['kv_cache_size_tokens']) if labels.get('kv_cache_size_tokens', 'None') != 'None' else (
                block * int(labels['num_gpu_blocks']))
        except (KeyError, ValueError):
            continue
        if capacity > 0 and block > 0:
            capacities.append(capacity)
            blocks.append(block)
    return (sum(capacities), max(blocks)) if capacities else (None, 1)


def capacity_from_profile(device):
    if device.get('runtime_cache_capacity_tokens'):
        return device['runtime_cache_capacity_tokens'], int(device.get('runtime_cache_block_tokens') or 1)
    detected, block = cache_parameters(device.get('/metrics'))
    explicit = device.get('cache_capacity_tokens')
    capacity = min(explicit, detected) if explicit and detected else explicit or detected
    return capacity, int(device.get('cache_block_tokens') or block)


@dataclass
class Work:
    started: float
    integral: float
    base_s: float
    kind: str


class Placement:
    def __init__(self, devices, config):
        self.config = config
        self.capacities, self.blocks = {}, {}
        self.leases = {dev: {} for dev in devices}
        self.active = {dev: {} for dev in devices}
        self.last_tick = {dev: time.monotonic() for dev in devices}
        self.integral = {dev: 0.0 for dev in devices}
        # Conservative initial contention prior; observations replace this prior.
        self.slope = {dev: 0.25 for dev in devices}
        self.bias = {dev: 1.0 for dev in devices}
        self.hit_confidence = {dev: 1.0 for dev in devices}
        self.samples = {dev: 0 for dev in devices}
        for dev, device in devices.items():
            self.capacities[dev], self.blocks[dev] = capacity_from_profile(device)

    def footprint(self, dev, n, output, growth=0):
        block = self.blocks[dev]
        return math.ceil((n + output + max(0, growth)) / block) * block

    def budget(self, dev):
        capacity = self.capacities[dev]
        return capacity * self.config.kv_budget_fraction if capacity else None

    def used(self, dev, exclude=None):
        return sum(n for wf, n in self.leases[dev].items() if wf != exclude)

    def pressure(self, dev, wf, footprint):
        budget = self.budget(dev)
        return (self.used(dev, wf) + footprint) / budget if budget else 0.0

    def fits(self, dev, wf, footprint):
        budget = self.budget(dev)
        return budget is None or self.used(dev, wf) + footprint <= budget

    def reserve(self, dev, wf, footprint):
        previous = self.leases[dev].get(wf)
        self.leases[dev][wf] = footprint
        return previous

    def rollback(self, dev, wf, previous):
        if previous is None:
            self.leases[dev].pop(wf, None)
        else:
            self.leases[dev][wf] = previous

    def commit(self, dev, wf, footprint):
        self.release(wf)
        self.leases[dev][wf] = footprint

    def release(self, wf):
        for leases in self.leases.values():
            leases.pop(wf, None)

    def _tick(self, dev):
        now = time.monotonic()
        self.integral[dev] += (now - self.last_tick[dev]) * len(self.active[dev])
        self.last_tick[dev] = now
        return now

    def begin(self, dev, key, base_s, kind):
        now = self._tick(dev)
        self.active[dev][key] = Work(now, self.integral[dev], base_s, kind)

    def end(self, dev, key, result=None, observed_base_s=None):
        now = self._tick(dev)
        work = self.active[dev].pop(key)
        if result is None or work.kind != 'call' or work.base_s <= 0:
            return
        elapsed = max(now - work.started, 1e-9)
        others = max(0.0, (self.integral[dev] - work.integral) / elapsed - 1)
        # Separate an unexpected cache miss from congestion whenever usage is
        # known; otherwise both predictors would charge for the same miss.
        base = observed_base_s if observed_base_s and observed_base_s > 0 else work.base_s
        ratio = result['latency_s'] / base
        alpha = self.config.online_alpha
        if others < 0.25:
            observed = min(3.0, max(0.5, ratio))
            self.bias[dev] += alpha * (observed - self.bias[dev])
        else:
            observed = min(4.0, max(0.0, (ratio - self.bias[dev]) / others))
            self.slope[dev] += alpha * (observed - self.slope[dev])
        self.samples[dev] += 1

    def predict(self, dev, base_s, pending_ends, after_s=0):
        now = time.monotonic()
        # Overdue requests remain active until the actual response completes.
        load = sum(end > now + after_s or end <= now for end in pending_ends)
        return base_s * (self.bias[dev] + self.slope[dev] * load)

    def observe_hit(self, dev, expected, actual):
        block = self.blocks[dev]
        if expected < 2 * block or actual is None:
            return
        fraction = min(1.0, actual / max(1, expected - block))
        self.hit_confidence[dev] += self.config.online_alpha * (fraction - self.hit_confidence[dev])

    def snapshot(self):
        return {dev: {
            'capacity_tokens': self.capacities[dev], 'budget_tokens': self.budget(dev),
            'leased_tokens': self.used(dev), 'leased_workflows': len(self.leases[dev]),
            'latency_bias': self.bias[dev], 'contention_slope': self.slope[dev],
            'hit_confidence': self.hit_confidence[dev], 'observed_calls': self.samples[dev],
        } for dev in self.leases}
