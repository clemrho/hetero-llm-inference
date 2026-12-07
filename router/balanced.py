"""Benefit-aware placement: distinguish known KV from speculative growth.

This extends the frozen v2 estimator without changing its selection rules. The
foreground uses soft cache-pressure costs; optional background copies still
require admission headroom. These are client estimates, not cache pins.
"""
import time

try:
    from .placement import Placement
except ImportError:  # python router/router.py
    from placement import Placement


class BalancedPlacement(Placement):
    def __init__(self, devices, config):
        super().__init__(devices, config)
        self.current_tokens = {dev: {} for dev in devices}

    def reserve(self, dev, wf, footprint, *, current=None):
        previous = (self.leases[dev].get(wf), self.current_tokens[dev].get(wf))
        super().reserve(dev, wf, footprint)
        self.current_tokens[dev][wf] = footprint if current is None else current
        return previous

    def rollback(self, dev, wf, previous):
        old_lease, old_current = previous
        super().rollback(dev, wf, old_lease)
        if old_current is None:
            self.current_tokens[dev].pop(wf, None)
        else:
            self.current_tokens[dev][wf] = old_current

    def commit(self, dev, wf, footprint, *, current=None):
        self.release(wf)
        self.reserve(dev, wf, footprint, current=current)

    def release(self, wf):
        super().release(wf)
        for current in self.current_tokens.values():
            current.pop(wf, None)

    def current_used(self, dev, exclude=None):
        return sum(n for wf, n in self.current_tokens[dev].items() if wf != exclude)

    def request_fits(self, dev, footprint):
        capacity = self.capacities[dev]
        return capacity is None or footprint <= capacity

    def fits(self, dev, wf, footprint):
        """Admission for optional copies, using other workflows' known sizes."""
        budget = self.budget(dev)
        return budget is None or self.current_used(dev, wf) + footprint <= budget

    def pressure(self, dev, wf, footprint):
        capacity = self.capacities[dev]
        return (self.current_used(dev, wf) + footprint) / capacity if capacity else 0.0

    def interference(self, dev, service, pending_ends, own_s, after_s=0):
        """Approximate added latency to already outstanding requests.

        Keep this system cost separate from the new request's own latency and
        completion-time reservation. No saved benchmark outcomes are used.
        """
        now = time.monotonic()
        harm = 0.0
        for key, end in pending_ends.items():
            if now < end <= now + after_s:
                continue
            base = service.get(key, 0.0)
            remaining = max(base, end - now - after_s, 1e-9)
            overlap = min(1.0, max(0.0, own_s) / remaining)
            harm += self.slope[dev] * base * overlap
        return harm

    def snapshot(self):
        out = super().snapshot()
        for dev, values in out.items():
            values['current_tokens'] = self.current_used(dev)
            values['forecast_tokens'] = self.used(dev)
        return out
