"""KV-capacity-aware affinity (KVA) and gap-time migration (GapShift-KV).

The EC2 logs show that the binding constraint is the TPU's prefix-cache capacity
(about 51k tokens versus about 211k on the L40S). Once the workflows homed on the
TPU no longer fit, the engine evicts their prefixes and every continuation pays a
full cold prefill. CA ignores capacity when it assigns a home; PROFILE and the
earlier GapShift controllers prefer the TPU because its single-request latency is
lower, which makes the thrashing worse.

This controller keeps a projected next-step KV footprint for every active workflow
(current prompt + output + growth learned from completed steps) and assigns homes
so that the projected sum on each device stays within a budget fraction of the
capacity reported by the engine:

    KVA            capacity-aware first placement, then strict cache affinity.
    GAPSHIFT_KV    KVA, plus moves decided only while a workflow waits for a tool.
                   A move rebuilds the known prefix on the destination during the
                   gap, so the next call finds it cached. Two triggers:
                     relieve  the home's projected footprint exceeds its budget and
                              the destination has room: move even if the rebuild
                              does not finish (staying would evict other prefixes);
                     balance  the destination has spare budget, its pressure is
                              lower by kv_balance_margin and the predicted rebuild
                              fits in the predicted gap: move only if the rebuild
                              completed before the tool returned.
    kv_cold_moves  ablation: same decisions, no rebuild during the gap.

Only completed-step history is used: no future trace steps, no actual tool times.
Footprints are controller estimates, not engine-side cache pins.
"""
import math


class KVAffinity:
    def __init__(self, devices, capacities, config, prefer):
        self.devices = list(devices)
        self.config = config
        self.capacity = {d: capacities.get(d) for d in self.devices}
        self.budget = {d: c * config.kv_budget_fraction if c else None for d, c in self.capacity.items()}
        self.prefer = prefer              # device order used to break exact ties
        self.home, self.footprint = {}, {}
        self.growth = {}
        self.shared_growth = float(config.growth_tokens)
        self.moving = {}                  # wf -> (source, target, trigger)
        self.reason = None

    # ---------------------------------------------------------------- accounting
    def resident(self, dev, exclude=None):
        return sum(f for wf, f in self.footprint.items() if self.home.get(wf) == dev and wf != exclude)

    def pressure(self, dev, extra=0, exclude=None):
        budget = self.budget[dev]
        return (self.resident(dev, exclude) + extra) / budget if budget else 0.0

    def workflows(self, dev, exclude=None):
        return sum(1 for wf in self.footprint if self.home.get(wf) == dev and wf != exclude)

    def fits(self, dev, size, exclude=None):
        budget = self.budget[dev]
        return budget is None or self.resident(dev, exclude) + size <= budget

    def project(self, wf, n, output):
        growth = self.growth.get(wf, self.shared_growth)
        return n + output + growth + output

    # ---------------------------------------------------------------- placement
    def first_home(self, wf, n, output, healthy, load):
        size = self.project(wf, n, output)
        fit = [d for d in healthy if self.fits(d, size)]
        if fit:
            # Least loaded device among those with room (CA's rule restricted by KV).
            self.reason = "kv_first_placement"
            best = min(fit, key=lambda d: (load(d), self.prefer.index(d)))
        else:
            self.reason = "kv_overcommit_fallback"
            best = min(healthy, key=lambda d: (self.pressure(d, size) if self.budget[d] else math.inf,
                                               self.prefer.index(d)))
        return best

    def pick(self, wf, n, output, healthy, load):
        move = self.moving.pop(wf, None)
        if move is not None:
            source, target, trigger = move
            if target in healthy:
                self.reason = f"gap_move_{trigger}"
                return target
            self.home[wf] = source
        home = self.home.get(wf)
        if home is None or home not in healthy:
            return self.first_home(wf, n, output, healthy, load)
        self.reason = "kv_affinity"
        return home

    def observe_call(self, wf, dev, n, output, previous_n):
        if previous_n is not None:
            growth = max(0, n - previous_n)
            old = self.growth.get(wf)
            self.growth[wf] = growth if old is None else 0.5 * growth + 0.5 * old
            self.shared_growth += 0.2 * (growth - self.shared_growth)
        self.home[wf] = dev
        self.footprint[wf] = self.project(wf, n, output)

    def release(self, wf):
        for mapping in (self.home, self.footprint, self.growth, self.moving):
            mapping.pop(wf, None)

    # ---------------------------------------------------------------- tool gaps
    def gap_decision(self, wf, known, healthy, rebuild_s, gap_s):
        """Choose (target, trigger) for a workflow entering a tool gap, or (None, reason)."""
        home = self.home.get(wf)
        size = self.footprint.get(wf)
        if home is None or size is None:
            return None, "unknown_workflow"
        others = [d for d in healthy if d != home and self.fits(d, size)]
        if not others:
            return None, "no_destination_room"
        target = min(others, key=lambda d: (self.workflows(d), self.prefer.index(d)))
        if self.budget[home] is not None and self.resident(home) > self.budget[home]:
            return target, "relieve"
        if self.workflows(home) - (self.workflows(target) + 1) < self.config.kv_balance_margin:
            return None, "balanced_enough"
        if rebuild_s(target, known) > gap_s:
            return None, "gap_too_short"
        return target, "balance"

    def begin_move(self, wf, target, trigger):
        source = self.home[wf]
        self.moving[wf] = (source, target, trigger)
        self.home[wf] = target          # count the footprint at the destination now

    def end_move(self, wf, completed):
        """Called when the tool returns. Keep the move only if it is still useful."""
        move = self.moving.get(wf)
        if move is None:
            return
        source, target, trigger = move
        if completed or trigger == "relieve" or self.config.kv_cold_moves:
            return
        self.moving.pop(wf)
        self.home[wf] = source

    def snapshot(self):
        return {d: {"capacity_tokens": self.capacity[d], "budget_tokens": self.budget[d],
                    "projected_tokens": self.resident(d),
                    "workflows": sum(1 for wf in self.footprint if self.home.get(wf) == d)}
                for d in self.devices}
