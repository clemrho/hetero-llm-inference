"""GapShift hybrid: KV admission, stable homes and benefit-checked gap moves.

Hannah's KVA controller supplies shared growth learning and affinity. V3 supplies
the block-rounded, transactional budget and online cost/interference estimates.
Only observed calls and gap history are visible; tool durations are used solely
by the simulated tool wait, never by the planner.
"""
import asyncio
import contextlib
import math
import time

if __package__:
    from .kv_affinity import KVAffinity
else:
    from kv_affinity import KVAffinity


class HybridAffinity(KVAffinity):
    def __init__(self, devices, capacities, config, prefer, placement, router):
        super().__init__(devices, capacities, config, prefer)
        self.placement, self.router = placement, router
        self.returns = {}
        self.error_s = router.prediction_error_s

    def first_home(self, wf, n, output, healthy, load):
        # Unloaded profiles alone do not describe a busy continuous-batching
        # engine. Keep the proven capacity-aware load rule for a busy first wave;
        # use calibrated costs when only a small number of workflows is active.
        calibrated = sum(self.placement.samples.values()) >= len(self.devices)
        busy = sum(self.workflows(dev) for dev in self.devices) >= len(self.devices)
        if not self.config.hybrid_cost_placement or not calibrated or busy:
            return super().first_home(wf, n, output, healthy, load)
        size = self.project(wf, n, output)
        fit = [dev for dev in healthy if self.fits(dev, size, wf)]
        if not fit:
            return super().first_home(wf, n, output, healthy, load)
        # KV admission comes first. Among feasible homes use the measured path
        # and outstanding work, rather than treating unequal replicas equally.
        def cost(dev):
            service = self.router.profiles.service(dev, n, self.router.cached(dev, wf, n), output)
            untracked = max(0, load(dev) - len(self.router.pending[dev]))
            return self.score(dev, wf, n, output) + self.placement.slope[dev] * service * untracked
        self.reason = 'hybrid_cost_placement'
        return min(fit, key=lambda dev: (cost(dev), load(dev), self.prefer.index(dev)))

    def resident(self, dev, exclude=None):
        # A move reserves the destination immediately. Its source allocation is
        # retained for rollback, but is no longer counted as future demand.
        used = self.placement.used(dev, exclude)
        used -= sum(self.placement.leases[dev].get(wf, 0)
                    for wf, (source, _, _) in self.moving.items() if source == dev and wf != exclude)
        return max(0, used)

    def workflows(self, dev, exclude=None):
        return sum(wf != exclude and not (wf in self.moving and self.moving[wf][0] == dev)
                   for wf in self.placement.leases[dev])

    def fits(self, dev, size, exclude=None):
        block = self.placement.blocks[dev]
        return super().fits(dev, math.ceil(size / block) * block, exclude)

    def actual_pressure(self, dev, except_move=None):
        capacity = self.capacity[dev]
        used = self.placement.current_used(dev)
        used -= sum(self.placement.current_tokens[dev].get(wf, 0)
                    for wf, (source, _, _) in self.moving.items()
                    if source == dev and wf != except_move)
        return max(0, used) / capacity if capacity else 0.0

    def return_load(self, dev, wf, after_s, window):
        now = time.monotonic()
        load = 0.0
        for other, (eta, spread) in self.returns.items():
            if other == wf or self.home.get(other) != dev:
                continue
            # A soft window avoids a discontinuity at an uncertain tool return.
            load += min(1.0, max(0.0, (now + after_s + window - eta + spread) / (2 * spread)))
        return self.config.hybrid_return_weight * load

    def relief_credit(self, wf, home):
        """Estimate avoided prefix-rebuild work on other resident workflows.

        A tiny overcommit is a risk rather than certain eviction of every peer.
        This term must exceed the moved request's extra cost before a cold move.
        """
        capacity = self.capacity[home]
        if not capacity:
            return 0.0
        overflow = max(0.0, (self.actual_pressure(home, except_move=wf) - 1) * capacity)
        size = max(1, self.placement.current_tokens[home].get(wf, 0))
        fraction = min(1.0, overflow / size)
        saved = 0.0
        for other, footprint in self.placement.current_tokens[home].items():
            if other == wf or (other in self.moving and self.moving[other][0] == home):
                continue
            n = max(1, footprint - self.router.last_output.get(other, 1))
            saved += max(0.0, self.router.profiles.service(home, n, 0, 1) -
                         self.router.profiles.service(home, n, n, 1))
        return fraction * saved

    def score(self, dev, wf, n, output, after_s=0, cached=None):
        own = self.router._score(dev, wf, n, output, after_s=after_s, cached=cached)
        cache = self.router.cached(dev, wf, n) if cached is None else cached
        service = self.router.profiles.service(dev, n, cache, output)
        return own + self.placement.slope[dev] * service * self.return_load(dev, wf, after_s, service)

    def enter_gap(self, wf):
        own = self.router.gap_history.get(wf)
        history = own if own and own.count >= 2 else self.router.shared_gaps
        gap = history.predict(self.config.gap_estimate_s, self.config.gap_uncertainty)
        average = history.mean if history.count else self.config.gap_estimate_s
        spread = max(math.sqrt(history.variance), 0.25 * average, 1e-6)
        self.returns[wf] = (time.monotonic() + average, spread)
        return gap

    def plan(self, wf, known, gap):
        router = self.router
        home = self.home[wf]
        output = router.last_output.get(wf, self.config.output_tokens)
        n = known + round(self.growth.get(wf, self.shared_growth))
        size = self.project(wf, known, output)
        urgent = self.actual_pressure(home) > 1
        stay = self.score(home, wf, n, output, gap)
        credit = self.relief_credit(wf, home) if urgent else 0.0
        alternatives = [d for d in self.devices if d != home and
            time.monotonic() >= router.backend_failed_until[d] and self.fits(d, size, wf)]
        best = None
        rejected = []
        for dev in alternatives:
            balance = self.workflows(home) - (self.workflows(dev) + 1) >= self.config.kv_balance_margin
            if not urgent and not balance and self.pressure(home) <= 1:
                rejected.append('balanced_enough')
                continue
            cached = router.cached(dev, wf, known)
            cold = self.score(dev, wf, n, output, gap)
            available = router.foreground_uncached_tokens * self.config.prewarm_token_ratio - router.prewarm_charged_tokens
            copies_allowed = (not self.config.kv_cold_moves and
                len(router.prewarms) < min(self.config.max_prewarms, self.config.kv_max_prewarms) and
                router.inflight[dev] <= self.config.background_max_inflight and
                time.monotonic() >= router.prewarm_blocked_until[dev])
            lengths = {known}
            minimum = router.profiles.devices[dev]['points'][0]['prompt_tokens']
            if self.config.partial_prewarm:
                lengths.update(int(p['prompt_tokens']) for p in router.profiles.devices[dev]['points']
                               if p['prompt_tokens'] < known)
                lengths.update(int(cached + (known - cached) * f) for f in (0.25, 0.5, 0.75))
            options = [(cold, 0, 0.0)] if urgent else []
            if cached >= known:
                options.append((cold, 0, 0.0))
            for length in sorted(lengths):
                block = self.placement.blocks[dev]
                length = min(known, length // block * block)
                if length < minimum:
                    continue
                work = max(0, length - cached)
                if not copies_allowed or work <= 0 or work > available:
                    continue
                rebuild = router._cost(dev, wf, length, 1) + self.error_s[dev]
                if rebuild > min(gap, self.config.prewarm_timeout_s):
                    continue
                penalty = self.config.prewarm_work_weight * router.profiles.service(dev, length, min(cached, length), 1)
                penalty += (1 - router.prewarm_usefulness[dev]) * max(0.0,
                    router.profiles.service(dev, length, min(cached, length), 1) -
                    router.profiles.service(dev, length, length, 1))
                penalty += self.config.background_interference_weight * self.placement.interference(
                    dev, router.pending_service[dev], router.pending[dev], rebuild)
                score = self.score(dev, wf, n, output, gap, cached=max(cached, length)) + penalty
                options.append((score, length, rebuild))
            if not options:
                rejected.append('no_feasible_copy')
                continue
            score, length, rebuild = min(options)
            margin = self.config.margin_s + max(self.config.migration_min_s,
                self.config.migration_relative_gain * stay)
            margin += max(self.error_s[home], self.error_s[dev])
            if stay + credit - score <= margin:
                rejected.append('no_predicted_saving')
                continue
            proposal = (score, self.prefer.index(dev), dev, length, rebuild)
            if best is None or proposal < best:
                best = proposal
        if best is None:
            return None, {'reason': rejected[0] if rejected else 'no_destination_room',
                'gap_estimate_s': gap, 'urgent': urgent, 'stay_score_s': stay}
        score, _, target, length, rebuild = best
        return target, {'reason': 'hybrid_relieve' if urgent else 'hybrid_balance',
            'gap_estimate_s': gap, 'urgent': urgent, 'stay_score_s': stay, 'move_score_s': score,
            'relief_credit_s': credit, 'predicted_saving_s': stay + credit - score,
            'prewarm_tokens': length, 'prewarm_estimate_s': rebuild}

    def release(self, wf):
        self.returns.pop(wf, None)
        super().release(wf)

    def snapshot(self):
        return {dev: {**row, 'known_tokens': self.placement.current_used(dev),
            'returning_workflows': sum(self.home.get(wf) == dev for wf in self.returns),
            'prediction_error_s': self.error_s[dev]}
            for dev, row in super().snapshot().items()}


async def tool_gap(router, wf, step, prompt, duration_s):
    """A tool wait with one budgeted, history-only migration proposal."""
    kv = router.kv
    started = time.monotonic()
    task, target, previous = None, None, None
    completed, interrupted = False, False
    home = kv.home[wf]
    gap = kv.enter_gap(wf)
    decision = {'reason': 'zero_gap', 'gap_estimate_s': gap}
    if duration_s > 0:
        target, decision = kv.plan(wf, len(prompt), gap)
    router.event(kind='gap_decision', wf_id=wf, step=step, oracle=False,
        home=home, target=target, kv=kv.snapshot(), **decision)
    if target is not None:
        length = decision['prewarm_tokens']
        previous = router._lease(target, wf, max(1, length), 1,
            forecast=router._footprint(target, wf, len(prompt), router.last_output[wf]))
        kv.begin_move(wf, target, 'relieve' if decision['urgent'] else 'balance')
        if length:
            uncached = max(0, length - router.cached(target, wf, length))
            router.prewarm_charged_tokens += uncached

            async def rebuild():
                nonlocal completed
                try:
                    await asyncio.wait_for(router._request(target, wf, step, prompt[:length], 1,
                        'prewarm', charged_uncached_tokens=uncached, partial=length < len(prompt)),
                        timeout=router.config.prewarm_timeout_s)
                    completed = True
                except asyncio.CancelledError:
                    raise
                except Exception as error:
                    router.event(kind='prewarm_failure', wf_id=wf, step=step, dev=target,
                        error=f'{type(error).__name__}: {error}'[:500])
                finally:
                    if not completed:
                        router.prewarm_blocked_until[target] = time.monotonic() + router.config.prewarm_failure_cooldown_s

            task = asyncio.create_task(rebuild())
            router.prewarms.add(task)
            task.add_done_callback(router.prewarms.discard)
        else:
            completed = router.cached(target, wf, len(prompt)) >= len(prompt)
    try:
        await asyncio.sleep(max(0, duration_s))
    except BaseException:
        interrupted = True
        raise
    finally:
        if task is not None:
            if not task.done():
                task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            router.prewarms.discard(task)
        kv.returns.pop(wf, None)
        if target is not None:
            healthy = time.monotonic() >= router.backend_failed_until[target]
            output = router.last_output[wf]
            n = len(prompt) + round(kv.growth.get(wf, kv.shared_growth))
            source_score, target_score = kv.score(home, wf, n, output), kv.score(target, wf, n, output)
            force = (decision['urgent'] and kv.actual_pressure(home, except_move=wf) > 1 and
                target_score + router.config.margin_s < source_score + kv.relief_credit(wf, home))
            useful = completed and target_score + router.config.margin_s < source_score
            room = kv.fits(target, kv.project(wf, len(prompt), output), exclude=wf)
            keep = not interrupted and healthy and room and (force or useful)
            if keep:
                router.home[wf] = target
                router._lease(target, wf, len(prompt), output, commit=True)
            else:
                router.placement.rollback(target, wf, previous)
                kv.moving.pop(wf, None)
                kv.home[wf] = home
            router.event(kind='gap_resolution', wf_id=wf, step=step, target=target,
                committed=keep, completed=completed, urgent=force)
        observed = time.monotonic() - started
        # Importing here avoids a router-module dependency in the policy class.
        if __package__:
            from .prediction import GapHistory
        else:
            from prediction import GapHistory
        router.gap_history.setdefault(wf, GapHistory()).observe(observed)
        router.shared_gaps.observe(observed)
