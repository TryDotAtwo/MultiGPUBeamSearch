"""Price optional full-step measurements. Only calibration_stats chooses a runner."""
from __future__ import annotations

from math import exp, fsum, isfinite, log
import time

from .calibration_stats import MIN_IMPROVEMENT, estimate, select


POLICY = "bayesian-full-step-v2"
_DIRECTIONS = (-1, 0, 1)  # reversed, unresolved, aligned with service work
# Multinomial Jeffreys reference measure. A *cohort*, never an individual
# rank or depth in that cohort, supplies one categorical observation.
_HALF = 1 / 2


def full_step_limit(width, moves, depth):
    """Upper bound for a single root. Duplicates and early solves only reduce it."""
    if moves <= 1 and width > 1:
        return 0
    parents = 1
    while parents < width and depth > 0:
        parents *= moves
        depth -= 1
    return max(0, depth)


def _proxy(row):
    value = row["estimate"]["service_work_seconds"]
    if not isfinite(value) or value <= 0:
        raise ValueError("invalid component service time")
    return log(value)


class FullStepSelector:
    """One-step pilot pricing within one fixed input, K, scorer and rank set.

    The posterior predicts a comparison direction, not numerical correctness
    or a probability that a particular unmeasured runner will win.
    """

    def __init__(self, width, moves, depth):
        self.width = width
        self.limit = full_step_limit(width, moves, depth)
        self.counts = [0, 0, 0]
        self.effects = []
        self.overhead = 0.
        self.trace = dict(policy=POLICY, full_step_limit=self.limit,
                          directions=_DIRECTIONS, prior=self.weights,
                          observations=[], decisions=[])

    @property
    def weights(self):
        total = sum(self.counts) + len(self.counts) * _HALF
        return tuple((v + _HALF) / total for v in self.counts)

    def observe(self, row, measured, wall):
        name = row["name"]
        if not isfinite(wall) or wall < 0:
            raise ValueError("invalid pilot wall time")
        try:
            timing = estimate(name, measured)
        except ValueError:
            if name == "baseline":
                raise
            return  # No likelihood from a rejected cohort.
        cohort = [r for r in measured if r.profile == name]
        world = len(cohort[0].seconds_by_rank)
        if cohort[0].parents != self.width or world != getattr(self, 'world', world):
            raise ValueError("full-step workload changed")
        seconds = timing.median * self.width
        # NativePipelineProbe launches one warmup plus the recorded steps.
        launches = 1 + timing.repeats
        direction = None
        if name == "baseline":
            self.anchor, self.seconds = _proxy(row), seconds
            self.reference, self.world, self.launches = timing, world, launches
        else:
            if launches != self.launches:
                raise ValueError("full-step repeat count changed")
            x = _proxy(row) - self.anchor
            if x:
                faster = timing.high < self.reference.low * (1 - MIN_IMPROVEMENT)
                slower = self.reference.high < timing.low * (1 - MIN_IMPROVEMENT)
                direction = (int(slower) - int(faster)) * (1 if x > 0 else -1)
                self.counts[direction + 1] += 1
                # Keep the observed effect size instead of fitting an arbitrary
                # time spread or projecting a tiny service difference to infinity.
                self.effects.append((direction, abs(log(seconds) - log(self.seconds))))
        self.overhead = max(self.overhead, wall - launches * seconds)
        self.trace["observations"].append(dict(name=name, seconds=seconds,
            wall_seconds=wall, observed_direction=direction, launches=launches,
            posterior=self.weights))

    def _price(self, row, best, remaining):
        x = _proxy(row) - self.anchor
        sign = (x > 0) - (x < 0)
        # Before observations, compare proportional service, overlap, and
        # reciprocal reversal symmetrically. Each accepted direction contributes
        # its measured log effect. No truncation of adverse service ratios.
        scenarios = [(_HALF, direction * x) for direction in _DIRECTIONS]
        scenarios += [(1., direction * sign * size) for direction, size in self.effects]
        total = fsum(p for p, _ in scenarios)
        upper_log = log(self.seconds) + max(y for _, y in scenarios)
        if remaining <= self.overhead or upper_log > log(remaining - self.overhead) - log(self.launches):
            return dict(name=row["name"], fits=False, net_seconds_at_limit=None,
                        reason="largest_scenario_exceeds_remaining_time")
        times = [(p / total, exp(log(self.seconds) + y)) for p, y in scenarios]
        saving = fsum(p * (best - t) for p, t in times if t < (1 - MIN_IMPROVEMENT) * best)
        cost = self.overhead + self.launches * fsum(p * t for p, t in times)
        upper = self.overhead + self.launches * max(t for _, t in times)
        return dict(name=row["name"], expected_probe_seconds=cost,
                    max_scenario_seconds=upper, fits=upper <= remaining,
                    expected_saving_per_step=saving,
                    break_even_full_steps=cost / saving if saving > 0 else None,
                    net_seconds_at_limit=self.limit * saving - cost)

    def optional(self, rows, samples, deadline):
        """Resume after the caller has observed the preceding launch, if valid."""
        pending = {r["name"]: r for r in rows}
        while pending:
            winner, _ = select(samples, baseline="baseline")
            remaining = max(0., deadline - time.monotonic())
            prices = [self._price(r, winner.median * self.width, remaining)
                      for r in pending.values()]
            affordable = [p for p in prices if p["fits"] and p["net_seconds_at_limit"] > 0]
            choice = max(affordable, key=lambda p: (p["net_seconds_at_limit"],
                         -_proxy(pending[p["name"]])), default=None)
            self.trace["decisions"].append(dict(leader=winner.profile,
                remaining_seconds=remaining, candidates=prices,
                probe=choice["name"] if choice else None))
            if choice is None:
                blocked = self.limit > 0 and any(not p["fits"] for p in prices)
                self.trace["stop_reason"] = "time_budget" if blocked else "no_profitable_probe"
                return
            yield pending.pop(choice["name"])
