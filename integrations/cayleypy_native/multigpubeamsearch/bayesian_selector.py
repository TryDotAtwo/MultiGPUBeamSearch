"""Price optional full-step measurements. Only calibration_stats chooses a runner."""
from __future__ import annotations

from math import exp, fsum, isfinite, log, sqrt
import time

from .calibration_stats import estimate, select


POLICY = "bayesian-full-step-v1"
_SLOPES = (-1, 0, 1)  # reversed, hidden by overlap, proportional
_PRIOR = (1 / 6, 2 / 6, 3 / 6)
_SPREAD = log(1.10)
_RESIDUALS = ((-sqrt(3), 1 / 6), (0, 2 / 3), (sqrt(3), 1 / 6))
_REPEATS = 6  # NativePipelineProbe: one warmup and five timed steps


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
    """A common uncertain relation between component work and full-step time.

    This is one-step lookahead. All observations concern the same admitted K,
    scorer and rank cohort. A new search starts from the prior again.
    """

    def __init__(self, width, moves, depth):
        self.width = width
        self.limit = full_step_limit(width, moves, depth)
        self.log_mass = [log(p) for p in _PRIOR]
        self.weights = _PRIOR
        self.overhead = 0.
        self.trace = dict(policy=POLICY, full_step_limit=self.limit,
                          slopes=_SLOPES, prior=_PRIOR, log_spread=_SPREAD,
                          observations=[], decisions=[])

    def _offset(self, row):
        return max(-log(2), min(log(2), _proxy(row) - self.anchor))

    def observe(self, row, measured, wall):
        name = row["name"]
        try:
            timing = estimate(name, measured)
        except ValueError:
            if name == "baseline":
                raise
            return  # no likelihood from a rejected cohort
        seconds = timing.median * self.width
        self.overhead = max(self.overhead, wall - _REPEATS * seconds)
        if name == "baseline":
            self.anchor, self.seconds = _proxy(row), seconds
        else:
            x, y = self._offset(row), log(seconds) - log(self.seconds)
            # One likelihood per completed cohort. Re-ranking never adds evidence.
            for i, slope in enumerate(_SLOPES):
                self.log_mass[i] -= .5 * ((y - slope * x) / _SPREAD) ** 2
            peak = max(self.log_mass)
            mass = [exp(v - peak) for v in self.log_mass]
            total = fsum(mass)
            self.weights = tuple(v / total for v in mass)
        self.trace["observations"].append(dict(name=name, seconds=seconds,
            wall_seconds=wall, posterior=self.weights))

    def _price(self, row, best, remaining):
        x = self._offset(row)
        # Three-point quadrature for a Gaussian log-time residual. Equal
        # component work need not imply identical behavior under contention.
        scenarios = [(p * q, self.seconds * exp(slope * x + z * _SPREAD))
                     for slope, p in zip(_SLOPES, self.weights)
                     for z, q in _RESIDUALS]
        saving = fsum(p * (best - t) for p, t in scenarios if t < .98 * best)
        cost = self.overhead + _REPEATS * fsum(p * t for p, t in scenarios)
        upper = self.overhead + _REPEATS * max(t for _, t in scenarios)
        return dict(name=row["name"], expected_probe_seconds=cost,
                    max_scenario_seconds=upper, fits=upper <= remaining,
                    net_seconds_at_limit=self.limit * saving - cost)

    def optional(self, rows, samples, deadline):
        """Resume after the caller has observed the preceding launch, if valid."""
        pending = {r["name"]: r for r in rows}
        while pending:
            winner, _ = select(samples, baseline="baseline")
            remaining = max(0., deadline - time.monotonic())
            prices = [self._price(r, winner.median * self.width, remaining)
                      for r in pending.values()]
            profitable = [p for p in prices if p["net_seconds_at_limit"] > 0]
            choice = max((p for p in profitable if p["fits"]),
                         key=lambda p: p["net_seconds_at_limit"], default=None)
            self.trace["decisions"].append(dict(leader=winner.profile,
                remaining_seconds=remaining, candidates=prices,
                probe=choice["name"] if choice else None))
            if choice is None:
                self.trace["stop_reason"] = "time_budget" if profitable else "no_profitable_probe"
                return
            yield pending.pop(choice["name"])
