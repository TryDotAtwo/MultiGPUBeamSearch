"""Price optional full-step measurements. Only calibration_stats chooses a runner."""
from __future__ import annotations

from math import exp, fsum, isfinite, log
import time

from .calibration_stats import estimate, select
from .forward_work import WorkHistory


POLICY = "bayesian-full-step-v3"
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

    def __init__(self, width, moves, depth, *, history=None, range_trials=False):
        self.width = width
        self.moves, self.depth = moves, depth
        self.limit = full_step_limit(width, moves, depth)
        evidence = history or WorkHistory()
        try:
            self.expected = evidence.forecast(self.limit)
        except ValueError:
            evidence = WorkHistory()
            self.expected = evidence.forecast(self.limit)
        self.history = evidence
        self.counts = [0, 0, 0]
        self.effects = []
        # A stopped pilot reveals a non-win and a transaction price. Its
        # median and its direction relative to the proxy are unobserved.
        # Group comparisons by proxy sign from the outset, so we never
        # have to impute an opposite-direction outcome from a censored loss.
        self.trials = {} if range_trials else None
        self.overhead = 0.
        self.pending_reference = None
        self.refresh_failed = False
        self.trace = dict(policy=POLICY, full_step_limit=self.limit,
                          expected_full_steps=self.expected, prior_calls=evidence.completed,
                          prior_positive_calls=evidence.positive, prior_full_steps=evidence.full_layers,
                          directions=_DIRECTIONS, prior=self.weights,
                          observations=[], decisions=[])

    @property
    def weights(self):
        total = sum(self.counts) + len(self.counts) * _HALF
        return tuple((v + _HALF) / total for v in self.counts)

    def _record(self, x, high, wall):
        sign = (x > 0) - (x < 0)
        self.trials.setdefault(sign, []).append((high, wall))
        return sign

    def exclude(self, row, evidence, wall):
        if self.trials is None or not isfinite(wall) or wall < 0 or self.pending_reference:
            raise ValueError("invalid excluded pilot")
        sign = self._record(_proxy(row) - self.anchor, None, wall)
        self.trace.setdefault("excluded", []).append(dict(name=row["name"], wall_seconds=wall,
            proxy_sign=sign, **evidence))

    def observe(self, row, measured, wall, *, service_known=True):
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
            self.anchor = _proxy(row) if service_known else None
            self.seconds = seconds
            self.reference, self.world, self.launches = timing, world, launches
        else:
            if launches != self.launches:
                raise ValueError("full-step repeat count changed")
            x = _proxy(row) - self.anchor if service_known else None
            if self.trials is not None and x is not None:
                self._record(x, timing.high * self.width, wall)
            elif x:
                faster = timing.high < self.reference.low
                slower = self.reference.high < timing.low
                direction = (int(slower) - int(faster)) * (1 if x > 0 else -1)
                self.counts[direction + 1] += 1
                # Keep the observed effect size instead of fitting an arbitrary
                # time spread or projecting a tiny service difference to infinity.
                self.effects.append((direction, abs(log(seconds) - log(self.seconds))))
        self.overhead = max(self.overhead, wall - launches * seconds)
        self.high_ratio = max(getattr(self, "high_ratio", 1.), timing.high / timing.median)
        self.trace["observations"].append(dict(name=name, seconds=seconds,
            wall_seconds=wall, observed_direction=direction, launches=launches,
            posterior=self.weights if self.trials is None else None))

    def defer_reference(self, wall, refresh):
        """A prior control can screen proposals. A switch needs a live comparison."""
        # Reserve the observed transaction, including growth and the warmup.
        reserve = max(wall, self.overhead + self.launches * self.reference.high * self.width)
        self.pending_reference = (wall, reserve, refresh)
        self.trace["reference_source"] = "prior_full_cohort"

    def renew(self, samples, deadline):
        """Run once before the first profitable full comparison, then reprice it."""
        _, reserve, refresh = self.pending_reference
        try:
            row, cohort, wall = refresh(min(reserve, deadline - time.monotonic()))
            self.observe(row, cohort, wall)
        except (ValueError, TimeoutError):
            self.refresh_failed = True
            self.trace["stop_reason"] = "reference_refresh_failed"
            return False
        samples[:] = cohort
        self.pending_reference = None
        self.trace["reference_source"] = "refreshed_for_comparison"
        return True

    def _price(self, row, incumbent, remaining):
        x = _proxy(row) - self.anchor
        sign = (x > 0) - (x < 0)
        # Before observations, compare proportional service, overlap, and
        # reciprocal reversal symmetrically. Each accepted direction contributes
        # its measured log effect. No truncation of adverse service ratios.
        scenarios = [(_HALF, direction * x) for direction in _DIRECTIONS]
        scenarios += [(1., direction * sign * size) for direction, size in self.effects]
        total = fsum(p for p, _ in scenarios)
        price = self.price_scenarios(row["name"], incumbent, remaining,
                                     [(p / total, y) for p, y in scenarios], self.seconds)
        if self.trials is not None and price["fits"]:
            self._condition(price, self.trials.get(sign, ()), total, incumbent, remaining)
        return price

    def _condition(self, price, trials, mass, incumbent, remaining):
        """Posterior predictive utility using observed prices, including early stops.

        Start with the three Jeffreys cells above. Each comparison adds
        one observation of the switching outcome and the price actually
        paid. Aggregating the two non-winning outcomes avoids assigning a
        fictitious adverse direction or effect size to a short prefix.
        """
        if not trials:
            return
        assert self.pending_reference is None
        upper = max(price["max_scenario_seconds"], max(w for _, w in trials))
        low = incumbent.low * self.width
        gaps = [low-high for high, _ in trials if high is not None and high < low]
        denominator = mass + len(trials)
        saving = (mass * price["expected_saving_per_step"] + fsum(gaps)) / denominator
        cost = (mass * price["expected_probe_seconds"] + fsum(w for _, w in trials)) / denominator
        probability = (mass * price["separated_mass"] + len(gaps)) / denominator
        gross = None if self.expected is None else self.expected * saving
        price.update(observed_comparisons=len(trials), separated_mass=probability,
            expected_saving_per_step=saving, expected_probe_seconds=cost,
            max_scenario_seconds=upper, fits=upper <= remaining,
            trial_seconds=min(remaining, max(upper, gross or 0.)),
            net_expected_seconds=None if gross is None else gross-cost,
            break_even_full_steps=cost/saving if saving > 0 else None,
            net_seconds_at_limit=self.limit*saving-cost)

    def price_scenarios(self, name, incumbent, remaining, scenarios, anchor):
        """Pool outcomes by the observation that permits switching.

        Predicted timing bands reuse the widest relative upper half-band seen
        on this request. Only trials whose projected interval clears the
        incumbent's lower endpoint earn credit, at the gap between endpoints.
        The measured selector decides again after the real cohort arrives.
        """
        # With a stored control, the first comparison pays for both cohorts.
        charge, reserve = self.pending_reference[:2] if self.pending_reference else (0., 0.)
        remaining -= reserve
        if self.refresh_failed:
            return dict(name=name, fits=False, net_seconds_at_limit=None,
                        net_expected_seconds=None, reason="reference_refresh_failed")
        upper_log = log(anchor) + max(y for _, y in scenarios) + log(self.high_ratio)
        if remaining <= self.overhead or upper_log > log(remaining - self.overhead) - log(self.launches):
            return dict(name=name, fits=False, net_seconds_at_limit=None,
                        net_expected_seconds=None, reason="largest_scenario_exceeds_remaining_time")
        times = [(p, exp(log(anchor) + y)) for p, y in scenarios]
        low = incumbent.low * self.width
        eligible = [(p, low - t * self.high_ratio) for p, t in times if t * self.high_ratio < low]
        probability = fsum(p for p, _ in eligible)
        saving = fsum(p * gap for p, gap in eligible)
        cost = charge + self.overhead + self.launches * fsum(p * t for p, t in times)
        upper = self.overhead + self.launches * max(t for _, t in times) * self.high_ratio
        net = None if self.expected is None else self.expected * saving - cost
        # A watchdog should not censor a scenario that was just priced.
        # Beyond that envelope, allow overruns only up to break-even value.
        gross = (self.expected or 0.) * saving
        return dict(name=name, expected_probe_seconds=cost, max_scenario_seconds=upper + reserve,
                    reference_refresh_seconds=charge,
                    trial_seconds=min(remaining, max(upper, gross)),
                    fits=upper <= remaining, separated_mass=probability,
                    expected_saving_per_step=saving, net_expected_seconds=net,
                    break_even_full_steps=cost / saving if saving > 0 else None,
                    net_seconds_at_limit=self.limit * saving - cost)

    @staticmethod
    def worthwhile(price):
        net = price["net_expected_seconds"]
        return price["fits"] and net is not None and net > 0

    def stop(self, prices):
        if self.limit and any(not p["fits"] for p in prices):
            return "time_budget"
        upper = any((p["net_seconds_at_limit"] or 0) > 0 for p in prices)
        if upper and self.expected is None:
            return "unknown_remaining_work"
        return "no_profitable_probe"

    def optional(self, rows, samples, deadline):
        """Resume after the caller has observed the preceding launch, if valid."""
        pending = {r["name"]: r for r in rows}
        while pending:
            winner, _ = select(samples, baseline="baseline")
            remaining = max(0., deadline - time.monotonic())
            prices = [self._price(r, winner, remaining)
                      for r in pending.values()]
            affordable = [p for p in prices if self.worthwhile(p)]
            choice = max(affordable, key=lambda p: (p["net_expected_seconds"],
                         -_proxy(pending[p["name"]])), default=None)
            self.trace["decisions"].append(dict(leader=winner.profile,
                remaining_seconds=remaining, candidates=prices,
                probe=choice["name"] if choice else None))
            if choice is None:
                self.trace["stop_reason"] = self.stop(prices)
                return
            if self.pending_reference:
                if not self.renew(samples, deadline):
                    return
                continue  # The fresh control can change the ranking or cancel every trial.
            yield dict(pending.pop(choice["name"]), trial_seconds=choice["trial_seconds"])
