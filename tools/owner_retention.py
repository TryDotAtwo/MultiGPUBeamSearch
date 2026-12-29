"""Choose the next disposition of an already paid, prepared GPU workspace.

All costs below are *future* deltas from releasing now. A common search,
its output, and equal recompilation or warm-up work cancel. A caller with
different workloads supplies their full incremental costs. A job boundary
does not imply an end of compatible work.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
import math
from statistics import fmean


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("expected a nonnegative finite measurement")
    return value


@dataclass(frozen=True)
class Cost:
    seconds: float
    usd: float

    def __post_init__(self):
        _number(self.seconds)
        _number(self.usd)

    @classmethod
    def activation(cls, *, queue, transfer, setup, build, warmup, hourly, transfer_usd,
                   queue_hourly=0):
        """Queue has its own tariff. Do not charge it a GPU unless billed."""
        work = sum(map(_number, (transfer, setup, build, warmup)))
        return cls(_number(queue) + work, _number(transfer_usd) +
                   (_number(queue_hourly) * queue + _number(hourly) * work) / 3600)

    @classmethod
    def mean(cls, samples):
        samples = tuple(samples)
        return cls(fmean(x.seconds for x in samples), fmean(x.usd for x in samples))


@dataclass(frozen=True)
class Gap:
    # Clock starts at usable results. None establishes absence only
    # through observed_until, even if the worker was released earlier.
    regime: str
    next_seconds: float | None
    observed_until: float

    def __post_init__(self):
        if not self.regime:
            raise ValueError("missing compatibility scope")
        _number(self.observed_until)
        if self.next_seconds is not None and _number(self.next_seconds) > self.observed_until:
            raise ValueError("future arrival supplied to the decision")


@dataclass(frozen=True)
class Restore:
    # Costs include queue, startup, restaging and disk while waiting.
    # A failed restart additionally needs the entire cold path.
    successful: tuple[Cost, ...]
    failed: tuple[Cost, ...]

    def prediction(self, cold: Cost):
        if not self.successful or not self.failed:
            return None
        p = _event(len(self.successful), len(self.failed))
        success, fail = Cost.mean(self.successful), Cost.mean(self.failed)
        return Cost(p * success.seconds + (1 - p) * (fail.seconds + cold.seconds),
                    p * success.usd + (1 - p) * (fail.usd + cold.usd))


def _event(yes, no):
    # The Bernoulli Fisher information is 1/(p*(1-p)). Its invariant
    # Jeffreys measure normalizes to Beta(1/2,1/2). The posterior predictive
    # allocates mass to non-return even after an uninterrupted series.
    return (yes + 0.5) / (yes + no + 1)


def _support(history, regime, elapsed, horizon, ready, earliest):
    """Yield deadline, predictive return probability and expected paid time."""
    if ready:
        yield 0.0, 1.0, 0.0
        return
    arrivals, censored = [], []
    for gap in history:
        if gap.regime != regime:
            continue
        if gap.next_seconds is None:
            censored.append(gap.observed_until)
        else:
            arrivals.append(gap.next_seconds)
    arrivals.sort()
    censored.sort()

    # Fit one CDF on the original gap clock. Later known arrivals are
    # misses. A censored observation is a miss only through its exposure.
    # The numerator increases and the denominator cannot increase.
    # If a dependency is pending, max(T, dependency) moves all early
    # arrivals to its completion. Their absence until then is uninformative.
    ruled_out = 0.0
    forecast = {}
    for when in sorted(set(arrivals)):
        deadline = max(earliest, when - elapsed)
        if deadline > horizon:
            break
        yes = bisect_right(arrivals, when)
        missed = len(arrivals) - yes + len(censored) - bisect_left(censored, when)
        cdf = _event(yes, missed)
        if deadline <= 0:
            ruled_out = cdf
        else:
            forecast[deadline] = cdf

    previous = event = paid = 0.0
    for deadline, cdf in forecast.items():
        # Condition exactly once on no request by the current review.
        # Re-fitting a fresh prior on the truncated sample would invent
        # another chance of a return each time the controller woke up.
        paid += (deadline - previous) * (1 - event)
        previous = deadline
        event = (cdf - ruled_out) / (1 - ruled_out)
        yield deadline, event, paid


def _row(action, seconds, hourly, event, paid, cold, resume, budget):
    idle = hourly * paid / 3600
    saving = event * (cold.usd - resume.usd) - idle
    latency = event * (cold.seconds - resume.seconds)
    return dict(action=action, through_seconds=seconds, return_probability=event,
                expected_holding_seconds=paid, expected_holding_usd=idle,
                no_return_cost_usd=seconds * hourly / 3600, expected_saved_usd=saving,
                expected_saved_seconds=latency,
                affordable=seconds * hourly / 3600 <= budget,
                break_even_if_due_at_deadline=(seconds * hourly / 3600 /
                    (cold.usd - resume.usd) if cold.usd > resume.usd else None))


def _review_policy(support, options, cold, budget):
    """Price what we will actually do when the next predicted return is missed.

    A run can later stop or release. A stopped host can only wait for a
    request or release. The budget must cover the entire no-return path.
    Use the same joint improvement criterion at each future review.
    """
    def choose(*rows):
        eligible = (r for r in rows if r and r["affordable"]
                    and r["expected_saved_usd"] >= 0 and r["expected_saved_seconds"] >= 0
                    and (r["expected_saved_seconds"] or r["expected_saved_usd"]))
        return max(eligible, key=lambda r: (r["expected_saved_seconds"],
                    r["expected_saved_usd"], -r["through_seconds"]), default=None)

    # Values are conditional on reaching the start of this interval.
    def extend(action, i, future, available):
        hourly, resume = options[action]
        end, event, _ = support[i]
        start, prior = support[i-1][:2] if i else (0.0, 0.0)
        chance = (event - prior) / (1 - prior)
        row = _row(action, end - start, hourly, chance, end - start,
                   cold, resume, available)
        if future:
            for key in ("return_probability", "expected_holding_seconds",
                        "expected_holding_usd", "expected_saved_usd", "expected_saved_seconds"):
                row[key] += (1 - chance) * future[key]
            row["no_return_cost_usd"] += future["no_return_cost_usd"]
            row["through_seconds"] += future["through_seconds"]
            row["affordable"] = row["no_return_cost_usd"] <= available
            if action != future["action"]:
                row["stop_after"] = end - start
            elif "stop_after" in future:
                row["stop_after"] = end - start + future["stop_after"]
            # For a return at the deadline, pay the final mode's activation.
            delta = cold.usd - options["stop" if "stop_after" in row else action][1].usd
            row["break_even_if_due_at_deadline"] = (
                row["no_return_cost_usd"] / delta if delta > 0 else None)
        return row

    times = [s[0] for s in support]
    active = options.get("run")
    # A switch after a longer running prefix may leave room for less disk
    # time. Group equal last fundable indices. In the live controller the
    # hard horizon already accounts for the larger tariff, giving one group.
    stopped = {}
    best = None
    for i in reversed(range(len(times))):
        start = times[i-1] if i else 0.0
        available = budget - start * active[0] / 3600 if active else budget
        if available < 0:
            best = None
            continue
        run = extend("run", i, best, available) if active else None
        hold = None
        if "stop" in options:
            rate = options["stop"][0]
            limit = start + available * 3600 / rate if rate else times[-1]
            last = bisect_right(times, limit) - 1
            if last >= i:
                # Once stopped, choose from the same shorter suffix
                # regardless of when the transition was originally made.
                j, hold = stopped.get(last, (last + 1, None))
                for step in reversed(range(i, j)):
                    hold = choose(extend("stop", step, hold, math.inf))
                stopped[last] = i, hold
                if hold and hold["no_return_cost_usd"] > available:
                    hold = None
        best = choose(run, hold)
    return best


def decide(*, regime: str, history: tuple[Gap, ...], cold: Cost, attach: Cost,
           running_hourly: float, remaining_usd: float, horizon: float,
           elapsed: float = 0.0, ready: bool = False, finished: bool = False,
           stopped_hourly: float | None = None, restore: Restore | None = None,
           earliest: float = 0.0, suspended: bool = False):
    """Compare dispatch now, keep warm, suspend and release.

    horizon and remaining_usd exclude the priced work, storage liabilities
    and exit time. They cap waiting even when no next task arrives. A
    running controller re-enters this function on new evidence, not with
    the clock reset. A ready task is an actual request, not a prediction.
    """
    for amount in (running_hourly, remaining_usd, horizon, elapsed, earliest):
        _number(amount)
    if stopped_hourly is not None:
        _number(stopped_hourly)
    if not regime or ready and finished:
        raise ValueError("inconsistent lease state")
    options = {} if suspended else {"run": (running_hourly, attach)}
    delays = {"run": cold.seconds - attach.seconds}
    unavailable = {}
    if stopped_hourly is None:
        unavailable["stop"] = "missing stopped-disk quote"
    elif restore is None or (resume := restore.prediction(cold)) is None:
        unavailable["stop"] = "unpriced restart success or queue failure"
    elif not ready:
        options["stop"] = (stopped_hourly, resume)
        delays["stop"] = cold.seconds - resume.seconds
    impacts = {}
    for action, (hourly, cost) in options.items():
        delta = cold.usd - cost.usd
        impacts[action] = dict(net_per_return_usd=delta,
            max_idle_if_certain_seconds=max(0, delta) * 3600 / hourly if hourly else None,
            seconds_per_return=delays[action])
    if "stop" in unavailable:
        # Even a free, instantaneous restart cannot save more than a
        # cold activation. No guessed availability or stopped-disk tariff.
        impacts["stop"] = dict(availability_bounds=[0, 1],
            max_idle_if_certain_seconds=(cold.usd * 3600 / stopped_hourly if stopped_hourly else None),
            max_stopped_hourly_if_certain=(cold.usd * 3600 / horizon if horizon else None),
            needed_availability_at_deadline=(stopped_hourly * horizon / (3600 * cold.usd)
                if stopped_hourly is not None and cold.usd else None))
    response = dict(action="release", through_seconds=0.0, comparisons=[],
                    break_even=impacts, unavailable=unavailable)
    if finished:
        return dict(response, reason="completed series")
    if not ready and (earliest > horizon or horizon == 0 or remaining_usd == 0):
        return dict(response, reason="no affordable compatible window")
    support = list(_support(history, regime, elapsed, horizon, ready, earliest))
    if not support:
        return dict(response, reason="no applicable return timing",
                    probability_bounds=[0, 1])
    # Between two arrival times the receipts predict no additional work.
    # Any later action in that interval can only add holding charges.
    for action, (hourly, cost) in options.items():
        for deadline, probability, paid in support:
            response["comparisons"].append(_row(
                action, deadline, hourly, probability, paid, cold, cost, remaining_usd))
    # Comparisons describe fixed deadlines. The actual return may be
    # preceded by one or more reviews, each able to release the host.
    response["review_after"] = support[0][0]
    winner = _review_policy(support, options, cold, remaining_usd)
    if not winner:
        return dict(response, reason="no affordable joint improvement")
    return dict(response, action=winner["action"], through_seconds=winner["through_seconds"],
                selected=winner, reason="ready" if ready else "positive forecast")


def transition(evidence, *, now, original_deadline, started, budget, reserved,
               hourly, idle_since, staged=False, finished=False, suspended=False):
    """Reprice a live lease from the original deadline and remaining liability.

    The caller reserves upload, disk and teardown plus the time needed to
    complete an observation. A later job never resets the lease clock.
    """
    for value in (now, original_deadline, started, budget, reserved, hourly, idle_since):
        _number(value)
    if not started <= idle_since <= now or not hourly:
        raise ValueError("invalid lease clock or rate")
    # Charge the full running rate since allocation even across pauses.
    # The stopped tariff may be higher, so use the larger while applicable.
    disk = evidence.get("stopped_hourly")
    rate = max(_number(disk), hourly) if disk is not None else hourly
    remaining = budget - reserved - rate * (now - started) / 3600
    connection = _number(evidence.get("connection_seconds", 0.0))
    work = _number(evidence["remaining_work_seconds"]) + connection
    horizon = min(original_deadline - now, remaining * 3600 / rate) - work
    # Opening a new control connection requires a strictly positive
    # window even if we do not yet have a duration sample. Use the last
    # representable time strictly inside the boundary, not a fixed margin.
    if not connection and horizon > 0:
        horizon = math.nextafter(horizon, 0.0)
    if horizon <= 0 or finished:
        return dict(action="release", through_seconds=0, until=now,
                    reason="series finished" if finished else "session bound")
    restore = evidence.get("restore")
    if restore:
        restore = Restore(*(tuple(Cost(**c) for c in restore[k]) for k in ("successful", "failed")))
    decision = decide(regime=evidence["regime"],
        history=tuple(Gap(**row) for row in evidence["gaps"]), cold=Cost(**evidence["cold"]),
        attach=Cost(**evidence["attach"]), running_hourly=hourly, stopped_hourly=disk,
        restore=restore, elapsed=now - idle_since, horizon=horizon,
        remaining_usd=remaining - rate * work / 3600, ready=staged, suspended=suspended,
        earliest=max(0, evidence.get("ready_not_before", now) - now))
    decision["until"] = min(original_deadline, now + decision["through_seconds"])
    decision["review_at"] = min(decision["until"], now + decision.get("review_after", 0))
    return decision


def forecast(records, *, regime, environment, build=None):
    """Construct predictions only from earlier compatible completed records.

    A source change still permits reuse of the CUDA distribution. Credit
    build time only for a known, already resident binary key. Distinct
    observation directories deliberately pay fresh calibration warm-ups.
    """
    setups, builds, gaps = [], [], []
    for r in records:
        if r.get("environment") != environment or r.get("regime") != regime:
            continue
        sample = r.get("cold")
        if sample is not None:
            setups.append(Cost(sample["setup_seconds"], sample["setup_usd"]))
        # A linked revision may compile without another provisioning.
        # Incompatible keys are not zero-duration samples of this build.
        if build and r.get("build_key") == build:
            measured = r.get("build", sample)
            if measured is not None:
                builds.append(Cost(measured["build_seconds"], measured["build_usd"]))
        if r.get("observed_until") is not None and not r.get("ready_at_first_check"):
            gaps.append(Gap(regime, r.get("next_seconds"), r["observed_until"]))
    if not setups:
        return None, gaps
    setup = Cost.mean(setups)
    if not builds:
        return setup, gaps
    compile_cost = Cost.mean(builds)
    return Cost(setup.seconds + compile_cost.seconds, setup.usd + compile_cost.usd), gaps
