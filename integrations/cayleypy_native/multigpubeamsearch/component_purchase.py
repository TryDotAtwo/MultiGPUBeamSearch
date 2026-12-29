"""Price component evidence before launching it, including any later full pilot."""
from __future__ import annotations

from contextlib import nullcontext
import math
import time

from .adaptive_profiles import key
from .beam_geometry import geometry
from .calibration_stats import Measurement, estimate, select
from .component_autotune import service_envelope
from .pipeline_profiles import rank_frontier_counts
from .pipeline_probe import trial_window
from . import ring_depth
from .profile_heuristics import job_counts


def _work(shape, env, row_factor, ring_limit):
    outer, slots, shards, lanes, flush, micro = (int(env["BEAM_" + name]) for name in (
        "B_MICRO", "STREAM3_RING_SLOTS", "SHARD_COUNT", "STREAM4_ACTIVE_SORT_SLOTS",
        "STREAM4_BATCH_CANDIDATES", "ENSEMBLE_INFERENCE_MICRO"))
    outer //= row_factor
    bound = geometry(shape.for_profile(outer, env), shards, slots, lanes,
                     physical_ring_limit=ring_limit, flush_floor=flush)
    jobs = job_counts(bound["local_parents"], shape.moves, outer, micro, slots, shards, flush)
    sort = jobs["gross_sort_jobs"]
    waves = math.ceil(sort / min(shards, lanes))
    capacity = bound["physical_shard_capacity"]
    # Job count and volume are alternatives, not simultaneous speedups.
    return ((jobs["stream3_jobs"], waves, jobs["stream3_jobs"], shards),
            (jobs["candidates"], sort * capacity, jobs["candidates"], shards * capacity))


def predictions(shape, center, env, row_factor, ring_limit):
    """Per-launch, masked, and per-item service hypotheses at fixed inference."""
    base = _work(shape, center["environment"], row_factor, ring_limit)
    new = _work(shape, env, row_factor, ring_limit)
    timing = center["estimate"]
    terms = tuple(timing[k] for k in ("stream3_seconds", "stream4_seconds",
                                      "transport_seconds", "union_seconds"))
    def project(old, changed):
        return timing["inference_seconds"] + math.fsum(
            dt * count / previous for dt, count, previous in zip(terms, changed, old))
    return (project(base[0], new[0]), timing["service_work_seconds"], project(base[1], new[1]))


def component_samples(row, moves, inference):
    """Use a complete transaction of rank-coherent component repeats."""
    result = []
    rows = row["rank_measurements"]
    for i in range(len(rows[0]["stream3_seconds"])):
        batch = []
        for rank in rows:
            item = dict(rank)
            for field in ("stream3_seconds", "stream4_group_seconds", "union_seconds"):
                item[field] = [rank[field][i]]
            item["transport"] = [dict(t, seconds=[t["seconds"][i]]) for t in rank["transport"]]
            batch.append(item)
        plan = row["plans"][0]
        value = service_envelope(batch, plan, moves=moves,
            inference_seconds=inference["estimate"]["median"], parent_batch=inference["parent_batch"])
        result.append(Measurement(row["name"], plan["GLOBAL_BEAM_WIDTH_EFFECTIVE"],
                      (value["downstream_service_work_seconds"],), True, True))
    return result


class ComponentPurchase:
    """One optional acquisition at a time, against the current legal incumbent.

    Each component observation is one categorical update. Equal predictions
    cannot distinguish models. Jeffreys weights apply to the three possible
    nearest log-service models, separately from full-step rank reversals.
    """

    def __init__(self, shape, inference, selector, probe, deadline, wall, *, row_factor, ring_limit):
        self.shape, self.inference, self.selector = shape, inference, selector
        self.probe, self.deadline = probe, deadline
        self.factor, self.ring_limit = row_factor, ring_limit
        self.counts = [0, 0, 0]
        self.charge = wall
        self.queue = ring_depth.QueueEvidence()
        self.trace = dict(models=["job_count", "masked", "volume"],
                          baseline_component_seconds=wall, decisions=[], observations=[])

    @property
    def weights(self):
        return tuple((count + .5) / (sum(self.counts) + 1.5) for count in self.counts)

    def observe(self, prediction, measured, elapsed):
        self.charge = max(self.charge, elapsed)
        distances = [abs(math.log(measured) - math.log(t)) for t in prediction]
        i = distances.index(min(distances))
        outcome = i if distances.count(distances[i]) == 1 else None
        if outcome is not None:
            self.counts[outcome] += 1
        self.trace["observations"].append(dict(prediction=prediction, measured=measured,
            wall_seconds=elapsed, outcome=outcome, posterior=self.weights))

    def price(self, name, prediction, incumbent, remaining, *, full):
        forecast = self.selector.expected
        # Admission plus one component launch are part of the baseline wall.
        # Once measured, keep the largest actual all-rank cost of this family.
        cost = self.charge
        if remaining <= cost or not forecast:
            return None
        credits = []
        for service in prediction:
            if full:
                hypothetical = dict(name=name, estimate=dict(service_work_seconds=service))
                receipt = self.selector._price(hypothetical, incumbent, remaining-cost)
                # No credit if the contingent full measurement cannot be
                # purchased under this observable outcome. Its price already
                # includes launch, warmup, repetitions and timing uncertainty.
                net = receipt["net_expected_seconds"] if self.selector.worthwhile(receipt) else 0.
            else:
                # Explicit component-only objective. Frozen inference is the
                # same constant in each arm. Never report this as GPU speed.
                inference = self.inference["estimate"]["median"] * self.shape.requested_beam
                high = max(0., service-inference) * incumbent.high / incumbent.median
                net = forecast * max(0., incumbent.low * self.shape.requested_beam - high)
            credits.append(net)
        gain = math.fsum(w * x for w, x in zip(self.weights, credits))
        return dict(name=name, expected_value_after_observation=gain, component_seconds=cost,
                    trial_seconds=min(remaining, gain),
                    net_expected_seconds=gain-cost, conditional_net=credits)

    def acquire(self, proposals, center, samples, data, *, full):
        if not self.selector.expected:
            self.trace["stop_reason"] = ("unknown_remaining_work" if self.selector.expected is None
                                        else "no_exposed_full_steps")
            return
        pending = {}
        for name, env in proposals:
            predicted = predictions(self.shape, center, env, self.factor, self.ring_limit)
            pending[key(env)] = (name, env, predicted)
        # Only end-to-end trials can observe the effect of queued S1 groups.
        # Compete for the same budget as component acquisitions, using evidence
        # already paid for at this exact shape. Never replay identical timers.
        rings = (ring_depth.proposals(self.shape, center, self.inference, self.ring_limit)
                 if full else {})
        if rings:
            self.trace.setdefault("ring_candidates", []).extend(name for name, _, _ in rings.values())
        admission = self.trace.get("admission_startup_seconds", self.charge)
        while pending or rings:
            incumbent, _ = select(samples, baseline="baseline")
            remaining = max(0., self.deadline-time.monotonic())
            priced = [(self.price(name, predicted, incumbent, remaining, full=full), fingerprint)
                      for fingerprint, (name, _, predicted) in pending.items()]
            priced.extend((self.queue.price(candidate, center, samples, incumbent, self.selector,
                                            remaining, admission), fingerprint)
                          for fingerprint, candidate in rings.items())
            bids = [(price, target) for price, target in priced if price is not None]
            # Execution settings break exact ties. A label is diagnostic only.
            best = min(bids, key=lambda item: (-item[0]["net_expected_seconds"], item[1]), default=None)
            self.trace["decisions"].append(dict(considered=len(pending)+len(rings), posterior=self.weights,
                remaining_seconds=remaining, best=best[0] if best else None))
            if best is None or best[0]["net_expected_seconds"] <= 0:
                self.trace["stop_reason"] = "time_budget" if not bids else "no_profitable_component"
                return
            if best[1] in rings:
                if self.selector.pending_reference:
                    if not self.selector.renew(samples, self.deadline):
                        self.trace["stop_reason"] = "reference_refresh_failed"
                        return
                    continue  # Use the refreshed reference and the remaining budget.
                candidate = rings.pop(best[1])
                name, env, _ = candidate
                started = time.monotonic()
                try:
                    with trial_window(self.probe, best[0]["trial_seconds"]+admission):
                        plans = self.probe.admit(env)
                        row = ring_depth.bind_trial(center, name, env, plans)
                except (ValueError, MemoryError, TimeoutError) as error:
                    data["tested"].append(dict(name=name, rejected=str(error)))
                    self.trace["incomplete_full_grid"] = True
                    continue
                finally:
                    admission = max(admission, time.monotonic()-started)
                    self.trace["admission_startup_seconds"] = admission
                price = self.queue.price(candidate, center, samples, incumbent, self.selector,
                                         self.deadline-time.monotonic(), 0.)
                if price is None or not self.selector.worthwhile(price):
                    self.trace["incomplete_full_grid"] = True
                    continue
                data["tested"].append(row)
                yield dict(row, trial_seconds=price["trial_seconds"])
                if any(s.profile == name for s in samples):
                    self.queue.observe(center, name, samples)
                continue
            name, env, predicted = pending.pop(best[1])
            started = time.monotonic()
            try:
                transaction = getattr(self.probe, "component_transaction", None)
                owner = transaction(env) if transaction else nullcontext()
                with trial_window(self.probe, best[0]["trial_seconds"]), owner:
                    plans = self.probe.admit(env)
                    if rank_frontier_counts(plans) != rank_frontier_counts(center["plans"]):
                        raise ValueError("component proposal changed the requested frontier")
                    rows = self.probe.measure_components(env, plans, move_count=self.shape.moves)
                value = service_envelope(rows, plans[0], moves=self.shape.moves,
                    inference_seconds=self.inference["estimate"]["median"],
                    parent_batch=self.inference["parent_batch"])
                candidate = dict(name=name, environment=env, plans=plans,
                                 rank_measurements=rows, estimate=value)
                cohort = component_samples(candidate, self.shape.moves, self.inference)
                estimate(name, cohort)
            except (ValueError, TimeoutError) as error:
                self.charge = max(self.charge, time.monotonic()-started)
                self.trace["incomplete_components"] = True
                data["tested"].append(dict(name=name, rejected=str(error)))
                continue
            self.observe(predicted, value["service_work_seconds"], time.monotonic()-started)
            data["tested"].append(candidate)
            if not full:
                samples.extend(cohort)
                continue
            # Reprice using the observation, not the best hypothetical branch.
            remaining = max(0., self.deadline - time.monotonic())
            price = self.selector._price(candidate, incumbent, remaining)
            buy = self.selector.worthwhile(price)
            self.selector.trace["decisions"].append(dict(leader=incumbent.profile,
                remaining_seconds=remaining, candidates=[price], probe=name if buy else None))
            if buy and self.selector.pending_reference:
                if not self.selector.renew(samples, self.deadline):
                    self.trace["stop_reason"] = "reference_refresh_failed"
                    return
                incumbent, _ = select(samples, baseline="baseline")
                remaining = max(0., self.deadline - time.monotonic())
                price = self.selector._price(candidate, incumbent, remaining)
                buy = self.selector.worthwhile(price)
                self.selector.trace["decisions"].append(dict(leader=incumbent.profile,
                    remaining_seconds=remaining, candidates=[price], probe=name if buy else None))
            if buy:
                yield dict(candidate, trial_seconds=price["trial_seconds"])
            else:
                self.trace["incomplete_full_grid"] = True
