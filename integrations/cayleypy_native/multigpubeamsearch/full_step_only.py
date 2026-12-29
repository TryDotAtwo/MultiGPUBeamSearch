"""Price native full-depth trials when no component timers are available."""
from __future__ import annotations

from dataclasses import asdict, replace
from math import ceil, fsum, log
import time

from . import adaptive_profiles as adaptive
from .bayesian_selector import FullStepSelector
from .beam_geometry import Shape, ring_pool_limit
from .calibration_stats import estimate, select
from .component_purchase import _work
from .pipeline_probe import trial_window
from .pipeline_profiles import rank_frontier_counts, supports_ring_depth, validate_rank_plans


def _schedule(shape, env, row_factor, ring_limit):
    jobs, volumes = _work(shape, env, row_factor, ring_limit)
    outer = int(env["BEAM_B_MICRO"]) // row_factor
    dispatches = ceil(shape.requested_beam / (shape.gpus * outer))
    # The same number of Stream3 groups and transport calls, and an
    # invariant gross candidate count. Don't count either twice.
    return (dispatches, jobs[0], jobs[1], volumes[1], jobs[3], volumes[3])


class ScheduleEvidence:
    """Categorical limiting-work models, including overlap and reversal.

    A model acts on the exposed difference between the measured full layer
    and the isolated inference curve. This difference is a forecast scale,
    never an operator timing or a proof of a throughput bound.
    """
    terms = ("outer", "groups", "sort_waves", "sort_volume", "shards", "union_volume")

    def __init__(self, control, work, exposed):
        # Merge identical predictions *over the entire domain*. Renaming a
        # proposal, or an extra proxy for one resource, must not add a vote.
        vectors = {tuple(0. for _ in work): "masked"}
        for j, label in enumerate(self.terms):
            for inverse in (False, True):
                def shift(count):
                    ratio = control[j] / count if inverse else count / control[j]
                    return log((1 - exposed) + exposed * ratio)
                vector = tuple(shift(counts[j]) for counts in work)
                vectors.setdefault(vector, ("inverse_" if inverse else "") + label)
        self.models = tuple(vectors.values())
        self.predicted = tuple(zip(*vectors))
        # Jeffreys categorical prior, one vote per resolved full cohort.
        self.mass = [.5] * len(vectors)

    def scenarios(self, index):
        total = fsum(self.mass)
        return [(m/total, y) for m, y in zip(self.mass, self.predicted[index])]

    def update(self, index, control, candidate):
        def nearest(value):
            distances = [abs(value-y) for y in self.predicted[index]]
            best = min(distances)
            return distances.index(best) if distances.count(best) == 1 else None
        # An interval spanning two decision regions is ambiguous.
        lower = nearest(log(candidate.low / control.high))
        upper = nearest(log(candidate.high / control.low))
        if lower is not None and lower == upper:
            self.mass[lower] += 1
            return self.models[lower]
        return None


def tune_pipeline(micro, baseline, *, plans, probe, admit, measure, deadline, tune_outer,
                  contract, storage, devices, inference, environment, forward_depth_limit,
                  history, admission_seconds):
    """Keep the mandatory control. Admit and measure optional cohorts one at a time."""
    validate_rank_plans(plans)
    first = plans[0]
    width, world = first["GLOBAL_BEAM_WIDTH_EFFECTIVE"], len(plans)
    control = dict(baseline)
    fields = ("SHARD_COUNT", "STREAM3_RING_SLOTS", "STREAM4_ACTIVE_SORT_SLOTS",
              "STREAM4_BATCH_CANDIDATES")
    for field in fields:
        if field in first:
            control["BEAM_"+field] = str(first[field])
    if control["BEAM_ENSEMBLE_INFERENCE_MICRO"] != str(micro):
        raise ValueError("inference batch changed before full calibration")

    def collect(name, env, target):
        cohort = [replace(item, profile=name) for item in measure(env, target)]
        if not cohort or any(r.parents != width or len(r.seconds_by_rank) != world for r in cohort):
            raise ValueError("incomplete full-step cohort")
        return cohort

    started = time.monotonic()
    samples = collect("baseline", control, plans)
    wall = time.monotonic() - started
    reference = estimate("baseline", samples)
    profiles = {"baseline": control}
    rejected = {}
    trace = dict(admission_seconds=admission_seconds, decisions=[], resolved_models=[])
    def finish(reason):
        winner, invalid = select(samples, baseline="baseline")
        trace["stop_reason"] = reason
        return dict(environment=profiles[winner.profile], selection=winner.profile,
                    estimate=asdict(winner), rejected={**rejected, **invalid},
                    effective_beam=width, workload_parents=width, world_size=world,
                    search_policy="full-step-only-v1", adaptive_search=trace,
                    planning_scope="exact_requested_frontier", measurements=[asdict(r) for r in samples])

    if forward_depth_limit is None:
        return finish("unknown_forward_depth")
    selector = FullStepSelector(width, contract.move_count, forward_depth_limit, history=history)
    selector.observe({"name": "baseline"}, samples, wall + admission_seconds, service_known=False)
    trace["selector"] = selector.trace
    if not selector.expected:
        return finish("unknown_remaining_work" if selector.expected is None else "no_exposed_full_steps")
    if not all(k in first for k in fields):
        return finish("native_geometry_unavailable")
    exposed = 1 - inference["estimate"]["median"] / reference.median
    trace["exposed_fraction_estimate"] = exposed
    if not 0 < exposed < 1:
        return finish("unresolved_work_outside_inference")

    context = adaptive.context(devices, plans, inference)
    factor, remainder = divmod(int(control["BEAM_B_MICRO"]), first["B_MICRO"])
    if remainder or factor < 1:
        return finish("unresolved_parent_row_mapping")
    context.update(outer_rows_per_parent=factor, native_bounds=adaptive.native_bounds(environment),
                   outer_may_group_forwards=tune_outer)
    shape = Shape.from_environment(width, world, first["B_MICRO"], contract.move_count,
        storage, alignment=first["STREAM4_BATCH_ALIGNMENT"], environment=environment,
        ring_depth_tuning=supports_ring_depth(plans))
    limit = ring_pool_limit(environment)
    proposed, trace["domain"] = adaptive.proposals(shape, control, context, ring_limit=limit)
    proposals = [(name, env) for name, env in proposed
                 if tune_outer or env["BEAM_B_MICRO"] == control["BEAM_B_MICRO"]]
    if not proposals:
        return finish("no_new_admissible_neighbors")
    def work(env):
        return _schedule(shape, env, factor, limit)
    model = ScheduleEvidence(work(control), [work(env) for _, env in proposals], exposed)
    trace["models"] = model.models
    pending = dict(enumerate(proposals))
    while pending:
        incumbent, _ = select(samples, baseline="baseline")
        left = max(0., deadline-time.monotonic())
        prices = {i: selector.price_scenarios(name, incumbent, left, model.scenarios(i), selector.seconds)
                  for i, (name, _) in pending.items()}
        chosen = min((i for i in pending if selector.worthwhile(prices[i])),
            key=lambda i: (-prices[i]["net_expected_seconds"], adaptive.key(pending[i][1])), default=None)
        trace["decisions"].append(dict(considered=len(pending), posterior_mass=model.mass.copy(),
            remaining_seconds=left, choice=prices.get(chosen)))
        if chosen is None:
            return finish(selector.stop(prices.values()))
        name, env = pending.pop(chosen)
        started = time.monotonic()
        try:
            with trial_window(probe, prices[chosen]["trial_seconds"]):
                target = admit(env)
                validate_rank_plans(target)
                if rank_frontier_counts(target) != rank_frontier_counts(plans):
                    raise ValueError("changed rank quotas")
                if (env["BEAM_ENSEMBLE_INFERENCE_MICRO"] != str(micro) or
                        any(row["B_MICRO"] * factor != int(env["BEAM_B_MICRO"]) or
                            any(str(row[k]) != env["BEAM_"+k] for k in fields) for row in target)):
                    raise ValueError("runner did not admit the proposed schedule")
                measured = collect(name, env, target)
            timing = estimate(name, measured)
        except (ValueError, MemoryError, TimeoutError) as error:
            rejected[name] = str(error)
            # An unsuccessful transaction still costs wall time and supplies
            # no performance evidence. Don't buy cheaper repeats on that basis.
            selector.overhead = max(selector.overhead, time.monotonic()-started)
            continue
        selector.observe({"name": name}, measured, time.monotonic()-started, service_known=False)
        trace["resolved_models"].append(model.update(chosen, reference, timing))
        profiles[name] = env
        samples.extend(measured)
    return finish("all_proposed_schedules_considered")
