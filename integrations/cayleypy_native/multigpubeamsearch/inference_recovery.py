"""Sparse feasibility probes after every measured B failed at a fixed K."""
from __future__ import annotations

import time

from .beam_capacity import CapacityRejected
from .errors import NativeBackendError


def resident_parents(capacity, world, moves):
    """Require occupancy of the loaded mark kernel from every rank."""
    plans = (capacity or {}).get("plans")
    if not plans or len(plans) != world or type(moves) is not int or moves <= 0:
        return None
    largest = 0
    for rank, row in enumerate(plans):
        mark = row.get("rank_mark_candidates")
        if (type(mark) is not int or mark <= 0
                or type(row.get("LOCAL_RANK")) is not int or row["LOCAL_RANK"] != rank
                or type(row.get("WORLD_SIZE")) is not int or row["WORLD_SIZE"] != world):
            return None
        largest = max(largest, mark)
    if all(type(row.get("cohort_mark_candidates")) is int
           and row["cohort_mark_candidates"] == largest for row in plans):
        return (largest + moves - 1) // moves
    return None


def recovery_batches(upper, attempted, *, resident_parents=None):
    """Visit left edges of mark plateaus, halving even after a skipped B."""
    a = resident_parents
    if type(upper) is not int or upper < 1 or (a is not None and (type(a) is not int or a < 1)):
        raise ValueError("invalid recovery geometry")
    bound = upper
    if upper in attempted:
        bound = upper - 1 if a is not None else upper // 2
    while bound:
        batch = bound
        if a is not None:
            # ceil(A/j) is the smallest B covering A parents in j calls.
            calls = (a + bound - 1) // bound
            batch = (a + calls - 1) // calls
        bound = batch // 2
        if batch not in attempted:
            yield batch


def _attempted(evidence):
    seen = {row["batch"] for row in evidence["records"]}
    seen.update(evidence.get("measured_candidates", ()))
    for key in ("rejected", "stat_rejected"):
        seen.update(int(b) for b in evidence.get(key, {}) if str(b).isdecimal())
    return seen


def check_deadline(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("fixed-width admission timed out, feasibility undetermined")


def recovery_candidates(calibration, trials, attempts, *, beam, deadline, resident, probe):
    """Yield one isolated, verified measurement at a time. Never rescore the sweep."""
    from .autotune import valid_cached_profile
    from .inference_admission import measured_candidates

    signature = calibration["signature"]
    if signature.get("requested_beam_width") != beam:
        raise NativeBackendError("recovery requires the exact calibrated frontier")
    world = signature["world_size"]
    upper = min(signature["probe_capacity"], signature["max_batch"], (beam + world - 1) // world)
    seen = _attempted(calibration)
    for trial in trials:
        seen.update(_attempted(trial))
    for batch in recovery_batches(upper, seen, resident_parents=resident):
        check_deadline(deadline)
        try:
            evidence = probe(batch)
        except CapacityRejected as error:
            check_deadline(deadline)
            attempts.append(dict(parent_batch=batch, phase="probe", admitted=False, reason=str(error)))
            continue
        check_deadline(deadline)
        expected = dict(signature, probe_capacity=batch)
        if (evidence.get("parent_batch") != batch
                or not valid_cached_profile(evidence, expected, signature["max_batch"])):
            raise NativeBackendError("invalid fixed-width recovery measurement")
        candidates = measured_candidates(evidence)
        if len(candidates) != 1 or candidates[0]["parent_batch"] != batch:
            raise NativeBackendError("expected one verified recovery batch")
        yield evidence, dict(candidates[0], recovered=True)
    check_deadline(deadline)
    raise NativeBackendError(
        f"sparse inference recovery exhausted for requested frontier {beam}, "
        "untested batches may still fit")


def check_recovery_plans(plans, beam, batch, world, preserve_parallel):
    """NativePlanSession already validates memory and common plan geometry."""
    if len(plans) != world:
        raise NativeBackendError("incomplete recovery cohort")
    for rank, plan in enumerate(plans):
        expected = dict(GLOBAL_BEAM_WIDTH_EFFECTIVE=beam, B_MICRO=batch,
                        LOCAL_RANK=rank, WORLD_SIZE=world)
        if any(type(plan.get(key)) is not int or plan[key] != value
               for key, value in expected.items()):
            raise NativeBackendError("native recovery changed K, B or the rank cohort")
    if preserve_parallel:
        from .maximum_beam import parallel_plan

        # Validate every rank even if an earlier one lost parallelism.
        parallel = [parallel_plan([row]) for row in plans]
        if not all(parallel):
            raise CapacityRejected("recovery reduces ordinary parallelism")
