"""Choose only on admitted full-step evidence. Operator probes omit owner routing."""
from dataclasses import asdict, replace
from itertools import product
import time

from .calibration_stats import Measurement, select
from .options import _OWNER_FLAGS
from .pipeline_profiles import rank_frontier_counts

_KEYS = tuple("BEAM_" + key.upper() for key in _OWNER_FLAGS)
_GEOMETRY = ("WORLD_SIZE", "LOCAL_RANK", "GLOBAL_BEAM_WIDTH_EFFECTIVE",
             "B_MICRO", "SHARD_COUNT", "STREAM3_RING_SLOTS", "RING_COUNT",
             "STREAM4_BATCH_CANDIDATES", "STREAM4_ACTIVE_SORT_SLOTS",
             "STREAM4_BATCH_ALIGNMENT", "frontier_state_capacity")
_MIN_GAIN = .02  # Same separation contract as the surrounding full-step selector.


def alternatives(options, environment):
    choices = []
    for flag, key in zip(_OWNER_FLAGS, _KEYS):
        pinned = getattr(options, flag, False)
        active = environment.get(key) == "1"
        # Never remove an explicit choice or the admission fallback.
        choices.append((False, True) if pinned is None and not active else (active,))
    result = {}
    for pair in product(*choices):
        delta = {k: "1" for k, on in zip(_KEYS, pair) if on and environment.get(k) != "1"}
        if delta:
            result["routing-" + "".join(str(int(v)) for v in pair)] = delta
    return result


def _admit(probe, reference, environment, geometry, delta):
    plans = probe.admit(dict(geometry, **delta))
    if len(plans) != len(reference) or rank_frontier_counts(plans) != rank_frontier_counts(reference):
        raise ValueError("owner calibration changed rank frontier sizes")
    for old, new in zip(reference, plans):
        if any(new.get(key) != old[key] for key in _GEOMETRY):
            raise ValueError("owner calibration changed scheduling geometry")
        for key in _KEYS:
            expected = int(delta.get(key, environment.get(key, "0")))
            if new.get(key[5:]) != expected:
                raise ValueError("runner did not acknowledge the owner mode")
    return plans


def _cohort(measurements, name, width, world):
    rows = [Measurement(**row) for row in measurements]
    if not rows or any(r.profile != name or r.parents != width or len(r.seconds_by_rank) != world for r in rows):
        raise ValueError("invalid owner measurement cohort")
    return rows


def adapt_owner(data, probe, options, environment, selector, deadline, *, cached=False):
    """Augment a frozen geometry, leaving the original geometry receipt intact."""
    arms = alternatives(options, environment)
    if not arms or selector is None or not data.get("pipeline_verified"):
        return {}
    geometry = data["environment"]
    reference = next(row["plans"] for row in data["tested"] if row["name"] == data["selection"])
    world = len(reference)
    if world < 2:
        return {}
    width = reference[0]["GLOBAL_BEAM_WIDTH_EFFECTIVE"]
    samples = _cohort(data["measurements"], data["selection"], width, world)
    leader, _ = select(samples, baseline=data["selection"], min_improvement=_MIN_GAIN)
    if cached:
        # Never restore arbitrary flags from a file. Reconstruct the winner
        # from its measurements, then repeat admission on today's free VRAM.
        record = data.get("owner_calibration", {})
        for name, rows in record.get("cohorts", {}).items():
            if name not in arms:
                raise ValueError("unknown cached owner mode")
            samples.extend(_cohort(rows, name, width, world))
        leader, _ = select(samples, baseline=data["selection"], min_improvement=_MIN_GAIN)
        if leader.profile != record.get("winner", data["selection"]):
            raise ValueError("cached owner selection does not match measurements")
        if leader.profile in arms:
            _admit(probe, reference, environment, geometry, arms[leader.profile])
        return arms.get(leader.profile, {})

    report = data["owner_calibration"] = dict(cohorts={}, rejected={}, winner=leader.profile)
    # No component measurements of owner work exist. Use the observed full
    # cohort wall cost (including launch) and price a minimum useful gain.
    # The remaining number of full layers is an upper bound for one root.
    observations = selector.trace["observations"]
    if not observations:
        return {}
    cost = max(obs["wall_seconds"] for obs in observations)
    pending = dict(arms)
    while pending:
        if min(deadline - time.monotonic(), selector.limit * leader.median * width * _MIN_GAIN) <= cost:
            report["stop"] = "insufficient time or remaining full steps"
            break
        # With limited time, compare the joint change first. Keep the
        # single-factor alternatives available even if it loses.
        name = max(pending, key=lambda key: len(pending[key]))
        delta = pending.pop(name)
        started = time.monotonic()
        try:
            plans = _admit(probe, reference, environment, geometry, delta)
            cohort = [replace(m, profile=name) for m in probe.measure(dict(geometry, **delta), plans)]
            records = [asdict(m) for m in cohort]
            trial = _cohort(records, name, width, world)
            candidate, _ = select(samples + trial, baseline=data["selection"], min_improvement=_MIN_GAIN)
        except (ValueError, TimeoutError) as error:
            report["rejected"][name] = str(error)
            continue
        samples.extend(trial)
        report["cohorts"][name] = records
        leader = candidate
        report["winner"] = leader.profile
        cost = max(cost, time.monotonic() - started)
    return arms.get(leader.profile, {})
