"""Choose only on admitted full-step evidence. Operator probes omit owner routing."""
from dataclasses import asdict, replace
from itertools import product
import time

from .calibration_stats import full_step_samples, select
from .bayesian_selector import FullStepSelector
from .options import _OWNER_FLAGS
from .pipeline_profiles import compact_wire, rank_frontier_counts
from .wire_evidence import WIRE_KEY, WIRE_SAVING, equal_storage
from .pipeline_probe import RangeExcluded, measure_challenger, trial_window

_KEYS = tuple("BEAM_" + key.upper() for key in _OWNER_FLAGS)
_GEOMETRY = ("WORLD_SIZE", "LOCAL_RANK", "GLOBAL_BEAM_WIDTH_EFFECTIVE",
             "B_MICRO", "SHARD_COUNT", "STREAM3_RING_SLOTS", "RING_COUNT",
             "STREAM4_BATCH_CANDIDATES", "STREAM4_ACTIVE_SORT_SLOTS",
             "STREAM4_BATCH_ALIGNMENT", "frontier_state_capacity")


def alternatives(options, environment, plans=None):
    # Preserve older protocols. A new wire option needs an acknowledgement
    # on every rank of the actual admitted candidate group.
    flags = _OWNER_FLAGS
    if plans and len(plans) > 1 and compact_wire(plans) is not None:
        flags += ("stream5_compact_wire",)
    keys = tuple("BEAM_" + flag.upper() for flag in flags)
    choices = []
    for flag, key in zip(flags, keys):
        pinned = getattr(options, flag, False)
        active = environment.get(key) == "1"
        # Never remove an explicit choice or the admission fallback.
        choices.append((False, True) if pinned is None and not active and not (key == WIRE_KEY and key in environment) else (active,))
    result = {}
    for pair in product(*choices):
        delta = {k: "1" for k, on in zip(keys, pair) if on and environment.get(k) != "1"}
        if delta:
            result["routing-" + "".join(str(int(v)) for v in pair)] = delta
    return result


def _admit(probe, reference, environment, geometry, delta):
    plans = probe.admit(dict(geometry, **delta))
    if len(plans) != len(reference) or rank_frontier_counts(plans) != rank_frontier_counts(reference):
        raise ValueError("owner calibration changed rank frontier sizes")
    before = compact_wire(reference)
    wire = compact_wire(plans, delta.get(WIRE_KEY, environment.get(WIRE_KEY, before)))
    if (wire is None) != (before is None):
        raise ValueError("owner calibration changed its transport protocol")
    for old, new in zip(reference, plans):
        if any(new.get(key) != old[key] for key in _GEOMETRY):
            raise ValueError("owner calibration changed scheduling geometry")
        for field in ("SHARD_CAPACITY_CANDIDATES", "STREAM1_CONCURRENCY",
                      "single_frontier", "final_birth_placement"):
            if old.get(field) != new.get(field):
                raise ValueError("owner calibration changed " + field)
        for key in _KEYS:
            expected = int(delta.get(key, environment.get(key, "0")))
            if new.get(key[5:]) != expected:
                raise ValueError("runner did not acknowledge the owner mode")
    return plans


def _cohort(measurements, name, width, world, growth):
    rows = full_step_samples(measurements, growth)
    if not rows or any(r.profile != name or r.parents != width or len(r.seconds_by_rank) != world for r in rows):
        raise ValueError("invalid owner measurement cohort")
    return rows


def adapt_owner(data, probe, options, environment, selector, deadline, *, cached=False):
    """Augment a frozen geometry, leaving the original geometry receipt intact."""
    if selector is None or not data.get("pipeline_verified"):
        return {}
    geometry = data["environment"]
    reference = next(row["plans"] for row in data["tested"] if row["name"] == data["selection"])
    world = len(reference)
    arms = alternatives(options, environment, reference)
    if world < 2 or not arms:
        return {}
    width = reference[0]["GLOBAL_BEAM_WIDTH_EFFECTIVE"]
    growth = (probe.growth.receipt(width, probe.repeats)
              if getattr(probe, "supports_range_exclusion", False) else None)
    samples = _cohort(data["measurements"], data["selection"], width, world, growth)
    leader, _ = select(samples, baseline=data["selection"])
    if cached:
        # Never restore arbitrary flags from a file. Reconstruct the winner
        # from its measurements, then repeat admission on today's free VRAM.
        record = data.get("owner_calibration", {})
        for name, rows in record.get("cohorts", {}).items():
            if name not in arms:
                raise ValueError("unknown cached owner mode")
            samples.extend(_cohort(rows, name, width, world, growth))
        leader, _ = select(samples, baseline=data["selection"])
        if leader.profile != record.get("winner", data["selection"]):
            raise ValueError("cached owner selection does not match measurements")
        if leader.profile in arms:
            _admit(probe, reference, environment, geometry, arms[leader.profile])
        return arms.get(leader.profile, {})

    report = data["owner_calibration"] = dict(cohorts={}, rejected={}, winner=leader.profile)
    # Components omit the owner variant. The measured exposed service sets
    # the scale of an extra pass, its reciprocal and complete masking. This
    # is a sensitivity model, not a measured transfer or a promised speedup.
    current = next(row for row in data["tested"] if row["name"] == data["selection"])
    times = current.get("estimate", {})
    work = times.get("service_work_seconds", 0.)
    observed = next((o for o in reversed(selector.trace["observations"]) if o["name"] == data["selection"]), None)
    if not observed or not work:
        report["stop"] = "missing_owner_service_evidence"
        return {}
    # Geometry observations have a different intervention. Reuse its measured
    # leader as the reference without treating those observations as votes.
    trial = FullStepSelector(width, selector.moves, selector.depth, history=selector.history,
                             range_trials=getattr(probe, "supports_range_exclusion", False))
    control = [replace(row, profile="baseline") for row in samples]
    trial.observe(dict(name="baseline", estimate=times), control, observed["wall_seconds"])
    startup = data.get("adaptive_search", {}).get("component_purchase", {}).get("admission_startup_seconds", 0.)
    trial.overhead = max(trial.overhead, selector.overhead) + startup
    if selector.refresh_failed:
        report["stop"] = "reference_refresh_failed"
        return {}
    if selector.pending_reference:
        # There has been no live geometry comparison yet. Replace every
        # baseline view before a routing measurement can reach selection.
        wall, _, refresh = selector.pending_reference

        def refresh_owner(seconds):
            row, fresh, elapsed = refresh(seconds)
            selector.observe(row, fresh, elapsed)
            selector.pending_reference = None
            selector.trace["reference_source"] = "refreshed_for_routing"
            samples[:] = fresh
            records = [asdict(item) for item in fresh]
            data.update(measurements=records, full_comparison_measurements=records,
                        estimate=asdict(selector.reference))
            return row, fresh, elapsed

        trial.defer_reference(wall, refresh_owner)
    report["selector"] = trial.trace
    pending = []
    for name, delta in arms.items():
        # A byte-proportional scenario can remove only the transport
        # fraction saved by this encoding. Keep hidden and adverse cases
        # in the selector. A shared-slot pass pays the NEW payload cost.
        transport = times.get("transport_seconds", 0.)
        tile = times.get("stream3_seconds", 0.) if _KEYS[0] in delta else 0.
        shared = _KEYS[1] in delta
        wire = WIRE_KEY in delta
        if ((shared or wire) and not 0 < transport <= work
                or _KEYS[0] in delta and not 0 < tile <= work):
            report["rejected"][name] = "unpriced owner component"
            continue
        saving = transport * WIRE_SAVING if wire else 0.
        changed = work - saving + tile + (transport - saving if shared else 0.)
        pending.append(dict(name=name, estimate=dict(service_work_seconds=changed)))
    for row in trial.optional(pending, control, deadline):
        name = row["name"]
        delta = arms[name]
        started = time.monotonic()
        try:
            with trial_window(probe, row["trial_seconds"]):
                plans = _admit(probe, reference, environment, geometry, delta)
                measuring = time.monotonic()
                rows = measure_challenger(probe, dict(geometry, **delta), plans, control, "baseline")
                cohort = [replace(m, profile=name) for m in rows]
                measurement_wall = time.monotonic() - measuring
            records = [asdict(m) for m in cohort]
            accepted = _cohort(records, name, width, world, growth)
            candidate, _ = select(samples + accepted, baseline=data["selection"])
            trial.observe(row, accepted, time.monotonic() - started)
        except RangeExcluded as error:
            trial.exclude(row, error.evidence, time.monotonic() - started)
            if delta == {WIRE_KEY: "1"} and equal_storage(reference, plans):
                report["wire_excluded"] = error.evidence
            continue
        except (ValueError, TimeoutError) as error:
            report["rejected"][name] = str(error)
            continue
        samples.extend(accepted)
        control.extend(accepted)
        report["cohorts"][name] = records
        report["winner"] = candidate.profile
        if delta == {WIRE_KEY: "1"} and equal_storage(reference, plans):
            # Pair a single intervention with its own live reference.
            # A previously saved pilot can screen but cannot supply the arm.
            observed_now = next(o for o in reversed(selector.trace["observations"])
                                if o["name"] == data["selection"])
            report["wire_pair"] = dict(candidate=name, control_wall=observed_now["wall_seconds"],
                                       compact_wall=measurement_wall)
    if trial.trace.get("stop_reason") or report["rejected"]:
        report["stop"] = trial.trace.get("stop_reason", "incomplete_owner_cohort")
    return arms.get(report["winner"], {})
