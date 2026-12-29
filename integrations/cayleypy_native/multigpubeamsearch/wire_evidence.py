"""Transfer one matched full-layer comparison independently of grid completion."""
from __future__ import annotations

from dataclasses import asdict, replace
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import time
from uuid import uuid4

from .calibration_stats import Measurement, estimate
from .pipeline_profiles import compact_wire, validate_rank_plans

WIRE_KEY = "BEAM_STREAM5_COMPACT_WIRE"
# src/owner_wire.hpp static_asserts. The allocated slot stays CandidateMeta.
RAW_BYTES, COMPACT_BYTES = 32, 24
WIRE_SAVING = (RAW_BYTES - COMPACT_BYTES) / RAW_BYTES
_GEOMETRY = (
    "WORLD_SIZE", "LOCAL_RANK", "GLOBAL_BEAM_WIDTH_EFFECTIVE", "BEAM_WIDTH_ALIGNMENT",
    "B_MICRO", "STREAM1_CONCURRENCY", "SHARD_COUNT", "SHARD_CAPACITY_CANDIDATES",
    "STREAM3_RING_SLOTS", "RING_COUNT", "STREAM4_BATCH_CANDIDATES",
    "STREAM4_ACTIVE_SORT_SLOTS", "STREAM4_BATCH_ALIGNMENT", "STREAM3_OWNER_TILED",
    "STREAM5_SHARED_SLOT", "single_frontier", "final_birth_placement",
    "frontier_state_capacity", "estimated_required_device_bytes",
)


def equal_storage(raw, compact):
    # Both forms lease CandidateMeta slots. Only their populated prefix
    # is exchanged. Check the actual plans before recording this transfer.
    return (len(raw) == len(compact) and compact_wire(raw) == "0"
            and compact_wire(compact) == "1" and all(
                key in a and a[key] == b.get(key)
                for a, b in zip(raw, compact) for key in _GEOMETRY))


def verify_trial(texts, plans):
    mode = compact_wire(plans)
    if mode is None or len(plans) == 1:
        return
    if len(texts) != len(plans):
        raise ValueError("owner timing is missing a rank")
    for text, plan in zip(texts, plans):
        expected = dict(STREAM5_COMPACT_WIRE=int(mode),
                        STREAM5_RECORD_BYTES=COMPACT_BYTES if mode == "1" else RAW_BYTES)
        for k in ("STREAM3_OWNER_TILED", "STREAM5_SHARED_SLOT", "SHARD_COUNT", "B_MICRO",
                  "RING_COUNT", "STREAM3_RING_SLOTS", "STREAM4_BATCH_CANDIDATES",
                  "STREAM4_ACTIVE_SORT_SLOTS", "final_birth_placement"):
            if k in plan:
                expected[k] = plan[k]
        for key, value in expected.items():
            actual = {int(v) for v in re.findall(r"^" + key + r"=(\d+)$", text, re.M)}
            if actual != {value}:
                raise ValueError("owner trial changed " + key)


def _pair_path(identity, root, plans, contract, grow, width, repeats):
    from .reference_cache import reference_cache
    if not identity or not grow or compact_wire(plans) != "0":
        return None
    sig = identity["signature"]
    if (sig.get("world_size") != len(plans) or sig.get("requested_beam_width") != width
            or any(sig.get(key) == sha256(b"").hexdigest()
                   for key in ("topology_sha256", "hardware_sha256"))
            or any(p["GLOBAL_BEAM_WIDTH_EFFECTIVE"] != width for p in plans)):
        return None
    validate_rank_plans(plans)
    # Remove only volatile admission counters by projecting onto execution
    # dimensions. Include the active topology, device order and exact root.
    shape = [{k: p[k] for k in (*_GEOMETRY, "STREAM5_COMPACT_WIRE", "gpu_budget_bytes")}
             for p in plans]
    start = json.dumps(list(map(int, contract.start)), separators=(",", ":")).encode()
    context = dict(natural_start=sha256(start).hexdigest(),
                   natural_growth=grow.receipt(width, repeats))
    key = dict(identity, adaptive_context=context, full_frontier=True)
    ref = reference_cache(root, key, shape, repeats)
    if ref is not None:
        return Path(root) / "owner-wire" / ref.path.name
    return None


def _validate(rows, wall, name, width, world, count):
    from .calibration_stats import FullStepRange
    from .component_observations import RANGE_MINIMUM
    # count is derived from the expected identity, never from the rows.
    sample = FullStepRange if count == RANGE_MINIMUM else Measurement
    group = [sample(**r) for r in rows]
    if (len(group) != count or type(wall) not in (int, float) or not math.isfinite(wall)
            or any(r.profile != name or r.parents != width or len(r.seconds_by_rank) != world
                   or r.correctness_passed is not True or r.memory_admitted is not True
                   or r.throttled is not False or any(type(t) not in (int, float)
                   for t in r.seconds_by_rank) for r in group)):
        raise ValueError("unverified routing cohort")
    timing = estimate(name, group)
    # Ranks can reach the next barrier at different times. Elapsed on
    # any one rank cannot exceed the complete transaction's wall time.
    if wall < max(math.fsum(times) for times in zip(*(r.seconds_by_rank for r in group))):
        raise ValueError("inconsistent routing wall")
    remainder = max(0., wall - math.fsum(max(r.seconds_by_rank) for r in group))
    return timing, remainder


def _compare(pair, key, width, world, count):
    if pair["key"] != key:
        raise ValueError("other routing workload")
    control, cold = _validate(pair["raw"], pair["control_wall"], "raw", width, world, count)
    packed, warm = _validate(pair["compact"], pair["compact_wall"], "compact", width, world, count)
    # Do not credit growth or setup improvements. Debit extra time outside
    # measured layers, which includes natural growth and the first warmup.
    return (control.low - packed.high) * width, max(0., warm - cold)


def _publish(path, data, width, world, count):
    report = data.get("owner_calibration", {})
    info = report.get("wire_pair")
    loss = report.get("wire_excluded")
    if not (info or loss) or data.get("cache_hit") or data.get("pipeline_verified") is not True:
        return
    def named(records, name):
        return [asdict(replace(Measurement(**r), profile=name)) for r in records]
    if loss:
        # A newly excluded compact trial supersedes an old positive pair.
        # This marker has no timing cohort and can never approve a switch.
        pair = dict(key=path.stem, excluded=loss)
    else:
        pair = dict(key=path.stem, raw=named(data["measurements"], "raw"),
                    compact=named(report["cohorts"][info["candidate"]], "compact"),
                    control_wall=info["control_wall"], compact_wall=info["compact_wall"])
        _compare(pair, path.stem, width, world, count)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix("." + uuid4().hex + ".tmp")
    try:
        tmp.write_text(json.dumps(pair, allow_nan=False))
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def apply_pair(data, contract, model, runtime, options, devices, width, environment,
               inference, depth, deadline):
    """Use the freshly admitted layout. Never request a new benchmark here."""
    from .pipeline_probe import natural_growth, full_step_repeats, FULL_STEP_REPEATS
    from .pipeline_cache import cache_identity
    from .forward_work import workload
    from .bayesian_selector import FullStepSelector
    began = time.monotonic()
    full = options.calibration_full_frontier
    if (began >= deadline or depth is None or len(devices) < 2
            or WIRE_KEY in environment or getattr(options, "stream5_compact_wire", None) is not None
            or full != (data.get("phase") == "pipeline_measured")
            or (full and not any(data.get("owner_calibration", {}).get(k)
                                 for k in ("wire_pair", "wire_excluded")))
            or data.get("phase") not in ("admitted_control", "component_calibrated", "pipeline_measured")):
        return
    try:
        plans = data.get("current_rank_plans") or data.get("plans")
        if not plans:
            plans = next(r["plans"] for r in data["tested"] if r["name"] == data["selection"])
        if len(plans) != len(devices) or compact_wire(plans) != "0":
            return
        grow = natural_growth(runtime.build_metadata, depth)
        if not grow:
            return
        identity = cache_identity(inference, environment, beam=width, world=len(plans),
                                  full_frontier=True)
        repeats = full_step_repeats(grow)
        if full and data.get("fixture") != grow.receipt(width, repeats):
            # Previously released trials have five real readings.
            # Their key is distinct even with the same model and geometry.
            repeats = FULL_STEP_REPEATS
        path = _pair_path(identity, options.cache_dir, plans, contract, grow, width, repeats)
        if path is None:
            return
        if not full and repeats != FULL_STEP_REPEATS and not path.exists():
            repeats = FULL_STEP_REPEATS
            path = _pair_path(identity, options.cache_dir, plans, contract, grow, width, repeats)
            if path is None:
                return
        count = repeats - 1
        if full:
            _publish(path, data, width, len(plans), count)
            return
        if not path.is_file():
            return
        pair = json.loads(path.read_text())
        if "excluded" in pair:
            return
        gap, overhead = _compare(pair, path.stem, width, len(plans), count)
        applied = dict(environment, **data["environment"])
        history = workload(contract, model, runtime, options, devices, width, depth,
                           applied, signature=inference["signature"]).read()
        expected = FullStepSelector(width, contract.move_count, depth, history=history).expected
        now = time.monotonic()
        net = (expected or 0.) * gap - overhead - (now - began)
        data["wire_decision"] = dict(selected="compact" if net > 0 and now < deadline else "raw",
            evidence="matched_natural_layers", expected_full_steps=expected,
            separated_gap_seconds=gap, extra_non_saturated_seconds=overhead,
            selection_seconds=now-began, net_seconds=net)
    except (OSError, ValueError, KeyError, TypeError, OverflowError, StopIteration, RecursionError):
        return  # Advisory evidence cannot invalidate a legal control.
