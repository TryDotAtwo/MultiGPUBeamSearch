"""Search downstream parameters while freezing the measured model microbatch."""
from __future__ import annotations

import json


TUNABLE_KEYS=frozenset({'BEAM_B_MICRO','BEAM_STREAM3_RING_SLOTS','BEAM_SHARD_COUNT',
    'BEAM_STREAM4_BATCH_CANDIDATES','BEAM_STREAM4_ACTIVE_SORT_SLOTS','BEAM_RING_COUNT'})


def supports_ring_depth(plans):
    """Older or heterogeneous planner cohorts must never receive a new knob."""
    return bool(plans) and all(type(p.get('ring_depth_tuning')) is int and
                               p['ring_depth_tuning'] == 1 for p in plans)


def validate_ring_depth(plans, environment):
    """Verify the actual admitted depth, including a final partial group."""
    if 'BEAM_RING_COUNT' not in environment:
        return
    if not supports_ring_depth(plans):
        raise ValueError("native planner does not support physical ring tuning")
    requested = int(environment['BEAM_RING_COUNT'])
    if not 0 < requested < 2**32:
        raise ValueError("invalid physical ring request")
    local = (plans[0]['GLOBAL_BEAM_WIDTH_EFFECTIVE'] - 1) // len(plans) + 1
    staging = plans[0].get('STREAM3_RING_SLOTS', 0)
    group = plans[0]['B_MICRO'] * staging
    if group <= 0:
        raise ValueError("invalid physical ring geometry")
    depth = min(requested, (local - 1) // group + 1)
    if depth * staging >= 2**32 or any(p.get('RING_COUNT') != depth or
            p.get('STREAM3_RING_SLOTS') != staging for p in plans):
        raise ValueError("runner did not admit the requested physical ring depth")


def preserves_forward_batches(outer, micro, largest_rank=None, *, may_group=True):
    """Compare parent counts, not a scalar scorer's input-row budget.

    NativeEnsemble restarts its microbatch loop at every outer boundary.
    A boundary before the last parent must land on a full microbatch.
    If one outer slot covers a rank, there is no internal boundary, even
    during growth. Single-launch scorers must retain the measured shape.
    """
    if (type(outer) is not int or not 0 < outer < 2**32 or
            type(micro) is not int or not 0 < micro < 2**32 or
            type(may_group) is not bool):
        return False
    if not may_group:
        return outer == micro
    return outer % micro == 0 or (type(largest_rank) is int and 0 < largest_rank <= outer)


def validate_forward_batches(plans, micro):
    """Use the native parent count from an already validated rank cohort."""
    first = plans[0]
    local = (first["GLOBAL_BEAM_WIDTH_EFFECTIVE"] - 1) // len(plans) + 1
    if not preserves_forward_batches(first["B_MICRO"], micro, local):
        raise ValueError("outer slot changes the frozen inference partition")


def _scales(minimum, maximum):
    """Integral doubling scales, plus an exact partial endpoint."""
    if minimum <= 0 or maximum < minimum:
        return
    value = minimum
    while value < maximum:
        yield value
        value *= 2
    yield maximum


def pipeline_candidates(inference_micro, baseline, *, max_outer=None, tune_outer=True, plan=None):
    """Explicit diagnostic sweep. Normal calls use the workload-priced selectors."""
    from .adaptive_profiles import native_bounds

    if type(inference_micro) is not int or inference_micro <= 0:
        raise ValueError("inference microbatch must be positive")
    cap = (1 << 32) - 1  # BEAM_B_MICRO is a native uint32 row budget.
    if max_outer is not None:
        if type(max_outer) is not int or max_outer < inference_micro:
            raise ValueError("outer capacity cannot truncate model microbatch")
        cap = min(cap, max_outer)
    plan = plan or {}
    if "frontier_state_capacity" in plan:
        cap = min(cap, plan["frontier_state_capacity"])
    fixed = dict(baseline, BEAM_ENSEMBLE_INFERENCE_MICRO=str(inference_micro))
    fixed["BEAM_B_MICRO"] = str(max(inference_micro, int(fixed.get("BEAM_B_MICRO", inference_micro))))
    result = [("baseline", fixed)]
    seen = {tuple(sorted(fixed.items()))}

    def add(name, key, value):
        if key not in TUNABLE_KEYS:
            raise ValueError("attempt to tune a semantic or capacity policy")
        env = dict(fixed, **{key: str(value)})
        identity = tuple(sorted(env.items()))
        if identity not in seen:
            result.append((name, env))
            seen.add(identity)

    if tune_outer:
        for multiple in _scales(1, cap // inference_micro):
            add(f"outer-{multiple}x", "BEAM_B_MICRO", inference_micro * multiple)
    bounds = native_bounds(baseline)
    # Explicit diagnostics can be called before any plan exists. Use
    # representation bounds in that case, then tighten by actual useful
    # submissions when the integer width is available. Sample scales, never
    # enumerate the entire uint32 range or assume cold planner defaults.
    local = None
    if plan.get("GLOBAL_BEAM_WIDTH_EFFECTIVE") and plan.get("WORLD_SIZE"):
        local = (plan["GLOBAL_BEAM_WIDTH_EFFECTIVE"] - 1) // plan["WORLD_SIZE"] + 1
    parents = plan.get("B_MICRO", inference_micro)
    cap_u32 = (1 << 32) - 1
    max_slots = min(bounds.get("max_slots", cap_u32),
                    ((1 << 31) - 1) // parents)
    if local:
        max_slots = min(max_slots, max(bounds["min_slots"], (local-1)//parents + 1))
    max_shards = min(bounds.get("max_shards", cap_u32 // 2), cap_u32 // 2)
    for ring in _scales(bounds["min_slots"], max_slots):
        add(f"ring-{ring}", "BEAM_STREAM3_RING_SLOTS", ring)
    for count in _scales(bounds.get("min_shards", 1), max_shards):
        add(f"shards-{count}", "BEAM_SHARD_COUNT", count)
    alignment = plan.get("STREAM4_BATCH_ALIGNMENT")
    capacity = plan.get("SHARD_CAPACITY_CANDIDATES")
    if alignment and capacity:
        for units in _scales(1, capacity // alignment):
            add(f"sort-batch-{units * alignment}", "BEAM_STREAM4_BATCH_CANDIDATES", units * alignment)
    shards = int(fixed.get("BEAM_SHARD_COUNT", plan.get("SHARD_COUNT", max_shards)))
    for slots in _scales(1, shards):
        add(f"sort-slots-{slots}", "BEAM_STREAM4_ACTIVE_SORT_SLOTS", slots)
    return result


def _native_rank_frontier_counts(plans):
    try:
        from .errors import NativeUnavailable
        from .rust_control import extension
        native = extension()
    except (ImportError, NativeUnavailable):
        return None
    builder = getattr(native, 'rank_frontier_counts', None)
    if not callable(builder):
        return None
    try:
        result = builder(json.dumps(plans))
        width = plans[0]['GLOBAL_BEAM_WIDTH_EFFECTIVE']
    except (IndexError, KeyError, TypeError, ValueError, OverflowError):
        return None
    if (type(result) is not list or len(result) != len(plans)
            or any(type(value) is not int or value < 0 for value in result)
            or sum(result) != width):
        return None
    return result


def rank_frontier_counts(plans):
    """Return logical rank quotas, using the existing Rust contract when available."""
    native = _native_rank_frontier_counts(plans)
    if native is not None:
        return native
    width=plans[0]['GLOBAL_BEAM_WIDTH_EFFECTIVE'];world=len(plans)
    from .inference_replay import quota
    return [quota(width, world, rank) for rank in range(world)]


def _native_validate_rank_plans(plans):
    """Validate ordinary rank plans in beam-core when the matching extension exists."""
    try:
        from .errors import NativeUnavailable
        from .rust_control import extension
        native = extension()
    except (ImportError, NativeUnavailable):
        return None
    validator = getattr(native, 'validate_rank_plans_json', None)
    if not callable(validator):
        return None
    if type(plans) is not list or not plans or any(type(row) is not dict for row in plans):
        return None
    keys=('GLOBAL_BEAM_WIDTH_EFFECTIVE','BEAM_WIDTH_ALIGNMENT','SHARD_COUNT',
          'B_MICRO','WORLD_SIZE','STREAM4_BATCH_ALIGNMENT','LOCAL_RANK',
          'estimated_required_device_bytes','gpu_budget_bytes')
    payload=[]
    for row in plans:
        if any(key in row and type(row[key]) is not int for key in keys):
            return None
        payload.append({key:row[key] for key in keys if key in row})
    try:
        result = validator(json.dumps(payload))
    except (TypeError, ValueError, OverflowError):
        # Run the established validator for unsupported values and to preserve
        # its public error messages when Rust rejects the same input.
        return None
    return True if result is True else None


def _python_validate_rank_plans(plans):
    """Compatibility validator for old extensions and legacy plan values."""
    if not plans:raise ValueError('no rank plans')
    common={'GLOBAL_BEAM_WIDTH_EFFECTIVE','BEAM_WIDTH_ALIGNMENT','SHARD_COUNT',
            'B_MICRO','WORLD_SIZE','STREAM4_BATCH_ALIGNMENT'}
    for key in common:
        if len({row[key] for row in plans})!=1:raise ValueError('rank plans disagree on '+key)
    world=plans[0]['WORLD_SIZE']
    if type(world) is not int or world<=0 or world!=len(plans):raise ValueError('missing rank admission')
    if any('LOCAL_RANK' in row for row in plans):
        # Native's historical LOCAL_RANK plan field is the communicator rank;
        # CUDA_DEVICE_LOCAL_RANK is the node-local ordinal and may repeat.
        ranks=[row.get('LOCAL_RANK') for row in plans]
        if any(type(rank) is not int for rank in ranks) or set(ranks)!=set(range(world)):
            raise ValueError('duplicate or missing communicator rank admission')
    for row in plans:
        if any(type(row[key]) is not int or row[key]<0 for key in
               ('estimated_required_device_bytes','gpu_budget_bytes')):
            raise ValueError('invalid native memory admission values')
        if row['estimated_required_device_bytes']>row['gpu_budget_bytes']:
            raise ValueError('rank exceeds exact native memory budget')
    return True


def _binary_layout(plans, key, requested):
    """A legacy cohort may omit a field, never a subset of its ranks."""
    if not any(key in p for p in plans):
        return None
    flags = [p.get(key) for p in plans]
    if any(type(f) is not int or f not in (0, 1) or f != flags[0] for f in flags):
        raise ValueError("rank plans disagree on " + key)
    value = str(flags[0])
    if requested is not None and value != requested:
        raise ValueError("native admission changed " + key)
    return value


def shared_slot(plans, requested=None):
    value = _binary_layout(plans, "STREAM5_SHARED_SLOT", requested)
    if len(plans) == 1 and value == "1":
        raise ValueError("native admission changed STREAM5_SHARED_SLOT")
    return value


def compact_wire(plans, requested=None):
    value = _binary_layout(plans, "STREAM5_COMPACT_WIRE", requested)
    if value == "1" and len(plans) == 1:
        raise ValueError("single-rank compact transport is unavailable")
    if value is None and requested == "1":
        raise ValueError("native admission did not acknowledge compact transport")
    return value


def single_frontier(plans, requested=None):
    """Single GPU and multi-rank runs can both reuse an arena."""
    value = _binary_layout(plans, "single_frontier", requested)
    if any("single_frontier_binding" in p for p in plans):
        if value is None or any(type(p.get("single_frontier_binding")) is not int
                                or p["single_frontier_binding"] != 1 for p in plans):
            raise ValueError("invalid single_frontier binding cohort")
    return value


def validate_rank_plans(plans):
    """Validate rank geometry in Rust, retaining exact Python compatibility."""
    # Rust wheels predating negotiation validate only the original fields.
    if plans and all(isinstance(p, dict) for p in plans):
        shared_slot(plans)
        compact_wire(plans)
        single_frontier(plans)
    if _native_validate_rank_plans(plans) is True:
        return True
    return _python_validate_rank_plans(plans)


def tune_pipeline(inference_micro, baseline, *, admit, measure, deadline,
                  max_outer=None, rounds=None, tune_outer=True, candidate_profiles=None,
                  finish_planning=None):
    """Coordinate search with native rank admission and full-step measurements.

    Callbacks must observe the actual requested beam. Admission returns native
    plans for every rank; measurement returns correctness-gated Measurement
    records of identical global parent workloads. No plan estimate is a timing.
    """
    import time
    from dataclasses import replace
    from .calibration_stats import select
    from itertools import count
    if rounds is not None and (type(rounds) is not int or rounds < 1):
        raise ValueError('pipeline search rounds must be positive')
    if not callable(admit) or not callable(measure):
        raise TypeError('native admission and full-step measurement are required')
    if candidate_profiles is not None:
        return _tune_shortlist(inference_micro,baseline,candidate_profiles,admit,measure,
                               deadline,finish_planning)
    fixed = pipeline_candidates(inference_micro, baseline, max_outer=max_outer, tune_outer=tune_outer)[0][1]
    plans = admit(dict(fixed))
    validate_rank_plans(plans)
    validate_forward_batches(plans, inference_micro)
    effective = plans[0]['GLOBAL_BEAM_WIDTH_EFFECTIVE']
    world = len(plans)
    if tune_outer:
        local = max(rank_frontier_counts(plans))
        max_outer = max(inference_micro, local if max_outer is None else min(local, max_outer))
    measured_plans = {'baseline': plans[0]}
    profiles = {'baseline': fixed}
    samples = [replace(row, profile='baseline') for row in measure(dict(fixed), plans)]
    if not samples or any(len(row.seconds_by_rank) != world for row in samples):
        raise ValueError('baseline measurement is missing ranks')
    workload = samples[0].parents
    if any(row.parents != workload for row in samples):
        raise ValueError('baseline workload changed between repeats')
    winner, rejected = select(samples, baseline='baseline')
    current = fixed
    seen = {tuple(sorted(fixed.items()))}
    for round_index in (count() if rounds is None else range(rounds)):
        previous = winner.profile
        for name, environment in pipeline_candidates(inference_micro, current, max_outer=max_outer,
                                                         tune_outer=tune_outer, plan=measured_plans[previous]):
            identity = tuple(sorted(environment.items()))
            if identity in seen:
                continue
            if time.monotonic() >= deadline:
                break
            seen.add(identity)
            label = f'round-{round_index}-{name}'
            try:
                plans = admit(dict(environment))
                validate_rank_plans(plans)
                if plans[0]['GLOBAL_BEAM_WIDTH_EFFECTIVE'] != effective:
                    raise ValueError('candidate changes effective beam; timing is not comparable')
                if plans[0]['SHARD_COUNT'] != measured_plans['baseline']['SHARD_COUNT']:
                    raise ValueError('candidate changes the cutoff tie order')
                validate_forward_batches(plans, inference_micro)
                rows = list(measure(dict(environment), plans))
                if not rows or any(row.parents != workload or len(row.seconds_by_rank) != world for row in rows):
                    raise ValueError('candidate changes workload or omits rank timing')
            except (ValueError, MemoryError) as error:
                rejected[label] = str(error)
                continue
            profiles[label] = environment
            measured_plans[label] = plans[0]
            samples.extend(replace(row, profile=label) for row in rows)
        winner, statistical_rejections = select(samples, baseline='baseline')
        rejected.update(statistical_rejections)
        current = profiles[winner.profile]
        if winner.profile == previous or time.monotonic() >= deadline:
            break
    return {'environment': current, 'estimate': winner.__dict__,
            'rejected': rejected, 'effective_beam': effective,
            'workload_parents': workload, 'world_size': world,
            'measurements': [row.__dict__ for row in samples]}


def _tune_shortlist(micro,baseline,candidates,admit,measure,deadline,finish_planning):
    """Admit the caller's explicit profiles within the deadline, then release planning owners."""
    import time
    from dataclasses import replace
    from .calibration_stats import select
    from itertools import chain
    profiles={};plans_by_profile={};rejected={};effective=None
    try:
        for name,env in chain([('baseline',dict(baseline))], candidates):
            if name in profiles:raise ValueError('duplicate profile name')
            if env.get('BEAM_ENSEMBLE_INFERENCE_MICRO')!=str(micro):
                raise ValueError('downstream cannot change measured inference microbatch')
            if time.monotonic()>=deadline:break
            try:
                plans=admit(dict(env));validate_rank_plans(plans)
                validate_forward_batches(plans, micro)
                value=plans[0]['GLOBAL_BEAM_WIDTH_EFFECTIVE']
                if effective is not None and value!=effective:
                    raise ValueError('candidate changes exact frontier')
                if effective is not None and plans[0]['SHARD_COUNT'] != plans_by_profile['baseline'][0]['SHARD_COUNT']:
                    raise ValueError('candidate changes the cutoff tie order')
                effective=value
            except (ValueError,MemoryError) as error:
                if name=='baseline':raise
                rejected[name]=str(error);continue
            profiles[name]=dict(env);plans_by_profile[name]=plans
    finally:
        if finish_planning is not None:finish_planning()
    if 'baseline' not in profiles:raise ValueError('no admitted baseline within calibration deadline')
    samples=[];world=len(plans_by_profile['baseline'])
    for name,env in profiles.items():
        if name!='baseline' and time.monotonic()>=deadline:break
        try:
            rows=list(measure(dict(env),plans_by_profile[name]))
            if not rows or any(row.parents!=effective or len(row.seconds_by_rank)!=world for row in rows):
                raise ValueError('full-step measurement does not match admitted frontier/cohort')
            samples.extend(replace(row,profile=name) for row in rows)
        except (ValueError,MemoryError) as error:
            if name=='baseline':raise
            rejected[name]=str(error)
    winner,stat_rejected=select(samples,baseline='baseline');rejected.update(stat_rejected)
    return dict(environment=profiles[winner.profile],estimate=winner.__dict__,rejected=rejected,
        effective_beam=effective,workload_parents=effective,world_size=world,
        planning_scope='exact_requested_frontier',search_policy='bounded-shortlist-v1',
        measurements=[row.__dict__ for row in samples])
