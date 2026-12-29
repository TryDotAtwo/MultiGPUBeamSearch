"""Exact-workload component receipts; cached plans never replace admission."""
from __future__ import annotations
import hashlib
import json
import math
import uuid
from pathlib import Path

from .inference_domain import MAX_PROBE_BATCH
from .autotune import valid_cached_profile
from .pipeline_profiles import (TUNABLE_KEYS, preserves_forward_batches, validate_rank_plans,
                                single_frontier, validate_ring_depth)

KEYS=TUNABLE_KEYS|{'BEAM_ENSEMBLE_INFERENCE_MICRO'}


def cache_identity(inference, environment, *, beam, world, full_frontier):
    signature=inference.get('signature',{})
    if (signature.get('requested_beam_width')!=beam or signature.get('world_size')!=world
            or not valid_cached_profile(inference,signature,signature.get('max_batch',MAX_PROBE_BATCH))):
        return None
    from .profile_heuristics import POLICY
    return dict(schema=6,policy=POLICY,signature=signature,
        parent_batch=inference['parent_batch'],reserve_bytes=inference['reserve_bytes'],
        full_frontier=bool(full_frontier),
        policy_environment={k:v for k,v in environment.items()
            if (k.startswith('BEAM_') or k.startswith('NCCL_'))
            and k not in {'BEAM_NCCL_RUN_ID','BEAM_PUZZLE_INFO_JSON','BEAM_TEST_CSV'}
            and not k.endswith(('_PATH','_FILE','_DIR'))})


def cache_path(root,identity):
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    return Path(root)/'pipeline-profiles'/f'{key}.json'


def _native_component_receipt(data, identity):
    if identity.get('full_frontier', False):
        return None
    try:
        from .errors import NativeUnavailable
        from .rust_control import extension
        native = extension()
    except (ImportError, NativeUnavailable):
        return None
    validator = getattr(native, 'validate_pipeline_profile_receipt', None)
    if not callable(validator):
        return None
    try:
        result = validator(json.dumps(data), json.dumps(identity))
    except (TypeError, ValueError, OverflowError):
        return None
    return result if result is None or type(result) is bool else None


def _matches_forward_batches(data, identity):
    """Bind the dispatched rows to admitted parents, even with an older wheel."""
    try:
        context = identity.get("adaptive_context", {})
        factor = context.get("outer_rows_per_parent", 1)
        signature = identity["signature"]
        width, world = signature["requested_beam_width"], signature["world_size"]
        if any(type(n) is not int or n < 1 for n in (width, world, factor)):
            return False
        chosen = next(row for row in data["tested"] if row["name"] == data["selection"])
        # A cached proposal can agree with its own readmission and disagree
        # with today's control. The latter defines the semantic tie domain.
        fixed = context.get("logical_shards")
        if fixed is not None:
            if type(fixed) is not int or fixed < 1 or data["environment"].get("BEAM_SHARD_COUNT") != str(fixed):
                return False
            for row in data["tested"]:
                if "plans" in row and any(p["SHARD_COUNT"] != fixed for p in row["plans"]):
                    return False
        requested = identity.get("policy_environment", {}).get("BEAM_SINGLE_FRONTIER")
        arena = single_frontier(chosen["plans"], requested)
        if any(single_frontier(row["plans"], requested) != arena
               for row in data["tested"] if "plans" in row):
            return False
        outer = chosen["plans"][0]["B_MICRO"]
        return (preserves_forward_batches(outer, identity["parent_batch"],
                    (width - 1) // world + 1,
                    may_group=context.get("outer_may_group_forwards", True))
                and int(data["environment"]["BEAM_B_MICRO"]) == outer * factor)
    except (AttributeError, IndexError, KeyError, StopIteration, TypeError, ValueError):
        return False


def valid_receipt(data,identity):
    """Use Rust for component receipts; retain Python as the compatibility path."""
    native = _native_component_receipt(data, identity)
    if native is not None:
        return native and _matches_forward_batches(data, identity)
    return _valid_receipt_python(data, identity)


def _valid_receipt_python(data,identity):
    """Reject incomplete cohorts and arbitrary environment injection."""
    try:
        if data['cache_identity']!=identity:return False
        full=identity.get('full_frontier',False)
        if data['phase']!=('pipeline_measured' if full else 'component_calibrated'):return False
        if data.get('pipeline_verified') is not full:return False
        env=data['environment'];micro=identity['parent_batch'];world=identity['signature']['world_size']
        if set(env)-KEYS or env.get('BEAM_ENSEMBLE_INFERENCE_MICRO')!=str(micro):return False
        if any(type(v) is not str or not v.isascii() or not v.isdecimal()
               or not 0<int(v)<2**32 for v in env.values()):return False
        chosen=[r for r in data['tested'] if r['name']==data['selection']]
        if len(chosen)!=1 or chosen[0]['environment']!=env:return False
        plans=chosen[0]['plans'];validate_rank_plans(plans)
        validate_ring_depth(plans, env)
        if len(plans)!=world or not _matches_forward_batches(data, identity):return False
        if data['requested_beam_width']!=identity['signature']['requested_beam_width']:return False
        if plans[0]['GLOBAL_BEAM_WIDTH_EFFECTIVE']!=data['requested_beam_effective']:return False
        if plans[0]['GLOBAL_BEAM_WIDTH_EFFECTIVE']!=data['requested_beam_width']:return False
        rows=chosen[0]['rank_measurements']
        if len(rows)!=world or {r['rank'] for r in rows}!=set(range(world)):return False
        for row in rows:
            if row.get('correctness_passed') is not True or row.get('full_step_verified') is not False:return False
            if row['shard_capacity']!=plans[row['rank']]['SHARD_CAPACITY_CANDIDATES']:return False
        from .component_observations import cohort_size
        cohort_size(rows)
        if full:
            from .calibration_stats import full_step_samples,select
            if data.get('measurement_scope')!='full_requested_frontier' or data.get('full_grid_complete') is not True:return False
            growth = identity.get('adaptive_context', {}).get('natural_growth')
            if growth and 'full_step_sample_protocol' in growth and data.get('fixture') != growth:
                return False
            samples=full_step_samples(data['full_comparison_measurements'], growth)
            names={r['name'] for r in data['tested'] if 'plans' in r and 'environment' in r}
            # The trace is part of the receipt for every adaptive policy.
            # Version changes must never turn a partial comparison into a hit.
            if 'adaptive_context' in identity or 'adaptive_search' in data or 'full_tested' in data:
                search=data['adaptive_search']
                if search['context']!=identity['adaptive_context']:return False
                if search['stop_reason'] not in {'round_limit','no_new_admissible_neighbors','no_statistically_separated_gain'}:return False
                measured=data['full_tested']
                traced=search['coarse_full_tested']+[name for row in search['rounds'] for name in row['full_tested']]
                if measured!=traced or 'baseline' not in measured:return False
                if len(measured)!=len(set(measured)) or not set(measured)<=names:return False
                names=set(measured)
            if {r.profile for r in samples}!=names:return False
            if any(r.parents!=data['requested_beam_effective'] or len(r.seconds_by_rank)!=world for r in samples):return False
            winner,_=select(samples,baseline='baseline')
            if winner.profile!=data['selection'] or winner.__dict__!=data['estimate']:return False
            if data['measurements']!=[r for r in data['full_comparison_measurements'] if r['profile']==winner.profile]:return False
        return True
    except (KeyError,ValueError,TypeError,OverflowError):return False


def read_profile(path,identity,admit):
    try:
        data=json.loads(path.read_text())
        if not valid_receipt(data,identity):return None
        plans=admit(data['environment'])  # Fresh all-rank VRAM admission is mandatory.
        validate_rank_plans(plans)
        validate_ring_depth(plans, data['environment'])
        if plans[0]['GLOBAL_BEAM_WIDTH_EFFECTIVE']!=data['requested_beam_effective']:return None
        row_factor=identity.get('adaptive_context',{}).get('outer_rows_per_parent',1)
        if plans[0]['B_MICRO']*row_factor!=int(data['environment']['BEAM_B_MICRO']):return None
        old=next(r['plans'] for r in data['tested'] if r['name']==data['selection'])
        geometry=('GLOBAL_BEAM_WIDTH_EFFECTIVE','frontier_state_capacity','B_MICRO',
            'WORLD_SIZE','SHARD_COUNT','SHARD_CAPACITY_CANDIDATES','STREAM3_RING_SLOTS','RING_COUNT',
            'STREAM4_ACTIVE_SORT_SLOTS','STREAM4_BATCH_CANDIDATES','STREAM4_BATCH_ALIGNMENT')
        if any(a[k]!=b[k] for a,b in zip(old,plans) for k in geometry):return None
        if len(plans)!=len(old):return None
        from .pipeline_profiles import shared_slot, compact_wire
        policy = identity.get('policy_environment', {})
        if (shared_slot(old) != shared_slot(plans, policy.get('BEAM_STREAM5_SHARED_SLOT'))
                or compact_wire(old) != compact_wire(plans, policy.get('BEAM_STREAM5_COMPACT_WIRE'))
                or single_frontier(old) != single_frontier(plans, policy.get('BEAM_SINGLE_FRONTIER'))):
            return None
        return dict(data,cache_hit=True,current_rank_plans=plans,
            cache_validation='fresh_all_rank_admission_and_geometry',
            measurement_scope=('full_requested_frontier' if identity.get('full_frontier')
                else 'cached_exact_capacities_with_fresh_admission'))
    except (OSError,ValueError,KeyError,TypeError):return None


def write_profile(path,identity,data):
    record=dict(data,cache_identity=identity)
    if not valid_receipt(record,identity):return
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.'+uuid.uuid4().hex+'.tmp')
    temporary.write_text(json.dumps(record,indent=2))
    temporary.replace(path)
