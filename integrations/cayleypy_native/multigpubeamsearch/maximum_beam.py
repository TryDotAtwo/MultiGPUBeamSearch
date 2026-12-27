"""Size a logical frontier using the same native schedule as an integer request."""
import json
from pathlib import Path
import time
import math
from collections import Counter
from .beam_capacity import CapacityRejected
from .plan_session import NativePlanSession


def capacity_seed(calibration):
    """Reserve the fastest verified inference cohort before sizing the frontier."""
    from .inference_admission import measured_candidates
    candidates=measured_candidates(calibration)
    if not candidates:raise CapacityRejected('no verified inference batch for maximum frontier')
    seed=min(candidates,key=lambda row:row['estimate']['median'])
    return dict(calibration,**seed,capacity_bootstrap=dict(
        objective='fastest verified inference first; frontier uses remaining memory',
        unconstrained_batch=calibration['parent_batch']))


def refine_maximum(initial_capacity,initial_inference,*,tune,discover,max_rounds=None):
    """Bootstrap an unknown width, then bind inference to its exact width.

    A changed inference batch/reserve invalidates admission and requires a new
    capacity search. Never label the bootstrap's small-beam cache as exact.
    """
    capacity=initial_capacity;previous=initial_inference;history=[]
    visited=set()
    while max_rounds is None or len(history)<max_rounds:
        round_index=len(history)
        beam=capacity['effective_beam']
        state=(beam,previous['parent_batch'],previous['reserve_bytes'])
        if type(beam) is not int or beam<=0 or state in visited:
            raise RuntimeError('maximum inference/admission did not converge to a positive stable width')
        visited.add(state)
        calibration=tune(beam,round_index)
        if calibration.get('signature',{}).get('requested_beam_width')!=beam:
            raise ValueError('maximum inference receipt is not bound to the exact frontier')
        rejection=calibration.get('rejected',{}).get(str(previous['parent_batch']), '')
        if 'GPU telemetry' in rejection:
            raise RuntimeError('cannot confirm inference winner: previous fastest batch '
                'has missing, incomplete or throttled GPU telemetry; maximum frontier '
                'must not expand by treating that cohort as a slower batch')
        changed=any(calibration[key]!=previous[key] for key in ('parent_batch','reserve_bytes'))
        if changed:capacity=discover(calibration,round_index)
        history.append(dict(beam=beam,parent_batch=calibration['parent_batch'],
                            reserve_bytes=calibration['reserve_bytes'],readmitted=changed))
        if capacity['effective_beam']==beam:
            capacity['inference_refinement']=history
            return capacity,calibration
        previous=calibration
    raise RuntimeError('maximum frontier/inference calibration did not converge')


def position_orbits(generators, size):
    """Components of gather edges equal position orbits of finite permutations."""
    roots=list(range(size))
    def root(i):
        while roots[i]!=i:
            roots[i]=roots[roots[i]]
            i=roots[i]
        return i
    for gather in generators:
        for i,j in enumerate(gather):
            roots[root(i)]=root(j)
    groups={}
    for i in range(size):
        groups.setdefault(root(i),[]).append(i)
    return tuple(tuple(group) for group in groups.values())


def orbit_bound(contract):
    """An upper bound only. A move may couple otherwise disjoint orbits."""
    groups=position_orbits(contract.generators,contract.state_len)
    bound=1
    for group in groups:
        arrangements=math.factorial(len(group))
        for n in Counter(contract.start[i] for i in group).values():
            arrangements//=math.factorial(n)
        bound*=arrangements
    return bound, [len(group) for group in groups]


def parallel_plan(plans):
    """Compare real concurrency before/after admission, on every rank.

    A group contains sequential submissions per lane, but also defines
    the size of the threshold grid. Preserve one resident wave where
    useful work permits. A larger cold packet is not a hardware minimum.
    """
    for plan in plans:
        keys=('preferred_sort_slots','preferred_ring_count','resident_staging_slots',
              'STREAM4_ACTIVE_SORT_SLOTS','RING_COUNT','STREAM3_RING_SLOTS','STREAM1_CONCURRENCY')
        if any(type(plan.get(k)) is not int or plan[k]<=0 for k in keys):
            raise ValueError('native scheduler must report pre-admission concurrency')
        if (plan['STREAM4_ACTIVE_SORT_SLOTS'] < plan['preferred_sort_slots'] or
                plan['RING_COUNT'] < plan['preferred_ring_count'] or
                plan['STREAM3_RING_SLOTS'] < max(plan['STREAM1_CONCURRENCY'],plan['resident_staging_slots'])):
            return False
    return True


def size_regular(upper, *, admit, deadline, try_ceiling=False):
    """Find a tested lower estimate near the fixed-width admission boundary.

    Automatic geometry can switch with K. Bisection is a proposal strategy,
    never a monotonicity or global-optimality proof. Only an actual all-rank
    acceptance can be deployed. Storage alignment does not round logical K.
    """
    from .pipeline_profiles import validate_rank_plans
    if type(upper) is not int or upper<1:
        raise CapacityRejected('no positive frontier within the graph and device bounds')
    low,high=0,upper+1
    winner=None
    checks=[]
    while high-low>1 and time.monotonic()<deadline:
        # A finite graph or depth can cap K far below memory capacity.
        # One ordinary admission of that value then proves maximality.
        k=upper if try_ceiling and not checks else (low+high)//2
        try:
            plans=admit(k,{})
            validate_rank_plans(plans)
            if plans[0]['GLOBAL_BEAM_WIDTH_EFFECTIVE']!=k:
                raise ValueError('regular planner changed K')
            reason='admitted' if parallel_plan(plans) else 'reduced_parallelism'
        except CapacityRejected:
            reason='capacity'
        checks.append(dict(beam=k,status=reason))
        if reason=='admitted':
            low,winner=k,plans
        else:
            high=k
    if winner is None:
        if high-low>1:
            raise TimeoutError('capacity planning deadline expired before admission')
        raise CapacityRejected('no frontier admitted with ordinary execution parallelism')
    return dict(requested_beam=low,effective_beam=low,profile={},plans=winner,
        probes=len(checks),upper_rejected_beam=high if high<=upper else None,
        search_complete=high-low==1,global_optimum_proven=low==upper,full_step_verified=False,
        sizing_checks=checks,profiles='ordinary fixed-width automatic planner',
        flush_policy='ordinary fixed-width planner',memory_ceiling=None,
        capacity_scope='admitted width estimate preserving configured parallelism')


def discover_capacity(contract,runtime,devices,environment,runner,run_dir,*,
                      seconds=None,working=False,deadline=None,domain=None):
    started=time.monotonic()
    if deadline is None:
        if seconds is None:
            raise ValueError('capacity planning requires a time budget')
        deadline=started+seconds
    elif seconds is not None:
        deadline=min(deadline,started+seconds)
    import torch
    if runtime.build_metadata.get('plan_calibration_protocol')!='json-session-v1':
        raise RuntimeError('maximum beam requires the verified persistent native planner')
    world=len(devices)
    storage=runtime.build_metadata['shape']['storage_len']
    free_ceiling=min(torch.cuda.get_device_properties(d).total_memory for d in devices)
    # Current states coexist with two CandidateMeta banks, each holding
    # at least the local logical width. Final target indices are uint32.
    physical=min((1<<32)-1,free_ceiling//(storage+2*32))*world
    arrangements,orbits=orbit_bound(contract)
    if domain is None:
        from .permutation_frontier import layer_domain
        domain=layer_domain(contract,ceiling=physical)
    upper=min(physical,arrangements,domain['upper_bound'])
    if deadline<=time.monotonic():
        raise TimeoutError('capacity planning deadline expired')
    with NativePlanSession(runner,environment,world,Path(run_dir)/'capacity-session',deadline=deadline) as session:
        data=size_regular(upper,admit=session.admit,deadline=deadline,try_ceiling=upper<physical)
    data.update(wall_seconds=time.monotonic()-started,upper_bound=upper,
        position_orbit_sizes=orbits,orbit_bound=arrangements,reachable_orbit_verified=False,
        layer_domain=domain,
        upper_bound_source='current state, two banks, local index, orbit counts and equal-length actions')
    (Path(run_dir)/'maximum-beam.json').write_text(json.dumps(data,indent=2))
    return data


def working_profile(memory_capacity,alignment):
    """Freeze enough arrivals to amortize a survivor-slab sort, preserving batch."""
    capacity=max(int(p['SHARD_CAPACITY_CANDIDATES']) for p in memory_capacity.plans)
    flush=max(8*alignment,((capacity+alignment-1)//alignment)*alignment)
    return dict(memory_capacity.profile,BEAM_STREAM4_BATCH_CANDIDATES=str(flush))
