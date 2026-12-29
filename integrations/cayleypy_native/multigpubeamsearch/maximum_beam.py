"""Size a logical frontier using the same native schedule as an integer request."""
import json
from pathlib import Path
import time
import math
from collections import Counter
from .beam_capacity import CapacityRejected
from .plan_session import NativePlanSession


def capacity_environment():
    """Load code and module data before asking CUDA how many bytes are free.

    A selected frontier may spend nearly every free page. Late loading of
    a finalization kernel can otherwise invalidate an admitted layout.
    Apply the same policy to both the sizing and the execution subprocess.
    """
    return {"CUDA_MODULE_LOADING": "EAGER", "CUDA_MODULE_DATA_LOADING": "EAGER"}


def _capacity_control(calibration, previous=None):
    """Use the calibrated choice at every sizing boundary.

    A lower median alone cannot override an overlapping timing interval.
    Only fixed-width admission can fall back after a native rejection.
    """
    from .inference_admission import measured_candidates

    batch = calibration['parent_batch']
    protected = batch if previous is None else previous['parent_batch']
    if 'GPU telemetry' in calibration.get('rejected', {}).get(str(protected), ''):
        raise RuntimeError('cannot confirm inference winner: selected batch '
                           'has missing, incomplete or throttled GPU telemetry')
    if previous is not None and 'records' not in calibration:
        # The standalone refinement callback can supply a bound summary.
        return calibration
    rows = [row for row in calibration['records'] if row['batch'] == batch]
    verified = measured_candidates(dict(calibration, records=rows))
    if type(batch) is not int or not verified:
        raise CapacityRejected('selected inference batch lacks a verified cohort')
    return dict(calibration, **verified[0])


def capacity_seed(calibration):
    """Reserve the selected inference cohort before sizing the frontier."""
    return dict(_capacity_control(calibration), capacity_bootstrap=dict(
        objective='reserve the verified calibration choice before sizing the frontier',
        unconstrained_batch=calibration['parent_batch']))


def _admission_identity(calibration):
    """Only changes to executed work or its memory invalidate this measurement."""
    from .inference_admission import bind_folded_input
    env = {}
    bind_folded_input(env, calibration, calibration.get("signature", {}).get("world_size"))
    return (calibration["parent_batch"], calibration["reserve_bytes"],
            env.get("BEAM_STREAM1_FOLDED_PROFILE"))


def refine_maximum(initial_capacity,initial_inference,*,tune,discover,max_rounds=None):
    """Bootstrap an unknown width, then bind inference to its exact width.

    A changed batch, reserve or per-rank input kernel requires a new
    capacity search. Never label the bootstrap's small-beam cache as exact.
    """
    capacity=initial_capacity;previous=initial_inference;history=[]
    visited=set()
    while max_rounds is None or len(history)<max_rounds:
        round_index=len(history)
        beam=capacity['effective_beam']
        previous_identity = _admission_identity(previous)
        state = (beam, previous_identity)
        if type(beam) is not int or beam<=0 or state in visited:
            raise RuntimeError('maximum inference/admission did not converge to a positive stable width')
        visited.add(state)
        measured=tune(beam,round_index)
        requested=measured.get('signature',{}).get('requested_beam_width')
        if type(requested) is not int or requested!=beam:
            raise ValueError('maximum inference receipt is not bound to the exact frontier')
        calibration=_capacity_control(measured,previous)
        changed = _admission_identity(calibration) != previous_identity
        if changed:capacity=discover(calibration,round_index)
        history.append(dict(beam=beam,parent_batch=calibration['parent_batch'],
                            reserve_bytes=calibration['reserve_bytes'],readmitted=changed))
        if type(capacity['effective_beam']) is int and capacity['effective_beam']==beam:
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


def parallel_plan(plans, *, control=None):
    """Compare real concurrency before/after admission, on every rank.

    A group contains sequential submissions per lane, but also defines
    the size of the threshold grid. Preserve one resident wave where
    useful work permits. A larger cold packet is not a hardware minimum.
    """
    if control is None:
        control = plans
    if not plans or len(plans) != len(control):
        raise ValueError('missing scheduler rank cohort')
    for plan, before in zip(plans, control):
        targets=('preferred_sort_slots','preferred_ring_count','resident_staging_slots')
        live=('STREAM4_ACTIVE_SORT_SLOTS','RING_COUNT','STREAM3_RING_SLOTS','STREAM1_CONCURRENCY')
        if any(type(row.get(k)) is not int or row[k]<=0
               for row, keys in ((before, targets), (plan, live)) for k in keys):
            raise ValueError('native scheduler must report pre-admission concurrency')
        if (plan['STREAM4_ACTIVE_SORT_SLOTS'] < before['preferred_sort_slots'] or
                plan['RING_COUNT'] < before['preferred_ring_count'] or
                plan['STREAM3_RING_SLOTS'] < max(plan['STREAM1_CONCURRENCY'],before['resident_staging_slots'])):
            return False
    return True


def size_regular(upper, *, admit, deadline, try_ceiling=False, confirm=None):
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
    def status(k, plans):
        validate_rank_plans(plans)
        if plans[0]['GLOBAL_BEAM_WIDTH_EFFECTIVE'] != k:
            raise ValueError('regular planner changed K')
        return 'admitted' if parallel_plan(plans) else 'reduced_parallelism'

    # Ordinary bisection is arithmetic. Only a failed terminal allocation
    # warrants a physical search: the arithmetic boundary is then insufficient.
    def predicted(k):
        try:
            return status(k, admit(k, {})) == 'admitted'
        except CapacityRejected:
            return False

    physical_search = False
    while True:
        while high-low>1 and time.monotonic()<deadline:
            k=upper if try_ceiling and not checks else (low+high)//2
            recovery = physical_search
            try:
                plans=admit(k,{})
                reason=status(k, plans)
                if recovery and reason=='admitted':
                    before=plans[0].get('gpu_headroom_bytes')
                    plans=confirm(k, {}, plans)
                    reason=status(k, plans)
                    # A later, successful upload may reveal the missing
                    # charge. Revisit the refused width under that budget.
                    # No inference from neighbouring K can certify a fit.
                    if (reason=='admitted' and before is not None
                            and plans[0]['gpu_headroom_bytes'] > before and high-k>1):
                        physical_search=predicted(high)
            except CapacityRejected:
                reason='capacity'
            receipt=dict(beam=k,status=reason)
            if recovery:
                receipt['recovery']=True
                if not physical_search:
                    receipt['recovery_repriced_upper']=high
            checks.append(receipt)
            if reason=='admitted':
                low,winner=k,plans
            else:
                high=k
        if winner is None or confirm is None:
            break
        try:
            winner=confirm(low, {}, winner)
            result=status(low, winner)
        except CapacityRejected:
            result='capacity'
        if result=='admitted':
            break
        # An observed charge can invalidate the entire arithmetic interval.
        # Do not publish any arithmetic-only lower bound after a rejection.
        # A measured high-water mark can explain the refusal entirely.
        # In that case another batch of allocations would only re-measure
        # the same charge. Fall back to physical bisection only if the
        # actual failed K would still be accepted by the updated model.
        physical_search=predicted(low)
        checks.append(dict(beam=low, status=result, terminal_rejection=True,
                           physical_recovery=physical_search))
        high,low,winner=low,0,None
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
        arm = getattr(session, "arm_startup_measurement", None)
        if arm is not None:
            arm()
        data=size_regular(upper,admit=session.admit,deadline=deadline,try_ceiling=upper<physical,
                          confirm=getattr(session, 'confirm_startup', None))
        from .pipeline_profiles import shared_slot, single_frontier
        arena = single_frontier(data['plans'], environment.get('BEAM_SINGLE_FRONTIER'))
        if arena is not None:
            data['profile']['BEAM_SINGLE_FRONTIER'] = arena
        slot = shared_slot(data['plans'], environment.get('BEAM_STREAM5_SHARED_SLOT'))
        if slot is not None and world > 1:
            data['profile']['BEAM_STREAM5_SHARED_SLOT'] = slot
        if getattr(session, 'startup', None) is not None:
            data['startup'] = dict(session.startup, profile={
                k: data['profile'].get(k, environment.get(k)) for k in (
                    'BEAM_B_MICRO', 'BEAM_ENSEMBLE_INFERENCE_MICRO', 'BEAM_ENSEMBLE_RESERVE_BYTES',
                    'BEAM_STREAM1_FOLDED_PROFILE', 'BEAM_STREAM5_SHARED_SLOT', 'BEAM_SINGLE_FRONTIER',
                    'BEAM_COMPACT_HISTORY')
            })
    data.update(wall_seconds=time.monotonic()-started,upper_bound=upper,physical_ceiling=physical,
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
