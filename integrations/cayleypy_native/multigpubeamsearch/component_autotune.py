"""Bounded exact-capacity service probes; no small-frontier profile transfer."""
from __future__ import annotations
import json
import math
import statistics
import time

from .errors import NativeUnavailable


def service_envelope(rows, plan, *, moves, inference_seconds, parent_batch):
    estimate, _ = _evaluate_component_costs(
        rows, plan, moves=moves, inference_seconds=inference_seconds, include_repeats=False)
    return estimate


def _evaluate_component_costs(rows, plan, *, moves, inference_seconds, include_repeats):
    from .rust_control import extension

    try:
        evaluate = getattr(extension(), "evaluate_public_component_costs", None)
    except NativeUnavailable:
        evaluate = None
    if evaluate is not None:
        estimate, repeats = json.loads(evaluate(rows, plan, moves, inference_seconds, include_repeats))
        return estimate, repeats

    estimate = _service_envelope_python(rows, plan, moves=moves, inference_seconds=inference_seconds)
    repeats = []
    if include_repeats:
        for index in range(5):
            cohort = []
            for row in rows:
                sample = dict(row)
                for key in ("stream3_seconds", "stream4_group_seconds", "union_seconds"):
                    sample[key] = [row[key][index]]
                sample["transport"] = [
                    dict(volume, seconds=[volume["seconds"][index]])
                    for volume in row["transport"]
                ]
                cohort.append(sample)
            repeats.append(_service_envelope_python(
                cohort, plan, moves=moves,
                inference_seconds=inference_seconds)["downstream_service_work_seconds"])
    return estimate, repeats


def _service_envelope_python(rows, plan, *, moves, inference_seconds):
    """Conservative scheduling proxy, NOT a measured complete depth.

    Sort cost is measured at actual C with actual concurrent lanes. Transport
    interpolation is restricted to its two measured volumes. Gross candidates
    assume no rejection; graph-specific acceptance and interference are unknown.
    """
    n=plan['frontier_state_capacity'];gross=n*moves
    q=rows[0]['outer_candidates'];c=rows[0]['shard_capacity']
    def slow(name):return max(statistics.median(r[name]) for r in rows)
    # Inference estimate is slowest-rank seconds / GLOBAL parent count.
    t1=n*plan['WORLD_SIZE']*inference_seconds
    t3=math.ceil(gross/q)*slow('stream3_seconds')
    jobs=rows[0]['sort_jobs_concurrent']
    trigger=min(plan['STREAM4_BATCH_CANDIDATES'],c)
    sort_jobs=plan['SHARD_COUNT']*math.ceil(math.ceil(gross/plan['SHARD_COUNT'])/trigger)
    t4=math.ceil(sort_jobs/jobs)*slow('stream4_group_seconds')
    transport=0.0
    if rows[0]['transport']:
        transport=max(math.ceil(gross/r['transport'][-1]['items'])*
            statistics.median(r['transport'][-1]['seconds']) for r in rows)
    union=plan['SHARD_COUNT']*slow('union_seconds')
    return {'service_envelope_seconds':max(t1,t3,t4,transport)+union,
            # A max-only envelope ties profiles once transport dominates and
            # ignores sort pressure on the inference producer. Minimize total
            # service work; do not claim its sum is an actual depth duration.
            'service_work_seconds':t1+t3+t4+transport+union,
            'downstream_service_work_seconds':t3+t4+transport+union,
            'inference_seconds':t1,'stream3_seconds':t3,'stream4_seconds':t4,
            'transport_seconds':transport,'union_seconds':union,
            'scope':'isolated exact-capacity service envelope; not full-step timing'}


def service_geometry(rows,plan,*,moves,inference):
    """Arrival/service bounds; only native admission can accept the proposal."""
    from .beam_geometry import round_up,staging_from_release_latency
    median=inference['estimate']['median'];world=plan['WORLD_SIZE']
    arrival=moves/(median*world)
    sort=max(statistics.median(r['stream4_group_seconds'])/r['sort_jobs_concurrent'] for r in rows)
    native_floor=math.ceil(plan['frontier_state_capacity']*moves/plan['SHARD_COUNT']/4)
    desired=min(plan['SHARD_CAPACITY_CANDIDATES'],native_floor,max(1,math.ceil(arrival*sort/.8)))
    trigger=round_up(desired,plan['STREAM4_BATCH_ALIGNMENT'])
    release=max(sorted(r['stream3_seconds'])[4]+(
        sorted(r['transport'][-1]['seconds'])[4] if r['transport'] else 0) for r in rows)
    producer=inference['parent_batch']*world*median
    ring=min(8,staging_from_release_latency(release,producer))
    return {'BEAM_STREAM4_BATCH_CANDIDATES':str(trigger),'BEAM_STREAM3_RING_SLOTS':str(ring)}


def tune_components(probe, session, plans, baseline, candidates, *, moves, inference, candidate_factory=None):
    admitted=[('baseline',dict(baseline),plans)]
    persistent=session is not None and session.supports_components
    if not persistent:
        if session is not None:session.close()
        probe.planning_session=None
    tested=[]
    samples=[]
    from .calibration_stats import Measurement,estimate as estimate_samples,select
    for name,env,target in admitted:
        if time.monotonic()>=probe.deadline:break
        try:
            rows=probe.measure_components(env,target,move_count=moves)
            estimate, repeat_costs = _evaluate_component_costs(
                rows, target[0], moves=moves, inference_seconds=inference['estimate']['median'],
                include_repeats=True)
            tested.append({'name':name,'environment':env,'plans':target,
                           'rank_measurements':rows,'estimate':estimate})
            if name=='baseline':
                proposal=service_geometry(rows,target[0],moves=moves,inference=inference)
                proposed=[('service-batch',dict(baseline,
                    BEAM_STREAM4_BATCH_CANDIDATES=proposal['BEAM_STREAM4_BATCH_CANDIDATES']))]
                # The service-latency batch is not a throughput upper bound:
                # repeated C-sized merges can dominate at very large beams.
                # Compare a bounded larger flush batch at the exact same C.
                from .beam_geometry import round_up
                bulk=round_up(min(target[0]['SHARD_CAPACITY_CANDIDATES'],
                    math.ceil(target[0]['frontier_state_capacity']*moves/target[0]['SHARD_COUNT']/4)),
                    target[0]['STREAM4_BATCH_ALIGNMENT'])
                if bulk>int(proposal['BEAM_STREAM4_BATCH_CANDIDATES']):
                    proposed.append(('throughput-batch',dict(baseline,
                        BEAM_STREAM4_BATCH_CANDIDATES=str(bulk))))
                if candidates:
                    candidate_name,candidate_env=candidates[0]
                    proposed.append((candidate_name,dict(candidate_env,**proposal)))
                else:
                    proposed.append(('service-staging',dict(baseline,**proposal)))
                if proposal['BEAM_STREAM3_RING_SLOTS']!=baseline['BEAM_STREAM3_RING_SLOTS']:
                    # Do not let a smaller flush batch mask a staging gain.
                    proposed.append(('staging-only',dict(baseline,
                        BEAM_STREAM3_RING_SLOTS=proposal['BEAM_STREAM3_RING_SLOTS'])))
                # Keep the inference winner frozen while testing amortization
                # of dispatch/transport over two inference batches. Admission
                # must preserve the exact frontier; no rounded smaller proxy.
                outer=int(baseline['BEAM_B_MICRO'])
                if outer*2<=target[0]['frontier_state_capacity']:
                    # Keep the existing flush batch: changing it as well can
                    # reject or slow this candidate for an unrelated reason.
                    # Halve staging to preserve its producer-buffer footprint.
                    staging=max(2,(int(baseline['BEAM_STREAM3_RING_SLOTS'])+1)//2)
                    proposed.append(('outer-double',dict(baseline,
                        BEAM_B_MICRO=str(outer*2),BEAM_STREAM3_RING_SLOTS=str(staging))))
                lanes=int(baseline['BEAM_STREAM4_ACTIVE_SORT_SLOTS'])
                alternative=min(target[0]['SHARD_COUNT'],lanes*2) if lanes==1 else max(1,lanes//2)
                if alternative!=lanes:
                    proposed.append(('sort-lanes-'+str(alternative),dict(baseline,
                        BEAM_STREAM4_ACTIVE_SORT_SLOTS=str(alternative))))
                if candidate_factory is not None:
                    proposed=candidate_factory(rows,target[0],proposal)
                # Close all native memory owners before measuring another profile.
                from .plan_session import NativePlanSession
                from contextlib import nullcontext
                owner=(nullcontext(session) if persistent else NativePlanSession(probe.runner,probe.environment,
                    probe.world,probe.directory/'service-plans',deadline=probe.deadline))
                with owner as planner:
                    for next_name,next_env in proposed:
                        try:
                            next_plans=planner.admit(probe.beam,next_env)
                            if next_plans[0]['GLOBAL_BEAM_WIDTH_EFFECTIVE']==plans[0]['GLOBAL_BEAM_WIDTH_EFFECTIVE']:
                                admitted.append((next_name,next_env,next_plans))
                        except ValueError as error:
                            tested.append({"name":next_name,"rejected":str(error)})
                            continue
            # Frozen inference is a constant, not an improvement hurdle.
            samples.extend(Measurement(name, plans[0]['GLOBAL_BEAM_WIDTH_EFFECTIVE'],
                (cost,), True, True) for cost in repeat_costs)
        except ValueError as error:
            if name=='baseline':raise
            tested.append({'name':name,'rejected':str(error)})
    valid=[r for r in tested if 'estimate' in r]
    if not valid:raise ValueError('no verified component profile')
    baseline_retry={'status':'not_needed','attempts':0}
    try:
        estimate_samples('baseline',samples)
    except ValueError as initial_error:
        if str(initial_error)!='unstable timing samples':
            raise
        if time.monotonic()>=probe.deadline:
            raise ValueError('baseline component calibration unstable; retry skipped because calibration budget expired') from initial_error
        baseline_result=next((row for row in tested if row['name']=='baseline'),None)
        if baseline_result is None:
            raise ValueError('baseline component calibration unstable; no baseline receipt is available for retry') from initial_error
        try:
            retry_rows=probe.measure_components(baseline_result['environment'],
                baseline_result['plans'],move_count=moves)
        except ValueError as retry_error:
            baseline_result['baseline_retry']={'status':'failed','attempts':1,
                'initial_error':str(initial_error),'retry_error':str(retry_error)}
            raise ValueError('baseline component calibration retry failed after initial instability: '+str(retry_error)) from retry_error
        retry_cost, retry_repeats = _evaluate_component_costs(
            retry_rows, baseline_result['plans'][0], moves=moves,
            inference_seconds=inference['estimate']['median'], include_repeats=True)
        retry_samples = [Measurement('baseline',
            baseline_result['plans'][0]['GLOBAL_BEAM_WIDTH_EFFECTIVE'], (cost,), True, True)
            for cost in retry_repeats]
        try:
            retry_estimate=estimate_samples('baseline',retry_samples)
        except ValueError as retry_error:
            baseline_result['baseline_retry']={'status':'failed','attempts':1,
                'initial_error':str(initial_error),'retry_error':str(retry_error),
                'rank_measurements':retry_rows}
            raise ValueError('baseline component calibration unstable after 1 retry: '+str(retry_error)) from retry_error
        baseline_result['initial_rank_measurements']=baseline_result['rank_measurements']
        baseline_result['rank_measurements']=retry_rows
        baseline_result['initial_estimate']=baseline_result['estimate']
        baseline_result['estimate']=retry_cost
        baseline_retry={'status':'recovered','attempts':1,'initial_error':str(initial_error),
            'estimate':retry_estimate.__dict__}
        baseline_result['baseline_retry']=baseline_retry
        samples=[row for row in samples if row.profile!='baseline']+retry_samples
    winner,rejected=select(samples,baseline='baseline',min_improvement=.05)
    best=next(r for r in valid if r['name']==winner.profile)
    return {'phase':'component_calibrated','environment':best['environment'],
            'requested_beam_effective':plans[0]['GLOBAL_BEAM_WIDTH_EFFECTIVE'],
            'workload_parents':plans[0]['GLOBAL_BEAM_WIDTH_EFFECTIVE'],
            'measurement_scope':'exact_admitted_component_capacities',
            'pipeline_verified':False,'cache_hit':False,'tested':tested,
            'selection':best['name'],'estimate':best['estimate'],
            'selection_rejections':rejected,
            'selection_objective':'minimize summed downstream service work after frozen inference; proxy only, not full-step wall time',
            'search_policy':'baseline plus at most six exact-capacity candidates; frozen inference microbatch',
            'baseline_retry':baseline_retry}
