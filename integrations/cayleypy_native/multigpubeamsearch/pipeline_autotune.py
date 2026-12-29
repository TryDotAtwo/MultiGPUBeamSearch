"""Automatic downstream calibration after the measured inference winner."""
from __future__ import annotations
import json
from pathlib import Path
import time

from .calibration_frontier import write_frontiers
from .models import verify_prepared_model
from .pipeline_probe import (full_step_repeats, NativePipelineProbe, RangeExcluded, measure_challenger,
                             natural_growth, trial_window)
from .pipeline_profiles import rank_frontier_counts, single_frontier, supports_ring_depth
from .full_step_only import tune_pipeline
from .errors import NativeBackendError


def tune_downstream(contract, model, runtime, options, devices, beam_width,
                    run_dir, environment, runner, inference, *, planning_session=None,
                    forward_depth_limit=None, prior_work=None, deadline=None, reference_reserve=0.):
    if deadline is None:
        deadline = time.monotonic() + options.calibration_pipeline_seconds
    if time.monotonic() >= deadline:
        raise NativeBackendError("pipeline calibration budget exhausted before planning")

    def tune(session):
        data = _tune_downstream(contract, model, runtime, options, devices, beam_width,
            run_dir, environment, runner, inference, session, forward_depth_limit, prior_work,
            deadline=deadline, optional_deadline=deadline-reference_reserve)
        # A stored decision is not an executable policy.
        data.pop("wire_decision", None)
        if (len(devices) > 1 and getattr(options, "stream5_compact_wire", None) is None
                and "BEAM_STREAM5_COMPACT_WIRE" not in environment
                and not getattr(options, "calibration_discover_capacity", False)):
            from .wire_evidence import apply_pair
            apply_pair(data, contract, model, runtime, options, devices, beam_width,
                       environment, inference, forward_depth_limit, deadline)
        return data

    if planning_session is not None:
        return tune(planning_session)
    if runtime.build_metadata.get('plan_calibration_protocol')=='json-session-v1':
        from .plan_session import NativePlanSession
        with NativePlanSession(runner,environment,len(devices),Path(run_dir)/'plan-session',
                               deadline=deadline) as session:
            return tune(session)
    return tune(None)


def _tune_downstream(contract, model, runtime, options, devices, beam_width,
                    run_dir, environment, runner, inference, session, forward_depth_limit,
                    prior_work, *, deadline, optional_deadline):
    if time.monotonic() >= deadline:
        raise NativeBackendError("pipeline calibration budget exhausted during planning startup")
    directory=Path(run_dir)/'pipeline-calibration';directory.mkdir()
    if session is not None:session.set_deadline(deadline)
    search_deadline=deadline
    world=len(devices);storage=runtime.build_metadata['shape']['storage_len']
    micro=inference['parent_batch']
    baseline={'BEAM_B_MICRO':str(micro),'BEAM_ENSEMBLE_INFERENCE_MICRO':str(micro)}
    if 'BEAM_SHARD_COUNT' in environment:
        baseline['BEAM_SHARD_COUNT'] = environment['BEAM_SHARD_COUNT']
    admission = inference.get("inference_admission", {})
    if admission.get("startup", {}).get("single_frontier_recovery"):
        from .plan_session import recovery_schedule
        baseline.update(recovery_schedule(admission["plans"]))
    native_single=model.backend=='mlp' if model is not None else False
    if native_single:
        baseline['BEAM_B_MICRO']=str(micro*(contract.move_count if model.manifest['output_dim']==1 else 1))
    grow=natural_growth(runtime.build_metadata, forward_depth_limit)
    repeats=full_step_repeats(grow)
    fixtures=[directory/'frontiers'/f'frontier-rank-{i}.bin' for i in range(world)]
    # The calibration fixture has no solved-neighborhood shortcut. Ordinary
    # execution retains its original touch-BFS settings and requested beam.
    probe_env=dict(environment,BEAM_SOLVED_NEIGHBORHOOD_RADIUS='0',
                   BEAM_STREAM2_SUFFIX_RADIUS='0',BEAM_SOLVE_BUCKET_MODE='0')
    def verify(texts,plans,completed=repeats):
        verify_prepared_model(model,contract)
        for text,count in zip(texts,rank_frontier_counts(plans)):
            fields={}
            for line in text.splitlines():
                if '=' in line and ' ' not in line:
                    key,value=line.split('=',1);fields[key]=value
            if fields.get('calibration_saturated_steps' if grow else 'completed_depths')!=str(completed):return False
            if int(fields.get('last_final_frontier_size','-1'))!=count:return False
            if 'production_runner_error=' in text:return False
        return inference.get('phase')=='inference_verified'
    actual=NativePipelineProbe(runner,probe_env,beam_width,world,directory/'actual-plans',
        fixtures,storage,deadline=search_deadline,verify=verify,grow=grow)
    actual.planning_session=session
    if "BEAM_RING_COUNT" in baseline:
        # A recovered schedule has already negotiated this option on every rank.
        actual._ring_depth = supports_ring_depth(admission["plans"])
    actual.telemetry_signature=dict(inference.get("signature", {}), world_size=world,
                                    device_indices=list(devices))
    # Failure to admit the real requested beam is an execution error, never a
    # reason to benchmark a smaller beam and silently run that instead.
    admission_started=time.monotonic()
    try:initial_plans=actual.admit(baseline)
    except ValueError as error:
        raise NativeBackendError('requested beam failed all-rank native admission') from error
    # Direct downstream calls can arrive without a retained admission.
    # Freeze the actual storage before creating any cache identity, cost
    # model, one-shot probe or component request. Keep it out of tunable keys.
    arena = single_frontier(initial_plans, environment.get("BEAM_SINGLE_FRONTIER"))
    if arena is not None:
        environment["BEAM_SINGLE_FRONTIER"] = probe_env["BEAM_SINGLE_FRONTIER"] = arena
    admission_wall=time.monotonic()-admission_started
    from .bayesian_selector import FullStepSelector, POLICY
    selector=None
    if forward_depth_limit is not None:
        selector=FullStepSelector(initial_plans[0]['GLOBAL_BEAM_WIDTH_EFFECTIVE'],
            contract.move_count,forward_depth_limit,history=prior_work,
            range_trials=getattr(actual, "supports_range_exclusion", False))
    no_work=None
    if selector is None or not selector.expected:
        no_work=('unknown_forward_depth' if selector is None else
                 'unknown_remaining_work' if selector.expected is None else 'no_exposed_full_steps')

    opening=None
    def admitted_control(context, policy, *, reason=None):
        if reason is None:
            reason = no_work
        # Admission is useful by itself. A missing forecast cannot pay for a
        # component trial, a shared proposal or a legacy full-step fixture.
        # An explicit request for verification still owns its control trial.
        verify_prepared_model(model,contract)
        trace=dict(context=context,rounds=[],stop_reason=reason,
                   component_purchase=dict(stop_reason=reason))
        if opening is not None:
            trace['component_purchase']['opening']=opening
        if selector is not None:
            trace['selector']=selector.trace
        plan=initial_plans[0]
        bindings={f'BEAM_{name}':str(plan[name]) for name in (
            'SHARD_COUNT','STREAM3_RING_SLOTS','STREAM4_ACTIVE_SORT_SLOTS',
            'STREAM4_BATCH_CANDIDATES') if name in plan}
        if supports_ring_depth(initial_plans):
            bindings['BEAM_RING_COUNT'] = environment.get('BEAM_RING_COUNT', str(plan['RING_COUNT']))
        data=dict(phase='admitted_control', requested_beam_width=beam_width,
            requested_beam_effective=plan['GLOBAL_BEAM_WIDTH_EFFECTIVE'],
            environment=dict(baseline,**bindings), selection='baseline', tested=[], plans=initial_plans,
            measurement_scope='native_admission_only', search_policy=policy,
            adaptive_search=trace, search_complete=False, pipeline_verified=False,
            cache_hit=False)
        (directory/'selection.json').write_text(json.dumps(data,indent=2))
        return data

    if runtime.build_metadata.get('component_calibration_protocol')=='exact-capacity-v1':
        from .pipeline_cache import cache_identity,cache_path,read_profile,write_profile
        from . import adaptive_profiles as adaptive
        adaptive_context=adaptive.context(devices,initial_plans,inference)
        adaptive_context["outer_rows_per_parent"]=(contract.move_count if native_single and model.manifest["output_dim"]==1 else 1)
        adaptive_context['native_bounds'] = adaptive.native_bounds(environment)
        # An MLP launch uses the outer parent count itself. Changing it
        # changes the admitted kernel and invalidates its measured projection.
        adaptive_context['outer_may_group_forwards'] = not native_single
        if selector is not None:
            adaptive_context['selector']=dict(policy=POLICY,forward_depth_limit=forward_depth_limit)
        if not options.calibration_full_frontier:
            adaptive_context["component_purchase_policy"]="exposed-work-v1"
        from .owner_calibration import adapt_owner, alternatives
        routes=alternatives(options,environment,initial_plans) if (selector and options.calibration_full_frontier and world>1 and
            not getattr(options,'calibration_discover_capacity',False)) else {}
        if routes:
            adaptive_context['owner_modes']=routes
        if grow and options.calibration_full_frontier:
            # Natural growth depends on the actual root even with a single
            # GPU or an explicitly pinned routing policy.
            from hashlib import sha256
            root = json.dumps(list(map(int, contract.start)), separators=(",", ":")).encode()
            adaptive_context['natural_start'] = sha256(root).hexdigest()
            adaptive_context['natural_growth'] = grow.receipt(beam_width, repeats)
        def choose_route(data,cached=False):
            # The baseline and its profile identity remain separate from the
            # exact full-step routing comparison. Never accept flags from disk.
            data.pop('owner_environment',None)
            if not routes:return {}
            try:
                return adapt_owner(data,actual,options,environment,selector,optional_deadline,cached=cached)
            except (ValueError,KeyError,TypeError,TimeoutError) as error:
                data['owner_fallback']=str(error)
                return {}
        identity=cache_identity(inference,environment,beam=beam_width,world=world,
            full_frontier=getattr(options,'calibration_full_frontier',False))
        if identity is not None:
            identity['runtime_metadata']=runtime.build_metadata
            identity['adaptive_context']=adaptive_context
        path=cache_path(options.cache_dir,identity) if identity is not None else None
        def confirm_choice(data, plans):
            # Compare against the unpinned control. A proposal cannot certify
            # its own reduced concurrency by freezing different defaults.
            from .beam_capacity import CapacityRejected
            from .maximum_beam import parallel_plan
            if inference.get('inference_admission', {}).get('preserve_parallel') and not parallel_plan(
                    plans, control=initial_plans):
                return False
            if session is None or not getattr(session, 'startup', None):
                return True
            try:
                data['current_rank_plans'] = session.confirm_choice(
                    beam_width, data['environment'], plans, runner=runner, environment=environment,
                    directory=directory, deadline=(optional_deadline+opening['deployment_seconds']
                                                   if opening is not None else deadline))
            except TimeoutError:
                if opening is None:
                    raise
                return False
            except CapacityRejected:
                return False
            data['deployment_startup'] = dict(session.startup)
            actual.environment.update(BEAM_GPU_HEADROOM_BYTES=environment['BEAM_GPU_HEADROOM_BYTES'])
            return True

        if path is not None:
            cached=read_profile(path,identity,actual.admit)
            if cached is not None and not confirm_choice(cached, cached['current_rank_plans']):
                return admitted_control(adaptive_context, adaptive.POLICY,
                                        reason='cached_layout_not_deployable')
            if cached is not None:
                verify_prepared_model(model,contract)
                if routes:
                    if session is not None:session.close()
                    actual.planning_session=None
                    actual.deadline=deadline
                cached['owner_environment']=choose_route(cached,True)
                (directory/'selection.json').write_text(json.dumps(cached,indent=2))
                return cached
        if no_work and not options.calibration_full_frontier:
            return admitted_control(adaptive_context,adaptive.POLICY)
        if not options.calibration_full_frontier:
            from .component_purchase import component_budget, price_control
            from .forward_work import workload
            # Match backend.current_work after real admission and any
            # inference recovery. Cache reads supply no new timing.
            previous=workload(contract,model,runtime,options,devices,beam_width,
                forward_depth_limit,environment,signature=inference.get('signature',{})).observed_cost()
            opening_started=time.monotonic()
            opening=component_budget(selector,inference,world,previous,session,admission_wall,
                                     optional_deadline-opening_started)
            if opening['reason']:
                return admitted_control(adaptive_context,adaptive.POLICY,reason=opening['reason'])
            # All optional costs compete for one exposed-wall budget. Keep
            # room for deploying a challenger on the production owner.
            optional_deadline=min(optional_deadline,
                opening_started+opening['saving_ceiling_seconds'])-opening['deployment_seconds']
        # Registry rows enter the same set of proposals and pay the same
        # measurement cost as locally generated rows. Registry membership
        # alone cannot select a schedule or replace current admission.
        from .shared_profiles import lookup, pipeline_environment
        shared = lookup(contract, model, runtime, options, devices, beam_width) if not no_work else None
        shared_env = pipeline_environment(shared, micro) if shared else None
        control_cache = prior_control = None
        if options.calibration_full_frontier and grow and selector and identity is not None:
            from .reference_cache import reference_cache
            control_cache = reference_cache(options.cache_dir, identity, initial_plans, actual.repeats)
            if control_cache and selector.history.completed:
                prior_control = control_cache.read()
        if options.calibration_full_frontier and prior_control is None:
            from .working_capacity import verification_cost
            remaining=deadline-time.monotonic()
            if remaining <= 0:
                raise NativeBackendError('pipeline calibration budget exhausted before full verification')
            cost=verification_cost(beam_width,inference,remaining,repeats=repeats,include_reference=False)
            (directory/'verification-budget.json').write_text(json.dumps(cost,indent=2))
            if not cost['fits']:
                raise NativeBackendError(
                    f"full-frontier verification for {beam_width:,} parents has projected "
                    f"inference time {cost['predicted_inference_seconds']:.0f}s versus "
                    f"remaining calibration budget {cost['budget_seconds']:.0f}s; "
                    "no full-frontier benchmark started and no smaller beam substituted")
        from .beam_geometry import Shape,ring_pool_limit
        from .component_autotune import tune_components
        initial=initial_plans[0]
        baseline.update(BEAM_SHARD_COUNT=str(initial['SHARD_COUNT']),
            BEAM_STREAM3_RING_SLOTS=str(initial['STREAM3_RING_SLOTS']),
            BEAM_STREAM4_ACTIVE_SORT_SLOTS=str(initial['STREAM4_ACTIVE_SORT_SLOTS']),
            BEAM_STREAM4_BATCH_CANDIDATES=str(initial['STREAM4_BATCH_CANDIDATES']))
        shape=Shape.from_environment(beam_width,world,int(initial.get('B_MICRO',baseline['BEAM_B_MICRO'])),
            contract.move_count,storage,alignment=initial['STREAM4_BATCH_ALIGNMENT'],environment=environment,
            ring_depth_tuning=supports_ring_depth(initial_plans))
        if opening is not None:
            # A measured latency seed may add proposals later. Only the
            # currently supported alternatives can fund that observation.
            proposed,_=adaptive.proposals(shape,baseline,adaptive_context,
                ring_limit=ring_pool_limit(environment),shared=shared_env)
            price_control(opening,shape,baseline,proposed,adaptive_context["outer_rows_per_parent"],
                          ring_pool_limit(environment))
            if opening['reason']:
                return admitted_control(adaptive_context,adaptive.POLICY,reason=opening['reason'])
            control_deadline=min(optional_deadline-opening['challenger_seconds'],
                                 opening_started+opening['control_value_seconds'])
            if control_deadline-time.monotonic() <= opening['control_seconds']:
                return admitted_control(adaptive_context,adaptive.POLICY,reason='time_budget')
            actual.deadline=control_deadline
            if session is not None:
                session.set_deadline(control_deadline)
        pending=[]
        search_trace=dict(context=adaptive_context,rounds=[],stop_reason=None)
        def candidate_factory(rows,plan,service):
            from .component_autotune import service_envelope
            from .profile_heuristics import narrow
            if no_work:
                search_trace["component_purchase"] = {"stop_reason": no_work}
                search_trace["stop_reason"] = no_work
                return []
            proposed,trace=adaptive.proposals(shape,baseline,adaptive_context,
                service=service,ring_limit=ring_pool_limit(environment),shared=shared_env)
            if any(name=='registry' for name,_ in proposed):
                search_trace['shared_proposal']=dict(name='coarse-registry',
                    registry_sha256=shared['registry_sha256'])
            pressure=service_envelope(rows,plan,moves=contract.move_count,
                inference_seconds=inference['estimate']['median'],parent_batch=micro,inference=inference)
            proposed,heuristic=narrow(proposed,baseline,pressure,plan=plan,moves=contract.move_count)
            search_trace['heuristic']=heuristic
            search_trace['coarse']=trace
            choices=[('coarse-'+name,env) for name,env in proposed]
            pending.extend(choices)
            return []  # Launch each optional probe only after its acquisition decision.
        component_started=time.monotonic()
        try:
            data=tune_components(actual,session,initial_plans,baseline,[],
                moves=contract.move_count,inference=inference,candidate_factory=candidate_factory)
        except (TimeoutError, ValueError) as error:
            from subprocess import TimeoutExpired
            if opening is None or not (isinstance(error,TimeoutError)
                                       or isinstance(error.__cause__,TimeoutExpired)):
                raise
            return admitted_control(adaptive_context,adaptive.POLICY,reason='component_control_timeout')
        if opening is not None:
            actual.deadline=optional_deadline
            opening['elapsed_to_control_seconds']=time.monotonic()-opening_started
        data['adaptive_search']=search_trace
        data['search_policy']=adaptive.POLICY
        # A retained planning session already paid for its CUDA/NCCL startup.
        # Price the next transaction with that startup and release its memory
        # before a complete step. Cold one-shot probes include their own start.
        actual.reopen_components=bool(session is not None and session.supports_components)
        if session is not None:session.close()
        actual.planning_session=None
        component_wall=(admission_wall + (time.monotonic()-component_started)
                        + getattr(session, "startup_seconds", 0.))
        verify_prepared_model(model,contract)
        data['requested_beam_width']=beam_width
        purchase=None
        if selector is not None:
            from .component_purchase import ComponentPurchase, component_samples
            purchase=ComponentPurchase(shape,inference,selector,actual,optional_deadline,component_wall,
                row_factor=adaptive_context["outer_rows_per_parent"], ring_limit=ring_pool_limit(environment),
                budget=opening)
            purchase.trace["admission_startup_seconds"] = admission_wall + getattr(session, "startup_seconds", 0.)
            if search_trace.get("stop_reason"):
                purchase.trace["stop_reason"]=search_trace["stop_reason"]
            search_trace["component_purchase"]=purchase.trace
            search_trace["selector"]=selector.trace
            if not options.calibration_full_frontier and pending:
                from .calibration_stats import select
                control=next(row for row in data["tested"] if row["name"]=="baseline")
                proxy=component_samples(control,contract.move_count,inference)
                # Component-only calls have an explicit proxy objective.
                for _ in purchase.acquire(pending,control,proxy,data,full=False):
                    raise AssertionError("unexpected full-step pilot")
                from .component_observations import RANGE_MINIMUM
                leader,failed=select(proxy,baseline="baseline",min_repeats=RANGE_MINIMUM)
                if leader.profile!='baseline' and opening is not None:
                    gain=purchase.switch_saving(leader)
                    purchase.trace["projected_switch_saving_seconds"]=gain
                    if purchase.deployment and (gain<=purchase.deployment or time.monotonic()>=optional_deadline):
                        purchase.trace["stop_reason"]='component_switch_not_affordable'
                        leader=purchase.control
                picked=next(row for row in data["tested"] if row["name"]==leader.profile)
                data.update(selection=leader.profile,selection_rejections=failed,
                    estimate=picked["estimate"],environment=picked["environment"])
                if leader.profile != 'baseline' and not confirm_choice(data, picked['plans']):
                    fallback=admitted_control(adaptive_context,adaptive.POLICY,
                                              reason='component_layout_not_deployable')
                    fallback.update(tested=data['tested'], rejected_selection=leader.profile,
                                    rejected_search=search_trace)
                    (directory/'selection.json').write_text(json.dumps(fallback, indent=2))
                    return fallback
        if (path is not None and not options.calibration_full_frontier
                and not (purchase and (purchase.trace.get("stop_reason")
                                       or purchase.trace.get("incomplete_components")))):
            write_profile(path,identity,data)
        (directory/'selection.json').write_text(json.dumps(data,indent=2))
        if options.calibration_full_frontier:
            from dataclasses import replace
            from .calibration_stats import select
            # Component timings propose the finite grid. Only full-depth times
            # select its winner, at every width (including widths above 1M).
            eligible=adaptive.shortlist(data['tested'])
            search_trace['coarse_full_candidates']=[r['name'] for r in eligible]+[n for n,_ in pending]
            search_trace['coarse_full_tested']=[]
            base=next(r for r in eligible if r['name']=='baseline')
            final_plans=base['plans']
            actual.deadline=deadline
            receipt=grow.receipt(beam_width, repeats) if grow else write_frontiers(contract,rank_frontier_counts(final_plans),
                storage,directory/'frontiers',deadline=deadline,
                max_states=options.calibration_frontier_max_states or final_plans[0]['GLOBAL_BEAM_WIDTH_EFFECTIVE'])
            samples=[];completed=[]
            if selector:
                search_trace['selector']=selector.trace
            def optional(rows):
                return selector.optional(rows,samples,optional_deadline) if selector else rows
            def live_measure(row, seconds):
                started=time.monotonic()
                with trial_window(actual, seconds):
                    # Ring-only observations update a different posterior
                    # that needs a complete direction, even on a loss.
                    if selector and row is not base and 'ring_source' not in row:
                        rows=measure_challenger(actual,row['environment'],row['plans'],samples,'baseline')
                    else:
                        rows=actual.measure(row['environment'],row['plans'])
                    cohort=[replace(r,profile=row['name']) for r in rows]
                return row, cohort, time.monotonic()-started

            def refresh_control(seconds):
                from .calibration_stats import estimate
                row, cohort, wall = live_measure(base, seconds)
                estimate("baseline", cohort)
                control_cache.save(cohort, wall)
                return row, cohort, wall

            def measure(row):
                if row is base and prior_control is not None:
                    cohort, wall = prior_control
                    selector.observe(base, cohort, wall)
                    selector.defer_reference(wall, refresh_control)
                    return cohort
                started=time.monotonic()
                try:
                    _, cohort, wall = live_measure(row, row.get("trial_seconds"))
                except RangeExcluded as error:
                    selector.exclude(row, error.evidence, time.monotonic()-started)
                    return None
                if selector:
                    selector.observe(row, cohort, wall, service_known='ring_source' not in row)
                if row is base and control_cache:
                    control_cache.save(cohort, wall)
                return cohort
            from itertools import chain
            acquired=purchase.acquire(pending,base,samples,data,full=True) if purchase else ()
            for row in chain([base],optional([r for r in eligible if r is not base]),acquired):
                if 'ring_source' in row:
                    search_trace['coarse_full_candidates'].append(row['name'])
                if rank_frontier_counts(row['plans']) != rank_frontier_counts(final_plans):
                    raise NativeBackendError('full comparison changed exact frontier')
                try:
                    measured=measure(row)
                except ValueError as error:
                    # Baseline correctness and a complete timing cohort remain mandatory.
                    # A failed optional challenger must not discard an accepted baseline.
                    if row['name']=='baseline':raise
                    search_trace.setdefault('coarse_full_rejected',[]).append(
                        dict(name=row['name'],reason=str(error)))
                    search_trace['stop_reason']=('time_budget' if time.monotonic()>=deadline
                        else 'coarse_measurement_failed')
                    break
                if measured is None:
                    continue
                samples.extend(measured);completed.append(row)
                search_trace['coarse_full_tested'].append(row['name'])
            eligible=completed
            winner,rejections=select(samples,baseline='baseline')
            if selector and selector.trace.get('stop_reason'):
                search_trace['stop_reason']=selector.trace['stop_reason']
            if winner.profile=='baseline' and search_trace['stop_reason'] is None:
                search_trace['stop_reason']='no_statistically_separated_gain'
            seen={adaptive.key(r['environment']) for r in data['tested'] if 'environment' in r}
            seen.update(adaptive.key(env) for _,env in pending)
            from .component_autotune import service_envelope
            from itertools import count
            for round_index in count():
                if search_trace['stop_reason'] is not None:break
                center=next(r for r in eligible if r['name']==winner.profile)
                proposed,trace=adaptive.proposals(shape,center['environment'],adaptive_context,
                    fine=True,round_index=round_index,ring_limit=ring_pool_limit(environment),seen=seen)
                trace.update(center=winner.profile,tested=[],full_tested=[])
                search_trace['rounds'].append(trace)
                fine_rows=[]
                def neighbors():
                    for name,env in proposed:
                        if time.monotonic()>=deadline:
                            search_trace['stop_reason']='time_budget'
                            return
                        try:
                            target=actual.admit(env)
                            if rank_frontier_counts(target)!=rank_frontier_counts(final_plans):
                                raise NativeBackendError('adaptive refinement changed exact frontier')
                            component_rows=actual.measure_components(env,target,move_count=contract.move_count)
                            estimate=service_envelope(component_rows,target[0],moves=contract.move_count,
                                inference_seconds=inference['estimate']['median'],parent_batch=micro,inference=inference)
                            row=dict(name=name,environment=env,plans=target,
                                rank_measurements=component_rows,estimate=estimate)
                            data['tested'].append(row)
                            yield row
                        except ValueError as error:
                            data['tested'].append(dict(name=name,rejected=str(error)))
                proposed=[(f'fine-{round_index+1}-'+name,env) for name,env in proposed
                          if adaptive.key(env) not in seen]
                seen.update(adaptive.key(env) for _,env in proposed)
                previous=winner.profile
                attempts=(purchase.acquire(proposed,center,samples,data,full=True)
                          if purchase else neighbors())
                for row in attempts:
                    fine_rows.append(row)
                    trace['tested'].append(row['name'])
                    if time.monotonic()>=deadline:
                        search_trace['stop_reason']='time_budget';break
                    try:
                        measured=measure(row)
                    except ValueError as error:
                        trace.setdefault('full_rejected',[]).append(dict(name=row['name'],reason=str(error)))
                        continue
                    if measured is None:
                        trace.setdefault('range_excluded',[]).append(row['name'])
                        continue
                    samples.extend(measured);eligible.append(row);trace['full_tested'].append(row['name'])
                winner,rejections=select(samples,baseline='baseline')
                trace['winner']=winner.profile
                if selector and selector.trace.get('stop_reason'):
                    search_trace['stop_reason']=selector.trace['stop_reason'];break
                if search_trace['stop_reason']=='time_budget':break
                if fine_rows and not trace['full_tested']:
                    search_trace['stop_reason']=('no_statistically_separated_gain'
                        if len(trace.get('range_excluded',[]))==len(fine_rows)
                        else 'no_valid_neighbor_measurements')
                    break
                if not proposed or not fine_rows:
                    search_trace['stop_reason']='no_new_admissible_neighbors';break
                local_winner,_=select(samples,baseline=previous)
                if local_winner.profile==previous:
                    search_trace['stop_reason']='no_statistically_separated_gain';break
            if purchase and purchase.trace.get("stop_reason"):
                search_trace['stop_reason']=purchase.trace["stop_reason"]
            search_trace['search_complete']=search_trace['stop_reason'] in {
                'no_new_admissible_neighbors','no_statistically_separated_gain'}
            search_trace['scope']='best statistically separated measured profile in bounded hardware-derived domain'
            data['full_tested']=[r['name'] for r in eligible]
            chosen=next(r for r in eligible if r['name']==winner.profile)
            final_plans=chosen['plans']
            data.update(phase='pipeline_measured',pipeline_verified=True,fixture=receipt,
                environment=chosen['environment'],selection=winner.profile,
                measurement_scope='full_requested_frontier',
                selection_objective='fastest statistically separated full step in hardware-adaptive coarse-to-fine search',
                full_grid_complete=not (search_trace.get('coarse_full_rejected')
                    or (selector and selector.trace.get('stop_reason'))
                    or (purchase and (purchase.trace.get('stop_reason')
                        or purchase.trace.get('incomplete_components')
                        or purchase.trace.get('incomplete_full_grid')))
                    or any(r.get('full_rejected') for r in search_trace['rounds'])),
                full_comparison_rejections=rejections,
                estimate=winner.__dict__,
                measurements=[r.__dict__ for r in samples if r.profile==winner.profile],
                full_comparison_measurements=[r.__dict__ for r in samples])
            # Preserve the measured winner and the explicit finite-search stop reason.
            (directory/'selection.json').write_text(json.dumps(data,indent=2))
        delta=choose_route(data)
        if data.get("owner_calibration", {}).get("stop") or (selector and selector.pending_reference):
            data["full_grid_complete"] = False
        if path is not None and options.calibration_full_frontier:
            write_profile(path,identity,data)
        if delta:data['owner_environment']=delta
        (directory/'selection.json').write_text(json.dumps(data,indent=2))
        return data
    if no_work and not options.calibration_full_frontier:
        return admitted_control({},POLICY)
    # A measured small-frontier profile cannot certify or optimize a larger
    # frontier. If an explicit fixture budget is exceeded, decline calibration.
    workload=beam_width
    probe=NativePipelineProbe(runner,probe_env,workload,world,directory/'measurements',
        fixtures,storage,deadline=search_deadline,verify=verify,grow=grow)
    probe.telemetry_signature=actual.telemetry_signature
    probe._ring_depth = supports_ring_depth(initial_plans)
    # The planner already admitted this exact baseline on every rank.
    # No CUDA planning arena survives into a full trial.
    if session is not None:
        session.close()
        actual.planning_session=None
    plans=initial_plans
    try:
        receipt=grow.receipt(beam_width, repeats) if grow else write_frontiers(contract,rank_frontier_counts(plans),
            storage,directory/'frontiers',deadline=deadline,
            max_states=options.calibration_frontier_max_states or plans[0]['GLOBAL_BEAM_WIDTH_EFFECTIVE'])
    except ValueError as error:
        data={'phase':'not_measured','reason':str(error),'requested_beam_width':beam_width,
              'pipeline_verified':False,'cache_hit':False}
        (directory/'selection.json').write_text(json.dumps(data,indent=2))
        return data
    try:
        selection=tune_pipeline(micro, baseline, plans=plans, probe=probe, admit=probe.admit,
            measure=probe.measure, deadline=optional_deadline, tune_outer=not native_single,
            contract=contract, storage=storage, devices=devices, inference=inference,
            environment=environment, forward_depth_limit=forward_depth_limit, history=prior_work,
            admission_seconds=admission_wall + getattr(session, "startup_seconds", 0.))
    except ValueError as error:
        raise NativeBackendError('full-pipeline baseline calibration failed: '+str(directory)) from error
    actual.deadline=deadline
    final_plans=actual.admit(selection['environment'])
    verify_prepared_model(model,contract)
    if selection['workload_parents']!=final_plans[0]['GLOBAL_BEAM_WIDTH_EFFECTIVE']:
        raise NativeBackendError('pipeline calibration attempted to transfer a smaller-frontier profile')
    data=dict(selection,phase='pipeline_measured',requested_beam_width=beam_width,
        requested_beam_effective=final_plans[0]['GLOBAL_BEAM_WIDTH_EFFECTIVE'],
        fixture=receipt,pipeline_verified=True,cache_hit=False,
        measurement_scope='full_requested_frontier' if selection['workload_parents']==final_plans[0]['GLOBAL_BEAM_WIDTH_EFFECTIVE'] else 'bounded_legal_frontier',
        correctness_scope='fixture legality, accepted model readout, native completion; normal solution replay checked by run_native')
    if grow:
        data['matched_stream1']={'measurement_scope':'unavailable',
            'reason':'natural search does not export its evolving frontier; isolated inference is a separate workload'}
    elif (getattr(model,'backend',None)=='ensemble' and
          runtime.build_metadata.get('calibration_protocol')=='json-session-v1'):
        from .matched_probe import measure_matched
        try:
            data['matched_stream1']=measure_matched(contract,model,runtime,probe_env,
                directory/'matched-stream1',receipt,selection,micro,deadline=deadline,devices=devices)
        except (ValueError,RuntimeError,TimeoutError) as error:
            data['matched_stream1']={'measurement_scope':'unavailable','reason':str(error)}
    (directory/'selection.json').write_text(json.dumps(data,indent=2))
    return data
