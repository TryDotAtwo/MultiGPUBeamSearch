"""Separate native admission, full-step evidence and measured efficiency."""
from dataclasses import replace
import json
import math
from pathlib import Path

from .pipeline_probe import FULL_STEP_REPEATS


# ARCHITECTURE_NEED.md, FrontierCalibration. This legacy working-width
# contract sets the throughput floor and the comparison count. Neither is
# evidence about the chance that beam search will return a solution.
_WORKING_NUMERATOR, _WORKING_DENOMINATOR = 4, 5
_MAX_COMPARISONS = 3


def maximum_options(options):
    """The old paired-throughput experiment explicitly requires full trials."""
    if options.maximum_objective == 'working':
        return replace(options, calibration_full_frontier=True)
    return options


def record_width_observation(capacity, rows):
    """Count only completed all-rank K-parent steps in the actual search.

    Keep live observations separate from explicit calibration trials. A run
    that solves early or never fills K is still a valid search.
    """
    width = capacity['effective_beam']
    observed = [r for r in rows if r['parents'] == width]
    capacity['observed_full_layers'] = len(observed)
    if not observed:
        return
    first = observed[0]
    capacity['first_observed_layer'] = dict(depth=first['depth'], parents=width,
                                           seconds=first['full_step_seconds'])
    if not capacity.get('full_step_verified'):
        capacity.update(full_step_verified=True, full_step_boundary_beam=width,
                        capacity_scope='completed at the requested width during search',
                        full_step_source='live_search')


def verification_cost(beam,inference,seconds,*,repeats=FULL_STEP_REPEATS,include_reference=True):
    """Conservative planning estimate, never a full-step performance receipt.

    A baseline and a half-width reference are mandatory. Use the optimistic
    isolated inference bound to avoid starting a cohort that cannot plausibly
    fit; allocation, fixture generation and downstream work only add time.
    """
    per_parent=float(inference['estimate']['low'])
    if not math.isfinite(per_parent) or per_parent<=0 or seconds<=0:
        raise ValueError('invalid verification budget or inference estimate')
    from .inference_replay import selected_model
    model = selected_model(inference)
    def seconds_at(width):
        if model and width:
            return model.project(width, inference['parent_batch'])['low']
        return per_parent * width
    predicted = (seconds_at(beam) + (seconds_at(beam // 2) if include_reference else 0)) * repeats
    return dict(predicted_inference_seconds=predicted,budget_seconds=seconds,
        repeats=repeats,fits=predicted<=seconds,
        scope='optimistic inference-only planning estimate; not a measured full step')


def require_full_step(beam,pipeline):
    if (pipeline.get('phase')!='pipeline_measured'
        or pipeline.get('pipeline_verified') is not True
        or pipeline.get('measurement_scope')!='full_requested_frontier'
        or pipeline.get('requested_beam_effective')!=beam):
        raise ValueError('maximum frontier requires a verified full step at its exact width')
    value=pipeline.get('estimate',{}).get('median',0)
    if not math.isfinite(value) or value<=0:
        raise ValueError('maximum frontier has no valid full-step timing')
    return value


def assess_efficiency(beam,seconds_per_parent,reference):
    result=dict(tested_beam=beam,full_step_verified=True,
        full_step_seconds=seconds_per_parent*beam,
        parents_per_second=1/seconds_per_parent,
        efficiency_verified=False,efficient_working_beam=None,
        scope='largest suitable measured width; not an exhaustive efficient maximum')
    if reference is None:
        result['reason']='no comparable smaller full-step receipt'
        return result
    retention=reference['seconds_per_parent']/seconds_per_parent
    # Compare the two costs directly, avoiding a rounded quotient at equality.
    near_linear=(_WORKING_DENOMINATOR * reference['seconds_per_parent']
                 >= _WORKING_NUMERATOR * seconds_per_parent)
    result.update(efficiency_verified=True,reference=reference,
        throughput_retention=retention,near_linear=near_linear,
        reference_full_step_seconds=reference['beam']*reference['seconds_per_parent'],
        full_step_time_ratio=(beam/reference['beam'])/retention,
        required_retention=_WORKING_NUMERATOR/_WORKING_DENOMINATOR,
        efficient_working_beam=beam if near_linear else reference['beam'],
        efficiency_policy='retain at least 80% of smaller measured-width throughput')
    return result


def record_evidence(capacity,pipeline,inference,cache_dir):
    """Historical scaling diagnostic. Never authorizes the working width."""
    from .pipeline_cache import valid_receipt
    beam=capacity['effective_beam'];value=require_full_step(beam,pipeline)
    signature=inference['signature'];matches=[]
    identity_keys=('graph','models','inference_backend','runner','probe','gpu_uuids',
        'world_size','torch','cuda','precision','topology_sha256','hardware_sha256')
    for path in sorted((Path(cache_dir)/'pipeline-profiles').glob('*.json')):
        try:
            row=json.loads(path.read_text());identity=row['cache_identity'];other=identity['signature']
            if not identity.get('full_frontier') or not valid_receipt(row,identity):continue
            if identity['parent_batch']!=inference['parent_batch']:continue
            if any(k not in signature or signature[k]!=other.get(k) for k in identity_keys):continue
            width=row['requested_beam_effective']
            if not 0<width<beam:continue
            seconds=require_full_step(width,row)
            matches.append(dict(beam=width,seconds_per_parent=seconds,
                profile=row['selection'],receipt=path.name))
        except (OSError,ValueError,KeyError,TypeError):continue
    reference=max(matches,key=lambda r:r['beam']) if matches else None
    return dict(assess_efficiency(beam,value,reference), source='historical_diagnostic')


def measure_reference(contract,model,runtime,options,devices,runner,environment,
                      pipeline,beam,run_dir,*,deadline=None,forward_depth_limit=None):
    """One smaller-width cohort; no profile grid or inference retuning."""
    import time
    from dataclasses import asdict,replace
    from .pipeline_probe import NativePipelineProbe, natural_growth
    from .pipeline_profiles import rank_frontier_counts
    from .calibration_frontier import write_frontiers
    from .calibration_stats import estimate
    from .models import verify_prepared_model
    if deadline is None:
        deadline=time.monotonic()+options.calibration_pipeline_seconds
    if deadline <= time.monotonic():
        raise ValueError('working reference exceeds remaining calibration time')
    directory=Path(run_dir)/('working-reference-'+str(beam));directory.mkdir()
    storage=runtime.build_metadata['shape']['storage_len'];world=len(devices)
    env=dict(environment,BEAM_SOLVED_NEIGHBORHOOD_RADIUS='0',
             BEAM_STREAM2_SUFFIX_RADIUS='0',BEAM_SOLVE_BUCKET_MODE='0')
    grow=natural_growth(runtime.build_metadata, forward_depth_limit)
    fixtures=[directory/'frontiers'/f'frontier-rank-{rank}.bin' for rank in range(world)]
    def verify(texts,plans):
        verify_prepared_model(model,contract)
        for text,count in zip(texts,rank_frontier_counts(plans)):
            fields=dict(line.split('=',1) for line in text.splitlines() if '=' in line and ' ' not in line)
            if fields.get('calibration_saturated_steps' if grow else 'completed_depths')!=str(FULL_STEP_REPEATS) or int(fields.get('last_final_frontier_size','-1'))!=count:return False
            if 'production_runner_error=' in text:return False
        return True
    probe=NativePipelineProbe(runner,env,beam,world,directory/'probe',fixtures,
        storage,deadline=deadline,verify=verify,grow=grow)
    calibration = getattr(runtime, 'profile', {}).get('inference_calibration', {})
    probe.telemetry_signature = dict(calibration.get('signature', {}), world_size=world,
                                     device_indices=list(devices))
    profile=dict(pipeline['environment']);plans=probe.admit(profile)
    fixture=grow.receipt(beam, probe.repeats) if grow else write_frontiers(contract,rank_frontier_counts(plans),storage,
        directory/'frontiers',deadline=deadline,max_states=beam)
    samples=[replace(row,profile='working-reference') for row in probe.measure(profile,plans)]
    measured=estimate('working-reference',samples)
    result=dict(phase='pipeline_measured',pipeline_verified=True,
        measurement_scope='full_requested_frontier',requested_beam_effective=beam,
        requested_beam_width=beam,environment=profile,selection='working-reference',
        selection_objective='same-profile bounded working-frontier comparison',
        estimate=asdict(measured),measurements=[asdict(x) for x in samples],fixture=fixture,
        full_tested=['working-reference'],cache_hit=False)
    (directory/'selection.json').write_text(json.dumps(result,indent=2))
    return result


def _comparison(current, pipeline, width, reference):
    """Report the observed scaling boundary separately from the policy choice."""
    larger = require_full_step(current, pipeline)
    smaller = require_full_step(width, reference)
    result = assess_efficiency(current, larger,
        dict(beam=width, seconds_per_parent=smaller, profile=reference['selection'],
             receipt='working-reference-'+str(width)))
    a, b = pipeline['estimate'], reference['estimate']
    result.update(reference_source='fresh_half_width', quality_measured=False)
    # Rectangular sensitivity range from the existing median bands. The
    # endpoints have no joint coverage or independence interpretation.
    if all(0 < e.get('low', 0) <= e['median'] <= e.get('high', 0) < math.inf
           for e in (a, b)):
        result['retention_range'] = [b['low'] / a['high'], b['high'] / a['low']]
        result['decision_sensitive_to_timing'] = (
            _WORKING_DENOMINATOR * b['low'] < _WORKING_NUMERATOR * a['high']
            and _WORKING_DENOMINATOR * b['high'] >= _WORKING_NUMERATOR * a['low'])
    return result


def choose_working_capacity(capacity, pipeline, inference, cache_dir, *, measure,
                            max_rounds=_MAX_COMPARISONS, objective="working"):
    """Either deploy the verified boundary or test its relative throughput."""
    current = capacity['effective_beam']
    if objective == "width":
        seconds = require_full_step(current, pipeline)
        return current, pipeline, dict(
            tested_beam=current, full_step_verified=True, full_step_seconds=seconds * current,
            parents_per_second=1 / seconds, efficiency_verified=False, quality_measured=False,
            efficient_working_beam=None, comparisons=[], reason="maximum width requested",
            scope="full-step verified at the admitted boundary under the selected profile")
    if objective != "working":
        raise ValueError("unknown maximum objective")
    # Keep cache_dir for existing callers. An earlier terminal search, even
    # at exactly half width, cannot fulfill the fresh comparison contract.
    if type(max_rounds) is not int or not 1 <= max_rounds <= _MAX_COMPARISONS:
        raise ValueError('comparison count outside FrontierCalibration contract')
    history = []
    min_width = inference['parent_batch'] * inference['signature']['world_size']
    for _ in range(max_rounds):
        require_full_step(current, pipeline)
        width = current // 2
        if width < min_width:
            raise ValueError('working boundary has no smaller saturated comparison')
        frozen = dict(pipeline['environment'])
        reference = measure(width, pipeline)
        if (reference.get('cache_hit') is not False or reference.get('environment') != frozen or
                pipeline['environment'] != frozen):
            raise ValueError('working comparison requires a fresh half width with the same profile')
        evidence = _comparison(current, pipeline, width, reference)
        history.append(evidence)
        if evidence['near_linear']:
            return current, pipeline, dict(evidence, comparisons=history.copy())
        current, pipeline = width, reference
    raise ValueError('bounded working-frontier comparison did not find stable scaling')
