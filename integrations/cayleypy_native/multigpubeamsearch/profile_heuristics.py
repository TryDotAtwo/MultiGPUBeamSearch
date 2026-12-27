"""Schedule estimates for distinct profiles. Only measurements may choose a winner."""
import math

POLICY = 'work-priced-joint-components-v5'


def job_counts(parents, moves, outer_parents, inference_parents, staging, shards, flush):
    """Per-rank/depth schedule proxy, NOT executed CUDA-kernel counts.

    Each inference forward/job can launch multiple kernels; graph replay counts
    are separate. Sort jobs assume gross candidates and balanced shards, before
    rejection; actual threshold/flush counts may differ.
    """
    values=(parents,moves,outer_parents,inference_parents,staging,shards,flush)
    if any(type(v) is not int or v<=0 for v in values):
        raise ValueError('positive integer schedule dimensions required')
    ceil=lambda a,b:(a+b-1)//b
    outer=ceil(parents,outer_parents)
    full,tail=divmod(parents,outer_parents)
    forwards=full*ceil(outer_parents,inference_parents)+ceil(tail,inference_parents)
    return dict(outer_jobs=outer,model_forwards_per_model=forwards,
        stream3_jobs=ceil(outer,staging),
        gross_sort_jobs=shards*ceil(ceil(parents*moves,shards),flush),
        parents=parents,candidates=parents*moves,
        outer_jobs_per_parent=outer/parents,
        scope='analytical per-rank full-step jobs; not CUDA kernels or graph replays')


def narrow(proposals, baseline, estimate, *, plan=None, moves=None):
    """Eliminate duplicates only. Pressure is reported, never bucketed."""
    inference = estimate.get('inference_seconds', 0)
    downstream = estimate.get('downstream_service_work_seconds', -1)
    valid = (math.isfinite(inference) and inference > 0 and
             math.isfinite(downstream) and downstream >= 0)
    seen = {tuple(sorted(baseline.items()))}
    selected, omitted = [], []
    for name, env in proposals:
        if env.get('BEAM_ENSEMBLE_INFERENCE_MICRO') != baseline.get('BEAM_ENSEMBLE_INFERENCE_MICRO'):
            raise ValueError('proposal changes frozen inference')
        key = tuple(sorted(env.items()))
        if key in seen:
            omitted.append(dict(name=name, reason='duplicate execution settings'))
            continue
        seen.add(key)
        selected.append((name, env))
    schedules = {}
    if plan is not None:
        row_factor = int(baseline['BEAM_B_MICRO']) // plan['B_MICRO']
        for name, env in [('baseline', baseline)] + selected:
            schedules[name] = job_counts(plan['frontier_state_capacity'], moves,
                int(env['BEAM_B_MICRO']) // row_factor,
                int(env['BEAM_ENSEMBLE_INFERENCE_MICRO']),
                int(env['BEAM_STREAM3_RING_SLOTS']), int(env['BEAM_SHARD_COUNT']),
                int(env['BEAM_STREAM4_BATCH_CANDIDATES']))
    return selected, dict(policy=POLICY, schedule_estimates=schedules,
        isolated_downstream_to_inference=downstream / inference if valid else None,
        selected=[name for name, _ in selected], omitted=omitted,
        scope='distinct proposals, subject to pricing and native admission')


def full_challengers(trace):
    """Legacy reporting helper. Execution uses the priced candidate iterator."""
    return len(trace['selected'])
