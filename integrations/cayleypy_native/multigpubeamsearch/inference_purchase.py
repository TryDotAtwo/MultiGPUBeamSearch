"""Price one optional comparison after binding the real K and rank cohort."""
from __future__ import annotations

import math

from .bayesian_selector import FullStepSelector
from .inference_admission import measured_candidates


def _jobs(parents, batch):
    return (parents + batch - 1) // batch


def alternatives(control, width):
    """Comparable local interventions, not a bound on legal batch sizes.

    A two-dispatch cohort isolates a single dispatch change. Grow from the
    executed shape again after a win. A fixed-size graph also pays for its
    padded tail, so it can benefit from *shrinking* at equal launch count.
    """
    signature = control['signature']
    domain = signature.get('inference_domain')
    if not domain or domain.get('source') == 'bootstrap':
        return ()
    b = control['parent_batch']
    local = _jobs(width, signature['world_size'])
    legal = min(domain.get('legal', domain['probe_cap']), local)
    jobs = _jobs(local, b)
    larger = min(b + b, legal)
    options = []
    if larger > b and _jobs(local, larger) < jobs:
        options.append(larger)
    rows = [r for r in control['records'] if r['batch'] == b]
    if rows and all(r.get('executor') == 'native_cuda_graph' for r in rows):
        tight = _jobs(local, jobs)
        if tight < b and tight <= legal:
            options.append(tight)
    return tuple(options)


def _positive(n):
    return type(n) in (float, int) and math.isfinite(n) and n > 0


def _comparison_cost(control, target):
    """Forecast process, warmup, timed repetitions and host work in seconds."""
    b = control['parent_batch']
    p = control['signature']['probe_parents']
    new_work = max(b, target)
    wall = control.get('probe_reuse', {}).get(
        'original_wall_seconds', control.get('calibration_wall_seconds'))
    if not _positive(wall):
        return None
    times = control.get('probe_times', {})
    if str(b) not in times:
        # Legacy receipts cannot separate startup. Never count a free
        # second shape when only one shape was timed.
        shapes = len({r['batch'] for r in control['records']})
        return wall * max(1., new_work / p) * max(1., 2 / shapes)
    try:
        row = times[str(b)]
        fixed = max(0., wall - math.fsum(v['wall_seconds'] for v in times.values()))
        fixed += math.fsum(v['startup_seconds'] for v in times.values())
        repeats = row['timed_seconds']
        rest = max(0., row['wall_seconds'] - row['startup_seconds'] - repeats)
        if not _positive(repeats):
            return None
        # Cover both row-bound work and dispatch-bound work. The two
        # shapes share the resident process but each needs a fresh warmup.
        def charge(x):
            scale = max(new_work / p, _jobs(new_work, x) / _jobs(p, b))
            return (rest + repeats) * scale
        return max(wall, fixed + charge(b) + charge(target))
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def price(control, width, moves, depth, history, previous, remaining, target, *,
          trial_limit=None, outcomes=(), observed_prices=()):
    b = control['parent_batch']
    p = control['signature']['probe_parents']
    world = control['signature']['world_size']
    local = _jobs(width, world)
    out = dict(parents=p, proposal=target, incumbent=b)
    if type(depth) is not int or depth <= 0:
        return dict(out, reason='unknown_forward_work')
    selector = FullStepSelector(width, moves, depth, history=history)
    out.update(upper_steps=selector.limit, expected_steps=selector.expected,
               previous_calls=selector.history.completed)
    if not selector.expected or not previous:
        return dict(out, reason='no_completed_exposure_or_cost')
    comparison = _comparison_cost(control, target)
    admission = previous.get('admission_seconds')
    step = previous.get('full_step_seconds')
    if not all(map(_positive, (comparison, admission, step))):
        return dict(out, reason='missing_observed_cost')
    for response in outcomes:
        selector.counts[response + 1] += 1
    # Recent actual wall time includes comparison I/O omitted in old
    # helper receipts. A cache read is never a timing of a new trial.
    if observed_prices:
        comparison = max(comparison, math.fsum(observed_prices) / len(observed_prices))
    estimates = measured_candidates(control)
    ref = next((r['estimate'] for r in estimates if r['parent_batch'] == b), None)
    if ref is None:
        return dict(out, reason='missing_control')
    old_jobs, new_jobs = _jobs(local, b), _jobs(local, target)
    avoided = old_jobs - new_jobs
    exposed = min(step, ref['low'] * width)
    spread = max(0., (ref['high'] - ref['low']) / ref['median'])
    # Economic scenarios only. When the mechanism dominates, service
    # scales with dispatches (or the fixed graph's padded rows). In
    # the unresolved and reversed directions retain the current runner.
    # A single shape supplies no evidence about the response direction.
    if target < b:
        effect = 1 - target / b
        mechanism = 'fixed_graph_padded_rows'
    else:
        effect = avoided / old_jobs
        mechanism = 'dispatch_limited_scenario'
    aligned = exposed * max(0., effect - spread)
    def by_launches(n):
        rows = (r['estimate'] for r in estimates if _jobs(p, r['parent_batch']) == n)
        return min(rows, key=lambda e: e['median'], default=None)
    single, split = by_launches(1), by_launches(2)
    if single and split and target > b:
        # One independent matched cohort, irrespective of the rank count.
        gap = max(0., split['low'] - single['high'], single['low'] - split['high'])
        dispatch = gap * p * world
        direction = int(split['low'] > single['high']) - int(single['low'] > split['high'])
        selector.counts[direction + 1] += 1
        aligned = min(exposed, dispatch * avoided)
        mechanism = 'measured_one_vs_two'
        out['measured_dispatch_gap_seconds'] = dispatch
    saved = selector.weights[2] * aligned
    gross = selector.expected * saved
    # No recompile in this path. All devices remain rented at the same
    # rate for both actions. Seconds therefore price the entire cohort.
    cost = comparison + admission
    out.update(estimated_trial_seconds=cost, estimated_comparison_seconds=comparison,
               admission_seconds=admission, expected_saving_per_step=saved,
               expected_net_seconds=gross-cost, direction_weights=selector.weights,
               effect_source=mechanism, avoided_dispatches=avoided, prior_step_seconds=step)
    if gross <= cost:
        return dict(out, reason='cost_exceeds_expected_saving')
    allowance = min(remaining - admission, gross - admission)
    if trial_limit is not None:
        allowance = min(allowance, trial_limit)
    if allowance < comparison:
        return dict(out, reason='insufficient_time_for_trial_and_admission')
    return dict(out, reason='offer', trial_seconds=allowance)
