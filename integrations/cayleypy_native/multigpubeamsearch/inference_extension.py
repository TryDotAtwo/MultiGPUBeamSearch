"""Decide whether a larger inference measurement pays for this exact search."""
from __future__ import annotations

import math
from pathlib import Path
import time

from .bayesian_selector import FullStepSelector
from .inference_admission import measured_candidates


def _next(control, width):
    signature = control['signature']
    domain = signature.get('inference_domain')
    if not domain or domain['source'] in ('caller', 'bootstrap'):
        return dict(reason='explicit_domain')
    world = signature['world_size']
    p = signature['probe_parents']
    local = (width + world - 1) // world
    target = min(domain['legal'], local, p + p)
    if target <= p:
        return dict(reason='no_larger_real_workload')
    return dict(parents=p, proposal=target)


def offer(control, width, moves, depth, history, previous, remaining, *, trial_limit=None):
    """Price a matched one-call vs two-call comparison.

    The first hardware scale is not a permanent cap. Repeat the previous
    launch-count transition on twice the work, or on the last partial group.
    A full-step observation limits credited service. The unknown response
    can align, disappear under overlap or reverse. The selector's Jeffreys
    predictive probabilities cover all three cases before any comparison.
    """
    proposal = _next(control, width)
    if 'reason' in proposal:
        return proposal
    p, target = proposal['parents'], proposal['proposal']
    world = control['signature']['world_size']
    local = (width + world - 1) // world
    selector = FullStepSelector(width, moves, depth, history=history)
    out = dict(parents=p, proposal=target, upper_steps=selector.limit,
               expected_steps=selector.expected, previous_calls=history.completed)
    if not selector.expected or not previous:
        return dict(out, reason='no_completed_exposure_or_cost')
    # A missing second timing gives no observed scale for a launch saving.
    # Within each class use the fastest measured schedule. Counting every
    # visited batch as an independent vote would favor dense search regions.
    estimates = measured_candidates(control)
    def by_launches(n):
        rows = (r['estimate'] for r in estimates
                if (p + r['parent_batch'] - 1) // r['parent_batch'] == n)
        return min(rows, key=lambda e: e['median'], default=None)
    single, split = by_launches(1), by_launches(2)
    if not single or not split:
        return dict(out, reason='missing_launch_contrast')
    incumbent = next((r['estimate'] for r in estimates
                      if r['parent_batch'] == control['parent_batch']), None)
    if incumbent is None:
        return dict(out, reason='missing_control')
    sweep = control.get('probe_reuse', {}).get(
        'original_wall_seconds', control.get('calibration_wall_seconds'))
    admission = previous['admission_seconds']
    step = previous['full_step_seconds']
    if not all(type(n) in (float, int) and math.isfinite(n) and n > 0
               for n in (sweep, admission, step)):
        return dict(out, reason='missing_observed_cost')
    # Price the previous entire sweep (including startup, warmup, precision
    # checks, telemetry and teardown) scaled by work, even though only two
    # batches will be run. Reserve a fresh admission if the new shape fails.
    # Compilation is already sunk and the selected executable does not change.
    price = sweep * target / p + admission
    # Estimate the cost of one additional dispatch from *equal work*.
    # An interval gap in seconds per global parent must be converted back
    # to the measured cohort. A partial last batch can eliminate a whole
    # dispatch. Its cost cannot be inferred from its fill fraction.
    gap = max(0., split['low'] - single['high'], single['low'] - split['high'])
    dispatch = gap * p * world
    current_jobs = (local + p - 1) // p
    proposed_jobs = (local + target - 1) // target
    avoided = current_jobs - proposed_jobs
    # This is a local service model, not an occupancy or speed guarantee.
    # Credit only work unavailable at the already observed scale. Discount
    # the gap if an available plan already beats the one-call reference.
    weights = selector.weights
    # Already charged the spread of the one-call sample in the separated gap.
    # A reference cannot be strictly faster than itself.
    gap_to_incumbent = (0. if incumbent is single else
                        max(0., single['high'] - incumbent['low']) * width)
    exposed = min(step, incumbent['low'] * width)
    saved = math.fsum(prob * min(exposed, max(0., response * avoided * dispatch - gap_to_incumbent))
                      for prob, response in zip(weights, (-1, 0, 1)))
    gross = selector.expected * saved
    out.update(estimated_trial_seconds=price, expected_saving_per_step=saved,
               expected_net_seconds=gross-price, direction_weights=weights,
               measured_dispatch_gap_seconds=dispatch, avoided_dispatches=avoided,
               prior_step_seconds=step)
    if gross <= price:
        return dict(out, reason='cost_exceeds_expected_saving')
    # A positive estimate is not permission to consume the baseline's time.
    allowance = min(remaining - admission, gross - admission)
    if trial_limit is not None:
        allowance = min(allowance, trial_limit)
    if allowance < price - admission:
        return dict(out, reason='insufficient_time_for_trial_and_admission')
    return dict(out, reason='offer', trial_seconds=allowance)


def comparison_counts(width, world, batches):
    """Cover the real root, balanced K quotas and the timed comparison cohort."""
    low, extra = divmod(width, world)
    quotas = {low, low + int(bool(extra)), max(batches)}
    return {str(b): sorted({1, b, *(n % b for n in quotas if n % b)}) for b in batches}


def keys_agree(directory, devices, batches, moves, period, counts, *, deadline=None):
    """Compare every represented integer key, including repeated sample rows.

    The helper fills state i with calibration_states[i % period] and emits
    one contiguous int32 score per (parent, move) after a full warmup.
    Compare only like inputs. Without a whole period in the reference the
    candidate can contain rows absent from the reference, so abstain.
    """
    control, candidate = batches
    if control < period or not 0 < period <= candidate:
        return False
    stride = moves * 4
    try:
        for rank in range(len(devices)):
            reference = None
            for batch in batches:
                for n in reversed(counts[str(batch)]):
                    if deadline is not None and time.monotonic() >= deadline:
                        raise TimeoutError('key comparison deadline')
                    path = Path(directory) / f'compare-{rank}-{batch}-{n}.bin'
                    if path.stat().st_size != n * stride:
                        return False
                    with path.open('rb') as stream:
                        for offset in range(0, n, period):
                            size = min(period, n-offset) * stride
                            chunk = stream.read(size)
                            if reference is None:
                                reference = chunk
                            if len(chunk) != size or chunk != reference[:size]:
                                return False
    except TimeoutError:
        raise
    except OSError:
        return False
    return True


def _same_reference(control, observation):
    from .inference_admission import bind_folded_input
    world = control['signature']['world_size']
    before, during = {}, {}
    bind_folded_input(before, control, world)
    bind_folded_input(during, dict(observation, parent_batch=control['parent_batch']), world)
    return before == during


def explore(control, *, width, moves, depth, work_for, probe, deadline, trial_limit=None,
            cached=None, accepted=None):
    """Advance the observation scale only after evidence from an executed plan.

    The initial call is also the fallback. Cached comparisons can be followed
    across previous calls. A newly proposed schedule has no forward-work credit
    until real search has used it. Strictly increasing workloads rule out cycles.
    """
    from .autotune import valid_comparison
    from .errors import NativeBackendError
    trace = []
    current = control
    while True:
        proposal = _next(current, width)
        if 'reason' in proposal:
            trace.append(proposal)
            break
        pair = current['parent_batch'], proposal['proposal']
        domain = dict(current['signature']['inference_domain'],
                      source='priced_launch_comparison', probe_cap=pair[1])
        started = time.monotonic()
        if started >= deadline:
            trace.append(dict(proposal, reason="deadline"))
            break
        measured = cached(pair, domain) if cached is not None else None
        if measured is None:
            work = work_for(current)
            decision = offer(current, width, moves, depth, work.read(), work.observed_cost(),
                             deadline-time.monotonic(), trial_limit=trial_limit)
            trace.append(decision)
            if decision['reason'] != 'offer':
                break
            issued = time.monotonic()
            try:
                measured = probe(pair, domain, decision['trial_seconds'])
                if time.monotonic() > min(deadline, issued+decision['trial_seconds']):
                    raise TimeoutError('trial overran its allowance')
            except (TimeoutError, NativeBackendError, RuntimeError, OSError) as error:
                # The verified original still undergoes current memory admission.
                decision['result'] = 'unavailable'
                decision['error_type'] = type(error).__name__
                break
            finally:
                decision['elapsed_seconds'] = time.monotonic()-started
        else:
            decision = dict(proposal, reason='reuse', elapsed_seconds=time.monotonic()-started)
            trace.append(decision)
        decision['cache_hit'] = measured.get('cache_hit', False)
        if (measured.get('signature', {}).get('requested_beam_width') != width
                or not valid_comparison(measured, pair)):
            state = measured.get('comparison_status')
            decision['result'] = state if state and state != 'keys_equal' else 'unverified'
            break
        try:
            same = _same_reference(current, measured)
        except NativeBackendError:
            same = False
        if not same:
            decision['result'] = 'reference_projection_changed'
            break
        if measured.get('parent_batch') != pair[1]:
            decision['result'] = 'retained_reference'
            break
        decision['result'] = 'faster_inference'
        current = measured
        if accepted is not None:
            accepted.append(current)
    return (None if current is control else current), trace
