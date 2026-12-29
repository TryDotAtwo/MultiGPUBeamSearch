"""Decide whether an inference measurement pays for this exact search."""
from __future__ import annotations

from pathlib import Path
import time

from .inference_purchase import alternatives, price


def _choose(rows):
    """A feasible offer beats a diagnostic. Break ties by the lower bill."""
    return max(rows, key=lambda r: (r['reason'] == 'offer',
               r.get('expected_net_seconds', float('-inf')),
               -r.get('estimated_trial_seconds', float('inf')), -r['proposal']))


def offer(control, width, moves, depth, history, previous, remaining, *, trial_limit=None):
    actions = alternatives(control, width)
    if not actions:
        return dict(reason='no_remaining_work_change')
    return _best_experiment(control, width, moves, depth, history, previous, remaining, actions,
                            trial_limit=trial_limit)


def _best_experiment(control, width, moves, depth, history, previous, remaining, actions, **kwargs):
    from .inference_admission import measured_candidates
    evidence = measured_candidates(control)
    def quote(t):
        return price(control, width, moves, depth, history, previous, remaining, t,
                     evidence=evidence, **kwargs)
    # Every proposal needs these same observations. A missing cohort
    # cannot justify pricing thousands of plateau edges separately.
    if not history or not previous:
        return quote(actions[0])
    chosen = _choose(quote(t) for t in actions)
    chosen['alternatives_considered'] = len(actions)
    return chosen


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


def reference_profile(data, batch):
    """The actual control projection, independent of timings and row order."""
    from .errors import NativeBackendError
    from .inference_admission import bind_folded_input
    world = data['signature']['world_size']
    rows = [row for row in data['records'] if row['batch'] == batch]
    if len(rows) != world or {r['device'] for r in rows} != set(range(world)):
        raise NativeBackendError('incomplete reference rank cohort')
    env = {}
    bind_folded_input(env, dict(data, parent_batch=batch), world)
    return dict(folded=env.get('BEAM_STREAM1_FOLDED_PROFILE'),
                executors=[r.get('executor') for r in sorted(rows, key=lambda r: r['device'])])


def matches_reference(observation, batch, expected):
    """A standalone diagnostic pair may have no pre-admitted reference."""
    if expected is None:
        return True
    from .errors import NativeBackendError
    try:
        return reference_profile(observation, batch) == expected
    except (NativeBackendError, KeyError, TypeError, ValueError):
        return False


def explore(control, *, width, moves, depth, work_for, probe, deadline, trial_limit=None,
            cached=None, accepted=None, known_targets=None):
    """Use exact hits first. Re-price from execution history after each response.

    A measurement does not supply a completed search on its winner. Keep
    history specific to the plan and never transfer work to a new shape.
    """
    from .autotune import valid_comparison
    from .errors import NativeBackendError
    from .inference_purchase import comparison_forecast
    trace = []
    current = control
    visited = {current['parent_batch']}
    outcomes, costs = [], []
    while True:
        b = current['parent_batch']
        pending = [t for t in alternatives(current, width) if t not in visited]
        if not pending:
            trace.append(dict(reason='no_remaining_work_change'))
            break
        reference = reference_profile(current, b)
        def domain(target):
            # Pass the active reference to both the lookup and the paid
            # probe. A later hop in the chain may have a different mask.
            return dict(current['signature']['inference_domain'], paired_reference=reference,
                        source='priced_launch_comparison', probe_cap=max(b, target))
        started = time.monotonic()
        if started >= deadline:
            trace.append(dict(reason="deadline"))
            break
        hits = []
        if cached is not None:
            known = known_targets(b) if known_targets is not None else pending
            for target in sorted(set(pending).intersection(known)):
                row = cached((b, target), domain(target))
                if row is not None and valid_comparison(row, (b, target), reference=reference):
                    hits.append((row, target))
        if hits:
            def retained_gain(hit):
                row, t = hit
                by_batch = comparison_forecast(row, (b, t))['by_batch']
                return (row['parent_batch'] != b,
                        1 - by_batch[str(t)]['median_seconds'] / by_batch[str(b)]['median_seconds'], -t)
            measured, target = max(hits, key=retained_gain)
            decision = dict(incumbent=b, proposal=target, reason='reuse',
                            elapsed_seconds=time.monotonic()-started)
            trace.append(decision)
        else:
            work = work_for(current)
            history = work.read()
            previous = (work.observed_cost(include_partial=True)
                        if history and history.completed else None)
            remaining = deadline - time.monotonic()
            decision = _best_experiment(
                current, width, moves, depth, history, previous, remaining, pending,
                trial_limit=trial_limit, outcomes=outcomes, observed_prices=costs)
            trace.append(decision)
            if decision['reason'] != 'offer':
                break
            target = decision['proposal']
            issued = time.monotonic()
            try:
                measured = probe((b, target), domain(target), decision['trial_seconds'])
                if time.monotonic() > min(deadline, issued+decision['trial_seconds']):
                    raise TimeoutError('trial overran its allowance')
            except (TimeoutError, NativeBackendError, RuntimeError, OSError) as error:
                decision.update(result='unavailable', error_type=type(error).__name__)
                break
            finally:
                decision['elapsed_seconds'] = time.monotonic()-issued
        visited.add(target)
        decision['cache_hit'] = measured.get('cache_hit', False)
        if (measured.get('signature', {}).get('requested_beam_width') != width
                or not valid_comparison(measured, (b, target))):
            state = measured.get('comparison_status')
            decision['result'] = state if state and state != 'keys_equal' else 'unverified'
            break
        if not matches_reference(measured, b, reference):
            # A live owner could not reproduce this control. Stop buying
            # against it without counting a loss for the proposed shape.
            decision['result'] = 'reference_projection_changed'
            break
        if not hits and not decision['cache_hit']:
            costs.append(decision['elapsed_seconds'])
        if measured['parent_batch'] == b:
            ref = comparison_forecast(measured, (b, target))['by_batch']
            outcomes.append(-int(ref[str(b)]['high_seconds'] < ref[str(target)]['low_seconds']))
            decision['result'] = 'retained_reference'
            continue
        decision['result'] = 'faster_inference'
        current = measured
        outcomes, costs = [], []
        if accepted is not None:
            accepted.append(current)
    return (None if current is control else current), trace
