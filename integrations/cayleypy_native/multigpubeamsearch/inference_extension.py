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
    return _choose(price(control, width, moves, depth, history, previous, remaining, target,
                         trial_limit=trial_limit) for target in actions)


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
    """Use exact hits first. Re-price from execution history after each response.

    A measurement does not supply a completed search on its winner. Keep
    history specific to the plan and never transfer work to a new shape.
    """
    from .autotune import valid_comparison
    from .errors import NativeBackendError
    from .inference_admission import measured_candidates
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
        def domain(target):
            return dict(current['signature']['inference_domain'],
                        source='priced_launch_comparison', probe_cap=max(b, target))
        started = time.monotonic()
        if started >= deadline:
            trace.append(dict(reason="deadline"))
            break
        hits = []
        if cached is not None:
            for target in pending:
                row = cached((b, target), domain(target))
                if row is not None and valid_comparison(row, (b, target)):
                    hits.append((row, target))
        if hits:
            measured, target = min(hits, key=lambda hit: (
                hit[0]['parent_batch'] == b, hit[0]['estimate']['median'], hit[1]))
            decision = dict(incumbent=b, proposal=target, reason='reuse',
                            elapsed_seconds=time.monotonic()-started)
            trace.append(decision)
        else:
            work = work_for(current)
            history, previous = work.read(), work.observed_cost()
            remaining = deadline - time.monotonic()
            offers = [price(current, width, moves, depth, history, previous, remaining,
                            t, trial_limit=trial_limit, outcomes=outcomes,
                            observed_prices=costs) for t in pending]
            decision = _choose(offers)
            decision['alternatives'] = [row for row in offers if row is not decision]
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
                costs.append(decision['elapsed_seconds'])
        visited.add(target)
        decision['cache_hit'] = measured.get('cache_hit', False)
        if (measured.get('signature', {}).get('requested_beam_width') != width
                or not valid_comparison(measured, (b, target))):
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
        if measured['parent_batch'] == b:
            ref = {r['parent_batch']: r['estimate'] for r in measured_candidates(measured)}
            outcomes.append(-int(ref[b]['high'] < ref[target]['low']))
            decision['result'] = 'retained_reference'
            continue
        decision['result'] = 'faster_inference'
        current = measured
        outcomes, costs = [], []
        if accepted is not None:
            accepted.append(current)
    return (None if current is control else current), trace
