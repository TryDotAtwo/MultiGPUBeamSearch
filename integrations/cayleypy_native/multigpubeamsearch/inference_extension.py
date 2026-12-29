"""Decide whether an inference measurement pays for this exact search."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from struct import unpack_from
import time

from .inference_purchase import alternatives, exposure, price, purchase_window


def _choose(rows):
    """A feasible offer beats a diagnostic. Break ties by the lower bill."""
    return max(rows, key=lambda r: (r['reason'] == 'offer',
               r.get('expected_net_seconds', float('-inf')),
               -r.get('estimated_trial_seconds', float('inf')), -r['proposal']))


def _paid_actions(control, selector, previous, remaining, trial_limit,
                  *, admission_due=True, observed_prices=()):
    window, bounds = purchase_window(control, selector, previous, remaining, trial_limit,
                                     admission_due=admission_due, observed_prices=observed_prices)
    if window is None:
        return (), bounds
    prefix = previous.get('prefix', ())
    actions = alternatives(control, selector.width, prefix=prefix,
                           include_full=not prefix or bool(selector.history.full_layers), window=window)
    return actions, bounds


def offer(control, width, moves, depth, history, previous, remaining, *, trial_limit=None):
    selector, facts = exposure(width, moves, depth, history, previous, control['signature']['world_size'])
    if 'reason' in facts:
        return facts
    actions, bounds = _paid_actions(control, selector, previous, remaining, trial_limit)
    if not actions:
        return {**facts, 'reason': 'no_remaining_work_change', **bounds}
    chosen = _best_experiment(control, width, moves, depth, history, previous, remaining, actions,
                              trial_limit=trial_limit)
    return dict(chosen, **bounds)


def _best_experiment(control, width, moves, depth, history, previous, remaining, actions, **kwargs):
    from .inference_admission import measured_candidates
    evidence = measured_candidates(control)
    model = None
    batch = control['parent_batch']
    if (history and previous and any(r['parent_batch'] == batch for r in evidence)
            and all(r.get('executor') == 'native_cuda_graph'
                    for r in control['records'] if r['batch'] == batch)):
        from .inference_replay import ReplayModel
        model = ReplayModel(control, batch)
    elif history and previous and any(r['parent_batch'] == batch for r in evidence):
        from . import inference_eager
        if inference_eager.enabled(control):
            from .inference_replay import RankLaunchModel
            model = RankLaunchModel(control, batch)

    def quote(t):
        return price(control, width, moves, depth, history, previous, remaining, t,
                     evidence=evidence, replay_model=model, **kwargs)
    chosen = _choose(quote(t) for t in actions)
    chosen['alternatives_considered'] = len(actions)
    return chosen


def comparison_counts(width, world, batches, *, quotas=()):
    """Cover the root, balanced K, measured group and changed eager launches."""
    low, extra = divmod(width, world)
    quotas = {low, low + int(bool(extra)), max(batches), *quotas}
    return {str(b): sorted({1, b, *(n % b for n in quotas if n % b)}) for b in batches}


@dataclass(frozen=True)
class KeyMismatch:
    """One int32 comparison against row (row % period) in the full control."""
    rank: int
    batch: int
    count: int
    row: int
    move: int
    expected: int
    actual: int

    def valid_for(self, signature, moves):
        control, target = signature['paired_batches']
        period = signature['sample_rows']
        return (all(type(x) is int for x in vars(self).values())
                and 0 < period <= min(control, target)
                and 0 <= self.rank < signature['world_size']
                and self.batch in (control, target)
                and self.count in signature['paired_counts'][str(self.batch)]
                and 0 <= self.row < self.count and 0 <= self.move < moves
                and (self.batch != control or self.count != control or self.row >= period)
                and -(1 << 31) <= self.expected < (1 << 31)
                and -(1 << 31) <= self.actual < (1 << 31)
                and self.expected != self.actual)


def keys_agree(directory, devices, batches, moves, period, counts, *, deadline=None, witness=None):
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
    difference = None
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
                            if len(chunk) != size:
                                return False
                            if difference is None and chunk != reference[:size]:
                                # Keep reading. A missing tail on any rank invalidates
                                # the entire comparison, even after a real difference.
                                byte = next(i for i, v in enumerate(chunk) if v != reference[i])
                                word = byte // 4
                                row, move = divmod(word, moves)
                                difference = KeyMismatch(
                                    rank, batch, n, offset + row, move,
                                    unpack_from('=i', reference, word * 4)[0],
                                    unpack_from('=i', chunk, word * 4)[0])
    except TimeoutError:
        raise
    except OSError:
        return False
    if difference is not None and witness is not None:
        witness.update(vars(difference))
    return difference is None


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
            cached=None, accepted=None, known_targets=None, control_available=None,
            restart_seconds=None, prepared_admission=None, refused=()):
    """Use exact hits first. Re-price from execution history after each response.

    A measurement does not supply a completed search on its winner. Keep
    history specific to the plan and never transfer work to a new shape.
    Supplying the cost of replacing live workers requests a quote only.
    Never call a probe, admit a candidate or follow speculative hops then.
    """
    from .autotune import valid_comparison
    from .errors import NativeBackendError
    from .inference_admission import measured_candidates
    from .inference_purchase import exposure_bound, workload_forecast
    trace = []
    current = control
    visited = {current['parent_batch'], *refused}
    outcomes, costs = [], []

    def incremental_admission():
        # Opening an exclusive comparison can evict the original rank
        # processes. Once that happens even doing nothing needs a new
        # admission. Ask their owner, including on failures or cache hits.
        return current is control and (control_available is None or control_available())

    while True:
        started = time.monotonic()
        if started >= deadline:
            trace.append(dict(reason="deadline"))
            break
        b = current['parent_batch']
        work = work_for(current)
        history = work.read()
        previous = None
        if history and history.completed:
            previous = (work.observed_cost(include_partial=True) if prepared_admission is None else
                        work.observed_cost(include_partial=True, prepared_admission=prepared_admission))
        selector, facts = exposure(width, moves, depth, history, previous,
                                   current['signature']['world_size'])
        if 'reason' in facts:
            # Even an already-paid pair needs this control's own exposure
            # before it can change the choice. Keep the live planner.
            trace.append(dict(facts, incumbent=b, alternatives_considered=0,
                              selection_seconds=time.monotonic() - started,
                              workload_forecast=dict(facts, selected_batch=b, direction=0)))
            break
        if restart_seconds is not None:
            # The current job can run with no new admission. Replacing it
            # costs a shutdown, another preparation (with its first control)
            # and the incremental readmission after a comparison.
            charge = previous['admission_seconds'] + restart_seconds
            upper = exposure_bound(selector, previous)
            if upper <= charge or time.monotonic() + charge >= deadline:
                trace.append(dict(facts, incumbent=b, alternatives_considered=0,
                                  exposed_seconds_bound=upper, admission_seconds=charge,
                                  reason=('restart_cost_exceeds_exposure' if upper <= charge
                                          else 'insufficient_time_for_admission')))
                break
            previous = dict(previous, admission_seconds=charge)
        prefix = previous.get('prefix', ())
        # A prospectively unpriced shape can still have matched evidence.
        # Cache names are hints only. Require the same ABI, bounds, keys,
        # executor, reference and exposure checks as for a fresh comparison.
        lookup = ()
        if cached is not None:
            if known_targets is None:
                # Callback-only legacy caches do not have an index. A hit
                # is free even when no fresh action is affordable.
                proposals = alternatives(current, width, prefix=prefix,
                                         include_full=not prefix or bool(history.full_layers))
                lookup = [t for t in proposals if t not in visited]
            else:
                sig = current['signature']
                bounds = sig.get('inference_domain', {})
                if bounds and bounds.get('source') != 'bootstrap':
                    local = (width + sig['world_size'] - 1) // sig['world_size']
                    legal = min(bounds.get('legal', bounds['probe_cap']), local)
                    lookup = sorted({t for t in known_targets(b)
                                     if type(t) is int and 0 < t <= legal and t not in visited})
        reference = reference_profile(current, b)
        def domain(target):
            # Pass the active reference to both the lookup and the paid
            # probe. A later hop in the chain may have a different mask.
            from . import inference_eager
            scope = dict(current['signature']['inference_domain'], paired_reference=reference,
                         source='priced_launch_comparison', probe_cap=max(b, target))
            if inference_eager.enabled(current):
                scope['eager_quotas'] = inference_eager.exposures(
                    width, current['signature']['world_size'], prefix,
                    include_full=not prefix or bool(history.full_layers), smaller=min(b, target))
            return scope
        def forecast(row, target):
            return workload_forecast(row, (b, target), moves, depth, history, previous,
                                     admission_due=incremental_admission())

        hits = []
        incompatible = {}
        if cached is not None:
            for target in lookup:
                if time.monotonic() >= deadline:
                    break
                row = cached((b, target), domain(target))
                if isinstance(row, KeyMismatch):
                    incompatible[target] = row
                    continue
                if (row is not None and row.get('signature', {}).get('requested_beam_width') == width
                        and valid_comparison(row, (b, target), reference=reference)):
                    hits.append((row, target, forecast(row, target)))
        if time.monotonic() >= deadline:
            # A partially read cache must not award the first hit.
            trace.append(dict(reason='deadline'))
            break
        if incompatible:
            # This evidence is specific to b -> t. A later control may
            # still compare against t, so leave the visited set unchanged.
            trace.extend(dict(reason='cached_key_mismatch', incumbent=b, proposal=t,
                              witness=vars(diff)) for t, diff in incompatible.items())
        if hits:
            def retained_gain(hit):
                _, t, projection = hit
                return (projection['selected_batch'] == t,
                        projection.get('net_seconds', float('-inf')), -t)
            measured, target, projection = max(hits, key=retained_gain)
            decision = dict(incumbent=b, proposal=target, reason='reuse',
                            elapsed_seconds=time.monotonic()-started)
            trace.append(decision)
        else:
            due = incremental_admission()
            proposals, bounds = _paid_actions(
                current, selector, previous, deadline - time.monotonic(), trial_limit,
                admission_due=due, observed_prices=costs)
            pending = [t for t in proposals if t not in visited and t not in incompatible]
            remaining = deadline - time.monotonic()
            if not pending or remaining <= 0:
                if not incompatible:
                    reason = ('deadline' if remaining <= 0 else
                              bounds.get('reason', 'no_remaining_work_change'))
                    trace.append(dict({**facts, **bounds}, incumbent=b, reason=reason,
                                      selection_seconds=time.monotonic()-started,
                                      alternatives_considered=0))
                break
            decision = _best_experiment(
                current, width, moves, depth, history, previous, remaining, pending,
                trial_limit=trial_limit, outcomes=outcomes, observed_prices=costs,
                admission_due=due)
            decision.update(bounds)
            issued = time.monotonic()
            decision['selection_seconds'] = issued - started
            trace.append(decision)
            if decision['reason'] != 'offer':
                break
            # The quote used the clock before ranking the proposals. An
            # exclusive comparison closes a live planner. Recheck the
            # actual time left before giving up that working admission.
            room = deadline - issued - decision['admission_seconds']
            if room < decision['estimated_comparison_seconds']:
                decision['reason'] = 'insufficient_time_for_trial_and_admission'
                break
            decision['trial_seconds'] = min(decision['trial_seconds'], room)
            target = decision['proposal']
            if restart_seconds is not None:
                decision['resident_action'] = 'reopen_for_comparison'
                break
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
            if measured.get('key_mismatch'):
                decision['witness'] = measured['key_mismatch']
            break
        if not matches_reference(measured, b, reference):
            # A live owner could not reproduce this control. Stop buying
            # against it without counting a loss for the proposed shape.
            decision['result'] = 'reference_projection_changed'
            break
        if not hits and not decision['cache_hit']:
            costs.append(decision['elapsed_seconds'])
        if not hits:
            projection = forecast(measured, target)
        decision['workload_forecast'] = projection
        if projection['selected_batch'] == b:
            decision['result'] = 'retained_reference'
            if 'by_batch' not in projection:
                # An unsupported eager tail gives no directional observation.
                # Missing exposure or costs preclude all further transfers.
                if projection['reason'] != 'unmeasured_eager_tail':
                    break
            else:
                outcomes.append(projection['direction'])
            continue
        # Even a cache hit can require closing the admitted control.
        if time.monotonic() + previous['admission_seconds'] > deadline:
            decision['result'] = 'insufficient_time_for_admission'
            break
        if restart_seconds is not None:
            decision['resident_action'] = 'reopen_for_cached_pair'
            break
        decision['result'] = 'faster_inference'
        # The signed pair answers the full-width question. Admission needs
        # the selected batch's own reserve and estimate, including when a
        # prefix reverses that answer. Never rewrite the measured receipt.
        deployed = next(row for row in measured_candidates(measured)
                        if row['parent_batch'] == target)
        current = dict(measured, **deployed, workload_forecast=projection)
        outcomes, costs = [], []
        if accepted is not None:
            accepted.append(current)
    return (None if current is control else current), trace
