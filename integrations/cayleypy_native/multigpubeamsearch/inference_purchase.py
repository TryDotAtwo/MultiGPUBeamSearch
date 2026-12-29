"""Price one optional comparison after binding the real K and rank cohort."""
from __future__ import annotations

import math

from .bayesian_selector import FullStepSelector
from .inference_admission import measured_candidates
from . import inference_eager
from .inference_replay import RankLaunchModel, ReplayModel, quota


def _jobs(parents, batch):
    return (parents + batch - 1) // batch


def comparison_forecast(data, pair):
    """Apply each rank's quota to its observed repetitions before taking maxima.

    CUDA graph replay pays for the captured rows even on a short tail.
    Preserve the original cohort and report this projection separately.
    Input-dependent masking and overlap can change the actual cost.
    """
    signature = data['signature']
    width, world, p = (signature[k] for k in ('requested_beam_width', 'world_size', 'probe_parents'))
    n = _jobs(width, world)
    estimates = {r['parent_batch']: r['estimate'] for r in measured_candidates(data)}
    if set(estimates) != set(pair):
        return dict(kind='incomplete')
    executors = {r.get('executor') for r in data['records'] if r['batch'] in pair}
    if len(executors) != 1:
        return dict(kind='executor_mismatch')
    graph = executors == {'native_cuda_graph'}
    eager = 'eager_dispatch_counts' in signature
    fields = {}
    if eager:
        if graph or not inference_eager.enabled(data):
            return dict(kind='executor_mismatch')
        try:
            fields = {b: inference_eager.EagerModel(data, b).project(width) for b in pair}
        except (ValueError, KeyError, TypeError, OverflowError):
            return dict(kind='missing_eager_timing')
        # Prefix-only work can pay for a different set of shapes. Do not
        # buy unrelated full-K timings to name a full-width winner.
        if any(value is None for value in fields.values()):
            fields = {}
    projected = {}
    for b in pair:
        probe_jobs, rank_jobs = _jobs(p, b), _jobs(n, b)
        if graph:
            model = ReplayModel(data, b)
            row = model.project(width, b)
            counts = model.counts(width, b)
        elif fields:
            row = fields[b]
            counts = [_jobs(quota(width, world, r), b) for r in range(world)]
        else:
            row = {k: estimates[b][k] * p * world for k in ('low', 'high', 'median')}
            counts = None
        result = {k + '_seconds': v for k, v in row.items()}
        projected[str(b)] = dict(result, probe_replays=probe_jobs, rank_replays=rank_jobs)
        if counts is not None:
            projected[str(b)]['rank_replays_by_rank'] = counts
    kind = ('native_cuda_graph_rank_replay_forecast' if graph else
            'libtorch_eager_rank_dispatch_forecast' if fields else
            'eager_cohort_without_full_quota' if eager else 'measured_cohort')
    return dict(kind=kind,
                width=width, world=world, parents_per_rank=p, largest_rank_parents=n, by_batch=projected)


def measured_winner(data, pair):
    forecast = comparison_forecast(data, pair)
    rows = forecast.get('by_batch')
    if (not rows or data.get('comparison_status') != 'keys_equal'
            or forecast['kind'] == 'eager_cohort_without_full_quota'):
        return pair[0], forecast
    a, b = map(str, pair)
    return (pair[1] if rows[b]['high_seconds'] < rows[a]['low_seconds'] else pair[0]), forecast


def reprice_legacy_pair(data, pair):
    """Use a complete prior pair without carrying over its old rank model."""
    if (data.get('comparison_status') != 'keys_equal'
            or data['signature'].get('paired_batches') != list(pair)
            or any(r.get('executor') != 'native_cuda_graph' for r in data['records'])):
        return None
    samples = {r['parent_batch']: r for r in measured_candidates(data)}
    if set(samples) != set(pair):
        return None
    sig = data['signature']
    n = _jobs(sig['requested_beam_width'], sig['world_size'])
    p = sig['probe_parents']
    def old_time(b, side):
        scale = p * sig['world_size'] * (_jobs(n, b) / _jobs(p, b))
        return samples[b]['estimate'][side] * scale
    promoted = old_time(pair[1], 'high') < old_time(pair[0], 'low')
    if (data['parent_batch'] != pair[int(promoted)] or
            data.get('comparison_promoted', promoted) is not promoted):
        return None
    selected, forecast = measured_winner(data, pair)
    if 'by_batch' not in forecast:
        return None
    return dict(data, **samples[selected], comparison_promoted=selected == pair[1],
                comparison_forecast=forecast, repriced_from=data['comparison_forecast']['kind'])


def _left_edges(local, b, legal, *, start=1):
    """First batch on each plateau of rank and reference replay counts.

    ceil(x/t) = floor((x-1)/t)+1. Jump to the first integer after the
    maximal interval on which the quotient is constant. O(sqrt(local))
    distinct intervals even for billion-state frontiers.
    """
    t = start
    while t <= legal:
        yield t
        stop = legal
        for n in (local, b):
            q = (n - 1) // t
            if q:
                stop = min(stop, (n - 1) // q)
        t = stop + 1


def _eager_groups(peak, b, t):
    """Whole timed groups plus a common, cancelling tail, or no forecast."""
    p = max(b, t)
    groups, tail = divmod(peak, p)
    if tail > min(b, t) or (peak > p and p % min(b, t)):
        return None
    return groups


def _eager_opportunities(peaks, b, legal):
    """Find every larger batch usable by the matched-group estimator.

    A peak at most b has no changed dispatch. The smallest larger peak
    m must cover the proposed batch t. If m == t, the probe itself is
    the layer. For a larger layer the measured group t must tile both
    executions, so t = k*b and m - floor(m/t)*t must be at most b.
    For each constant q=floor(m/t), ceil((m-b)/(q*b)) <= k <=
    floor(m/(q*b)). There are at most two integers in each interval.
    Jump over the whole plateau and check all other observed peaks.
    """
    changed = sorted(n for n in peaks if n > b)
    if not changed or legal <= b:
        return ()
    m = changed[0]
    candidates = {m} if m <= legal else set()
    units = m // b
    k, limit = 2, min(legal, m) // b
    while k <= limit:
        q = units // k
        last = min(limit, units // q)
        first = max(k, _jobs(m - b, q * b))
        candidates.update(i * b for i in range(first, last + 1))
        k = last + 1
    return tuple(t for t in sorted(candidates)
                 if all(_eager_groups(n, b, t) is not None for n in changed))


def alternatives(control, width, *, prefix=(), include_full=True, window=None):
    """Intersect structural opportunities with an optional purchase interval."""
    signature = control['signature']
    domain = signature.get('inference_domain')
    if not domain or domain.get('source') == 'bootstrap':
        return ()
    b = control['parent_batch']
    local = _jobs(width, signature['world_size'])
    legal = min(domain.get('legal', domain['probe_cap']), local)
    first = 1
    if window is not None:
        first, last = window
        legal = min(legal, last)
    peaks = {peak for _, peak, _, _ in prefix if type(peak) is int and 0 < peak <= local}
    rows = [r for r in control['records'] if r['batch'] == b]
    if rows and all(r.get('executor') == 'native_cuda_graph' for r in rows):
        # A shape dominated at full K may remove padding on shorter levels.
        # A fixed capture can be priced at every peak, including partials.
        # An extra job can disappear on the shorter quota while the
        # peak stays unchanged. Either class can contain the slowest rank.
        world = signature['world_size']
        peaks.update(n // world for n, _, _, _ in prefix if n >= world)
        # Keep the full-width edges as proposals even when no full
        # layer was visited. Only observed work contributes to their price.
        peaks.add(local)
        if width >= world:
            peaks.add(width // world)
        return tuple(sorted({
            # Starting at the predecessor preserves the first true plateau
            # edge. Clipping inside an interval must not invent a proposal.
            t for n in peaks for t in _left_edges(n, b, legal, start=max(1, first - 1))
            if t >= first and (_jobs(n, t) < _jobs(n, b) or _jobs(n, t) * t < _jobs(n, b) * b)
        }))
    # Only observed layers constrain the eager transfer. Adding an
    # unvisited full layer could forbid the actual prefix's only comparison.
    world = signature['world_size']
    peaks.update(n // world for n, _, _, _ in prefix if n >= world)
    if include_full:
        peaks.update((local, width // world))
    matched = tuple(t for t in _eager_opportunities(peaks, b, legal) if t >= first)
    if not inference_eager.enabled(control):
        return matched
    # A measured residual removes the tiling restriction. Keep exact group
    # opportunities as well as launch transitions on either quota size.
    edges = set(matched)
    for n in peaks:
        upper = min(n, legal)
        for t in _left_edges(n, b, upper, start=b + 1):
            if _jobs(n, t) >= _jobs(n, b):
                continue
            edges.add(t)
            # A complete group of control dispatches avoids having to
            # measure the full control separately. The first such group
            # inside a plateau can be cheaper than its left edge.
            multiple = _jobs(t, b) * b
            if multiple <= upper and _jobs(n, multiple) == _jobs(n, t):
                edges.add(multiple)
    return tuple(sorted(t for t in edges if t >= first))


def _positive(n):
    return type(n) in (float, int) and math.isfinite(n) and n > 0


def _exposure_error(selector, previous, world):
    local = _jobs(selector.width, world)
    prefix = (previous or {}).get('prefix', ())
    if (not selector.history.completed or not previous
            or not (selector.expected or prefix)):
        return 'no_completed_exposure_or_cost'
    if (any(not (type(n) is int and type(peak) is int and type(visits) is int
                 and 0 < peak <= min(n, local) and peak == _jobs(n, world)
                 and n < selector.width and visits > 0 and _positive(seconds))
            for n, peak, visits, seconds in prefix)
            or sum(row[2] for row in prefix) + selector.history.full_layers
            > selector.depth * selector.history.completed):
        return 'invalid_prefix_exposure'
    if (not _positive(previous.get('admission_seconds')) or
            (selector.expected and not _positive(previous.get('full_step_seconds')))):
        return 'missing_observed_cost'
    return None


def exposure(width, moves, depth, history, previous, world):
    """Evidence shared by every possible purchase and cache promotion."""
    if type(depth) is not int or depth <= 0:
        return None, dict(reason='unknown_forward_work')
    selector = FullStepSelector(width, moves, depth, history=history)
    facts = dict(upper_steps=selector.limit, expected_steps=selector.expected,
                 previous_calls=selector.history.completed)
    issue = _exposure_error(selector, previous, world)
    if issue:
        facts['reason'] = issue
    return selector, facts


def workload_forecast(data, pair, moves, depth, history, previous, *, admission_due):
    """Price deployment from a validated pair and this control's actual exposure.

    Keep the pair's recorded full-width winner and timings immutable. A
    completed measurement is sunk. Switching the original admission requires
    one new plan across the whole chain of accepted alternatives.
    """
    signature = data['signature']
    width = signature['requested_beam_width']
    world = signature['world_size']
    b, t = pair
    out = dict(full_width_winner=data['parent_batch'], selected_batch=b, direction=0)
    selector, facts = exposure(width, moves, depth, history, previous, world)
    out.update(facts)
    if 'reason' in out:
        return out
    prefix = previous.get('prefix', ())
    layers = [(n, peak, visits / selector.history.completed, seconds / visits)
              for n, peak, visits, seconds in prefix]
    if selector.expected:
        layers.append((width, _jobs(width, world), selector.expected, previous['full_step_seconds']))
    graph = all(r.get('executor') == 'native_cuda_graph' for r in data['records'])
    eager = 'eager_dispatch_counts' in signature
    admission = previous['admission_seconds'] if admission_due else 0.
    out.update(admission_seconds=admission, prior_partial_steps=sum(row[2] for row in prefix),
               kind='fixed_graph_replays' if graph else
                    'rank_eager_dispatches' if eager else 'matched_eager_groups')
    # Fixed graph tails replay the captured shape. New eager helpers
    # measure partial dispatches. A legacy pair needs a matched tiling on
    # each rank and a bound on changes of the bottleneck.
    models = {x: ReplayModel(data, x) for x in pair} if graph else {}
    if eager:
        try:
            models = {x: inference_eager.EagerModel(data, x) for x in pair}
        except (TypeError, ValueError, KeyError, OverflowError):
            return dict(out, reason='unmeasured_eager_tail')
    counts = {x: [] for x in pair}
    values = {x: {k: [] for k in ('low', 'median', 'high')} for x in pair}
    savings, upside = [], []
    for n, peak, frequency, elapsed in layers:
        bounds = None
        if graph:
            launches = {x: _jobs(peak, x) for x in pair}
            times = {x: models[x].project(n, x) for x in pair}
        elif peak <= min(pair):
            # Every eager rank runs precisely the same shape in either arm.
            continue
        elif eager:
            launches = {x: _jobs(peak, x) for x in pair}
            times = {x: models[x].project(n) for x in pair}
            if any(v is None for v in times.values()):
                return dict(out, reason='unmeasured_eager_tail')
        else:
            groups = _eager_groups(peak, *pair)
            if groups is None or _eager_groups(n // world, *pair) is None:
                return dict(out, reason='unmeasured_eager_tail')
            launches = {x: groups for x in pair}
            times, bounds = inference_eager.matched_projection(data, pair, n)
        for x in pair:
            counts[x].append(frequency * launches[x])
            for k in values[x]:
                values[x][k].append(frequency * times[x][k])
        lower = times[b]['low']
        upper = times[t]['high']
        delta, favorable = bounds or (lower - upper, times[b]['high'] - times[t]['low'])
        upside.append(frequency * favorable)
        # Credit only actual exposed time. Preserve a potential regression.
        if delta > 0:
            delta *= min(1., elapsed / lower)
        savings.append(frequency * delta)
    rows = {}
    for x in pair:
        row = {k + '_seconds': math.fsum(v) for k, v in values[x].items()}
        rows[str(x)] = dict(row, expected_groups=math.fsum(counts[x]))
    benefit = math.fsum(savings)
    out.update(by_batch=rows, saving_seconds=benefit, net_seconds=benefit - admission)
    if math.fsum(upside) < 0:
        return dict(out, direction=-1, reason='projected_regression')
    if benefit <= 0:
        return dict(out, reason='no_separated_workload_gain')
    if benefit <= admission:
        return dict(out, reason='gain_below_admission_cost')
    return dict(out, reason='profitable_workload_switch', selected_batch=t, direction=1)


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


def exposure_bound(selector, previous):
    """Upper bound on the forecast, not on unobserved physical performance.

    The estimator clips each positive saving to that layer's recorded
    duration, even if every launch could be eliminated with certainty.
    """
    prefix = math.fsum(row[3] for row in previous.get('prefix', ()))
    full = previous['full_step_seconds'] if selector.expected else 0.
    return selector.expected * full + prefix / selector.history.completed


def purchase_window(control, selector, previous, remaining, trial_limit, *,
                    admission_due=True, observed_prices=()):
    """Necessary conditions for paying for a new comparison under price().

    Left of the control b the common workload stays b, and ceil(b/t)
    decreases. To its right the workload is t and ceil(t/b) increases.
    Thus the base quote has interval sublevel sets even across jumps.
    Additional eager dispatches and observed costs can only raise it.
    """
    signature = control['signature']
    domain = signature.get('inference_domain')
    if not domain or domain.get('source') == 'bootstrap':
        return None, dict(reason='no_remaining_work_change')
    local = _jobs(selector.width, signature['world_size'])
    legal = min(domain.get('legal', domain['probe_cap']), local)
    b = control['parent_batch']
    rows = [r for r in control['records'] if r['batch'] == b]
    # A smaller fixed capture can remove padding. Eager opportunities
    # change the dispatch count only by combining control launches.
    graph = rows and all(r.get('executor') == 'native_cuda_graph' for r in rows)
    begin = 1 if graph else b + 1
    if legal < begin:
        return None, dict(reason='no_remaining_work_change')
    center = min(legal, max(begin, b))
    upper = exposure_bound(selector, previous)
    admission = previous['admission_seconds']
    incremental = admission if admission_due else 0.
    time = remaining - admission
    if trial_limit is not None:
        time = min(time, trial_limit)
    minimum = _comparison_cost(control, center)
    if not _positive(minimum):
        return None, dict(reason='missing_observed_cost')
    observed = math.fsum(observed_prices) / len(observed_prices) if observed_prices else 0.
    floor = max(minimum, observed)
    facts = dict(minimum_comparison_seconds=floor, exposed_seconds_bound=upper)
    if floor + incremental >= upper or floor > upper - incremental:
        return None, dict(facts, reason='cost_exceeds_expected_saving')
    if floor > time:
        return None, dict(facts, reason='insufficient_time_for_trial_and_admission')

    def possible(t):
        cost = _comparison_cost(control, t)
        return cost <= time and cost + incremental < upper and cost <= upper - incremental

    lo, hi = begin, center
    while lo < hi:
        mid = (lo + hi) // 2
        if possible(mid):
            hi = mid
        else:
            lo = mid + 1
    first = lo
    lo, hi = center, legal
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if possible(mid):
            lo = mid
        else:
            hi = mid - 1
    return (first, hi), dict(facts, purchase_interval=[first, hi])


def price(control, width, moves, depth, history, previous, remaining, target, *,
          trial_limit=None, outcomes=(), observed_prices=(), evidence=None, admission_due=True,
          replay_model=None):
    b = control['parent_batch']
    p = control['signature']['probe_parents']
    world = control['signature']['world_size']
    local = _jobs(width, world)
    out = dict(parents=p, proposal=target, incumbent=b)
    selector, facts = exposure(width, moves, depth, history, previous, world)
    out.update(facts)
    if 'reason' in out:
        return out
    prefix = previous.get('prefix', ())
    comparison = _comparison_cost(control, target)
    admission = previous['admission_seconds']
    step = previous.get('full_step_seconds', 0.)
    if not _positive(comparison):
        return dict(out, reason='missing_observed_cost')
    if inference_eager.enabled(control):
        quotas = inference_eager.exposures(width, world, prefix,
            include_full=bool(selector.expected), smaller=min(b, target))
        dispatches = inference_eager.missing_counts(quotas, (b, target))
        delta = inference_eager.incremental_cost(control, dispatches)
        if delta is None:
            return dict(out, reason='missing_observed_cost')
        out.update(eager_dispatch_counts=dispatches, extra_dispatch_seconds=delta)
        comparison += delta
    for response in outcomes:
        selector.counts[response + 1] += 1
    # Recent actual wall time includes comparison I/O omitted in old
    # helper receipts. A cache read is never a timing of a new trial.
    if observed_prices:
        comparison = max(comparison, math.fsum(observed_prices) / len(observed_prices))
    estimates = measured_candidates(control) if evidence is None else evidence
    ref = next((r['estimate'] for r in estimates if r['parent_batch'] == b), None)
    if ref is None:
        return dict(out, reason='missing_control')
    old_jobs, new_jobs = _jobs(local, b), _jobs(local, target)
    avoided = old_jobs - new_jobs
    graph = all(r.get('executor') == 'native_cuda_graph'
                for r in control['records'] if r['batch'] == b)
    ranked = graph or inference_eager.enabled(control)
    if ranked and replay_model is None:
        replay_model = (ReplayModel if graph else RankLaunchModel)(control, b)
    exposed = min(step, replay_model.project(width, b)['low'] if ranked else ref['low'] * width)
    spread = max(0., (ref['high'] - ref['low']) / ref['median'])
    # Economic scenarios only. When the mechanism dominates, service
    # scales with dispatches (or the fixed graph's padded rows). In
    # the unresolved and reversed directions retain the current runner.
    # A single shape supplies no evidence about the response direction.
    if target < b:
        effect = 1 - new_jobs * target / (old_jobs * b)
        mechanism = 'fixed_graph_padded_rows'
    else:
        effect = avoided / old_jobs
        mechanism = 'dispatch_limited_scenario'
    # A smaller capture proposed by the prefix can cost more at full K.
    aligned = exposed * (effect - spread if target < b else max(0., effect - spread))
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
        aligned = min(exposed, dispatch * max(0, avoided))
        mechanism = 'measured_one_vs_two'
        out['measured_dispatch_gap_seconds'] = dispatch
    # A terminal search can spend most of its time strictly below K.
    # Average the *sum* of exposed costs per completed call (including
    # zero-visit calls), the posterior mean under the Bayesian bootstrap.
    # Do not add these observations to the distribution of full steps.
    def gain(n, peak, visits, seconds):
        before, after = _jobs(peak, b), _jobs(peak, target)
        if ranked:
            # This is a scenario prior to purchase. After measurement
            # eager costs use actual launches, including partial rows.
            # Preserve the actual service bottleneck even when changing
            # the capture shape moves that bottleneck to another GPU.
            base = replay_model.project(n, b)
            cost = visits * base['low']
            service = min(seconds, cost)
            if (mechanism == 'measured_one_vs_two' and
                    before == _jobs(n // world, b) and after == _jobs(n // world, target)):
                return min(service, visits * (before - after) * dispatch)
            predicted = replay_model.project(n, target)
            delta = cost - visits * predicted['high'] * min(1., target / b)
            if delta > 0:
                return min(service, delta * (service / cost))
            # Noise alone is not a predicted slowdown. A smaller graph
            # can require extra padded work on another layer.
            return min(0., cost - visits * predicted['low'] * min(1., target / b))
        service = min(seconds, visits * ref['low'] * n)
        if mechanism == 'measured_one_vs_two':
            return min(service, visits * (before - after) * dispatch)
        return service * max(0., (before - after) / before - spread)

    if ranked:
        aligned = gain(width, local, 1, step)
        out['replay_scope'] = ('rank_quotas_per_repeat' if graph else
                               'eager_dispatch_limited_rank_scenario')
    partial = math.fsum(gain(*row) for row in prefix) / selector.history.completed
    saved = selector.weights[2] * aligned
    gross = selector.weights[2] * max(0., selector.expected * aligned + partial)
    out.update(prior_partial_steps=sum(item[2] for item in prefix),
               expected_prefix_saving_seconds=selector.weights[2] * partial)
    # No recompile in this path. All devices remain rented at the same
    # rate for both actions. Seconds therefore price the entire cohort.
    # A pending mandatory readmission occupies time even if this new
    # alternative is skipped. Only the increment lowers economic value.
    incremental = admission if admission_due else 0.
    cost = comparison + incremental
    out.update(estimated_trial_seconds=cost, estimated_comparison_seconds=comparison,
               admission_seconds=admission, incremental_admission_seconds=incremental,
               expected_saving_per_step=saved,
               expected_net_seconds=gross-cost, direction_weights=selector.weights,
               effect_source=mechanism, avoided_dispatches=avoided, prior_step_seconds=step)
    if gross <= cost:
        return dict(out, reason='cost_exceeds_expected_saving')
    allowance = min(remaining - admission, gross - incremental)
    if trial_limit is not None:
        allowance = min(allowance, trial_limit)
    if allowance < comparison:
        return dict(out, reason='insufficient_time_for_trial_and_admission')
    return dict(out, reason='offer', trial_seconds=allowance)
