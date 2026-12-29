"""Physical queue proposals from already measured service delays.

A ring is held until Stream3 and the owner exchange release it. Isolated
components cannot measure overlap. Only a complete trial may select a depth.
"""
from dataclasses import replace
from math import ceil, fsum, isfinite, log
from statistics import median

from .beam_geometry import geometry
from .calibration_stats import estimate
from .pipeline_profiles import supports_ring_depth, validate_ring_depth


def _release_samples(rows):
    # Separate probes have no common clock. Vary one component at a time,
    # holding the other at its observed median. Never pair unrelated tails.
    mark = [max(values) for values in zip(*(r['stream3_seconds'] for r in rows))]
    if len(rows) == 1:
        return [mark]
    if not all(r['transport'] for r in rows):
        return []
    network = [max(values) for values in zip(*(r['transport'][-1]['seconds'] for r in rows))]
    if not mark or not network:
        return []
    typical_network, typical_mark = median(network), median(mark)
    return [[x + typical_network for x in mark], [x + typical_mark for x in network]]


def _drain(depth, groups, producer, steady, delay):
    """Elapsed after S1 first completes, in an isolated transient model.

    One observed long hold, followed by median releases. The consumer
    either drains its backlog or waits for the last producer. For R >= 2
    the producer can prepare R-1 groups during the hold. If service is
    persistently slower than production, a deeper queue cannot fix it.
    """
    tail = groups - 1
    if depth == 1:
        return delay + tail * (producer + steady)
    blocked = max(0., delay - (depth - 1) * producer) if groups > depth else 0.
    return max(delay + tail * steady, tail * producer + steady + blocked)


def proposals(shape, center, inference, limit):
    """Bound proposals by actual rank memory, ABI and distinct observed delays.

    The forecast credits only one transient per full layer. It does not
    multiply isolated launch jitter by millions of unobserved transactions.
    """
    plans = center['plans']
    if (not supports_ring_depth(plans) or not shape.ring_depth_tuning or
            shape.requested_rings is not None or 'ring_source' in center or
            not center.get('rank_measurements')):
        return {}
    plan = plans[0]
    depth, staging = plan['RING_COUNT'], plan['STREAM3_RING_SLOTS']
    groups = ((shape.requested_beam-1)//(shape.gpus*plan['B_MICRO']*staging)) + 1
    ceiling = min(groups, limit or (2**32-1), (2**32-1)//staging)
    if depth >= ceiling:
        return {}
    budget = min(row['gpu_budget_bytes'] for row in plans)
    def layout(rings):
        return geometry(replace(shape, native_b_micro=plan['B_MICRO'], requested_rings=rings),
                        plan['SHARD_COUNT'], staging, plan['STREAM4_ACTIVE_SORT_SLOTS'],
                        physical_ring_limit=limit, flush_floor=plan['STREAM4_BATCH_CANDIDATES'])
    try:
        bound = layout(depth)
    except ValueError:
        return {}
    # All these allocations coexist. Union, selection and publication may
    # dominate the peak, so do not subtract from the aggregate phase maximum.
    fixed = sum(bound[k] for k in ('current_frontier_bytes','frontier_map_bytes',
        'survivor_bytes','histogram_bytes','local_pending_bytes','sort_named_bytes'))
    slope = (bound['ring_network_bytes']//depth if shape.gpus>1 and not shape.stream5_shared_slot
             else 20*bound['transaction_candidates'])
    ceiling = min(ceiling, depth+(budget-fixed-bound['ring_network_bytes'])//slope)
    if depth >= ceiling:
        return {}
    period = inference['estimate']['median'] * shape.gpus * plan['B_MICRO'] * staging
    if not isfinite(period) or period <= 0:
        return {}
    series = _release_samples(center['rank_measurements'])
    series = [s for s in series if s and all(isfinite(v) and v > 0 for v in s)]
    if not series:
        return {}
    # First possible increment and the depth sufficient to cover each
    # observed hold. This is O(number of samples), independent of beam width.
    seeds = {depth+1}
    for samples in series:
        seeds.update(1+ceil(min(ceiling-1, v/period)) for v in samples)
    def saving(samples, rings):
        steady = median(samples)
        def elapsed(r, value):
            return _drain(r, groups, period, steady, max(value, steady))
        return fsum(elapsed(depth, v)-elapsed(rings, v) for v in samples)/len(samples)
    choices = {}
    previous = 0.
    for rings in sorted(r for r in seeds if depth < r <= ceiling):
        # Use the more exposed of the two one-component disturbances as
        # the effect scale. A masked or reversed result remains possible.
        delta = max(saving(s, rings) for s in series)
        if delta <= previous or layout(rings)['named_memory_lower_bound_bytes'] > budget:
            continue
        previous = delta
        env = dict(center['environment'], BEAM_RING_COUNT=str(rings))
        choices[tuple(sorted(env.items()))] = (center['name']+'-rings-'+str(rings), env, delta)
    return choices


class QueueEvidence:
    """A separate directional posterior: a queue trial does not change service work."""
    def __init__(self):
        # Categorical Jeffreys prior over slower, unresolved, faster.
        self.mass = [.5, .5, .5]

    def price(self, candidate, center, samples, incumbent, selector, remaining, admission):
        name, _, gain = candidate
        reference = estimate(center['name'], samples)
        anchor = reference.median * selector.width
        exposed = anchor - center['estimate']['inference_seconds']
        if exposed <= 0 or remaining <= admission:
            return None
        shift = log(max(center['estimate']['inference_seconds'], anchor-gain)) - log(anchor)
        scenarios = [(m/fsum(self.mass), x) for m, x in zip(self.mass, (-shift, 0., shift))]
        price = selector.price_scenarios(name, incumbent, remaining-admission, scenarios, anchor)
        if not price['fits']:
            return None
        price.update(ring_service_gain_seconds=gain, admission_seconds=admission,
                     queue_posterior=list(self.mass))
        for field in ('net_expected_seconds','net_seconds_at_limit'):
            if price[field] is not None:
                price[field] -= admission
        price['expected_probe_seconds'] += admission
        price['max_scenario_seconds'] += admission
        saved = price['expected_saving_per_step']
        price['break_even_full_steps'] = price['expected_probe_seconds']/saved if saved else None
        return price

    def observe(self, center, name, samples):
        control = estimate(center['name'], samples)
        measured = estimate(name, samples)
        outcome = int(measured.high < control.low) - int(measured.low > control.high)
        self.mass[1+outcome] += 1


def bind_trial(center, name, env, plans):
    """Reuse isolated timings only for unchanged component shapes."""
    validate_ring_depth(plans, env)
    fields = ('GLOBAL_BEAM_WIDTH_EFFECTIVE','B_MICRO','STREAM3_RING_SLOTS',
              'SHARD_COUNT','SHARD_CAPACITY_CANDIDATES','STREAM4_ACTIVE_SORT_SLOTS',
              'STREAM4_BATCH_CANDIDATES')
    if (len(plans) != len(center['plans']) or
            any(new[k] != old[k] for new, old in zip(plans,center['plans']) for k in fields)):
        raise ValueError("queue trial changed the workload or component geometry")
    return dict(name=name, environment=env, plans=plans, ring_source=center['name'],
                estimate=center['estimate'], rank_measurements=center['rank_measurements'])
