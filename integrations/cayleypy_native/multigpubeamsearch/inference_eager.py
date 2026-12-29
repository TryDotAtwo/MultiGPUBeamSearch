"""Transfer eager measurements to real rank workloads, including partial layers."""
from __future__ import annotations

import math

from .inference_replay import _interval, quota


PROTOCOL = 'eager-dispatch-v1'


def enabled(control):
    return control['signature'].get('eager_dispatch_protocol') == PROTOCOL


def exposures(width, world, prefix, *, include_full, smaller):
    """Keep both classes on any layer whose launches can change.

    A rank below the smaller batch can still be the bottleneck if a peer
    has a larger quota.
    """
    sizes = {n for n, _, _, _ in prefix if type(n) is int and 0 < n < width}
    if include_full:
        sizes.add(width)
    counts = set()
    for n in sizes:
        low, rem = divmod(n, world)
        high = low + bool(rem)
        if high > smaller:
            counts.add(high)
            if low:
                counts.add(low)
    return sorted(counts)


def missing_counts(quotas, pair):
    """Only request launches not already measured by the common workload."""
    p = max(pair)
    request = {}
    for batch in pair:
        counts = set()
        for q in quotas:
            if q == p:
                continue
            full, tail = divmod(q, batch)
            if full and p % batch:
                counts.add(batch)
            if tail:
                counts.add(tail)
        request[str(batch)] = sorted(counts)
    return request


def incremental_cost(control, request):
    """Charge extra launches within the paired processes.

    Use the slower of scaling the observed shape by rows or by launches.
    The startup does not recur. Share the control's measured host and
    warm-up time per launch, allowing at least one untimed dispatch before
    running the same number of timed repetitions.
    """
    counts = [n for arm in request.values() for n in arm]
    if not counts:
        return 0.
    b = control['parent_batch']
    p = control['signature']['probe_parents']
    jobs = (p + b - 1) // b
    times = control.get('probe_times', {}).get(str(b))
    if not times:
        scale = control.get('probe_reuse', {}).get(
            'original_wall_seconds', control.get('calibration_wall_seconds'))
        if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
            return None
    else:
        repeats = min(len(row['seconds']) for row in control['records'] if row['batch'] == b)
        timed = times['timed_seconds']
        other = max(0., times['wall_seconds'] - times['startup_seconds'] - timed)
        scale = timed + max(timed / repeats, other)
    return math.fsum(scale * max(n / p, 1 / jobs) for n in counts)


class EagerModel:
    """Preserve the association between ranks and their actual launch shapes.

    A time series for P parents is already a measurement at q=P. When
    batch divides P it also supplies a mean cost of one full launch.
    Additional launches are measured outside that original time series.
    The sum is an additive forecast, not a measurement of a full layer.
    """

    def __init__(self, data, batch):
        sig = data['signature']
        self.world = sig['world_size']
        self.p = sig['probe_parents']
        self.batch = batch
        self.rows = sorted((r for r in data['records'] if r['batch'] == batch),
                           key=lambda r: r['device'])
        required = sig['eager_dispatch_counts'][str(batch)]
        checked = sig['paired_counts'][str(batch)]
        if (len(self.rows) != self.world
                or any(type(n) is not int or n not in checked for n in required)):
            raise ValueError('unverified eager workload')
        for rank, row in enumerate(self.rows):
            extra = row.get('eager_dispatch_seconds', {})
            if (row['device'] != rank or row.get('executor') not in (None, 'libtorch_eager')
                    or row.get('parents') != self.p or type(extra) is not dict):
                raise ValueError('mismatched eager rank')
            for n in required:
                values = extra.get(str(n))
                if (type(values) is not list or len(values) != len(row['seconds']) or
                        any(type(t) not in (float, int) or not math.isfinite(t) or t <= 0
                            for t in values)):
                    raise ValueError('incomplete eager dispatch timings')
        self.required = set(required)

    def _rank(self, row, parents):
        series = row['seconds']
        if not parents:
            return [0.] * len(series)
        if parents == self.p:
            return series
        full, tail = divmod(parents, self.batch)
        if full and self.p % self.batch and self.batch not in self.required:
            return None
        if tail and tail not in self.required:
            return None
        lengths = row.get('eager_dispatch_seconds', {})
        if not full:
            return lengths[str(tail)]
        if self.p % self.batch:
            totals = [v * full for v in lengths[str(self.batch)]]
        else:
            totals = [v * full / (self.p // self.batch) for v in series]
        if tail:
            totals = [a + b for a, b in zip(totals, lengths[str(tail)])]
        return totals

    def project(self, parents):
        ranks = [self._rank(row, quota(parents, self.world, r))
                 for r, row in enumerate(self.rows)]
        if any(x is None for x in ranks):
            return None
        combined = [max(series) for series in zip(*ranks)]
        if not combined or any(not math.isfinite(value) or value <= 0 for value in combined):
            return None
        return _interval(combined)


def matched_projection(data, pair, parents):
    """Bound the saving when only legacy matched groups are available.

    A common uncaptured residual cancels within one rank. It can move the
    maximum to a different rank. For any common vector u the difference
    max(A+u) - max(B+u) lies between min(A-B) and max(A-B).
    """
    world = data['signature']['world_size']
    p = max(pair)
    active = [(r, quota(parents, world, r)) for r in range(world)]
    groups = {r: q // p for r, q in active if q}
    series = {b: {row['device']: row['seconds'] for row in data['records']
                  if row['batch'] == b} for b in pair}
    times = {b: _interval([max(repeat) for repeat in zip(*(
                 [v * g for v in series[b][r]] for r, g in groups.items()))])
             for b in pair}
    if not any(q % p for _, q in active):
        return times, None
    a, b = (series[x] for x in pair)
    lower = min(g * (min(a[r]) - max(b[r])) for r, g in groups.items())
    upper = max(g * (max(a[r]) - min(b[r])) for r, g in groups.items())
    return times, (lower, upper)
