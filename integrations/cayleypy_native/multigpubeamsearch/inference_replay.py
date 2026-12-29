"""Apply fixed CUDA Graph costs to the runner's actual balanced rank quotas."""
from __future__ import annotations

import math
from statistics import median


def _ceil(n, d):
    return (n + d - 1) // d


def quota(parents, world, rank):
    # The dispatcher partitions with ceil boundaries, including when n<W.
    return _ceil((rank + 1) * parents, world) - _ceil(rank * parents, world)


def _interval(values):
    return dict(low=min(values), median=median(values), high=max(values))


class RankLaunchModel:
    """Retain repeat alignment and rank identity from one verified batch.

    Forecast the dispatch-limited case with equal cost per launch.
    A balanced frontier has only two quotas. Grouping by which ranks get
    the longer quota costs O(W * repeats) once per observed remainder,
    rather than once per proposed launch shape.
    """

    def __init__(self, data, batch):
        signature = data['signature']
        self.world = signature['world_size']
        self.probes = _ceil(signature['probe_parents'], batch)
        rows = sorted((r for r in data['records'] if r['batch'] == batch),
                      key=lambda r: r['device'])
        if len(rows) != self.world or any(type(r['device']) is not int or r['device'] != i
                                           for i, r in enumerate(rows)):
            raise ValueError('missing measured rank')
        self.repeats = tuple(zip(*(r['seconds'] for r in rows)))
        if not self.repeats:
            raise ValueError('empty rank timing cohort')
        self.uniform = _interval([max(row) for row in self.repeats])
        self._groups = {}

    def counts(self, parents, batch):
        return [_ceil(quota(parents, self.world, r), batch) for r in range(self.world)]

    def project(self, parents, batch):
        low, extra = divmod(parents, self.world)
        short = _ceil(low, batch)
        long = _ceil(low + bool(extra), batch)
        if long == short:
            row = {k: v * long / self.probes for k, v in self.uniform.items()}
        else:
            # Remainder classes do not in general form rank prefixes.
            if extra not in self._groups:
                longer = [i for i in range(self.world) if quota(extra, self.world, i)]
                shorter = [i for i in range(self.world) if not quota(extra, self.world, i)]
                self._groups[extra] = tuple((max(r[i] for i in longer), max(r[i] for i in shorter))
                                            for r in self.repeats)
            row = _interval([max(x * long, y * short) / self.probes
                             for x, y in self._groups[extra]])
        if not all(math.isfinite(t) and t > 0 for t in row.values()):
            raise ValueError('invalid rank launch forecast')
        return row


class ReplayModel(RankLaunchModel):
    """A partial CUDA Graph job pays the cost of its entire capture."""

    def __init__(self, data, batch):
        if any(r.get('executor') != 'native_cuda_graph'
               for r in data['records'] if r['batch'] == batch):
            raise ValueError('missing measured rank')
        super().__init__(data, batch)


def selected_model(inference, world=None):
    """Model only fixed-graph cohorts. Never assign rows by list position."""
    batch = inference.get('parent_batch')
    rows = [r for r in inference.get('records', ()) if r.get('batch') == batch]
    if not any(row.get('executor') == 'native_cuda_graph' for row in rows):
        return None
    signature = inference.get('signature', {})
    size = signature.get('world_size')
    parents = signature.get('probe_parents')
    if (type(size) is not int or size <= 0 or world is not None and size != world or
            type(batch) is not int or type(parents) is not int or not 0 < batch <= parents
            or any(row.get('parents') != parents for row in rows)):
        raise ValueError('invalid graph cohort for the admitted width')
    return ReplayModel(inference, batch)
