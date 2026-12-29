"""One-sided pricing of optional cold inference probes."""
from __future__ import annotations

from dataclasses import dataclass, field
import math


def _repeat_ceiling(depth, moves, width, world, parents, batch):
    """Count measured service groups in an optimistic, never-ending prefix.

    At forward step d the single root produced at most moves**d parents,
    split by the native ceil quotas. Charge even the last partial group as
    a whole repeat. Only complete batches in a timed repeat count towards
    its capacity. Saturation avoids a loop proportional to the depth limit.
    """
    group = world * (parents // batch) * batch
    count, layer = 0, 1
    while depth and layer < width and moves > 1:
        count += (layer + group - 1) // group
        layer = min(width, layer * moves)
        depth -= 1
    return count + depth * ((layer + group - 1) // group)


@dataclass
class ProbePurchase:
    scope: dict
    world: int
    parents: int
    prices: list = field(default_factory=list)

    @classmethod
    def ordinary(cls, options, signature, moves, depth, width):
        if (type(depth) is not int or depth <= 0
                or getattr(options, 'calibration_max_batch', None) is not None
                or getattr(options, 'calibration_full_frontier', False)
                or getattr(options, 'calibration_discover_capacity', False)
                or getattr(options, 'maximum_objective', 'width') == 'working'):
            return None
        world = signature['world_size']
        bounds = signature['inference_domain'].get('bounds', {})
        if 'parent_layer' in bounds:
            width = min(width, world * bounds['parent_layer'])
        return cls(dict(depth=depth, moves=moves, width_ceiling=width),
                   world, signature['probe_parents'])

    def covers(self, refusal):
        """A refusal for identical probe inputs stays valid at a smaller K."""
        if not isinstance(refusal, dict) or not isinstance(refusal.get('scope'), dict):
            return False
        scope = refusal['scope']
        return (scope.get('moves') == self.scope['moves']
                and scope.get('depth') == self.scope['depth']
                and type(scope.get('width_ceiling')) is int
                and scope['width_ceiling'] >= self.scope['width_ceiling'])

    def observe(self, wall, worker):
        if math.isfinite(wall) and 0 <= worker <= wall:
            self.prices.append((wall, wall - worker))

    def mean_wall(self):
        """Price the next deadline admission using comparable complete requests."""
        return math.fsum(wall for wall, _ in self.prices) / len(self.prices)

    def refusal(self, incumbent, candidate):
        """An upper scenario can rule out a purchase, never justify one.

        No terminal history estimates *all* parent layers on a cold start.
        Credit a free replacement for all incumbent service with no overlap,
        using the slowest measured repeat. Even let the next helper run for
        free: telemetry, validation and receipts still cost time. This is
        conditional on observed host costs and repeated service scaling,
        not a guarantee for unseen shapes or a forecast of search length.
        """
        repeats = _repeat_ceiling(self.scope['depth'], self.scope['moves'],
                                  self.scope['width_ceiling'], self.world, self.parents,
                                  int(incumbent.profile))
        saving = repeats * incumbent.high * self.world * self.parents
        walls, overheads = zip(*self.prices)
        if not math.isfinite(saving) or saving > min(overheads):
            return None
        return dict(scope=self.scope, reason='observed_host_cost_covers_optimistic_service',
                    declined_batch=candidate, incumbent=int(incumbent.profile),
                    repeat_ceiling=repeats, optimistic_saving_seconds=saving,
                    comparable_probes=len(walls), minimum_host_seconds=min(overheads),
                    minimum_wall_seconds=min(walls), mean_wall_seconds=self.mean_wall())
