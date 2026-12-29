"""Check the scope of a prepared decision separately from worker identity."""
from __future__ import annotations

from dataclasses import dataclass

from .inference_domain import expansion_domain
from .permutation_frontier import label_partition, layer_domain


@dataclass(frozen=True)
class ResidentGeometry:
    start: tuple
    world: int
    depth: int
    paired: bool
    publication: tuple | None
    parents: tuple | None

    @classmethod
    def prepared(cls, contract, outcome, world, *, automatic):
        """Keep the inputs to the bounds, even if Rust owns the metadata.

        Calibration, if performed, records all parent limits independently.
        Removing only the parent-layer constraint recovers the hardware and
        caller domain that was available before considering this root.
        """
        metadata = outcome.metadata
        profile = metadata.get('profile') or {}
        calibration = profile.get('inference_calibration') or {}
        signature = calibration.get('signature') or {}
        paired = bool(signature.get('paired_batches') or calibration.get('extended_trial'))
        capacity = profile.get('maximum_beam') or {}
        layer = capacity.get('layer_domain') or {}
        depth = metadata.get('native_forward_depth_limit', layer.get('depth_limit'))
        publication = parents = None
        if automatic and layer and depth is not None:
            publication = (layer['external_ceiling'], capacity.get('physical_ceiling'),
                           capacity['upper_bound'], layer['upper_bound'])
        bounds = (signature.get('inference_domain') or {}).get('bounds') or {}
        limits = [v for k, v in bounds.items() if k != 'parent_layer']
        if limits and depth is not None:
            local = (outcome.effective_beam_width + world - 1) // world
            cap = min(local, min(limits))
            parents = (cap, min(cap, bounds.get('parent_layer', cap)))
        if not paired and publication is None and parents is None:
            return None
        return cls(tuple(contract.start), world, depth, paired, publication, parents)

    def accepts(self, contract):
        start = tuple(contract.start)
        if self.start == start:
            return True
        if self.paired:
            # Sample zero was the old root. A label bijection preserves
            # cardinality but does not imply neural score-key invariance.
            return False
        if label_partition(self.start) == label_partition(start):
            return True

        # Changed equality classes need not change the admitted work. Only
        # re-run the combinatorial analysis, without touching the workers.
        published = None
        if self.publication is not None:
            ceiling, physical, upper, previous = self.publication
            published = layer_domain(contract, ceiling=ceiling, depth=self.depth)
            bound = published['upper_bound']
            # Every relative-action block lies in a position orbit. Its
            # arrangement bound already implies the coarser orbit bound.
            if physical is None:
                if bound != previous:
                    return False
            elif min(physical, bound) != upper:
                return False
        if self.parents is not None:
            cap, previous = self.parents
            limited = expansion_domain(dict(legal=cap, probe_cap=cap, bounds={}),
                                       contract, self.world, self.depth, published=published)
            if limited['legal'] != previous:
                return False
        return True
