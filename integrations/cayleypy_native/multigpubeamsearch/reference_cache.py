"""A verified control may price a fresh comparison. It cannot install a challenger."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from uuid import uuid4

from .calibration_stats import full_step_samples, estimate
from .pipeline_profiles import validate_rank_plans


@dataclass(frozen=True)
class ReferenceCache:
    path: Path
    width: int
    world: int
    repeats: int
    growth: dict | None = None

    def read(self):
        try:
            value = json.loads(self.path.read_text())
            if value["key"] != self.path.stem:
                return None
            rows = full_step_samples(value["measurements"], self.growth)
            wall = value["wall_seconds"]
            if (len(rows) != self.repeats - 1 or
                    type(wall) not in (float, int) or not isfinite(wall) or wall <= 0):
                return None
            for row in rows:
                if (row.profile != "baseline" or row.parents != self.width or
                        len(row.seconds_by_rank) != self.world or
                        row.correctness_passed is not True or row.memory_admitted is not True or
                        row.throttled is not False or
                        any(type(x) not in (float, int) for x in row.seconds_by_rank)):
                    return None
            estimate("baseline", rows)
            return rows, wall
        except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError):
            return None

    def save(self, rows, wall):
        # Only called for a live, accepted full reference after rank checks.
        tmp = self.path.with_suffix(f".{uuid4().hex}.tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(dict(key=self.path.stem, wall_seconds=wall,
                measurements=[asdict(row) for row in rows]), allow_nan=False))
            tmp.replace(self.path)
        except (OSError, ValueError):
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass  # A cache failure must never invalidate an admitted search.


def reference_cache(root, identity, plans, repeats):
    """Bind actual rank geometry after admission, ignoring only unused memory headroom."""
    if not identity or not identity.get("full_frontier"):
        return None
    sig = identity["signature"]
    ids = sig.get("gpu_uuids", ())
    unknown = sha256(b"unavailable").hexdigest()
    if (len(ids) != len(plans) or len(set(ids)) != len(plans) or
            any(not x or x == "unavailable" for x in ids) or
            any(not sig.get(k) or sig[k] == unknown for k in (
                "runner", "probe", "topology_sha256", "hardware_sha256", "models", "graph"))):
        return None
    validate_rank_plans(plans)
    # Planning slack is volatile. Every allocated byte and every scheduling
    # field remain in the key. A memory rejection precedes this lookup.
    geometry = [{k: v for k, v in plan.items() if k != "gpu_budget_bytes"} for plan in plans]
    context = {k: v for k, v in identity["adaptive_context"].items() if k != "budget_bytes"}
    if not context.get("natural_start"):
        return None
    key = dict(identity, adaptive_context=context, plans=geometry,
               repeats=repeats, measurement="natural-growth-v1")
    digest = sha256(json.dumps(key, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return ReferenceCache(Path(root) / "pipeline-references" / (digest + ".json"),
                          sig["requested_beam_width"], len(plans), repeats, context.get("natural_growth"))
