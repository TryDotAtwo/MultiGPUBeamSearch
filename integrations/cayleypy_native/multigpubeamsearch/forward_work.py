"""Predict useful full layers using only earlier, terminal executions of this request."""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sqlite3


@dataclass(frozen=True)
class WorkHistory:
    completed: int = 0
    positive: int = 0
    full_layers: int = 0

    def forecast(self, limit):
        if (not all(type(v) is int for v in (self.completed, self.positive, self.full_layers))
                or not 0 <= self.positive <= self.completed
                or not self.positive <= self.full_layers <= self.positive * limit):
            raise ValueError("incompatible completed-work evidence")
        if limit == 0:
            return 0.
        if not self.completed:
            return None
        if not self.positive:
            return 0.  # No measured nonempty duration to credit.
        # Bernoulli Jeffreys prediction for reaching any full step. Given
        # that event, use the Bayesian bootstrap mean of positive durations.
        # One terminal search is one observation, never one sample per GPU.
        reach = (self.positive + .5) / (self.completed + 1)
        return reach * (self.full_layers / self.positive)


@dataclass(frozen=True)
class Workload:
    database: Path
    key: str

    def read(self):
        if not self.database.is_file():
            return WorkHistory()
        try:
            with closing(sqlite3.connect(self.database, timeout=0)) as db:
                row = db.execute("SELECT calls, positive, layers FROM work WHERE key = ?",
                                 (self.key,)).fetchone()
                return WorkHistory(*row) if row else WorkHistory()
        except (OSError, sqlite3.Error):
            return WorkHistory()

    def record(self, count, limit):
        if type(count) is not int or not 0 <= count <= limit:
            return False
        try:
            self.database.parent.mkdir(parents=True, exist_ok=True)
            # A concurrent writer or a read-only cache can lose an observation.
            # Forecasting must never block the search or invalidate a solution.
            with closing(sqlite3.connect(self.database, timeout=0)) as db, db:
                db.execute("CREATE TABLE IF NOT EXISTS work (key TEXT PRIMARY KEY, "
                           "calls INTEGER, positive INTEGER, layers INTEGER)")
                db.execute("INSERT INTO work VALUES (?,1,?,?) ON CONFLICT(key) DO UPDATE SET "
                           "calls=calls+1,positive=positive+excluded.positive,layers=layers+excluded.layers",
                           (self.key, int(count > 0), count))
            return True
        except (OSError, sqlite3.Error):
            return False


def workload(contract, model, runtime, options, devices, width, depth, environment, *, signature=None):
    """Bind the distribution to the start, scoring, geometry contract and stop policy."""
    # Earlier rows were keyed before admission, even when the final width
    # or numerical batch differed. Leave those rows intact but segregated.
    signature = signature or {}
    platform = tuple((k, signature.get(k)) for k in (
        "gpu_uuids", "hardware_sha256", "topology_sha256", "cuda", "torch",
        "inference_backend", "precision"))
    identity = ("executed-plan-v2", platform,
                contract.graph_hash, tuple(map(int, contract.start)), model.artifact_hash,
                runtime.build_metadata.get("binary_sha256"), tuple(devices), width, depth,
                options.solution_mode, options.collect_extra_depths, options.max_collected_solutions,
                options.touch_bfs_radius, options.touch_bfs_max_entries,
                *((k, environment.get(k)) for k in (
                    "BEAM_SOLVED_NEIGHBORHOOD_RADIUS", "BEAM_ENSEMBLE_BACKEND",
                    "BEAM_ENSEMBLE_INFERENCE_MICRO", "BEAM_B_MICRO", "BEAM_FINAL_BIRTH_PLACEMENT",
                    "BEAM_SINGLE_FRONTIER", "BEAM_STREAM5_COMPACT_WIRE")))
    key = hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()
    return Workload(Path(options.cache_dir) / "full-step-work-v1.sqlite", key)
