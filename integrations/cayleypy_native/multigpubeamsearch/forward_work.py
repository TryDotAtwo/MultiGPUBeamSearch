"""Predict useful full layers using only earlier, terminal executions of this request."""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass, replace
import hashlib
import json
from math import isfinite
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
    context: str | None = None

    def for_start(self, start):
        """Resident workers retain the plan, while each request supplies a root."""
        if self.context is None:
            raise ValueError("unbound workload has no reusable plan")
        payload = json.dumps((self.context, tuple(map(int, start))), separators=(",", ":"))
        return Workload(self.database, hashlib.sha256(payload.encode()).hexdigest(), self.context)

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

    def observed_cost(self, *, include_partial=False, prepared_admission=None):
        """Use completed jobs only. Missing older price data cannot buy a trial."""
        if not self.database.is_file():
            return None
        try:
            with closing(sqlite3.connect(self.database, timeout=0)) as db:
                row = db.execute("SELECT calls, layers, seconds, admission FROM execution_cost "
                                 "WHERE key = ?", (self.key,)).fetchone()
                if row:
                    calls, layers, seconds, admission = row
                    if calls == 0 and admission == 0 and prepared_admission is not None:
                        # A new root may have used already prepared workers
                        # for every call. Only the price of the unchanged
                        # admission can transfer, never another root's work.
                        calls, admission = 1, prepared_admission
                    if not (calls > 0 and isfinite(admission) and admission > 0):
                        return None
                    cost = dict(admission_seconds=admission/calls)
                    if layers > 0 and isfinite(seconds) and seconds > 0:
                        cost['full_step_seconds'] = seconds/layers
                    if include_partial and db.execute(
                            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='inference_prefix'").fetchone():
                        data = list(db.execute(
                            "SELECT parents, peak, visits, seconds FROM inference_prefix WHERE key = ?",
                            (self.key,)))
                        if data:
                            cost['prefix'] = tuple(data)
                    return cost if 'full_step_seconds' in cost or 'prefix' in cost else None
        except (OSError, sqlite3.Error, TypeError, ValueError, OverflowError):
            pass
        return None

    def record(self, count, limit, *, layer_seconds=(), admission_seconds=None, partial_layers=()):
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
                if partial_layers:
                    # One aggregate per observed parent cohort. This remains
                    # independent of the number of states in a frontier.
                    db.execute("CREATE TABLE IF NOT EXISTS inference_prefix (key TEXT, "
                               "parents INTEGER, peak INTEGER, visits INTEGER, seconds REAL, "
                               "PRIMARY KEY(key, parents, peak))")
                    db.executemany(
                        "INSERT INTO inference_prefix VALUES (?,?,?,1,?) "
                        "ON CONFLICT(key,parents,peak) DO UPDATE SET visits=visits+1, "
                        "seconds=seconds+excluded.seconds",
                        ((self.key,n,peak,dt) for n,peak,dt in partial_layers
                         if type(n) is int and type(peak) is int and 0 < peak <= n
                         and type(dt) in (int,float) and isfinite(dt) and dt > 0))
                # Reuse contributes depth times but pays no new admission.
                paid = admission_seconds is not None
                costs = (*layer_seconds, admission_seconds) if paid else layer_seconds
                if (len(layer_seconds) == count and (paid or count)
                        and all(type(t) in (float, int) and isfinite(t) and t > 0 for t in costs)):
                    db.execute("CREATE TABLE IF NOT EXISTS execution_cost (key TEXT PRIMARY KEY, "
                               "calls INTEGER, layers INTEGER, seconds REAL, admission REAL)")
                    db.execute("INSERT INTO execution_cost VALUES (?,?,?,?,?) ON CONFLICT(key) "
                               "DO UPDATE SET calls=calls+excluded.calls, layers=layers+excluded.layers, "
                               "seconds=seconds+excluded.seconds, admission=admission+excluded.admission",
                               (self.key, int(paid), count, sum(layer_seconds), admission_seconds or 0.))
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
    # A complete number of ensemble microbatches in each outer slot has
    # identical forward splits. Share the exposure to full steps across
    # these schedules. Their timings are prior observed costs only, never
    # evidence of a head-to-head speedup for a different geometry.
    if getattr(model, "backend", None) == "ensemble":
        from .pipeline_profiles import preserves_forward_batches
        outer = environment.get("BEAM_B_MICRO")
        inner = environment.get("BEAM_ENSEMBLE_INFERENCE_MICRO")
        if (outer and inner and preserves_forward_batches(
                int(outer), int(inner), (width + len(devices)-1)//len(devices))):
            environment = dict(environment, BEAM_B_MICRO=inner)
    identity = ("executed-plan-v4", platform,
                contract.graph_hash, model.artifact_hash,
                runtime.build_metadata.get("binary_sha256"), tuple(devices), width, depth,
                options.solution_mode, options.collect_extra_depths, options.max_collected_solutions,
                options.touch_bfs_radius, options.touch_bfs_max_entries,
                *((k, environment.get(k)) for k in (
                    "BEAM_SOLVED_NEIGHBORHOOD_RADIUS", "BEAM_STREAM2_SUFFIX_RADIUS",
                    "BEAM_STREAM2_SUFFIX_BACKEND", "BEAM_ENSEMBLE_BACKEND",
                    "BEAM_ENSEMBLE_INFERENCE_MICRO", "BEAM_B_MICRO", "BEAM_FINAL_BIRTH_PLACEMENT",
                    "BEAM_SINGLE_FRONTIER", "BEAM_STREAM5_COMPACT_WIRE", "BEAM_STREAM5_SHARED_SLOT",
                    "BEAM_STREAM1_FOLDED_PROFILE", "BEAM_SHARD_COUNT")))
    context = hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()
    base = Workload(Path(options.cache_dir) / "full-step-work-v1.sqlite", "", context)
    return base.for_start(contract.start)


@dataclass(frozen=True)
class SearchExposure:
    """The plan survives request reuse. Only accepted terminals can update it."""
    work: Workload
    depth: int
    limit: int
    per_parent: float
    partial_layers: tuple = ()

    def commit(self, start, reports, complete, admission_seconds):
        if complete:
            self.work.for_start(start).record(
                len(reports), self.limit,
                layer_seconds=[r["full_step_seconds"] for r in reports],
                admission_seconds=admission_seconds, partial_layers=self.partial_layers)

    def observe_reuse(self, outcome, world, directory, *, owns_profile):
        from .runtime_report import observed_depths
        from .working_capacity import record_width_observation

        exposure = {}
        reports = []
        try:
            log = (directory / "native.log").read_text(errors="replace")
            reports = observed_depths(
                log, world, outcome.effective_beam_width, self.per_parent,
                exposure=exposure, solved=outcome.path is not None, depth_limit=self.depth)
        except (OSError, KeyError, ValueError):
            # Missing/invalid timings never count as a short search.
            pass
        if owns_profile:
            profile = outcome.metadata["profile"]
            profile["observed_saturated_depths"] = reports
            capacity = profile.get("maximum_beam")
            if capacity is not None:
                capacity.pop("first_observed_layer", None)
                if capacity.get("full_step_source") == "live_search":
                    capacity.pop("full_step_boundary_beam", None)
                    capacity.update(full_step_verified=False, full_step_source=None,
                                    capacity_scope="native memory admission only")
                record_width_observation(capacity, reports)
        return replace(self, partial_layers=exposure.get("partial", ())), reports, exposure.get("complete", False), None
