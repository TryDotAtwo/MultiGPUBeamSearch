"""Native rank-plan and full-frontier adapters for downstream calibration."""
from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass
import math
import json
import os
from pathlib import Path
import re
import subprocess
import time
import uuid

from .calibration_stats import FullStepRange, Measurement
from .component_observations import LEGACY_MINIMUM, RANGE_MINIMUM, RANGE_PROTOCOL
from .pipeline_profiles import (validate_forward_batches, validate_rank_plans, rank_frontier_counts,
                                shared_slot, single_frontier, supports_ring_depth, validate_ring_depth)
from .calibration_telemetry import CalibrationTelemetry, verified_telemetry


# Existing full-step receipt requires a warmup before its measured rows.
FULL_STEP_REPEATS = 1 + LEGACY_MINIMUM


@dataclass(frozen=True)
class NaturalGrowth:
    horizon: int | None
    supports_depth: bool

    @property
    def copy_slots(self):
        return self.supports_depth and self.horizon is None

    def depth(self, repeats):
        # The last published frontier can fill for the first time after
        # H expansions. Allow the requested verification cohort after it.
        # A standalone probe has no H. Its time budget and saturation
        # count stop it, with no history allocation proportional to depth.
        ceiling = (1 << 32) - 1 if self.supports_depth else 64  # v1 CLI bound
        return ceiling if self.horizon is None else min(ceiling, self.horizon + repeats)

    def receipt(self, beam, repeats):
        # Preserve the identity of the original long trials. A short trial
        # requires both an opted-in runner and its own complete receipt.
        timing = (dict(full_step_sample_protocol=RANGE_PROTOCOL, full_step_repeats=repeats)
                  if self.supports_depth and repeats < FULL_STEP_REPEATS else {})
        return dict(kind='native-natural-growth-v1', requested_beam=beam, **timing,
                    growth_horizon=self.horizon, runner_depth=self.depth(repeats),
                    history='copy_slots' if self.copy_slots else 'search')


def full_step_repeats(grow):
    # A cold step is never evidence. Two post-warmup observations are
    # necessary and sufficient to observe a within-profile spread.
    if isinstance(grow, NaturalGrowth) and grow.supports_depth:
        return 1 + RANGE_MINIMUM
    return FULL_STEP_REPEATS


def natural_growth(metadata, horizon):
    if metadata.get('frontier_calibration_protocol') != 'natural-growth-v1':
        return None
    if horizon is not None and (type(horizon) is not int or not 0 <= horizon < 1 << 32):
        raise ValueError('invalid forward depth for natural growth')
    return NaturalGrowth(horizon, metadata.get('growth_depth_protocol') == 'caller-or-copy-slots-v2')


def parse_plan(text):
    result = {}
    for line in text.splitlines():
        match = re.fullmatch(r'([A-Za-z_][A-Za-z_0-9]*)=(\d+)', line)
        if match:
            key, value = match.groups()
            if key in result and result[key] != int(value):
                raise ValueError('native plan changes '+key)
            result[key] = int(value)
    if 'GLOBAL_BEAM_WIDTH_EFFECTIVE' not in result:
        raise ValueError('native plan is missing effective beam')
    return result


class RangeExcluded(ValueError):
    """A valid prefix rules out promotion. It cannot supply a full timing."""

    def __init__(self, control, seconds):
        super().__init__('timed rank already reached the control lower endpoint')
        self.evidence = dict(control_seconds=control, measured_by_rank=[t[1:] for t in seconds])


def measure_challenger(probe, environment, plans, control, baseline):
    # A known complete baseline with the same K and rank set is mandatory.
    # Compare seconds before division by K. Rounding can miss an exclusion
    # but monotone division cannot make an excluded sample strictly faster.
    if not getattr(probe, 'supports_range_exclusion', False):
        return probe.measure(environment, plans)
    reference = [r for r in control if r.profile == baseline]
    parents = sum(rank_frontier_counts(plans))
    if not reference or any(r.parents != parents or len(r.seconds_by_rank) != len(plans)
                            for r in reference):
        raise ValueError("incompatible full-step control")
    bound = min(max(r.seconds_by_rank) for r in reference)
    return probe.measure(environment, plans, beat_seconds=bound)


def parse_depths(text, expected_parents, repeats, *, rank=None):
    rows = []
    for line in text.splitlines():
        if not line.startswith('calibration_depth='):
            continue
        fields = dict(part.split('=', 1) for part in line.split())
        if int(fields['calibration_depth']) != len(rows):
            raise ValueError('missing, duplicate or reordered calibration depth')
        if rank is not None and int(fields.get('rank', -1)) != rank:
            raise ValueError('wrong calibration rank')
        if int(fields['parents']) != expected_parents:
            raise ValueError('frontier workload changed during calibration')
        seconds = float(fields['depth_sec'])
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError('invalid complete-depth timing')
        rows.append(seconds)
    if len(rows) != repeats:
        raise ValueError('native run did not complete all calibration depths')
    return rows


@contextmanager
def trial_window(probe, seconds):
    """A failed optional trial must release the remaining caller budget."""
    deadline = getattr(probe, "deadline", None)
    if seconds is None or deadline is None:
        yield
        return
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("invalid optional trial allowance")
    probe.deadline = min(deadline, time.monotonic() + seconds)
    try:
        yield
    finally:
        probe.deadline = deadline


class NativePipelineProbe:
    """Runs the actual native planner and pipeline, without timing estimates.

    Natural growth measures saturated steps of an ordinary search. Legacy
    fixtures require independently verified legal states and exact physical size.
    One process group per rank is always cleaned up on timeout or failure.
    """
    def __init__(self, runner, environment, beam_width, world_size, directory,
                 fixtures, physical_bytes, *, deadline, verify, repeats=None, puzzle_id=0, planning_session=None, grow=False):
        self.grow = bool(grow)
        self.growth = grow if isinstance(grow, NaturalGrowth) else NaturalGrowth(None, False)
        limit = (1 << 32) - 1 if self.growth.supports_depth else 16  # legacy fixture/growth ABI
        minimum = full_step_repeats(self.growth)
        if repeats is None:
            repeats = minimum
        if type(repeats) is not int or not minimum <= repeats <= limit:
            raise ValueError('invalid cohort for warmup, full-step receipt or native depth ABI')
        self.runner = Path(runner)
        self.environment = dict(environment)
        self.beam = beam_width
        self.world = world_size
        self.telemetry_signature = dict(world_size=world_size, device_indices=list(range(world_size)))
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.fixtures = tuple(Path(x) for x in fixtures)
        if len(self.fixtures) != world_size:
            raise ValueError('missing rank fixtures')
        self.physical_bytes = physical_bytes
        self.deadline = deadline
        self.repeats = repeats
        if not callable(verify):
            raise TypeError('independent pipeline correctness verifier is required')
        self.verify = verify
        self.counter = 0
        if type(puzzle_id) is not int or puzzle_id < 0:
            raise ValueError('calibration puzzle ID must be nonnegative')
        self.puzzle_id = puzzle_id
        self.planning_session = planning_session

    @property
    def supports_range_exclusion(self):
        return self.grow and self.growth.supports_depth

    def _run(self, environment, *, planning, components=False, beat_seconds=None):
        from .backend import _stop_process_tree
        if time.monotonic() >= self.deadline:
            raise ValueError('pipeline calibration budget expired')
        # Optional trials narrow this absolute deadline with trial_window.
        # Admission, all ranks and startup share one clock.
        run_deadline = self.deadline
        self.counter += 1
        directory = self.directory / str(self.counter)
        directory.mkdir()
        (directory / 'test_results').mkdir()
        env = dict(self.environment, **environment)
        env.update(BEAM_NCCL_RUN_ID='calibration-'+uuid.uuid4().hex,
                   BEAM_NCCL_ID_FILE=str(directory/'nccl-id.bin'))
        env.pop('BEAM_BENCHMARK_PLAN_ONLY', None)
        env.pop('BEAM_BENCHMARK_FRONTIER_FILE', None)
        env.pop('BEAM_BENCHMARK_GROW_STEPS', None)
        env.pop('BEAM_BENCHMARK_GROW_DEPTH_V2', None)
        env.pop('BEAM_BENCHMARK_BEAT_SECONDS', None)
        env.pop('BEAM_CALIBRATION_COMPONENT_ONLY', None)
        for key in ('BEAM_SESSION_DIR', 'BEAM_RANK_STATUS_DIR', 'BEAM_CALIBRATION_PLAN_SESSION'):
            env.pop(key, None)
        if planning:
            env['BEAM_BENCHMARK_PLAN_ONLY'] = '1'
        elif components:
            env['BEAM_CALIBRATION_COMPONENT_ONLY'] = '1'
        else:
            env['BEAM_BENCHMARK_FRONTIER_REPEATS'] = str(self.repeats)
            if self.grow:
                env['BEAM_BENCHMARK_GROW_STEPS'] = str(self.repeats)
                if beat_seconds is not None:
                    env['BEAM_BENCHMARK_BEAT_SECONDS'] = repr(float(beat_seconds))
                if self.growth.copy_slots:
                    env['BEAM_BENCHMARK_GROW_DEPTH_V2'] = '1'
            env['BEAM_HISTORY_DIR'] = str(directory/'history')
            env['BEAM_HISTORY_DISK_PATH'] = str(directory/'history')
        depth = 1 if planning else self.repeats
        if self.grow and not (planning or components):
            depth = self.growth.depth(self.repeats)
            if depth < self.repeats:
                raise ValueError("growth cohort exceeds runner depth ABI")
        processes = []
        try:
            for rank in range(self.world):
                rank_env = dict(env, RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(self.world))
                if not planning and not components and not self.grow:
                    rank_env['BEAM_BENCHMARK_FRONTIER_FILE'] = str(self.fixtures[rank])
                log = (directory/f'rank-{rank}.log').open('wb')
                command = [str(self.runner), str(self.puzzle_id), str(depth),
                           str(self.beam), str(self.world), str(rank)]
                process = subprocess.Popen(command, env=rank_env, cwd=directory, stdout=log,
                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
                processes.append((process, log, directory/f'rank-{rank}.log'))
            texts = []
            for process, log, path in processes:
                try:
                    code = process.wait(timeout=max(0., run_deadline-time.monotonic()))
                except subprocess.TimeoutExpired as error:
                    raise ValueError('native calibration timed out: '+str(directory)) from error
                log.close()
                text = path.read_text(errors='replace')
                if code or 'production_runner_error=' in text:
                    raise ValueError('native calibration failed: '+str(path))
                texts.append(text)
            return texts
        finally:
            for process, log, _ in processes:
                if process.poll() is None:
                    _stop_process_tree(process)
                log.close()

    @contextmanager
    def component_transaction(self, environment):
        """Use one fresh all-rank owner for admission and the component cohort.

        No planner may own memory while a full pipeline runs. Older binaries
        without persistent components use their existing one-shot protocol.
        """
        if not getattr(self, "reopen_components", False):
            yield
            return
        from .plan_session import NativePlanSession
        root = self.directory / ("component-owner-" + uuid.uuid4().hex)
        env = dict(self.environment, **environment)
        with NativePlanSession(self.runner, env, self.world, root,
                               deadline=self.deadline, puzzle_id=self.puzzle_id) as owner:
            if not owner.supports_components:
                raise ValueError("component session capability changed")
            self.planning_session = owner
            try:
                yield
            finally:
                self.planning_session = None

    def _check_telemetry(self, telemetry, stage):
        receipt = telemetry.receipt()
        (self.directory / str(self.counter) / 'gpu-telemetry.json').write_text(
            json.dumps(receipt, indent=2))
        if receipt.get('throttled') is True:
            raise ValueError(f'{stage} calibration observed thermal or power-brake event')
        if not verified_telemetry(receipt, self.telemetry_signature):
            raise ValueError(f'{stage} calibration missing complete GPU telemetry')

    def _check_frontier(self, environment, plans):
        key = "BEAM_SINGLE_FRONTIER"
        fixed = self.environment.get(key)
        if fixed is not None and environment.get(key, fixed) != fixed:
            raise ValueError("proposal changes the admitted single_frontier")
        return single_frontier(plans, environment.get(key, fixed))

    def measure_components(self, environment, plans, *, move_count):
        self._check_frontier(environment, plans)
        with CalibrationTelemetry() as telemetry:
            if self.planning_session is not None and self.planning_session.supports_components:
                values_by_rank=self.planning_session.measure_components(self.beam,environment)
                self.counter+=1;(self.directory/str(self.counter)).mkdir()
                (self.directory/str(self.counter)/'components.json').write_text(json.dumps(values_by_rank,indent=2))
                texts=None
            else:
                texts = self._run(environment, planning=False, components=True)
                values_by_rank=None
        rows=[]
        for rank in range(self.world):
            text=texts[rank] if texts is not None else ''
            values=[json.loads(line) for line in text.splitlines()
                    if line.startswith('{') and 'component_calibration' in line]
            if values_by_rank is not None:values=[values_by_rank[rank]]
            if len(values)!=1:raise ValueError('missing component calibration receipt')
            row=values[0]
            if (row.get('rank')!=rank or row.get('correctness_passed') is not True
                or row.get('full_step_verified') is not False
                or row.get('shard_capacity')!=plans[rank]['SHARD_CAPACITY_CANDIDATES']
                # BEAM_B_MICRO is a scorer row budget for scalar MLPs.
                # Native B_MICRO records the admitted parent batch instead.
                or row.get('outer_candidates')!=plans[rank]['B_MICRO']*
                    plans[rank]['STREAM3_RING_SLOTS']*move_count):
                raise ValueError('component calibration contract mismatch')
            rows.append(row)
        from .component_observations import cohort_size
        cohort_size(rows)
        from .component_observations import RANGE_PROTOCOL
        for rank, row in enumerate(rows):
            if row.get("component_sample_protocol") != RANGE_PROTOCOL:
                continue
            q = row["outer_candidates"]
            transfers = row["transport"]
            expected = 1 if self.world > 1 else 0
            wire_bytes = 24 if plans[rank].get("STREAM5_COMPACT_WIRE") else 32
            if len(transfers) != expected or any(
                    t.get("items") != q or t.get("remote_items") != q - q // self.world or
                    t.get("wire_record_bytes") != wire_bytes for t in transfers):
                raise ValueError("component transfer disagrees with the admitted wire layout")
        if (self.planning_session is not None and self.planning_session.supports_components
                and getattr(self.planning_session, "component_sample_protocol", None)
                    != rows[0].get("component_sample_protocol")):
            raise ValueError("component timing protocol changed after admission")
        self._check_telemetry(telemetry, 'component')
        return rows

    def admit(self, environment):
        if 'BEAM_RING_COUNT' in environment and not getattr(self, '_ring_depth', False):
            raise ValueError('physical ring tuning was not negotiated')
        fixed = getattr(self, '_logical_shards', None)
        requested = environment.get('BEAM_SHARD_COUNT', self.environment.get('BEAM_SHARD_COUNT'))
        if fixed is not None and requested is not None and int(requested) != fixed:
            raise ValueError('proposal changes the cutoff tie order')
        plans = (self.planning_session.admit(self.beam, environment) if self.planning_session is not None else
                 [parse_plan(text) for text in self._run(environment, planning=True)])
        validate_rank_plans(plans)
        key = "BEAM_STREAM5_SHARED_SLOT"
        shared_slot(plans, environment.get(key, self.environment.get(key)))
        from .pipeline_profiles import compact_wire
        key = "BEAM_STREAM5_COMPACT_WIRE"
        compact_wire(plans, environment.get(key, self.environment.get(key)))
        arena = self._check_frontier(environment, plans)
        actual = plans[0]["SHARD_COUNT"]
        if ((requested is not None and int(requested) != actual) or
                (fixed is not None and fixed != actual)):
            raise ValueError('native admission changed the cutoff tie order')
        self._ring_depth = supports_ring_depth(plans)
        validate_ring_depth(plans, environment)
        if plans[0]['GLOBAL_BEAM_WIDTH_EFFECTIVE'] != self.beam:
            raise ValueError('native admission changes requested logical beam')
        self._check_forwards(environment, plans)
        if arena is not None:
            self.environment["BEAM_SINGLE_FRONTIER"] = arena
            if self.planning_session is not None and hasattr(self.planning_session, "bind_frontier"):
                self.planning_session.bind_frontier(plans)
        self._logical_shards = actual
        return plans

    def _check_forwards(self, environment, plans):
        key = "BEAM_ENSEMBLE_INFERENCE_MICRO"
        micro = self.environment.get(key, environment.get(key))
        if micro is not None:
            if environment.get(key, micro) != micro:
                raise ValueError("downstream cannot change measured inference microbatch")
            validate_forward_batches(plans, int(micro))
            if self.environment.get("BEAM_BLEND_DIR"):
                rows = environment.get("BEAM_B_MICRO", self.environment.get("BEAM_B_MICRO"))
                if rows is not None and int(rows) != plans[0]["B_MICRO"]:
                    raise ValueError("ensemble outer slot differs from admitted parents")

    def measure(self, environment, plans, *, beat_seconds=None):
        if beat_seconds is not None and (not self.supports_range_exclusion or
                not math.isfinite(beat_seconds) or beat_seconds <= 0):
            raise ValueError('invalid natural trial control')
        arena = self._check_frontier(environment, plans)
        self._check_forwards(environment, plans)
        for rank, path in enumerate(() if self.grow else self.fixtures):
            if path.stat().st_size != rank_frontier_counts(plans)[rank] * self.physical_bytes:
                raise ValueError('fixture must fill the exact admitted rank frontier')
        with CalibrationTelemetry() as telemetry:
            bound = {} if beat_seconds is None else dict(beat_seconds=beat_seconds)
            texts = self._run(environment, planning=False, **bound)
        self._check_telemetry(telemetry, 'full-step')
        if arena is not None:
            for text, plan in zip(texts, plans):
                actual = set(re.findall(r"^single_frontier=(\d+)$", text, re.MULTILINE))
                if (actual or plan.get("single_frontier_binding")) and actual != {arena}:
                    raise ValueError("full trial ran with a different single_frontier")
        if 'BEAM_SHARD_COUNT' in environment:
            for text, plan in zip(texts, plans):
                actual = {int(v) for v in re.findall(r"^SHARD_COUNT=(\d+)$", text, re.MULTILINE)}
                # Legacy release runners logged S only in their planning
                # response. For those, retain the pinned, admitted control.
                if (int(environment['BEAM_SHARD_COUNT']) != plan["SHARD_COUNT"]
                        or (actual and actual != {plan["SHARD_COUNT"]})):
                    raise ValueError('full trial ran with a different cutoff tie order')
        if 'BEAM_RING_COUNT' in environment:
            validate_ring_depth(plans, environment)
            for text, plan in zip(texts, plans):
                actual = {int(v) for v in re.findall(r"^RING_COUNT=(\d+)$", text, re.MULTILINE)}
                if actual != {plan["RING_COUNT"]}:
                    raise ValueError("full trial ran with a different physical ring depth")
        from .wire_evidence import verify_trial
        verify_trial(texts, plans)
        if self.grow and self.growth.copy_slots and any(
                'calibration_history=copy_slots' not in text.splitlines() for text in texts):
            raise ValueError('runner did not bind the requested copy-slot history')
        if any('calibration_range_excluded=' in text for text in texts):
            self._validate_exclusion(texts, plans, beat_seconds)
        if self.verify(texts, plans) is not True:
            raise ValueError('full-pipeline correctness verification failed')
        if self.grow and any(f'calibration_saturated_steps={self.repeats}' not in text.splitlines() for text in texts):
            raise ValueError('natural search did not complete the saturated frontier cohort')
        seconds = [parse_depths(text, rank_frontier_counts(plans)[rank], self.repeats)
                   for rank, text in enumerate(texts)]
        parents = sum(rank_frontier_counts(plans))
        # First complete depth is warmup. No mean-of-means or summed GPU rates.
        sample = FullStepRange if self.repeats < FULL_STEP_REPEATS else Measurement
        return [sample('', parents, tuple(row[index] for row in seconds), True, True)
                for index in range(1, self.repeats)]

    def _validate_exclusion(self, texts, plans, bound):
        if (bound is None or len(texts) != self.world or len(plans) != self.world or
                any(re.findall(r"^calibration_range_excluded=(.*)$", t, re.M) != ["1"] for t in texts)):
            raise ValueError("unexpected or inconsistent range exclusion")
        completed = sum(line.startswith("calibration_depth=") for line in texts[0].splitlines())
        if (not 1 < completed < self.repeats or
                any(re.findall(r"^calibration_saturated_steps=(.*)$", t, re.M) != [str(completed)]
                    for t in texts)):
            raise ValueError("invalid excluded prefix length")
        quotas = rank_frontier_counts(plans)
        seconds = [parse_depths(t, quotas[i], completed, rank=i) for i, t in enumerate(texts)]
        if (max(row[-1] for row in seconds) < bound or
                any(s >= bound for row in seconds for s in row[1:-1]) or
                self.verify(texts, plans, completed) is not True):
            raise ValueError("unverified range exclusion")
        raise RangeExcluded(bound, seconds)
