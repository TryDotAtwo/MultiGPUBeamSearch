"""Native rank-plan and full-frontier adapters for downstream calibration."""
from __future__ import annotations
import math
import json
import os
from pathlib import Path
import re
import subprocess
import time
import uuid

from .calibration_session import _rust_probe_runtime
from .calibration_stats import Measurement
from .pipeline_profiles import validate_rank_plans, rank_frontier_counts
from .calibration_telemetry import CalibrationTelemetry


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


def parse_depths(text, expected_parents, repeats):
    rows = []
    for line in text.splitlines():
        if not line.startswith('calibration_depth='):
            continue
        fields = dict(part.split('=', 1) for part in line.split())
        if int(fields['calibration_depth']) != len(rows):
            raise ValueError('missing, duplicate or reordered calibration depth')
        if int(fields['parents']) != expected_parents:
            raise ValueError('frontier workload changed during calibration')
        seconds = float(fields['depth_sec'])
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError('invalid complete-depth timing')
        rows.append(seconds)
    if len(rows) != repeats:
        raise ValueError('native run did not complete all calibration depths')
    return rows


class NativePipelineProbe:
    """Runs the actual native planner and pipeline, without timing estimates.

    Natural growth measures saturated steps of an ordinary search. Legacy
    fixtures require independently verified legal states and exact physical size.
    One process group per rank is always cleaned up on timeout or failure.
    """
    def __init__(self, runner, environment, beam_width, world_size, directory,
                 fixtures, physical_bytes, *, deadline, verify, repeats=6, puzzle_id=0, planning_session=None, grow=False):
        if not 6 <= repeats <= 16:
            raise ValueError('need a warmup depth and at least five measurements')
        self.grow = bool(grow)
        self.runner = Path(runner)
        self.environment = dict(environment)
        self.beam = beam_width
        self.world = world_size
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
        self.fastest_measure_wall_seconds = None
        if type(puzzle_id) is not int or puzzle_id < 0:
            raise ValueError('calibration puzzle ID must be nonnegative')
        self.puzzle_id = puzzle_id
        self.planning_session = planning_session

    def _run(self, environment, *, planning, components=False):
        if time.monotonic() >= self.deadline:
            raise ValueError('pipeline calibration budget expired')
        # A failed candidate must not consume the whole search. After a valid
        # baseline, use four times its wall time as the candidate budget.
        # Keep startup allowance and the overall deadline as hard bounds.
        allowance = max(30.0, 2.0*self.world) if planning else (
            max(30.0, 4.0*self.fastest_measure_wall_seconds)
            if self.fastest_measure_wall_seconds is not None else None)
        run_deadline = self.deadline if allowance is None else min(
            self.deadline, time.monotonic()+allowance)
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
        env.pop('BEAM_CALIBRATION_COMPONENT_ONLY', None)
        if planning:
            env['BEAM_BENCHMARK_PLAN_ONLY'] = '1'
        elif components:
            env['BEAM_CALIBRATION_COMPONENT_ONLY'] = '1'
        else:
            env['BEAM_BENCHMARK_FRONTIER_REPEATS'] = str(self.repeats)
            if self.grow:
                env['BEAM_BENCHMARK_GROW_STEPS'] = str(self.repeats)
            env['BEAM_HISTORY_DIR'] = str(directory/'history')
            env['BEAM_HISTORY_DISK_PATH'] = str(directory/'history')
        depth = 1 if planning else (32 + self.repeats if self.grow and not components else self.repeats)
        fixtures = self.fixtures if not planning and not components and not self.grow else None
        native = getattr(_rust_probe_runtime(), "run_pipeline_probe_ranks", None) if os.name == "posix" else None
        if callable(native):
            return native(self.runner, self.puzzle_id, depth, self.beam, self.world, directory, env,
                          fixtures, max(.001, run_deadline - time.monotonic()))

        from .backend import _stop_process_tree

        processes = []
        try:
            for rank in range(self.world):
                rank_env = dict(env, RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(self.world))
                if fixtures is not None:
                    rank_env['BEAM_BENCHMARK_FRONTIER_FILE'] = str(fixtures[rank])
                path = directory / f'rank-{rank}.log'
                log = path.open('wb')
                command = [str(self.runner), str(self.puzzle_id), str(depth), str(self.beam),
                           str(self.world), str(rank)]
                try:
                    process = subprocess.Popen(command, env=rank_env, cwd=directory, stdout=log,
                        stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
                except BaseException:
                    log.close()
                    raise
                processes.append((process, log, path))
            texts = []
            for process, log, path in processes:
                try:
                    code = process.wait(timeout=max(.1, run_deadline-time.monotonic()))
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

    def measure_components(self, environment, plans, *, move_count):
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
            for name in ('stream3_seconds','stream4_group_seconds','union_seconds'):
                samples=row[name]
                if len(samples)<5 or any(not math.isfinite(v) or v<=0 for v in samples):
                    raise ValueError('invalid component timing cohort')
            rows.append(row)
        if telemetry.throttled:raise ValueError('component calibration GPU throttled')
        (self.directory/str(self.counter)/'gpu-telemetry.json').write_text(
            json.dumps(telemetry.receipt(),indent=2))
        return rows

    def admit(self, environment):
        plans = (self.planning_session.admit(self.beam, environment) if self.planning_session is not None else
                 [parse_plan(text) for text in self._run(environment, planning=True)])
        validate_rank_plans(plans)
        if plans[0]['GLOBAL_BEAM_WIDTH_EFFECTIVE'] != self.beam:
            raise ValueError('native admission changes requested logical beam')
        return plans

    def measure(self, environment, plans):
        for rank, path in enumerate(() if self.grow else self.fixtures):
            if path.stat().st_size != rank_frontier_counts(plans)[rank] * self.physical_bytes:
                raise ValueError('fixture must fill the exact admitted rank frontier')
        started = time.monotonic()
        with CalibrationTelemetry() as telemetry:
            texts = self._run(environment, planning=False)
        (self.directory/str(self.counter)/'gpu-telemetry.json').write_text(
            json.dumps(telemetry.receipt(), indent=2))
        if self.verify(texts, plans) is not True:
            raise ValueError('full-pipeline correctness verification failed')
        if self.grow and any(f'calibration_saturated_steps={self.repeats}' not in text.splitlines() for text in texts):
            raise ValueError('natural search did not complete the saturated frontier cohort')
        seconds = [parse_depths(text, rank_frontier_counts(plans)[rank], self.repeats)
                   for rank, text in enumerate(texts)]
        wall_seconds = time.monotonic()-started
        self.fastest_measure_wall_seconds = min(wall_seconds,
            self.fastest_measure_wall_seconds if self.fastest_measure_wall_seconds is not None else wall_seconds)
        parents = sum(rank_frontier_counts(plans))
        # First complete depth is warmup. No mean-of-means or summed GPU rates.
        return [Measurement('', parents, tuple(row[index] for row in seconds), True, True,
                            throttled=telemetry.throttled)
                for index in range(1, self.repeats)]

