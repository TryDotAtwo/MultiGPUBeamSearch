"""Queue choices exercised through the ordinary planner and full-step runner."""
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from multigpubeamsearch import adaptive_profiles, pipeline_autotune, pipeline_probe, shared_profiles
from multigpubeamsearch.beam_geometry import Shape
from multigpubeamsearch.forward_work import WorkHistory
from multigpubeamsearch.ring_depth import proposals


def plan(width, rings):
    return dict(WORLD_SIZE=1, LOCAL_RANK=0, B_MICRO=4, SHARD_COUNT=1,
                GLOBAL_BEAM_WIDTH_EFFECTIVE=width, frontier_state_capacity=width,
                STREAM4_BATCH_ALIGNMENT=4, BEAM_WIDTH_ALIGNMENT=4,
                SHARD_CAPACITY_CANDIDATES=width+12, STREAM4_BATCH_CANDIDATES=20,
                STREAM4_ACTIVE_SORT_SLOTS=1, STREAM3_RING_SLOTS=1,
                estimated_required_device_bytes=1<<23, gpu_budget_bytes=1<<30,
                RING_COUNT=rings, ring_depth_tuning=1)


def component(delay):
    return dict(rank=0, stream3_seconds=[delay, .1, .1, .1, .1], transport=[],
                outer_candidates=12, shard_capacity=32, sort_jobs_concurrent=1,
                stream4_group_seconds=[.01]*5, union_seconds=[.01]*5,
                correctness_passed=True, full_step_verified=False)


def test_proposal_depth_follows_delays_and_caps_without_sweeping_width():
    shape = Shape(4096, 1, 4, 3, 32, alignment=4)
    target = plan(4096, 2)
    row = dict(name='baseline', plans=[target], environment={},
               rank_measurements=[dict(component(30), shard_capacity=target['SHARD_CAPACITY_CANDIDATES'])])
    def candidates(limit=None):
        rows = proposals(shape, row, dict(estimate=dict(median=.25)), limit)
        return {int(env['BEAM_RING_COUNT']) for _, env, _ in rows.values()}
    # A 30-second observed hold and one group produced per second.
    assert candidates() == {3, 31}
    assert candidates(19) == {3, 19}
    target['gpu_budget_bytes'] = 1
    assert not candidates()


@pytest.mark.parametrize('mode', ['gain', 'old', 'pinned', 'short', 'steady', 'wrong_runtime'])
def test_physical_depth_requires_permitted_profitable_full_measurement(tmp_path, monkeypatch, mode):
    components, admissions, trials = [], [], []
    environment = {'BEAM_RING_COUNT': '3'} if mode == 'pinned' else {}

    def run(self, env, *, planning, components=False):
        depth = int(env.get('BEAM_RING_COUNT', environment.get('BEAM_RING_COUNT', 2)))
        if planning:
            admissions.append(dict(env))
            receipt = plan(self.beam, depth)
            if mode == 'old':
                receipt.pop('ring_depth_tuning')
            return ['\n'.join(f'{k}={v}' for k, v in receipt.items())]
        assert not components
        trials.append(depth)
        actual = 2 if mode == 'wrong_runtime' else depth
        seconds = 8.1 if depth == 2 else 5.4
        lines = [f'RING_COUNT={actual}', 'calibration_saturated_steps=6',
                 f'last_final_frontier_size={self.beam}']
        lines += [f'calibration_depth={i} parents={self.beam} depth_sec={seconds}' for i in range(6)]
        return ['\n'.join(lines)]

    def timed_components(self, env, plans, **kw):
        components.append(dict(env))
        return [component(.1 if mode == 'steady' else 4.)]

    monkeypatch.setattr(pipeline_probe.NativePipelineProbe, '_run', run)
    monkeypatch.setattr(pipeline_probe.NativePipelineProbe, 'measure_components', timed_components)
    monkeypatch.setattr(pipeline_probe.NativePipelineProbe, '_check_telemetry', lambda *a: None)
    monkeypatch.setattr(pipeline_probe, 'CalibrationTelemetry', nullcontext)
    monkeypatch.setattr(pipeline_autotune, 'verify_prepared_model', lambda *a: None)
    monkeypatch.setattr(shared_profiles, 'lookup', lambda *a: None)
    monkeypatch.setattr(adaptive_profiles, 'context', lambda *a: {})
    # Isolate the ring bid with no alternative changes to component capacities.
    monkeypatch.setattr(adaptive_profiles, 'proposals', lambda *a, **kw: ([], {}))
    runtime = SimpleNamespace(build_metadata=dict(shape=dict(storage_len=32),
        frontier_calibration_protocol='natural-growth-v1', component_calibration_protocol='exact-capacity-v1'))
    result = pipeline_autotune.tune_downstream(
        SimpleNamespace(move_count=3, start=(0,)), SimpleNamespace(backend='ensemble'), runtime,
        SimpleNamespace(calibration_pipeline_seconds=600, calibration_full_frontier=True), [0],
        20, tmp_path, environment, 'runner', dict(parent_batch=4, phase='inference_verified',
        estimate=dict(median=.25, low=.25)), forward_depth_limit=1000,
        prior_work=WorkHistory(1, 1, 1 if mode == 'short' else 900))

    assert len(components) == 1  # no new isolated timing can measure overlap
    if mode in ('gain','wrong_runtime'):
        assert trials == [2, 5]
        assert admissions[-1]['BEAM_RING_COUNT'] == '5'
        if mode == 'gain':
            assert result['environment']['BEAM_RING_COUNT'] == '5'
            assert result['estimate']['median'] == pytest.approx(5.4/20)
        else:
            assert result['selection'] == 'baseline'
            assert not result['full_grid_complete']
    else:
        assert trials == ([3] if mode == 'pinned' else [2])
        assert all('BEAM_RING_COUNT' not in e for e in admissions)
        assert result['selection'] == 'baseline'
