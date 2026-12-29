"""Exercise inference extension across ordinary Python searches at one K."""
import json
from types import SimpleNamespace as NS

import pytest
import torch

from multigpubeamsearch import (
    NativeOptions, autotune, backend, calibration_session, forward_work, models,
    pipeline_autotune, plan_session, rust_control,
)
from multigpubeamsearch.bayesian_selector import full_step_limit


@pytest.mark.parametrize('slow_tail', [False, True])
def test_terminal_work_reopens_cached_control_then_reuses_verified_pair(tmp_path, monkeypatch, slow_tail):
    devices = (0, 1)
    root = tuple(range(11))
    graph = NS(start=root, move_count=2, graph_hash='cycle-and-swap', replay=lambda _: False,
               generators=(root[1:] + root[:1], (1, 0) + root[2:]))
    model = NS(backend='mlp', manifest={'output_dim': 1}, weights_dir=tmp_path,
               artifact_hash='scalar')
    helper = tmp_path / 'stream1_libtorch_mlp_benchmark'
    helper.write_bytes(b'CPU fixture')
    digest = autotune.file_sha256(helper)
    runtime = NS(runner=tmp_path / 'runner', build_metadata=dict(
        calibration_binary_name=helper.name, calibration_binary_sha256=digest,
        calibration_protocol='json-session-v1', inference_backend='libtorch',
        eager_dispatch_protocol='eager-dispatch-v1',
        shape=dict(storage_len=16), binary_sha256='runner'))
    options = NativeOptions(cache_dir=tmp_path / 'cache', report_calibration=False)
    # Two scalar rows per parent. The larger batch covers the longest rank,
    # while the other rank has a tail that must also pass the key comparison.
    gpu = NS(multi_processor_count=1, max_threads_per_multi_processor=1024,
             total_memory=8 << 30)
    cap = gpu.max_threads_per_multi_processor // graph.move_count
    width, depth = 2 * cap * len(devices) - 1, 320
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: gpu)
    monkeypatch.setattr(backend, 'prepare_runtime', lambda *a, **kw: runtime)
    monkeypatch.setattr(backend, 'snapshot_runtime_nccl', lambda *a: tmp_path / 'libnccl.so')
    monkeypatch.setattr(backend, 'snapshot_runtime_runner', lambda *a: runtime.runner)
    monkeypatch.setattr(backend, 'child_environment', lambda *a: {})
    monkeypatch.setattr(rust_control, 'write_search_inputs', lambda *a: True)
    for module in (models, autotune):
        monkeypatch.setattr(module, 'verify_prepared_model', lambda *a: None)
    monkeypatch.setattr(autotune, 'free_memory_snapshot', lambda *a: None)
    monkeypatch.setattr(autotune, 'calibration_signature', lambda *a: dict(
        world_size=len(devices), device_indices=list(devices), requested_beam_width=a[-1],
        schema=10, probe=digest, inference_backend='libtorch'))

    class Telemetry:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def receipt(self):
            sample = [dict(index=r, throttled=False) for r in devices]
            return dict(samples=[sample, sample], throttled=False, errors=[])

    launches, probes, admissions, active = [], [], [], set()

    class Pool:
        def __init__(self, tool, inputs, capacity, parents, world, env, directory, deadline):
            assert not active and world == len(devices) and capacity == parents
            self.starts = 0
            self.inputs = inputs
            self.counts = json.loads(env.get('MGB_INFERENCE_COMPARE_COUNTS', '{}'))
            self.timings = json.loads((inputs / 'calibration.json').read_text()).get('eager_dispatch_counts')
            if self.counts:
                assert self.timings == {str(cap): [cap - 1], str(2*cap): [2*cap - 1]}
            else:
                assert self.timings is None
            active.add(self)

        def measure(self, batch, parents, deadline):
            if not self.starts:
                self.starts = len(devices)
                launches.append((parents, self.starts))
            probes.append((parents, batch))
            for rank in devices:
                for n in self.counts.get(str(batch), ()):
                    (self.inputs / f'compare-{rank}-{batch}-{n}.bin').write_bytes(
                        bytes([rank]) * (4 * n * graph.move_count))
            # At identical parent counts the second shape avoids one dispatch.
            seconds = .04 * (parents // batch)
            def extras(r):
                # Both timed P series favor the larger batch. Only the
                # actual short quota on rank one can reverse this choice.
                timing = .11 if slow_tail and r == 1 and batch > cap else .04
                return {str(n): [timing] * 7 for n in (self.timings or {}).get(str(batch), ())}
            return [dict(device=r, batch=batch, parents=parents, seconds=[seconds] * 7,
                         executor='libtorch_eager', eager_dispatch_seconds=extras(r),
                         correctness_passed=True, numeric_error=0,
                         torch_reserved_peak_bytes=(1 << 30) + r + batch) for r in devices], []

        def close(self):
            active.remove(self)

    class Plan:
        def __init__(self, runner, env, world, directory, *, deadline):
            assert not active and world == len(devices)
            self.reserve = int(env['BEAM_ENSEMBLE_RESERVE_BYTES'])
            active.add(self)

        def admit(self, beam, env):
            batch = int(env['BEAM_ENSEMBLE_INFERENCE_MICRO'])
            assert beam == width and int(env['BEAM_B_MICRO']) == graph.move_count * batch
            assert self.reserve == (1 << 30) + max(devices) + batch
            if batch != cap:
                # A fresh choice for the larger shape alone would return a
                # different partition and change the cutoff tie order.
                assert env.get('BEAM_SHARD_COUNT') == '3'
            admissions.append(batch)
            return [dict(WORLD_SIZE=len(devices), LOCAL_RANK=r, B_MICRO=batch,
                         GLOBAL_BEAM_WIDTH_EFFECTIVE=beam, SHARD_COUNT=3, preferred_sort_slots=1,
                         preferred_ring_count=1, resident_staging_slots=1, RING_COUNT=1,
                         STREAM4_ACTIVE_SORT_SLOTS=1, STREAM3_RING_SLOTS=1,
                         STREAM1_CONCURRENCY=1) for r in devices]

        def close(self):
            active.remove(self)

    class Delivered(Exception):
        pass

    def downstream(contract, model, runtime, options, devices, beam, run_dir, env, runner,
                   evidence, *, planning_session, forward_depth_limit, **kw):
        assert active == {planning_session}
        assert beam == width and forward_depth_limit == depth
        batch = evidence['parent_batch']
        assert batch == admissions[-1] == int(env['BEAM_ENSEMBLE_INFERENCE_MICRO'])
        assert int(env['BEAM_B_MICRO']) == graph.move_count * batch
        assert {row['device'] for row in evidence['records'] if row['batch'] == batch} == set(devices)
        assert env['BEAM_SHARD_COUNT'] == '3'
        if turn == 0:
            # Stand in for the terminal callback, keeping the real plan identity,
            # SQL storage and prediction used by the next native request.
            work = forward_work.workload(contract, model, runtime, options, devices,
                                         beam, depth, env, signature=evidence['signature'])
            assert not work.read().completed
            other = forward_work.workload(contract, model, runtime, options, devices, beam, depth,
                                          dict(env, BEAM_SHARD_COUNT='4'), signature=evidence['signature'])
            assert work.key != other.key
            limit = full_step_limit(beam, contract.move_count, depth)
            assert work.record(256, limit, layer_seconds=[.12] * 256, admission_seconds=.1)
        elif slow_tail:
            assert 'comparison_status' not in evidence
        else:
            assert evidence['comparison_status'] == 'keys_equal'
            assert evidence['signature']['paired_batches'] == [cap, 2 * cap]
            assert evidence['cache_hit'] is (turn == 2)
        raise Delivered

    monkeypatch.setattr(autotune, 'CalibrationTelemetry', Telemetry)
    monkeypatch.setattr(calibration_session, 'EnsembleProbePool', Pool)
    monkeypatch.setattr(plan_session, 'NativePlanSession', Plan)
    monkeypatch.setattr(pipeline_autotune, 'tune_downstream', downstream)

    selected = cap if slow_tail else 2 * cap
    for turn, expected in enumerate((cap, selected, selected)):
        runtime.profile = {}
        directory = tmp_path / f'call-{turn}'
        with pytest.raises(Delivered):
            backend._run_native_once(graph, model, options, width, depth, directory, devices)
        # This snapshot precedes extension and admission, unlike the final profile.
        snapshot = json.loads((directory / 'runtime-config.json').read_text())
        control = snapshot['profile']['inference_calibration']
        assert control['parent_batch'] == cap and control['cache_hit'] is (turn > 0)
        if turn == 1:
            decision = runtime.profile['inference_exploration']['decisions'][0]
            assert decision['previous_calls'] == 1 and decision['expected_steps'] == .75 * 256
            assert decision['expected_net_seconds'] > 0
            assert decision['extra_dispatch_seconds'] > 0
            assert decision['workload_forecast']['selected_batch'] == selected
            assert decision['workload_forecast']['kind'] == 'rank_eager_dispatches'
            assert decision['incremental_admission_seconds'] == .1
            # The paid comparison already closed the planner processes.
            assert decision['workload_forecast']['admission_seconds'] == 0.
        if turn == 2:
            decision = runtime.profile['inference_exploration']['decisions'][0]
            assert decision['reason'] == 'reuse'
            assert decision['workload_forecast']['admission_seconds'] == .1
            assert decision['workload_forecast']['selected_batch'] == selected
        assert not active and admissions[-1] == expected
        assert launches == [(cap, 2)] + ([(2 * cap, 2)] if turn else [])
        assert probes == [(cap, cap)] + ([(2 * cap, cap), (2 * cap, 2 * cap)] if turn else [])
    # A rejected cache hit leaves the admitted worker open.
    assert admissions == [cap, cap, selected, cap] + ([] if slow_tail else [selected])
