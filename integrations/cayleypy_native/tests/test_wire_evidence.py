"""Replay an actual selector decision through the installed two-rank adapter."""
from dataclasses import asdict, replace
from math import inf
from types import SimpleNamespace as NS

import pytest

from multigpubeamsearch import (autotune, backend, forward_work, inference_admission,
    inference_domain, local_launcher, owner_calibration, pipeline_autotune, pipeline_cache,
    rust_control, wire_evidence)
from multigpubeamsearch.bayesian_selector import FullStepSelector
from multigpubeamsearch.calibration_stats import Measurement
from multigpubeamsearch.options import NativeOptions

WIRE = wire_evidence.WIRE_KEY


def plans(env):
    return [dict.fromkeys(wire_evidence._GEOMETRY, 1) | dict(
        WORLD_SIZE=2, LOCAL_RANK=r, GLOBAL_BEAM_WIDTH_EFFECTIVE=128, frontier_state_capacity=64,
        B_MICRO=8, SHARD_CAPACITY_CANDIDATES=128, STREAM4_BATCH_CANDIDATES=16,
        STREAM3_OWNER_TILED=0, STREAM5_SHARED_SLOT=0, STREAM5_COMPACT_WIRE=int(env.get(WIRE, 0)),
        final_birth_placement=0, estimated_required_device_bytes=100, gpu_budget_bytes=110)
        for r in range(2)]


def test_actual_payload_and_geometry_must_agree():
    selected = plans({WIRE: '1'})
    logs = ['\n'.join(f'{k}={v}' for k, v in p.items()) + '\nSTREAM5_RECORD_BYTES=24\n'
            for p in selected]
    wire_evidence.verify_trial(logs, selected)
    with pytest.raises(ValueError, match='STREAM5_RECORD_BYTES'):
        wire_evidence.verify_trial([logs[0], logs[1].replace('BYTES=24', 'BYTES=32')], selected)
    with pytest.raises(ValueError, match='STREAM5_COMPACT_WIRE'):
        owner_calibration.alternatives(NativeOptions(), {}, [selected[0], plans({})[1]])
    with pytest.raises(ValueError, match='STREAM5_COMPACT_WIRE'):
        owner_calibration._admit(NS(admit=lambda e: plans({})), plans({}), {}, {}, {WIRE:'1'})
    assert wire_evidence.equal_storage(plans({}), selected)
    selected[0]['frontier_state_capacity'] += 1
    assert not wire_evidence.equal_storage(plans({}), selected)


def test_paid_pair_applies_to_the_admitted_default_only_with_remaining_work(tmp_path, monkeypatch):
    width, depth = 128, 10007
    opts = NativeOptions(cache_dir=tmp_path, stream3_owner_tiled=False,
                         stream5_shared_slot=False, report_calibration=False)
    graph = NS(start=(1, 0, 2), center=(0, 1, 2), generators=((1, 0, 2), (2, 1, 0)),
        move_count=2, state_len=3, graph_hash='graph', to_puzzle_info=lambda: {},
        replay=lambda path: False)
    model = NS(backend='ensemble', weights_dir=tmp_path, artifact_hash='model',
               manifest=dict(output_dim=1, ensemble=dict(models=[{'weights_dir': 'member'}])))
    runtime = NS(profile={},build_metadata=dict(binary_sha256='runner',
        shape=dict(storage_len=16), frontier_calibration_protocol='natural-growth-v1',
        growth_depth_protocol='caller-or-copy-slots-v2'))
    sig = dict(requested_beam_width=width, world_size=2, gpu_uuids=['a', 'b'],
               graph='graph', models='model', runner='runner', probe='probe',
               hardware_sha256='devices', topology_sha256='links')
    inference = dict(parent_batch=8, reserve_bytes=100, signature=sig,
                     phase='inference_verified', estimate=dict(median=.001))
    measured, deployments = [], []
    clock = [0.]
    monkeypatch.setattr(owner_calibration, 'time', NS(monotonic=lambda: clock[0]))
    monkeypatch.setattr(backend, 'prepare_runtime', lambda *a, **kw: runtime)
    monkeypatch.setattr(backend, 'snapshot_runtime_runner', lambda *a: tmp_path/'runner')
    monkeypatch.setattr(backend, 'snapshot_runtime_nccl', lambda *a: tmp_path/'nccl')
    monkeypatch.setattr(backend, 'verify_prepared_model', lambda *a: None)
    monkeypatch.setattr(backend, 'child_environment', lambda *a: {})
    monkeypatch.setattr(rust_control, 'write_search_inputs', lambda *a: False)
    monkeypatch.setattr(inference_domain, 'probe_domain', lambda *a: {})
    monkeypatch.setattr(inference_domain, 'expansion_domain', lambda *a, **kw: {})
    monkeypatch.setattr(autotune, 'tune_inference', lambda *a, **kw: inference)
    monkeypatch.setattr(pipeline_cache, 'valid_cached_profile', lambda *a: True)
    monkeypatch.setattr(inference_admission, 'admit_inference',
                        lambda *a, **kw: (inference, NS(close=lambda: None)))
    monkeypatch.setattr(backend, 'collect_worker_logs', lambda *a, **kw: {})
    monkeypatch.setattr(backend, 'parse_terminal', lambda *a, **kw:
                        (None, width, dict(native_seconds=1., terminal_records=2)))
    def launch(command, **kw):
        deployments.append(kw['env'].get(WIRE))
        mode = int(kw['env'].get(WIRE, 0))
        (kw['cwd']/'native.log').write_text(f'STREAM5_COMPACT_WIRE={mode}\n')
        return 1.
    monkeypatch.setattr(local_launcher, 'run_local_ranks', launch)

    def cohort(name, t):
        return [Measurement(name, width, (.5, t), True, True) for _ in range(5)]
    def measure(env, plan):
        assert env[WIRE] == '1' and all(p['STREAM5_COMPACT_WIRE'] == 1 for p in plan)
        measured.append(True)
        clock[0] += 8.  # 4 s of measured service, 4 s outside timed steps
        return cohort('', .8)
    def tune(contract, model, runtime, options, devices, beam_width, directory,
             environment, runner, inference, session, horizon, prior, **kw):
        geometry = dict(BEAM_SHARD_COUNT='1', BEAM_B_MICRO='8',
                        BEAM_ENSEMBLE_INFERENCE_MICRO='8')
        control = plans(environment)
        data = dict(phase='admitted_control', environment=geometry, plans=control,
                    wire_decision={'selected':'compact'})  # never trust a stale verdict
        if not options.calibration_full_frontier:
            return data
        row = dict(name='baseline', plans=control, estimate=dict(
            service_work_seconds=1.,stream3_seconds=.1,transport_seconds=.8))
        samples = cohort('baseline', 1.)
        data.update(phase='pipeline_measured', pipeline_verified=True, selection='baseline',
                    tested=[row], measurements=[asdict(r) for r in samples])
        selector = FullStepSelector(width, 2, depth, history=prior)
        selector.observe(row, samples, 6.)
        data['owner_environment'] = owner_calibration.adapt_owner(
            data, NS(admit=plans, measure=measure), options, environment, selector, inf)
        assert data['owner_environment'] == {WIRE:'1'}
        # The stored comparison needs these actual environment bindings.
        saved.update(environment, **geometry)
        return data
    saved = {}
    monkeypatch.setattr(pipeline_autotune, '_tune_downstream', tune)

    def call(options=opts):
        result = backend.run_native(graph, model, options, width, depth,
                                    tmp_path/str(len(deployments)), (0, 1))
        return result.metadata['profile']['pipeline_calibration'].get('wire_decision')
    # Put work into the real history at the admitted control before the trial.
    original_tune = pipeline_autotune._tune_downstream
    def paid(*args, **kw):
        return original_tune(*args[:-1], forward_work.WorkHistory(1, 1, 10000), **kw)
    monkeypatch.setattr(pipeline_autotune, '_tune_downstream', paid)
    call(replace(opts, calibration_full_frontier=True))
    monkeypatch.setattr(pipeline_autotune, '_tune_downstream', tune)
    assert deployments == ['1'] and measured == [True]
    work = forward_work.workload(graph, model, runtime, opts, (0,1), width, depth, saved, signature=sig)
    assert work.record(1, 10000)
    assert call()['selected'] == 'raw'  # growing to K costs more than the one-layer gain
    assert work.record(200, 10000)
    promotion = call()
    assert promotion['selected'] == 'compact' and promotion['net_seconds'] > 0
    assert promotion['extra_non_saturated_seconds'] == pytest.approx(3.)
    sig['topology_sha256'] = 'new-links'
    assert call() is None
    from hashlib import sha256
    sig['topology_sha256'] = sha256(b'').hexdigest()
    assert call() is None
    sig['topology_sha256'] = 'links'
    assert call(replace(opts, stream5_compact_wire=False)) is None
    graph.start = (2, 0, 1)
    assert call() is None
    assert deployments == ['1', None, '1', None, None, '0', None]
    assert measured == [True]
