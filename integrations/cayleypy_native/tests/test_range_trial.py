"""Exercise installed owner routing with a compiled two-process timing fixture."""
from contextlib import nullcontext
from dataclasses import asdict, replace
from math import inf
from pathlib import Path
import shutil
import subprocess
import time

import pytest

from multigpubeamsearch import owner_calibration as owner, pipeline_probe as pipeline
from multigpubeamsearch.bayesian_selector import FullStepSelector
from multigpubeamsearch.forward_work import WorkHistory
from multigpubeamsearch.options import NativeOptions


def test_range_trial(tmp_path, monkeypatch):
    root = Path(__file__).resolve()
    if not (root.parent / "native_range_rank.cpp").is_file():
        root = root.parents[3] / 'tests' / 'native_range_rank.cpp'
    source = root.parent / "native_range_rank.cpp"
    if not shutil.which('g++'):
        pytest.skip("requires the host C++ compiler")
    exe = tmp_path/'rank'
    subprocess.run(['g++','-std=c++17','-I'+str(source.parent),'-I'+str(source.parents[1]/'src'),
                    str(source),'-o',str(exe)],check=True)
    monkeypatch.setattr(pipeline,'CalibrationTelemetry',nullcontext)
    lengths = []
    def verify(texts, plans, steps=pipeline.FULL_STEP_REPEATS):
        lengths.append(steps)
        return all('last_final_frontier_size=64' in t for t in texts)
    probe = pipeline.NativePipelineProbe(exe, {'BEAM_BENCHMARK_BEAT_SECONDS':'0.1'},128,2,
        tmp_path/'trials',('a','b'),128,deadline=time.monotonic()+60,
        verify=verify,grow=pipeline.NaturalGrowth(10007,True))
    probe._check_telemetry=lambda *a: None
    def plans(env):
        return [dict(dict.fromkeys(owner._GEOMETRY,1), WORLD_SIZE=2,LOCAL_RANK=i,
                     GLOBAL_BEAM_WIDTH_EFFECTIVE=128,frontier_state_capacity=64,
                     STREAM3_OWNER_TILED=int(env.get('BEAM_STREAM3_OWNER_TILED',0)),
                     STREAM5_SHARED_SLOT=0) for i in range(2)]
    probe.admit = plans
    samples = [replace(m,profile='baseline') for m in probe.measure({},plans({}))]
    base = dict(name='baseline',plans=plans({}),estimate=dict(service_work_seconds=1.,
                stream3_seconds=.5,transport_seconds=.5))
    data = dict(selection='baseline',environment={},pipeline_verified=True,
                tested=[base],measurements=[asdict(m) for m in samples])
    opts = NativeOptions(stream5_shared_slot=False)
    selector = FullStepSelector(128,2,10007,history=WorkHistory(1,1,10000),range_trials=True)
    selector.observe(base,samples,8.)
    assert owner.adapt_owner(data,probe,opts,{},selector,inf) == {}
    report = data['owner_calibration']
    assert not report['rejected'] and not report['cohorts']
    loss, = report['selector']['excluded']
    assert loss['control_seconds'] == 1. and loss['measured_by_rank']==[[.25],[1.]]
    assert lengths == [6,2]  # 4s warmup never excludes a trial
    row = dict(name='other',estimate=dict(service_work_seconds=1.5))
    before = selector._price(row,selector.reference,inf)
    selector.exclude(row,dict(measured_by_rank=loss['measured_by_rank'],control_seconds=1.),3.)
    after = selector._price(row,selector.reference,inf)
    assert after['separated_mass'] < before['separated_mass']
    assert after['expected_probe_seconds'] == pytest.approx((1.5*before['expected_probe_seconds']+3.)/2.5)
    probe.environment['BROKEN']='1'
    assert not owner.adapt_owner(data,probe,opts,{},selector,inf)
    assert 'inconsistent' in str(data['owner_calibration']['rejected'])
    probe.environment['FAST']='1'
    assert owner.adapt_owner(data,probe,opts,{},selector,inf)=={'BEAM_STREAM3_OWNER_TILED':'1'}
    assert lengths == [6,2,6] and len(next(iter(data['owner_calibration']['cohorts'].values())))==5
