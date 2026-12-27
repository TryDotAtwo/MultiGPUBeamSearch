"""Control-path regression: a non-power batch can beat the coarse winner."""
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from multigpubeamsearch import autotune as module


def test_noisy_baseline_uses_stable_complete_candidate():
    from multigpubeamsearch.calibration_stats import Measurement
    samples=[Measurement('256',100,(value,value),True,True)
             for value in (1.,2.,3.,4.,5.,6.,7.)]
    samples.extend(Measurement('8192',100,(.5,.5),True,True) for _ in range(7))
    chosen,rejected=module.select_inference(samples,baseline='256')
    assert chosen.profile=='8192' and '256' not in rejected


def test_noisy_baseline_cannot_accept_throttled_fallback():
    from multigpubeamsearch.calibration_stats import Measurement
    samples=[Measurement('256',100,(value,),True,True)
             for value in (1.,2.,3.,4.,5.,6.,7.)]
    samples.extend(Measurement('8192',100,(.5,),True,True,throttled=True) for _ in range(7))
    chosen,rejected=module.select_inference(samples,baseline='256')
    assert chosen.profile=='256' and 'throttled' in rejected['8192']
    assert chosen.low == .01 and chosen.high == .07
    assert chosen.relative_mad > .10


def test_observed_slow_tail_prevents_a_claim_of_separation():
    from multigpubeamsearch.calibration_stats import Measurement
    samples=[Measurement(name,1,(v,),True,True)
             for name,values in (('control',[1.]*7), ('candidate',[.8]*6+[1.1]))
             for v in values]
    chosen,_=module.select_inference(samples,baseline='control')
    assert chosen.profile=='control'


def test_separated_one_percent_gain_and_no_switch_on_overlap():
    from multigpubeamsearch.calibration_stats import Measurement
    samples=[Measurement(name,100,(value,),True,True)
             for name,value in (('256',1.),('8192',.99)) for _ in range(7)]
    chosen,_=module.select_inference(samples,baseline='256')
    assert chosen.profile=='8192'
    noisy=[Measurement(name,100,(value,),True,True) for name in ('256','8192')
           for value in (1.,.99,1.,1.01,1.)]
    chosen,_=module.select_inference(noisy,baseline='256')
    assert chosen.profile=='256'


@pytest.mark.parametrize('cap',[1,17,256,1000,1536,8192,65536])
def test_real_cap_is_measured_without_exceeding_it(cap):
    values=module.coarse_batches(cap)
    assert values[0]==min(256,cap) and cap in values
    assert len(values)==len(set(values))
    assert all(0<x<=cap for x in values)


def test_refinement_adds_non_power_neighbors_and_respects_cap():
    values=module.refinement_batches(1024,1536,{32,64,128,256,512,1024,1536})
    assert {768,896,1152,1280}.issubset(values)
    assert all(0<x<=1536 for x in values)
    assert not set(values)&{32,64,128,256,512,1024,1536}
    assert module.refinement_batches(1,1,{1})==[]


@pytest.mark.parametrize("scenario", ["ordinary", "fast_after_rejection", "slow_after_rejection", "none_valid"])
def test_real_tuning_control_selects_refined_batch_with_all_rank_evidence(tmp_path,monkeypatch,scenario):
    # Both clocks cross the former split before a first valid measurement.
    clock = SimpleNamespace(now=0.)
    monkeypatch.setattr(module,'time',SimpleNamespace(monotonic=lambda:clock.now))
    helper=tmp_path/'stream1_ensemble_benchmark';helper.write_bytes(b'fake helper')
    runtime=SimpleNamespace(runner=tmp_path/'runner',build_metadata={
        'calibration_binary_name':helper.name,'calibration_binary_sha256':module.file_sha256(helper)})
    graph=SimpleNamespace(start=(0,1),generators=((1,0),(0,1)),move_count=2)
    model=SimpleNamespace(backend='ensemble',weights_dir=tmp_path,manifest={
        'ensemble_output_dims':[2], 'ensemble':{'models':[{'weights_dir':'member-0','coefficient':1}]}})
    options=SimpleNamespace(cache_dir=tmp_path/'cache',calibration_max_batch=1024,calibration_seconds=120)
    monkeypatch.setattr(module,'verify_prepared_model',lambda *args:None)
    monkeypatch.setattr(module,'calibration_signature',lambda *args:{'world_size':2,'schema':7,
        'device_indices':[0,1],'gpu_uuids':['GPU-a','GPU-b']})
    class Telemetry:
        throttled=False
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def receipt(self):
            sample=[{'index':0,'uuid':'GPU-a','throttled':False},{'index':1,'uuid':'GPU-b','throttled':False}]
            if scenario == "none_valid" or (scenario != "ordinary" and measured[-1][0] == 256):
                sample[0]['throttled']=True
            return {'throttled':sample[0]['throttled'],'errors':[],'samples':[sample,sample]}
    monkeypatch.setattr(module,'CalibrationTelemetry',Telemetry)
    measured=[]
    class Process:
        def __init__(self,command,stdout,**kwargs):
            batch,parents,rank=map(int,command[2:]);measured.append((batch,rank))
            seconds=1. if batch==384 else 2. if batch==512 else 4.
            if scenario != "ordinary":
                seconds /= 16
                if rank==1:
                    clock.now += 86 if batch==256 else 3 if scenario=="fast_after_rejection" else 8
            stdout.write((json.dumps(dict(batch=batch,parents=parents,device=rank,
                seconds=[seconds]*7,correctness_passed=True,numeric_error=0,
                torch_reserved_peak_bytes=1234))+'\n').encode())
            stdout.flush()
        def wait(self,timeout):return 0
        def poll(self):return 0
    monkeypatch.setattr(module.subprocess,'Popen',Process)
    def run():
        return module.tune_inference(graph,model,runtime,options,[0,1],8192,tmp_path,{})
    if scenario=="none_valid":
        with pytest.raises(module.NativeBackendError, match='no stable complete'):
            run()
        assert not list(options.cache_dir.glob("profiles/*.json"))
        return
    result=run()
    if scenario != "ordinary":
        calls=[batch for batch,rank in measured if rank==0]
        assert calls[:2]==[256,1024] and result["parent_batch"]!=256
        assert "telemetry" in result["rejected"]["256"]
        assert module.valid_cached_profile(result,result["signature"],1024)
        if scenario=="slow_after_rejection":
            assert calls[2] in result["refinement_candidates"]
        else:
            assert calls[2]==result["coarse_candidates"][2]
        assert len(set(calls))==len(calls)
        return
    assert result['parent_batch']==384
    assert 384 not in result['coarse_candidates'] and 384 in result['refinement_candidates']
    assert {rank for batch,rank in measured if batch==384}=={0,1}
    assert module.valid_cached_profile(result,result['signature'],1024)


def test_upper_throughput_range_precedes_tiny_capacity_probes():
    values=module.coarse_batches(8192)
    assert values[:2]==[256,8192]
    assert max(values.index(x) for x in (512,1024,2048,4096))<min(values.index(x) for x in (32,64,128))


def test_no_new_probe_when_remaining_budget_cannot_cover_observed_work():
    assert module.probe_time_allowance([])==12.
    assert module.probe_time_allowance([{'seconds':[2.]*7}])==23.
