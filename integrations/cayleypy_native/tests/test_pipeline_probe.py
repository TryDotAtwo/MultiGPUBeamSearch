import pytest
from multigpubeamsearch.pipeline_probe import parse_plan, parse_depths


def sampled(world):
    rows = [dict(index=i, uuid=f"GPU-{i}", throttled=False) for i in range(world)]
    return dict(samples=[rows, rows], throttled=False, errors=[])


def test_native_plan_rejects_conflicting_values():
    assert parse_plan('GLOBAL_BEAM_WIDTH_EFFECTIVE=8192\nB_MICRO=32\n')['B_MICRO']==32
    with pytest.raises(ValueError,match='changes'):
        parse_plan('GLOBAL_BEAM_WIDTH_EFFECTIVE=8192\nB_MICRO=32\nB_MICRO=64')


def test_depth_measurements_require_exact_workload_and_completion():
    text='\n'.join(f'calibration_depth={i} rank=0 parents=4096 depth_sec=1.25 next_frontier_size=4096' for i in range(6))
    assert parse_depths(text,4096,6)==[1.25]*6
    with pytest.raises(ValueError,match='workload'):
        parse_depths(text,8192,6)
    with pytest.raises(ValueError,match='all calibration'):
        parse_depths(text,4096,7)
    with pytest.raises(ValueError,match='reordered'):
        parse_depths(text+'\n'+text.splitlines()[0],4096,7)


def test_nonfinite_depth_time_is_never_a_performance_sample():
    with pytest.raises(ValueError,match='timing'):
        parse_depths('calibration_depth=0 rank=0 parents=4096 depth_sec=nan',4096,1)


@pytest.mark.parametrize('row_budget,outer', [(192,384),(64,384),(192,1152)])
def test_component_receipt_uses_native_parent_batch_not_scalar_row_budget(
        tmp_path,monkeypatch,row_budget,outer):
    import time
    from multigpubeamsearch import pipeline_probe as module
    class Telemetry:
        throttled=False
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def receipt(self):return sampled(1)
    monkeypatch.setattr(module,'CalibrationTelemetry',Telemetry)
    row=dict(rank=0,correctness_passed=True,full_step_verified=False,
        shard_capacity=8192,outer_candidates=outer,
        stream3_seconds=[.001]*5,stream4_group_seconds=[.001]*5,union_seconds=[.001]*5)
    class Planner:
        supports_components=True
        def measure_components(self,*args):return [row]
    probe=module.NativePipelineProbe('runner',{},4096,1,tmp_path/'probe',
        [tmp_path/'rank.bin'],16,deadline=time.monotonic()+60,
        verify=lambda *args:True,planning_session=Planner())
    plan={'SHARD_CAPACITY_CANDIDATES':8192,'B_MICRO':64,'STREAM3_RING_SLOTS':2}
    env={'BEAM_B_MICRO':str(row_budget),'BEAM_STREAM3_RING_SLOTS':'2'}
    if outer==384:
        assert probe.measure_components(env,[plan],move_count=3)==[row]
    else:
        with pytest.raises(ValueError,match='contract mismatch'):
            probe.measure_components(env,[plan],move_count=3)


@pytest.mark.parametrize("budget,window", [(600., 3.), (2.6, 2.6)])
def test_slow_candidate_has_own_timeout_and_cleans_every_rank(tmp_path,monkeypatch,budget,window):
    import subprocess
    import time
    from multigpubeamsearch import pipeline_probe as module, backend
    launched=[];stopped=[];timeouts=[]
    class Process:
        def __init__(self,*args,**kwargs):launched.append(self)
        def wait(self,timeout):
            timeouts.append(timeout)
            raise subprocess.TimeoutExpired('candidate',timeout)
        def poll(self):return None
    monkeypatch.setattr(module.subprocess,'Popen',Process)
    monkeypatch.setattr(backend,'_stop_process_tree',lambda process:stopped.append(process))
    from multigpubeamsearch.bayesian_selector import FullStepSelector
    from multigpubeamsearch.forward_work import WorkHistory
    from multigpubeamsearch.calibration_stats import Measurement
    deadline=time.monotonic()+budget
    probe=module.NativePipelineProbe('runner',{},8192,2,tmp_path,
        [tmp_path/'rank0.bin',tmp_path/'rank1.bin'],16,
        deadline=deadline,verify=lambda *args:True)
    def row(name, work):
        return dict(name=name,estimate=dict(service_work_seconds=work))
    # Exposed work is .75 * 120 = 90 steps. A 1/3 chance of saving
    # .1 s gives 3 s gross, above the slowest modeled 6 * .4 = 2.4 s.
    selector=FullStepSelector(8192,3,200,history=WorkHistory(1,1,120))
    samples=[Measurement("baseline",8192,(.1,.2),True,True)]*5
    selector.observe(row("baseline",1.),samples,1.2)
    bid=next(selector.optional([row("other",.5)],samples,deadline))
    with pytest.raises(ValueError,match='timed out'):
        with module.trial_window(probe,bid["trial_seconds"]):
            probe._run({},planning=False)
    assert len(launched)==2 and stopped==launched
    assert 0<timeouts[0]<=window
    assert probe.deadline==deadline


def test_logical_rank_frontiers_preserve_odd_global_width_without_padding():
    from multigpubeamsearch.pipeline_profiles import rank_frontier_counts
    for width,world in ((7,5),(1,8),(1001,2),(65536,1)):
        plans=[dict(GLOBAL_BEAM_WIDTH_EFFECTIVE=width,
            frontier_state_capacity=(width+world-1)//world) for _ in range(world)]
        counts=rank_frontier_counts(plans)
        expected=[sum(i*world//width==r for i in range(width)) for r in range(world)]
        assert counts==expected
        assert sum(counts)==width


@pytest.mark.parametrize('complete', [True, False])
def test_natural_growth_requires_saturated_cohort_without_fixture(tmp_path, monkeypatch, complete):
    import time
    from multigpubeamsearch import pipeline_probe as module
    class Telemetry:
        throttled=False
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def receipt(self):return sampled(2)
    monkeypatch.setattr(module,'CalibrationTelemetry',Telemetry)
    probe=module.NativePipelineProbe('runner',{},8192,2,tmp_path,
        [tmp_path/'missing-0',tmp_path/'missing-1'],16,
        deadline=time.monotonic()+60,verify=lambda *args:True,grow=True)
    def run(*args,**kwargs):
        probe.counter+=1;(tmp_path/str(probe.counter)).mkdir()
        return ['\n'.join([f'calibration_depth={i} rank={rank} parents=4096 depth_sec=1 search_depth={i+7}'
                   for i in range(6 if complete else 2)]+[
                   f'calibration_saturated_steps={6 if complete else 2}']) for rank in range(2)]
    monkeypatch.setattr(probe,'_run',run)
    plans=[dict(GLOBAL_BEAM_WIDTH_EFFECTIVE=8192,frontier_state_capacity=4096)]*2
    if complete:
        assert len(probe.measure({},plans))==5
        probe.telemetry_signature = dict(world_size=2, gpu_uuids=['GPU-0','GPU-other'])
        with pytest.raises(ValueError, match='missing complete GPU telemetry'):
            probe.measure({}, plans)
        monkeypatch.setattr(Telemetry, 'receipt', lambda self: dict(sampled(2), throttled=True))
        with pytest.raises(ValueError, match='thermal or power-brake'):
            probe.measure({}, plans)
        assert (tmp_path / str(probe.counter) / 'gpu-telemetry.json').is_file()
    else:
        with pytest.raises(ValueError,match='saturated frontier'):
            probe.measure({},plans)


def test_natural_growth_launches_bounded_search_without_frontier_file(tmp_path,monkeypatch):
    import time
    from multigpubeamsearch import pipeline_probe as module
    launched=[]
    class Process:
        def __init__(self,command,**kwargs):launched.append((command,kwargs['env']))
        def wait(self,**kwargs):return 0
        def poll(self):return 0
    monkeypatch.setattr(module.subprocess,'Popen',Process)
    probe=module.NativePipelineProbe('runner',{'BEAM_BENCHMARK_FRONTIER_FILE':'stale'},8192,2,tmp_path,
        [tmp_path/'missing-0',tmp_path/'missing-1'],16,
        deadline=time.monotonic()+60,verify=lambda *args:True,grow=True)
    probe._run({},planning=False)
    assert len(launched)==2
    for command,env in launched:
        assert command[2]=='38'
        assert env['BEAM_BENCHMARK_GROW_STEPS']=='6'
        assert 'BEAM_BENCHMARK_FRONTIER_FILE' not in env
