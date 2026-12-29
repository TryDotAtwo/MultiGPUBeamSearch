from types import SimpleNamespace

import pytest

from multigpubeamsearch import pipeline_autotune as module
from multigpubeamsearch.errors import NativeBackendError


def setup_probe(monkeypatch, fail_actual=False, fail_fixture=False):
    calls = []

    class Probe:
        def __init__(self, runner, env, beam, world, directory, fixtures, storage,
                     deadline, verify, grow=False):
            self.beam, self.deadline = beam, deadline

        def admit(self, env):
            calls.append((self.beam, dict(env)))
            if fail_actual and self.beam == 1000000:
                raise ValueError('memory budget')
            return [dict(frontier_state_capacity=self.beam // 2,
                         GLOBAL_BEAM_WIDTH_EFFECTIVE=self.beam)] * 2

        def measure(self, env):
            raise AssertionError('selector stub must not run hardware')

    def fixture(*args, **kwargs):
        if fail_fixture:
            raise ValueError('finite graph cannot fill frontier')
        return {'legal': True}

    def select(micro, baseline, admit, measure, **kwargs):
        env = dict(baseline, BEAM_B_MICRO=str(micro * 2))
        admit(env)
        return dict(environment=env, workload_parents=1000000)

    monkeypatch.setattr(module, 'NativePipelineProbe', Probe)
    monkeypatch.setattr(module, 'write_frontiers', fixture)
    monkeypatch.setattr(module, 'tune_pipeline', select)
    monkeypatch.setattr(module, 'verify_prepared_model', lambda *args: None)
    return calls


def invoke(tmp_path, grow=False):
    options = SimpleNamespace(calibration_pipeline_seconds=600,calibration_full_frontier=True,
                              calibration_frontier_max_states=None,
                              calibration_max_batch=1024)
    runtime = SimpleNamespace(build_metadata={'shape': {'storage_len': 112},
        'frontier_calibration_protocol': 'natural-growth-v1' if grow else 'fixture-v1'})
    return module.tune_downstream(None, None, runtime, options, [0, 1],
        1000000, tmp_path, {}, 'runner',
        {'parent_batch': 1024, 'phase': 'inference_verified'})


def test_exact_measurement_preserves_requested_beam_and_inference(tmp_path, monkeypatch):
    calls = setup_probe(monkeypatch)
    result = invoke(tmp_path)
    assert result['requested_beam_effective'] == 1000000
    assert result['measurement_scope'] == 'full_requested_frontier'
    assert result['environment']['BEAM_B_MICRO'] == '2048'
    assert all(env['BEAM_ENSEMBLE_INFERENCE_MICRO'] == '1024' for _, env in calls)
    # Initial native admission, challenger and final live check.
    assert [beam for beam, _ in calls] == [1000000]*3


@pytest.mark.parametrize('beam',[1024,2_097_152])
@pytest.mark.parametrize('failure',[None,'candidate','baseline'])
def test_full_frontier_rejects_slow_component_proxy_winner(tmp_path,monkeypatch,beam,failure):
    from multigpubeamsearch.calibration_stats import Measurement
    from multigpubeamsearch import component_autotune,beam_geometry,adaptive_profiles
    plan=dict(frontier_state_capacity=beam//2,GLOBAL_BEAM_WIDTH_EFFECTIVE=beam,
        SHARD_COUNT=4,STREAM3_RING_SLOTS=2,STREAM4_ACTIVE_SORT_SLOTS=1,
        STREAM4_BATCH_CANDIDATES=1024,STREAM4_BATCH_ALIGNMENT=1024,gpu_budget_bytes=10**9,
        estimated_required_device_bytes=100)
    class Probe:
        def __init__(self,*args,**kwargs):pass
        def admit(self,env):return [plan]*2
        def measure(self,env,plans):
            if (failure=='candidate' and env.get('marker')=='candidate') or (
                    failure=='baseline' and env.get('marker')=='base'):
                raise ValueError('native calibration timed out')
            seconds=.01 if env.get('marker')=='base' else .03
            return [Measurement('unused',beam,(seconds,seconds),True,True)]*5
    def components(probe,session,plans,baseline,candidates,**kwargs):
        base=dict(baseline,marker='base');candidate=dict(baseline,marker='candidate')
        return dict(selection='candidate',environment=candidate,
            tested=[dict(name='baseline',plans=plans,environment=base,estimate={'downstream_service_work_seconds':2}),
                    dict(name='candidate',plans=plans,environment=candidate,estimate={'downstream_service_work_seconds':1})])
    monkeypatch.setattr(module,'NativePipelineProbe',Probe)
    monkeypatch.setattr(module,'verify_prepared_model',lambda *a:None)
    monkeypatch.setattr(module,'write_frontiers',lambda *a,**kw:{'legal':True})
    monkeypatch.setattr(component_autotune,'tune_components',components)
    monkeypatch.setattr(beam_geometry,'memory_shortlist',lambda *a,**kw:[])
    monkeypatch.setattr(adaptive_profiles,'context',lambda *a:{})
    monkeypatch.setattr(adaptive_profiles,'proposals',lambda *a,**kw:([],{}))
    def run():return module.tune_downstream(SimpleNamespace(move_count=3),SimpleNamespace(backend='ensemble'),
        SimpleNamespace(build_metadata={'shape':{'storage_len':32},'component_calibration_protocol':'exact-capacity-v1'}),
        SimpleNamespace(calibration_pipeline_seconds=600,calibration_full_frontier=True,
            calibration_frontier_max_states=None,calibration_max_batch=256),[0,1],beam,tmp_path,{},'runner',
        {'parent_batch':256,'phase':'inference_verified','estimate':{'low':1e-8,'median':1e-8}})
    if failure=='baseline':
        with pytest.raises(ValueError,match='timed out'):run()
        return
    result=run()
    assert result['selection']=='baseline'
    assert result['environment']['marker']=='base'
    assert result['estimate']['profile']=='baseline'
    assert len(result['full_comparison_measurements'])==(5 if failure else 10)
    if not failure:
        assert result['adaptive_search']['rounds']==[]
        assert result['adaptive_search']['stop_reason']=='no_statistically_separated_gain'
    if failure:
        assert result['pipeline_verified'] is True
        assert result['full_grid_complete'] is False
        assert result['adaptive_search']['search_complete'] is False
        assert result['full_tested']==['baseline']
        assert result['adaptive_search']['coarse_full_rejected'][0]['name']=='candidate'


def test_real_beam_admission_failure_cannot_be_hidden_by_small_fixture(tmp_path, monkeypatch):
    calls = setup_probe(monkeypatch, fail_actual=True)
    with pytest.raises(NativeBackendError, match='requested beam'):
        invoke(tmp_path)
    assert [beam for beam, _ in calls] == [1000000]


def test_finite_graph_declines_calibration_without_claiming_verification(tmp_path, monkeypatch):
    setup_probe(monkeypatch, fail_fixture=True)
    result = invoke(tmp_path)
    assert result['phase'] == 'not_measured'
    assert result['pipeline_verified'] is False
    assert 'environment' not in result


def test_native_scalar_inference_parent_batch_maps_to_child_row_budget(tmp_path, monkeypatch):
    calls=setup_probe(monkeypatch)
    def select(micro, baseline, **kwargs):
        assert micro==256 and kwargs['tune_outer'] is False
        assert baseline['BEAM_B_MICRO']=='768'
        return dict(environment=baseline,workload_parents=1000000)
    monkeypatch.setattr(module,'tune_pipeline',select)
    options=SimpleNamespace(calibration_pipeline_seconds=600,calibration_full_frontier=True,
        calibration_frontier_max_states=None,calibration_max_batch=1024)
    runtime=SimpleNamespace(build_metadata={'shape':{'storage_len':16}})
    result=module.tune_downstream(SimpleNamespace(move_count=3),
        SimpleNamespace(backend='mlp',manifest={'output_dim':1}),runtime,options,
        [0,1],1000000,tmp_path,{},'runner',
        {'parent_batch':256,'phase':'inference_verified','estimate':{'low':1e-8,'median':1e-8}})
    assert result['environment']['BEAM_B_MICRO']=='768'
    assert all(env['BEAM_ENSEMBLE_INFERENCE_MICRO']=='256' for _,env in calls)

def test_full_refinement_uses_measured_winner_and_stops(tmp_path,monkeypatch):
    from multigpubeamsearch import component_autotune,adaptive_profiles,pipeline_cache
    from multigpubeamsearch.calibration_stats import Measurement
    centers=[];measured=[]
    plan=dict(frontier_state_capacity=4097,GLOBAL_BEAM_WIDTH_EFFECTIVE=4097,
        SHARD_COUNT=4,STREAM3_RING_SLOTS=2,STREAM4_ACTIVE_SORT_SLOTS=1,
        STREAM4_BATCH_CANDIDATES=1024,STREAM4_BATCH_ALIGNMENT=1024,
        gpu_budget_bytes=10**9,estimated_required_device_bytes=100,WORLD_SIZE=1)
    class Probe:
        def __init__(self,*args,**kw):self.deadline=kw['deadline']
        def admit(self,env):return [dict(plan)]
        def measure_components(self,*a,**kw):return [{}]
        def measure(self,env,plans):
            batch=int(env['BEAM_STREAM4_BATCH_CANDIDATES']);measured.append(batch)
            return [Measurement('x',4097,({1024:10,2048:8,3072:6,4096:6.01}[batch],),True,True)]*5
    def components(probe,session,plans,baseline,candidates,**kw):
        env=dict(baseline,BEAM_STREAM4_BATCH_CANDIDATES='2048')
        rows=[dict(name='baseline',environment=baseline,plans=plans,estimate={'downstream_service_work_seconds':2}),
              dict(name='coarse',environment=env,plans=plans,estimate={'downstream_service_work_seconds':1})]
        return dict(tested=rows)
    def neighbors(shape,env,context,**kw):
        centers.append(int(env['BEAM_STREAM4_BATCH_CANDIDATES']))
        value=centers[-1]+1024
        return [('batch',dict(env,BEAM_STREAM4_BATCH_CANDIDATES=str(value)))],{}
    monkeypatch.setattr(module,'NativePipelineProbe',Probe)
    monkeypatch.setattr(module,'verify_prepared_model',lambda *a:None)
    monkeypatch.setattr(module,'write_frontiers',lambda *a,**kw:{'legal':True})
    monkeypatch.setattr(component_autotune,'tune_components',components)
    monkeypatch.setattr(component_autotune,'service_envelope',lambda *a,**kw:{'downstream_service_work_seconds':1})
    monkeypatch.setattr(adaptive_profiles,'context',lambda *a:{})
    monkeypatch.setattr(adaptive_profiles,'proposals',neighbors)
    monkeypatch.setattr(pipeline_cache,'cache_identity',lambda *a,**kw:None)
    result=module.tune_downstream(SimpleNamespace(move_count=3),SimpleNamespace(backend='ensemble'),
        SimpleNamespace(build_metadata={'shape':{'storage_len':32},'component_calibration_protocol':'exact-capacity-v1'}),
        SimpleNamespace(calibration_pipeline_seconds=600,calibration_full_frontier=True,
            calibration_frontier_max_states=None,calibration_max_batch=256),[0],4097,tmp_path,{},'runner',
        {'parent_batch':256,'phase':'inference_verified','estimate':{'low':.001,'median':.001}})
    assert centers==[2048,3072]
    assert measured==[1024,2048,3072,4096]
    assert result['environment']['BEAM_STREAM4_BATCH_CANDIDATES']=='3072'
    assert result['adaptive_search']['stop_reason']=='no_statistically_separated_gain'
    assert len(result['full_tested'])==4


def test_cached_full_profile_is_reused_before_expensive_verification_budget(tmp_path,monkeypatch):
    from multigpubeamsearch import pipeline_cache,adaptive_profiles,working_capacity
    setup_probe(monkeypatch)
    cached=dict(phase='pipeline_measured',cache_hit=True)
    monkeypatch.setattr(pipeline_cache,'cache_identity',lambda *a,**kw:{})
    monkeypatch.setattr(pipeline_cache,'cache_path',lambda *a:tmp_path/'cached.json')
    def cache_hit(path, identity, admit):
        cached['environment'] = {}
        cached['current_rank_plans'] = admit(cached['environment'])
        return cached
    monkeypatch.setattr(pipeline_cache,'read_profile',cache_hit)
    monkeypatch.setattr(adaptive_profiles,'context',lambda *a:{})
    def forbidden(*a,**kw):raise AssertionError('cache hit must not budget or rerun full verification')
    monkeypatch.setattr(working_capacity,'verification_cost',forbidden)
    options=SimpleNamespace(cache_dir=tmp_path,calibration_pipeline_seconds=1,calibration_full_frontier=True)
    runtime=SimpleNamespace(build_metadata={'shape':{'storage_len':16},'component_calibration_protocol':'exact-capacity-v1'})
    result=module.tune_downstream(SimpleNamespace(move_count=3),SimpleNamespace(backend='ensemble'),
        runtime,options,[0,1],1000000,tmp_path,{},'runner',{'parent_batch':256,'phase':'inference_verified'})
    assert result is cached


def test_natural_growth_tuner_never_builds_python_frontier(tmp_path,monkeypatch):
    setup_probe(monkeypatch)
    def forbidden(*args,**kwargs):raise AssertionError('Python frontier generation forbidden')
    monkeypatch.setattr(module,'write_frontiers',forbidden)
    result=invoke(tmp_path,grow=True)
    assert result['fixture']['kind']=='native-natural-growth-v1'
    assert result['requested_beam_effective']==1000000


@pytest.mark.parametrize('exact', [True,False])
def test_no_component_timing_or_cache_publication_without_exposed_work(tmp_path,monkeypatch,exact):
    from multigpubeamsearch import pipeline_cache, adaptive_profiles, shared_profiles, component_autotune
    calls=setup_probe(monkeypatch)
    def plans(self, env):
        calls.append(self.beam)
        return [dict(GLOBAL_BEAM_WIDTH_EFFECTIVE=self.beam,B_MICRO=256,
            STREAM3_RING_SLOTS=3,SHARD_COUNT=5,STREAM4_BATCH_CANDIDATES=8192,
            STREAM4_ACTIVE_SORT_SLOTS=2,STREAM4_BATCH_ALIGNMENT=1024)]*2
    def forbidden(*args,**kw):
        raise AssertionError("no optional measurements or unmeasured profile writes")
    monkeypatch.setattr(module.NativePipelineProbe,'admit',plans)
    monkeypatch.setattr(pipeline_cache,'cache_identity',lambda *a,**kw:None)
    monkeypatch.setattr(shared_profiles,'lookup',forbidden)
    monkeypatch.setattr(module,'write_frontiers',forbidden)
    monkeypatch.setattr(module,'tune_pipeline',forbidden)
    monkeypatch.setattr(pipeline_cache,'write_profile',forbidden)
    monkeypatch.setattr(component_autotune,'tune_components',forbidden)
    monkeypatch.setattr(adaptive_profiles,'context',lambda *a:{})
    result=module.tune_downstream(SimpleNamespace(move_count=3),SimpleNamespace(backend='ensemble'),
        SimpleNamespace(build_metadata={'shape':{'storage_len':32},
            'component_calibration_protocol':'exact-capacity-v1' if exact else None}),
        SimpleNamespace(calibration_pipeline_seconds=60,calibration_full_frontier=False),
        [0,1],1000000,tmp_path,{},'runner',{'parent_batch':256,'phase':'inference_verified'},
        forward_depth_limit=30)
    assert calls==[1000000] and result['phase']=='admitted_control'
    assert not result['pipeline_verified'] and not result['search_complete']
    assert result['adaptive_search']['stop_reason']=='unknown_remaining_work'
    assert result['environment']['BEAM_STREAM3_RING_SLOTS']=='3'


@pytest.mark.parametrize("layers, step, expected, stop", [
    (4, .50, [], "insufficient_exposed_step_time"),
    (4, 1., [], "no_profitable_component_control"),
    (100, 1., [8], "component_control_timeout"),
    (100, 1., [8, 16], None),
])
def test_ordinary_search_prices_the_first_component_and_its_followup(
        tmp_path, monkeypatch, layers, step, expected, stop):
    from multigpubeamsearch import adaptive_profiles, forward_work, pipeline_cache, shared_profiles

    setup_probe(monkeypatch)
    calls = []
    key = "BEAM_STREAM4_BATCH_CANDIDATES"

    def admit(self, env):
        return [dict(WORLD_SIZE=2, LOCAL_RANK=i, GLOBAL_BEAM_WIDTH_EFFECTIVE=self.beam,
                     frontier_state_capacity=17, B_MICRO=8, SHARD_COUNT=2,
                     SHARD_CAPACITY_CANDIDATES=64, STREAM3_RING_SLOTS=1,
                     STREAM4_BATCH_CANDIDATES=int(env.get(key, 8)),
                     STREAM4_ACTIVE_SORT_SLOTS=1, STREAM4_BATCH_ALIGNMENT=8)
                for i in range(2)]

    def measure(self, env, plans, *, move_count):
        calls.append(int(env[key]))
        if stop == "component_control_timeout":
            raise TimeoutError
        return [dict(outer_candidates=24, shard_capacity=64, sort_jobs_concurrent=1,
                     component_sample_protocol="observed-range-v1",
                     stream3_seconds=[.001]*2, stream4_group_seconds=[.1]*2,
                     union_seconds=[.01]*2, transport=[dict(items=24, seconds=[.001]*2)])
                for _ in plans]

    monkeypatch.setattr(module.NativePipelineProbe, "admit", admit)
    monkeypatch.setattr(module.NativePipelineProbe, "measure_components", measure, raising=False)
    monkeypatch.setattr(adaptive_profiles, "context", lambda *a: {})
    monkeypatch.setattr(adaptive_profiles, "proposals", lambda shape, base, context, **kw:
                        ([("wider", dict(base, **{key: "16"}))], {}))
    monkeypatch.setattr(pipeline_cache, "cache_identity", lambda *a, **kw: None)
    monkeypatch.setattr(shared_profiles, "lookup", lambda *a: None)

    contract = SimpleNamespace(graph_hash="fixture", move_count=3, start=(0, 1))
    model = SimpleNamespace(backend="ensemble", artifact_hash="model")
    runtime = SimpleNamespace(build_metadata=dict(shape=dict(storage_len=16),
        component_calibration_protocol="exact-capacity-v1"))
    options = SimpleNamespace(cache_dir=tmp_path, calibration_pipeline_seconds=60,
        calibration_full_frontier=False, solution_mode="first", collect_extra_depths=0,
        max_collected_solutions=1, touch_bfs_radius=0, touch_bfs_max_entries=1)
    inference = dict(parent_batch=8, estimate=dict(median=.01), cache_hit=True,
        signature=dict(probe_parents=16, world_size=2),
        records=[dict(batch=8, device=rank, parents=16, seconds=[.32]*7, executor="native_cuda_graph")
                 for rank in (1, 0)])
    args = (contract, model, runtime, options, [0, 1], 33)
    work = forward_work.workload(*args, 104, {}, signature=inference["signature"])
    assert work.record(layers, 100, layer_seconds=(step,)*layers, admission_seconds=.2)
    session = SimpleNamespace(supports_components=True, component_sample_protocol="observed-range-v1",
                              startup_seconds=.1, set_deadline=lambda t: None, close=lambda: None)
    result = module.tune_downstream(*args, tmp_path, {}, "runner", inference,
                                    forward_depth_limit=104, prior_work=work.read(), planning_session=session)
    receipt = result["adaptive_search"]["component_purchase"]
    # 17 parents need three replays, versus two in the 16-parent cohort.
    assert receipt["opening"]["frozen_forecast_seconds"] == pytest.approx(.48)
    assert calls == expected
    if stop:
        assert result["phase"] == "admitted_control" and receipt["stop_reason"] == stop
    else:
        assert result["selection"] == "coarse-wider"
        assert receipt["service_to_wall_scale"] == pytest.approx(.52 / .826)


def test_native_growth_uses_the_callers_horizon_or_isolated_copy_slots(tmp_path):
    """Drive the installed launcher past both old caps on a slow cyclic action."""
    import os
    import time
    import sys
    from multigpubeamsearch.pipeline_probe import (
        NativePipelineProbe, natural_growth, parse_depths, FULL_STEP_REPEATS)
    runner = tmp_path / 'cyclic'
    runner.write_text(f'#!{sys.executable}\n' + """
import os, sys
_, depth, beam, _, rank = map(int, sys.argv[1:])
goal = int(os.environ['BEAM_BENCHMARK_GROW_STEPS'])
slots = 'BEAM_BENCHMARK_GROW_DEPTH_V2' in os.environ
if slots:
    assert not any(k in os.environ for k in (
        'BEAM_SESSION_DIR', 'BEAM_RANK_STATUS_DIR', 'BEAM_CALIBRATION_PLAN_SESSION'))
    print('calibration_history=copy_slots')
print(f'depth_limit={depth}')
states, count = {0}, 0
for d in range(depth):
    children = sorted({(x + move) % 151 for x in states for move in (-1, 1)})[:beam]
    if len(states) == beam:
        print(f'calibration_depth={count} rank={rank} parents={beam} depth_sec=1 search_depth={d} next_frontier_size={len(children)}')
        count += 1
        if count == goal:
            break
    states = children
print(f'calibration_saturated_steps={count}')
""")
    runner.chmod(0o700)
    metadata = dict(frontier_calibration_protocol='natural-growth-v1',
                    growth_depth_protocol='caller-or-copy-slots-v2')
    for horizon in (74, None):
        grow = natural_growth(metadata, horizon)
        env = dict(os.environ, BEAM_BENCHMARK_GROW_DEPTH_V2='stale',
                   BEAM_SESSION_DIR='stale', BEAM_RANK_STATUS_DIR='stale',
                   BEAM_CALIBRATION_PLAN_SESSION='stale')
        probe = NativePipelineProbe(runner, env, 75, 1, tmp_path / str(horizon),
            [tmp_path / 'unused'], 16, deadline=time.monotonic()+30, verify=lambda *_:True, grow=grow)
        text, = probe._run({}, planning=False)
        assert probe.repeats == 3
        assert len(parse_depths(text, 75, probe.repeats)) == probe.repeats
        assert 'search_depth=74 ' in text
        assert ('calibration_history=copy_slots' in text) == (horizon is None)
        expected = 2**32-1 if horizon is None else horizon + probe.repeats
        assert f'depth_limit={expected}' in text.splitlines()
    legacy = natural_growth(dict(frontier_calibration_protocol='natural-growth-v1'), 74)
    assert legacy.depth(FULL_STEP_REPEATS) == 64 and not legacy.copy_slots
