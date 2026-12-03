import os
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
    options = SimpleNamespace(calibration_pipeline_seconds=600,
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
    assert [beam for beam, _ in calls] == [1000000]*4


@pytest.mark.parametrize('beam',[1024,2_097_152])
@pytest.mark.parametrize('failure',[None,'candidate','baseline'])
def test_full_frontier_rejects_slow_component_proxy_winner(tmp_path,monkeypatch,beam,failure):
    check_full_frontier(tmp_path,monkeypatch,beam,failure)


def test_installed_full_frontier_uses_rust_profile_shortlist(tmp_path, monkeypatch):
    from multigpubeamsearch import adaptive_profiles, component_autotune, profile_heuristics
    from multigpubeamsearch.calibration_session import _rust_probe_runtime

    native = _rust_probe_runtime()
    selector = getattr(native, 'shortlist_profiles', None)
    component_selector = getattr(native, 'select_public_component_candidates', None)
    if not all(map(callable, (selector, component_selector))):
        if os.environ.get('REQUIRE_RUST_PROFILE_SHORTLIST'):
            pytest.fail('installed wheel lacks Rust profile shortlist')
        pytest.skip('installed Rust profile selector required')

    def unexpected_fallback(*args):
        pytest.fail('public calibration used the Python shortlist')

    monkeypatch.setattr(adaptive_profiles, '_python_shortlist', unexpected_fallback)
    cases = []

    def examine_candidates(factory, plan, baseline):
        proposals = [
            ('bulk', dict(baseline)),
            ('outer-small', dict(baseline, BEAM_STREAM4_BATCH_CANDIDATES='1')),
            ('outer-first', dict(baseline)),
            ('outer-later', dict(baseline)),
            ('shards-8', dict(baseline)),
            ('staging-4', dict(baseline)),
            ('lanes-2', dict(baseline)),
        ]
        admitted = dict(plan, B_MICRO=int(baseline['BEAM_B_MICRO']))
        monkeypatch.setattr(adaptive_profiles, 'proposals', lambda *args, **kw: (proposals, {}))
        for inference, downstream, sort, regime, first in (
                (10.0, .05, .03, 'inference_dominated', 'outer-first'),
                (1.0, 2.0, 1.8, 'sort_pressure', 'bulk'),
                (1.0, 2.0, 0.1, 'transport_or_mixed', 'outer-first'),
                (float('nan'), 2.0, 1.8, 'unknown', 'outer-first')):
            pressure = {'inference_seconds': inference, 'downstream_service_work_seconds': downstream,
                        'stream4_seconds': sort}
            monkeypatch.setattr(component_autotune, 'service_envelope', lambda *a, **kw: pressure)
            with monkeypatch.context() as legacy:
                legacy.delattr(native, 'select_public_component_candidates')
                expected, trace = profile_heuristics.narrow(
                    proposals, baseline, pressure, plan=admitted, moves=3)
            assert trace['regime'] == regime and expected[0][0] == first
            with monkeypatch.context() as active:
                active.setattr(profile_heuristics, '_narrow_python', unexpected_fallback)
                actual = factory([], admitted, {})
                assert profile_heuristics.narrow(
                    proposals, baseline, pressure, plan=admitted, moves=3) == (expected, trace)
            assert actual == [('coarse-' + name, env) for name, env in expected]
            cases.append(regime)

    check_full_frontier(tmp_path, monkeypatch, 1024, None, pareto_ties=True,
                        examine_candidates=examine_candidates)
    assert cases == ['inference_dominated', 'sort_pressure', 'transport_or_mixed', 'unknown']


def test_installed_full_frontier_uses_rust_calibration_statistics(tmp_path, monkeypatch):
    from dataclasses import asdict, replace
    from multigpubeamsearch import calibration_session, calibration_stats as stats

    native = calibration_session._rust_probe_runtime()
    if not all(callable(getattr(native, operation, None))
               for operation in ('estimate_public_profile', 'select_public_profile')):
        if os.environ.get('REQUIRE_RUST_PUBLIC_CALIBRATION_STATS'):
            pytest.fail('installed wheel lacks Rust calibration statistics')
        pytest.skip('installed Rust calibration statistics required')

    beam = 1024
    def measurements(profile, timings, throttled=False):
        return [stats.Measurement(profile, beam, (0.25, seconds), True, True, throttled)
                for seconds in timings]

    # Near the 97.5% boundary, resampling the same timings in a different
    # input order can change the interval. Keep a seed-sensitive cohort.
    timings = [0.97 if i in (1, 4, 8, 13) else 0.96 for i in range(15)]
    for offset in range(len(timings)):
        faster = measurements('z_first', timings[offset:] + timings[:offset])
        expected_estimate = stats._estimate_python('z_first', faster)
        other_seed = stats._estimate_python('z_first', faster, seed=1)
        if expected_estimate.high != other_seed.high:
            break
    else:
        pytest.fail('bootstrap fixture does not distinguish seed 0')

    baseline = measurements('baseline', [1.0] * 15)
    throttled = measurements('second_tradeoff', [0.75] * 15, throttled=True)
    samples = baseline + faster + throttled
    expected, rejected = stats._select_python(samples, baseline='baseline')
    component = stats._select_python(samples, baseline='baseline', min_improvement=0.05)
    assert expected == expected_estimate
    assert component[0].profile == 'baseline'
    assert list(component[1]) == ['second_tradeoff', 'z_first']
    broken = [replace(row, throttled=True) for row in baseline]
    with pytest.raises(ValueError) as python_failure:
        stats._select_python(broken + faster + throttled, baseline='baseline')

    def reject_fallback(*args, **kwargs):
        pytest.fail('standard calibration statistics fell back to Python')

    def run(name, base_rows):
        directory = tmp_path / name
        directory.mkdir()
        probe, measured = setup_full_frontier(directory, monkeypatch, beam, None,
            statistics_rows={'base': base_rows, 'z_first': faster, 'second_tradeoff': throttled})
        result = probe()
        assert measured == ['base', 'z_first', 'second_tradeoff']
        return result

    with monkeypatch.context() as fallback:
        fallback.setattr(calibration_session, '_rust_probe_runtime', lambda: None)
        legacy = run('compatibility', baseline)

    monkeypatch.setattr(stats, '_select_python', reject_fallback)
    monkeypatch.setattr(stats, '_estimate_python', reject_fallback)
    result = run('rust', baseline)
    for key in ('estimate', 'environment', 'full_comparison_rejections',
                'full_comparison_measurements', 'full_tested', 'adaptive_search'):
        assert result[key] == legacy[key], key
    assert result['estimate'] == asdict(expected)
    assert result['full_comparison_rejections'] == rejected
    assert stats.estimate('z_first', samples) == expected_estimate
    selected, rejection_order = stats.select(samples, baseline='baseline', min_improvement=0.05)
    assert selected == component[0]
    assert list(rejection_order.items()) == list(component[1].items())
    with pytest.raises(ValueError) as native_failure:
        run('rust-baseline-error', broken)
    assert str(native_failure.value) == str(python_failure.value)


def test_installed_public_component_costs_preserve_retry_and_selection(monkeypatch, tmp_path):
    from multigpubeamsearch import component_autotune, plan_session
    from multigpubeamsearch.errors import NativeUnavailable
    from multigpubeamsearch.rust_control import extension

    try:
        native = extension()
    except NativeUnavailable:
        native = None
    evaluate = getattr(native, "evaluate_public_component_costs", None)
    driver = getattr(native, "run_public_component_trials", None)
    if evaluate is None or driver is None:
        if os.environ.get("REQUIRE_RUST_PUBLIC_CALIBRATION_STATS") == "1":
            pytest.fail("installed wheel lacks the Rust component calibration driver")
        pytest.skip("requires the installed Rust component calibration driver")

    native_calls = []
    driver_calls = []
    inside_driver = False

    def observe_driver(*args):
        nonlocal inside_driver
        driver_calls.append(args[0])
        inside_driver = True
        try:
            return driver(*args)
        finally:
            inside_driver = False

    monkeypatch.setattr(native, "run_public_component_trials", observe_driver)

    def observe(rows, plan, moves, inference_seconds, include_repeats):
        native_calls.append(include_repeats)
        return evaluate(rows, plan, moves, inference_seconds, include_repeats)

    monkeypatch.setattr(native, "evaluate_public_component_costs", observe)
    plan = dict(
        frontier_state_capacity=1000, GLOBAL_BEAM_WIDTH_EFFECTIVE=2999,
        WORLD_SIZE=3, SHARD_COUNT=1, SHARD_CAPACITY_CANDIDATES=4000,
        STREAM4_BATCH_CANDIDATES=500, STREAM4_BATCH_ALIGNMENT=1,
        STREAM4_ACTIVE_SORT_SLOTS=1, STREAM3_RING_SLOTS=2, B_MICRO=500,
    )
    baseline = dict(
        BEAM_B_MICRO="500", BEAM_STREAM3_RING_SLOTS="2",
        BEAM_STREAM4_BATCH_CANDIDATES="500", BEAM_STREAM4_ACTIVE_SORT_SLOTS="1",
    )
    bulk = dict(baseline, BEAM_STREAM4_BATCH_CANDIDATES="1000")

    events = []
    expect_driver = True

    class Planner:
        def __init__(self, runner, environment, world, directory, *, deadline):
            assert world == 3 and directory == tmp_path / "service-plans"
            assert inside_driver == expect_driver

        def __enter__(self):
            events.append("planner-open")
            return self

        def __exit__(self, *_):
            events.append("planner-close")

        def admit(self, beam, environment):
            assert beam == 2999 and inside_driver == expect_driver
            flush = int(environment["BEAM_STREAM4_BATCH_CANDIDATES"])
            events.append(("admit", flush))
            if flush == 800:
                raise ValueError("not enough native workspace")
            return [dict(plan, STREAM4_BATCH_CANDIDATES=flush,
                         GLOBAL_BEAM_WIDTH_EFFECTIVE=2998 if flush == 750 else beam)
                    for _ in range(3)]

    monkeypatch.setattr(plan_session, "NativePlanSession", Planner)

    class Probe:
        deadline = float("inf")
        beam = 2999
        runner = "fixture"
        environment = {}
        world = 3
        directory = tmp_path

        def __init__(self, expire):
            self.measured = []
            self.expire = expire

        def measure_components(self, environment, plans, *, move_count):
            assert move_count == 1 and len(plans) == 3
            assert inside_driver == expect_driver
            flush = int(environment["BEAM_STREAM4_BATCH_CANDIDATES"])
            events.append(("measure", flush))
            self.measured.append(flush)
            if self.expire and flush == 1000:
                self.deadline = 0
            seconds = [0.5, 0.5, 2.5, 5.0, 5.0] if len(self.measured) == 1 else [0.5] * 5
            # The NCCL probe divides the outer count into equal per-rank
            # volumes. With three ranks, 1000 candidates gives 999 items.
            return [dict(
                rank=rank, component_calibration=True, correctness_passed=True,
                full_step_verified=False, outer_candidates=1000, shard_capacity=4000,
                sort_jobs_concurrent=1, stream3_seconds=[0.003 * scale] * 5,
                stream4_group_seconds=[0.3 * scale] * 5, union_seconds=[0.01 * scale] * 5,
                transport=[dict(items=249, seconds=[0.25 * scale] * 5),
                           dict(items=999, seconds=[value * scale for value in seconds])],
            ) for rank, scale in enumerate((0.75, 0.875, 1.0))]

    def run(*, expire=False):
        events.clear()
        probe = Probe(expire)
        coarse_estimates = []

        def candidate_factory(rows, admitted, _):
            assert inside_driver == expect_driver
            events.append("propose")
            coarse_estimates.append(component_autotune.service_envelope(
                rows, admitted, moves=1, inference_seconds=0.0001, parent_batch=500))
            return [
                ("narrow", dict(baseline, BEAM_STREAM4_BATCH_CANDIDATES="750")),
                ("rejected", dict(baseline, BEAM_STREAM4_BATCH_CANDIDATES="800")),
                ("bulk", bulk),
            ]

        def tune():
            return component_autotune.tune_components(
                probe, None, [plan] * 3, baseline, [], moves=1,
                inference={"estimate": {"median": 0.0001}, "parent_batch": 500},
                candidate_factory=candidate_factory,
            )

        expected_events = [("measure", 500), "propose", "planner-open", ("admit", 750),
                           ("admit", 800), ("admit", 1000), "planner-close",
                           ("measure", 1000)]
        if expire:
            with pytest.raises(ValueError, match="retry skipped because calibration budget expired") as caught:
                tune()
            assert str(caught.value.__cause__) == "unstable timing samples"
            assert events == expected_events
            return None

        result = tune()
        assert events == expected_events + [("measure", 500)]
        assert probe.measured == [500, 1000, 500]
        assert [row["name"] for row in result["tested"]] == ["baseline", "rejected", "bulk"]
        assert result["tested"][1]["rejected"] == "not enough native workspace"
        assert result["baseline_retry"]["status"] == "recovered"
        assert result["baseline_retry"]["attempts"] == 1
        assert result["requested_beam_effective"] == 2999
        assert result["selection"] == "bulk"
        estimates = {row["name"]: row["estimate"] for row in result["tested"] if "estimate" in row}
        assert estimates["baseline"]["service_envelope_seconds"] == pytest.approx(1.01)
        assert estimates["bulk"]["service_envelope_seconds"] == pytest.approx(1.01)
        assert estimates["baseline"]["downstream_service_work_seconds"] == pytest.approx(1.613)
        assert estimates["bulk"]["downstream_service_work_seconds"] == pytest.approx(1.313)
        assert estimates["bulk"]["inference_seconds"] == pytest.approx(0.3)
        return result, coarse_estimates

    compiled = run()
    assert native_calls == [True, False, True, True]
    run(expire=True)
    assert driver_calls == [2999, 2999]
    expect_driver = False
    monkeypatch.delattr(native, "run_public_component_trials")
    monkeypatch.delattr(native, "evaluate_public_component_costs")
    assert run() == compiled
    run(expire=True)


def setup_full_frontier(tmp_path,monkeypatch,beam,failure,*,pareto_ties=False,
                        statistics_rows=None, examine_candidates=None):
    from multigpubeamsearch.calibration_stats import Measurement
    from multigpubeamsearch import component_autotune,beam_geometry,adaptive_profiles
    plan=dict(frontier_state_capacity=beam//2,GLOBAL_BEAM_WIDTH_EFFECTIVE=beam,
        SHARD_COUNT=4,STREAM3_RING_SLOTS=2,STREAM4_ACTIVE_SORT_SLOTS=1,
        STREAM4_BATCH_CANDIDATES=1024,STREAM4_BATCH_ALIGNMENT=1024,gpu_budget_bytes=10**9,
        estimated_required_device_bytes=100)
    measured = []

    class Probe:
        def __init__(self,*args,**kwargs):pass
        def admit(self,env):return [plan]*2
        def measure(self,env,plans):
            measured.append(env.get('marker'))
            if statistics_rows is not None:
                return statistics_rows[env['marker']]
            if (failure=='candidate' and env.get('marker')=='candidate') or (
                    failure=='baseline' and env.get('marker')=='base'):
                raise ValueError('native calibration timed out')
            seconds=.01 if env.get('marker')=='base' else .03
            return [Measurement('unused',beam,(seconds,seconds),True,True)]*5
    def components(probe,session,plans,baseline,candidates,**kwargs):
        if examine_candidates is not None:
            examine_candidates(kwargs['candidate_factory'], plans[0], baseline)
        base=dict(baseline,marker='base');candidate=dict(baseline,marker='candidate')
        tested = [dict(name='baseline', plans=plans, environment=base,
                       estimate={'downstream_service_work_seconds': 2.0})]
        if pareto_ties or statistics_rows is not None:
            def trial(name, work, memory):
                rank_plans = [dict(plan, estimated_required_device_bytes=1),
                              dict(plan, estimated_required_device_bytes=memory)]
                return dict(name=name, plans=rank_plans, environment=dict(baseline, marker=name),
                            estimate={'downstream_service_work_seconds': work})

            first = trial('z_first', 0.1, 90)
            tested.extend([first, dict(first)])
            if pareto_ties:
                tested.append(trial('a_equal', 0.1, 90))
            tested.extend([trial('dominated', 0.15, 100), trial('second_tradeoff', 0.2, 70),
                           trial('cheap_memory', 0.3, 40), dict(name='rejected', rejected='capacity')])
        tested.append(dict(name='candidate', plans=plans, environment=candidate,
                           estimate={'downstream_service_work_seconds': 1.0}))
        return dict(selection='candidate', environment=candidate, tested=tested)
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
    return run, measured


def check_full_frontier(tmp_path,monkeypatch,beam,failure,*,pareto_ties=False,
                        examine_candidates=None):
    run, measured = setup_full_frontier(tmp_path, monkeypatch, beam, failure,
        pareto_ties=pareto_ties, examine_candidates=examine_candidates)
    if failure=='baseline':
        with pytest.raises(ValueError,match='timed out'):run()
        return
    result=run()
    assert result['selection']=='baseline'
    assert result['environment']['marker']=='base'
    assert result['estimate']['profile']=='baseline'
    if pareto_ties:
        expected = ['baseline', 'z_first', 'a_equal']
        assert result['adaptive_search']['coarse_full_candidates'] == expected
        assert result['full_tested'] == expected
        assert measured == ['base', 'z_first', 'a_equal']
        assert len(result['full_comparison_measurements']) == 15
    else:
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
    options=SimpleNamespace(calibration_pipeline_seconds=600,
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
    from multigpubeamsearch.calibration_session import _rust_probe_runtime
    from multigpubeamsearch.calibration_stats import Measurement

    native = _rust_probe_runtime()
    refine = getattr(native, 'refine_public_full_frontier', None)
    if os.environ.get('REQUIRE_RUST_PUBLIC_CALIBRATION_STATS'):
        assert callable(refine), 'installed wheel lacks the Rust full-frontier controller'
    dispatched = []
    if callable(refine):
        def observe(samples, prior_stop, max_rounds, round):
            def observed_round(index, winner):
                dispatched.append((index, winner))
                return round(index, winner)
            return refine(samples, prior_stop, max_rounds, observed_round)
        monkeypatch.setattr(native, 'refine_public_full_frontier', observe)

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
            return [Measurement('x',4097,({1024:10.0,2048:8.0,3072:6.0,4096:6.01}[batch],),True,True)]*5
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
    def execute(path):
        centers.clear()
        measured.clear()
        path.mkdir()
        result=module.tune_downstream(SimpleNamespace(move_count=3),SimpleNamespace(backend='ensemble'),
            SimpleNamespace(build_metadata={'shape':{'storage_len':32},'component_calibration_protocol':'exact-capacity-v1'}),
            SimpleNamespace(calibration_pipeline_seconds=600,calibration_full_frontier=True,
                calibration_frontier_max_states=None,calibration_max_batch=256),[0],4097,path,{},'runner',
            {'parent_batch':256,'phase':'inference_verified','estimate':{'low':.001,'median':.001}})
        assert centers==[2048,3072]
        assert measured==[1024,2048,3072,4096]
        assert result['environment']['BEAM_STREAM4_BATCH_CANDIDATES']=='3072'
        assert result['adaptive_search']['stop_reason']=='no_statistically_separated_gain'
        assert len(result['full_tested'])==4
        return result

    result = execute(tmp_path / 'installed')
    if callable(refine):
        assert dispatched == [(0, 'coarse'), (1, 'fine-1-batch')]
        with monkeypatch.context() as legacy:
            legacy.delattr(native, 'refine_public_full_frontier')
            compared = execute(tmp_path / 'older-wheel')
        assert result == compared
        assert dispatched == [(0, 'coarse'), (1, 'fine-1-batch')]


def test_cached_full_profile_is_reused_before_expensive_verification_budget(tmp_path,monkeypatch):
    from multigpubeamsearch import pipeline_cache,adaptive_profiles,working_capacity
    setup_probe(monkeypatch)
    cached=dict(phase='pipeline_measured',cache_hit=True)
    monkeypatch.setattr(pipeline_cache,'cache_identity',lambda *a,**kw:{})
    monkeypatch.setattr(pipeline_cache,'cache_path',lambda *a:tmp_path/'cached.json')
    monkeypatch.setattr(pipeline_cache,'read_profile',lambda *a:cached)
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


def test_shared_pipeline_validates_exact_beam_without_parameter_sweep(tmp_path, monkeypatch):
    from multigpubeamsearch import pipeline_cache, adaptive_profiles, shared_profiles, component_autotune
    calls = setup_probe(monkeypatch)
    env={'BEAM_B_MICRO':'512','BEAM_ENSEMBLE_INFERENCE_MICRO':'256',
         'BEAM_STREAM3_RING_SLOTS':'2','BEAM_SHARD_COUNT':'4',
         'BEAM_STREAM4_BATCH_CANDIDATES':'8192','BEAM_STREAM4_ACTIVE_SORT_SLOTS':'2'}
    shared={'inference':{'parent_batch':256},'pipeline':{'environment':env},'registry_sha256':'a'*64}
    monkeypatch.setattr(shared_profiles,'lookup',lambda *args:shared)
    monkeypatch.setattr(adaptive_profiles,'context',lambda *args:{})
    monkeypatch.setattr(pipeline_cache,'cache_identity',lambda *args,**kw:None)
    measured=[]
    def components(probe,session,plans,baseline,candidates,**kwargs):
        measured.append((probe.beam,baseline,candidates))
        assert kwargs['candidate_factory']([],plans[0],{})==[]
        return dict(phase='component_calibrated',environment=baseline,pipeline_verified=False,cache_hit=False)
    monkeypatch.setattr(component_autotune,'tune_components',components)
    session=SimpleNamespace(supports_components=True,set_deadline=lambda *args:None,close=lambda:None)
    result=module.tune_downstream(SimpleNamespace(move_count=3),SimpleNamespace(backend='ensemble'),
        SimpleNamespace(build_metadata={'shape':{'storage_len':32},'component_calibration_protocol':'exact-capacity-v1'}),
        SimpleNamespace(calibration_pipeline_seconds=600,calibration_full_frontier=False),
        [0,1],1000000,tmp_path,{},'runner',{'parent_batch':256,'phase':'inference_verified'},planning_session=session)
    assert measured==[(1000000,env,[])]
    assert calls[-1]==(1000000,env)
    assert result['shared_profile_validated'] and not result['pipeline_verified']
    assert not result['cache_hit']
