import json
from types import SimpleNamespace
import pytest
from multigpubeamsearch.options import NativeOptions
from multigpubeamsearch.working_capacity import maximum_options, assess_efficiency, require_full_step


def test_width_resolution_preserves_exact_options_and_ownership():
    from multigpubeamsearch.options import owner_environment
    for options in (NativeOptions(), NativeOptions(stream3_owner_tiled=True, stream5_shared_slot=False),
                    NativeOptions(single_frontier=True), NativeOptions(calibration_full_frontier=True)):
        assert maximum_options(options) is options
    experiment = maximum_options(NativeOptions(maximum_objective="working"))
    assert experiment.calibration_full_frontier and owner_environment(experiment, 2) == {}


def test_rank_replay_price_reaches_component_and_full_step_planning():
    from multigpubeamsearch.component_autotune import service_envelope
    from multigpubeamsearch.component_purchase import component_budget
    from multigpubeamsearch.working_capacity import verification_cost

    rank_times = (.001, .002)
    per_parent = max(rank_times) / 16
    inference = dict(parent_batch=8, signature=dict(world_size=2, probe_parents=8),
        estimate=dict(low=per_parent, median=per_parent),
        records=[dict(batch=8, parents=8, device=r, seconds=[rank_times[r]] * 7,
                      executor='native_cuda_graph') for r in (1, 0)])
    fee = verification_cost(33, inference, 1.)
    # Full width has (3, 2) jobs, the reference (1, 1).
    assert fee['predicted_inference_seconds'] == pytest.approx((.004 + .002) * fee['repeats'])
    quote = component_budget(SimpleNamespace(width=33, expected=1), inference, 2,
        dict(full_step_seconds=.005, admission_seconds=.01), None, 0., 1.)
    assert quote['frozen_forecast_seconds'] == pytest.approx(.004)
    assert quote['projected_downstream_seconds'] == pytest.approx(.001)
    plan = dict(frontier_state_capacity=17, WORLD_SIZE=2, GLOBAL_BEAM_WIDTH_EFFECTIVE=33,
                SHARD_COUNT=1, STREAM4_BATCH_CANDIDATES=8)
    row = dict(outer_candidates=8, shard_capacity=32, sort_jobs_concurrent=1,
               transport=[], stream3_seconds=[.001], stream4_group_seconds=[.001],
               union_seconds=[.001])
    estimated = service_envelope([row, row], plan, moves=3, inference=inference,
                                 inference_seconds=per_parent, parent_batch=8)
    assert estimated['inference_seconds'] == pytest.approx(.004)


def test_large_frontier_verification_is_budgeted_before_full_benchmark():
    from multigpubeamsearch.working_capacity import verification_cost
    model={'estimate':{'low':8.46e-5}}
    cost=verification_cost(55173120,model,7200)
    assert not cost['fits'] and cost['predicted_inference_seconds']>40000
    assert verification_cost(100000,model,300)['fits']
    with pytest.raises(ValueError):
        verification_cost(100,{'estimate':{'low':float('nan')}},300)


def full(beam,seconds_per_parent):
    return dict(phase='pipeline_measured',pipeline_verified=True,
        measurement_scope='full_requested_frontier',requested_beam_effective=beam,
        estimate=dict(median=seconds_per_parent))


def test_allocation_or_component_evidence_cannot_certify_maximum():
    for row in ({},dict(phase='component_calibrated'),full(1024,.01)):
        with pytest.raises(ValueError):require_full_step(2048,row)
    assert require_full_step(2048,full(2048,.01))==.01


def test_efficiency_distinguishes_missing_reference_and_throughput_collapse():
    assert assess_efficiency(4096,.01,None)['efficiency_verified'] is False
    reference=dict(beam=1024,seconds_per_parent=.01)
    good=assess_efficiency(4096,.0105,reference)
    assert good['efficient_working_beam']==4096 and good['near_linear']
    slow=assess_efficiency(4096,.02,reference)
    assert slow['full_step_verified'] and not slow['near_linear']
    assert slow['efficient_working_beam']==1024
    assert slow['tested_beam']==4096  # no silent execution-width change


def test_backend_keeps_ordinary_options_for_automatic_width(tmp_path,monkeypatch):
    from multigpubeamsearch import backend
    class Prepared(Exception):pass
    def prepare(contract,model,options,*args,**kwargs):
        assert not options.calibration_full_frontier and options.stream5_shared_slot is None
        raise Prepared
    monkeypatch.setattr(backend,'prepare_runtime',prepare)
    monkeypatch.setattr(backend,'validate_touch_bfs_contract',lambda *a:1)
    with pytest.raises(Prepared):
        backend.run_native(SimpleNamespace(replay=lambda path:False),None,
            NativeOptions(), 'max',4,tmp_path,[0])


def test_efficiency_reference_requires_same_model_and_gpu(tmp_path,monkeypatch):
    from multigpubeamsearch import pipeline_cache
    from multigpubeamsearch.working_capacity import record_evidence
    monkeypatch.setattr(pipeline_cache,'valid_receipt',lambda *a:True)
    keys=('graph','models','inference_backend','runner','probe','gpu_uuids',
        'world_size','torch','cuda','precision','topology_sha256','hardware_sha256')
    sig={k:k for k in keys};inference=dict(signature=sig,parent_batch=256)
    row=full(1024,.01);row.update(selection='baseline',cache_identity=dict(
        full_frontier=True,parent_batch=256,signature=dict(sig)))
    directory=tmp_path/'pipeline-profiles';directory.mkdir();path=directory/'reference.json'
    path.write_text(json.dumps(row))
    assert record_evidence({'effective_beam':4096},full(4096,.01),inference,tmp_path)['efficiency_verified']
    row['cache_identity']['signature']['models']='different'
    path.write_text(json.dumps(row))
    assert not record_evidence({'effective_beam':4096},full(4096,.01),inference,tmp_path)['efficiency_verified']


def test_working_profile_amortizes_survivor_sort_and_keeps_inference_batch():
    from multigpubeamsearch.maximum_beam import working_profile
    memory=SimpleNamespace(profile={'BEAM_B_MICRO':'1024','BEAM_SHARD_COUNT':'8',
        'BEAM_STREAM4_BATCH_CANDIDATES':'8192'},plans=[{'SHARD_CAPACITY_CANDIDATES':100001}])
    result=working_profile(memory,1024)
    assert result['BEAM_B_MICRO']=='1024' and result['BEAM_SHARD_COUNT']=='8'
    assert int(result['BEAM_STREAM4_BATCH_CANDIDATES'])==100352
    assert memory.profile['BEAM_STREAM4_BATCH_CANDIDATES']=='8192'


def test_working_selection_reduces_only_max_candidate_after_measured_collapse(tmp_path):
    from multigpubeamsearch.working_capacity import choose_working_capacity
    inference=dict(signature={'world_size':2},parent_batch=16)
    widths=[]
    def measure(width,profile):
        widths.append(width);row=full(width,.01)
        row.update(selection='reference',environment={},cache_hit=False)
        return row
    initial=dict(full(4096,.03),environment={})
    width,row,evidence=choose_working_capacity({'effective_beam':4096},initial,
        inference,tmp_path,measure=measure)
    assert widths==[2048,1024] and width==2048
    assert evidence['near_linear'] and len(evidence['comparisons'])==2


@pytest.mark.parametrize("objective,full_trial", [("working", True), ("width", True), ("width", False)])
def test_observed_exposure_uses_published_width_after_maximum_reduction(tmp_path, monkeypatch, objective, full_trial):
    """Exercise the adapter's forecast and terminal recording on different K."""
    from multigpubeamsearch import backend, build, autotune, maximum_beam, working_capacity
    from multigpubeamsearch import pipeline_autotune, inference_admission
    from multigpubeamsearch.contracts import GraphContract
    from cayleypy import CayleyGraph, PermutationGroups

    graph = CayleyGraph(PermutationGroups.lrx(5), device="cpu", random_seed=42)
    contract = GraphContract.from_graph(graph, [1, 0, 2, 3, 4])
    request = {"maximum_objective": objective} if objective == "working" else {}
    options = NativeOptions(cache_dir=tmp_path, calibration_full_frontier=full_trial, report_calibration=False,
                            calibration_max_batch=48, **request)
    assert options.maximum_objective == objective
    model = SimpleNamespace(backend="ensemble", artifact_hash="fixture", weights_dir=tmp_path,
        manifest=dict(output_dim=1, dtype="fp16", ensemble_output_dims=[1],
                      ensemble=dict(models=[dict(weights_dir="member")])))
    monkeypatch.setattr(backend, "prepare_runtime", lambda *a, **kw: SimpleNamespace(
        profile={}, build_metadata=dict(shape=build.shape_contract(contract), backend="ensemble",
            component_calibration_protocol="exact-capacity-v1", frontier_calibration_protocol="natural-growth-v1")))
    monkeypatch.setattr(backend, "snapshot_runtime_nccl", lambda *a: tmp_path / "libnccl.so")
    monkeypatch.setattr(backend, "snapshot_runtime_runner", lambda *a: tmp_path / "runner")
    monkeypatch.setattr(backend, "verify_prepared_model", lambda *a: None)
    bootstrap = []
    def inference(*args, domain, forward_depth_limit, unresolved_width_ceiling):
        assert forward_depth_limit == backend.native_depth_budget(6, options.touch_bfs_radius)[0]
        if not bootstrap:
            assert unresolved_width_ceiling >= args[5]
        else:
            assert unresolved_width_ceiling is None
        assert domain["probe_cap"] == options.calibration_max_batch
        bootstrap.append(args[5])
        return dict(parent_batch=4, reserve_bytes=10, phase="inference_verified",
                    signature=dict(world_size=len(args[4]), requested_beam_width=args[5]),
                    estimate=dict(median=.001, low=.001))
    monkeypatch.setattr(autotune, "tune_inference", inference)
    monkeypatch.setattr(maximum_beam, "capacity_seed", lambda c:c)
    clock = [100.]
    deadlines = []
    monkeypatch.setattr(backend, "time", SimpleNamespace(monotonic=lambda:clock[0]))
    def discovery(*args, deadline, **kw):
        deadlines.append(deadline)
        clock[0] += options.calibration_pipeline_seconds / 3
        return dict(effective_beam=32, profile={"BEAM_SHARD_COUNT":"99"})
    monkeypatch.setattr(maximum_beam, "discover_capacity", discovery)
    monkeypatch.setattr(maximum_beam, "refine_maximum", lambda cap, cal, **kw: (cap, cal))
    admissions = []
    def integer_admission(*args, **kw):
        assert "BEAM_SHARD_COUNT" not in args[7]
        admissions.append(args[5])
        return args[-1], SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(inference_admission, "admit_inference", integer_admission)
    def measured(width):
        return dict(full(width, .01), environment={"BEAM_B_MICRO":"4", "BEAM_ENSEMBLE_INFERENCE_MICRO":"4"})
    prior = []
    def tune(*args, prior_work, deadline, **kw):
        if not prior:
            deadlines.append(deadline)
            assert kw['reference_reserve'] == pytest.approx(6 * 16 * .001 if objective == 'working' else 0.)
            clock[0] += options.calibration_pipeline_seconds / 3
        prior.append((args[5], prior_work.completed, prior_work.full_layers))
        assert kw["planning_session"] is not None
        row = measured(args[5])
        if not full_trial:
            row.update(phase="component_calibrated",pipeline_verified=False)
        return row
    monkeypatch.setattr(pipeline_autotune, "tune_downstream", tune)
    def reference(*args, deadline, forward_depth_limit):
        assert forward_depth_limit == backend.native_depth_budget(6, options.touch_bfs_radius)[0]
        assert objective == 'working', "Width request should not buy a half-width trial"
        deadlines.append(deadline)
        clock[0] += 1.
        row = measured(args[-2])
        row['estimate']['median'] = .005
        return dict(row, selection='working-reference', cache_hit=False)
    monkeypatch.setattr(working_capacity, "measure_reference", reference)
    def launch(args, *, env, log_path, **kw):
        width = int(args[3])
        timing = "".join(f"runtime_depth_start={d} frontier_size={min(3**d,width)}\n"
                         f"runtime_depth_done={d} depth_sec=1.0\n" for d in range(6))
        log_path.write_text(f"GLOBAL_BEAM_WIDTH_EFFECTIVE={width}\n" + timing +
                            "completed_depths=6\npuzzle_solved=0 puzzle_id=0 seconds=6 solution_length=-1 solution=\n")
        return 6.
    monkeypatch.setattr(backend, "run_process", launch)
    for i, width in enumerate(("max", 32, 16)):
        backend.run_native(contract, model, options, width, 6, tmp_path / str(i), [0])
    cap = json.loads((tmp_path / "0" / "maximum-beam.json").read_text())
    working = objective == 'working'
    assert cap['maximum_objective'] == objective
    assert cap['full_step_verified'] and cap['full_step_boundary_beam'] == 32
    assert cap['effective_beam'] == (16 if working else 32)
    assert admissions == [32, 32, 16]
    if full_trial:
        assert cap['working_capacity']['efficiency_verified'] is working
        assert bool(cap['working_capacity']['comparisons']) is working
        assert cap['full_step_source'] == 'explicit_calibration'
    else:
        assert cap['working_capacity'] is None
        assert cap['full_step_source'] == 'live_search'
        assert cap['first_observed_layer'] == dict(depth=4, parents=32, seconds=1.)
        assert cap['observed_full_layers'] == 2
    assert ('working_reference_forecast' in cap) is working
    assert deadlines == [100. + options.calibration_pipeline_seconds] * (4 if working else 2)
    assert bootstrap == [options.calibration_max_batch, 32, 16]
    assert prior == ([(32, 0, 0), (32, 0, 0), (16, 1, 3)] if working
                     else [(32, 0, 0), (32, 1, 2), (16, 0, 0)])


def test_symbolic_frontier_transmits_the_objective_even_to_a_different_rust_default(tmp_path, monkeypatch):
    import torch
    from multigpubeamsearch import models, rust_control
    calls = []
    def capture(message):
        calls.append(json.loads(message))
        return SimpleNamespace(run=lambda: "{}")
    monkeypatch.setattr(rust_control, "extension", lambda: SimpleNamespace(FrontierCalibration=capture))
    monkeypatch.setattr(rust_control, "_inference_request", lambda *a: dict(
        options=rust_control.options_descriptor(a[3])))
    monkeypatch.setattr(models, "verify_prepared_model", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(
        total_memory=1 << 30, multi_processor_count=1, max_threads_per_multi_processor=1024, L2_cache_size=1))
    runtime = SimpleNamespace(build_metadata=dict(binary_sha256="fixture", shape=dict(storage_len=16)))
    graph = SimpleNamespace(start=(0, 1, 2), move_count=2, generators=((1, 0, 2), (0, 2, 1)))
    model = SimpleNamespace(backend="ensemble", manifest=dict(
        ensemble_output_dims=[2], ensemble=dict(models=[dict(weights_dir="member")])))
    for options, width in ((NativeOptions(), "max"), (NativeOptions(maximum_objective="working"), "max"),
                           (NativeOptions(), 16)):
        rust_control.calibrate_frontier(graph, model, runtime,
            options, [0], width, tmp_path, {}, tmp_path / "runner")
    assert [call["inference"]["options"].get("maximum_objective") for call in calls] == [
        "width", "working", None]


def test_width_objective_still_requires_full_step_at_admitted_width():
    from multigpubeamsearch.working_capacity import choose_working_capacity

    with pytest.raises(ValueError, match="maximum_objective"):
        NativeOptions(maximum_objective="automatic")
    for invalid in (full(16, .01), dict(full(32, .01), pipeline_verified=False)):
        with pytest.raises(ValueError, match="verified full step"):
            choose_working_capacity({"effective_beam": 32}, invalid, {}, None, objective="width",
                                    measure=lambda *_: pytest.fail("No verification at boundary"))


def test_truncated_all_rank_prefix_is_not_terminal_work():
    from multigpubeamsearch.runtime_report import observed_depths
    lines = "".join(f"[rank {r} stdout.log]\nruntime_depth_start=0 frontier_size=1\n"
                    "runtime_depth_done=0 depth_sec=1\ncompleted_depths=2\n" for r in (0, 1))
    exposure = {}
    observed_depths(lines, 2, 2, 1., exposure=exposure, depth_limit=2)
    assert exposure["complete"] is False


def test_legacy_working_uses_fresh_half_width_even_when_history_looks_efficient(tmp_path, monkeypatch):
    from multigpubeamsearch import working_capacity as working

    monkeypatch.setattr(working, 'record_evidence',
                        lambda *args: dict(efficiency_verified=True, near_linear=True))
    inference = dict(signature={'world_size': 2}, parent_batch=8)
    profile = {'BEAM_B_MICRO': '8'}
    def row(width, median, low, high):
        return dict(full(width, median), environment=dict(profile), cache_hit=False,
                    estimate=dict(median=median, low=low, high=high), selection='baseline')
    boundary = row(64, .0125, .012, .013)
    calls = []
    def measure(width, pipeline):
        calls.append((width, pipeline['environment']))
        return row(width, .01, .0099, .0101)
    chosen, _, evidence = working.choose_working_capacity(
        {'effective_beam': 64}, boundary, inference, tmp_path, measure=measure)
    assert calls == [(32, profile)]
    assert chosen == 64  # equality is admissible at precisely 4/5
    assert evidence['reference_source'] == 'fresh_half_width'
    assert evidence['decision_sensitive_to_timing']
    assert evidence['full_step_time_ratio'] == pytest.approx(2.5)
    assert evidence['quality_measured'] is False

    for mismatch in ({'cache_hit':True}, {'environment':{'BEAM_B_MICRO':'16'}}):
        with pytest.raises(ValueError, match='fresh half width'):
            working.choose_working_capacity({'effective_beam': 64}, boundary, inference,
                tmp_path, measure=lambda w, p: dict(row(w, .01, .01, .01), **mismatch))


def test_planner_startup_cannot_renew_the_pipeline_deadline(tmp_path, monkeypatch):
    from multigpubeamsearch import pipeline_autotune as tune, plan_session
    from multigpubeamsearch.errors import NativeBackendError
    now = [10.]
    monkeypatch.setattr(tune, 'time', SimpleNamespace(monotonic=lambda: now[0]))
    class Startup:
        def __init__(self, *args, deadline):
            assert deadline == 17.
            now[0] = deadline
        def __enter__(self):
            return self
        def __exit__(self, *exc):
            pass
    monkeypatch.setattr(plan_session, 'NativePlanSession', Startup)
    runtime = SimpleNamespace(build_metadata=dict(plan_calibration_protocol='json-session-v1'))
    with pytest.raises(NativeBackendError, match='during planning startup'):
        tune.tune_downstream(None, None, runtime, NativeOptions(calibration_pipeline_seconds=7.),
                             [0], 64, tmp_path, {}, 'runner', {})


def test_sizing_rejects_queue_and_lane_cuts_without_pinning_a_geometry():
    from multigpubeamsearch.maximum_beam import size_regular
    from multigpubeamsearch.working_capacity import record_width_observation
    from multigpubeamsearch.beam_capacity import CapacityRejected
    def admit(k, env):
        assert not env
        if k > 81:
            raise CapacityRejected("native memory")
        return [dict(GLOBAL_BEAM_WIDTH_EFFECTIVE=k, WORLD_SIZE=2, LOCAL_RANK=r, B_MICRO=3,
                SHARD_COUNT=5, BEAM_WIDTH_ALIGNMENT=160, STREAM4_BATCH_ALIGNMENT=16,
                STREAM4_ACTIVE_SORT_SLOTS=2 if k>63 else 3, preferred_sort_slots=3,
                preferred_ring_count=7, RING_COUNT=6 if k>43 else 7,
                STREAM3_RING_SLOTS=2 if k>37 else 3, STREAM1_CONCURRENCY=2,
                preferred_staging_slots=5, resident_staging_slots=3,
                estimated_required_device_bytes=k, gpu_budget_bytes=81) for r in range(2)]
    cap=size_regular(200,admit=admit,deadline=float('inf'))
    assert cap['effective_beam']==37 and cap['upper_rejected_beam']==38
    assert cap['search_complete'] and not cap['global_optimum_proven']
    record_width_observation(cap,[])
    assert not cap['full_step_verified'] and cap['observed_full_layers']==0
    with pytest.raises(RuntimeError,match='worker failure'):
        size_regular(200,admit=lambda *_: (_ for _ in ()).throw(RuntimeError('worker failure')),
                     deadline=float('inf'))


def test_coupled_orbits_bound_counts_repeated_labels_and_fixed_coordinates():
    from multigpubeamsearch.maximum_beam import orbit_bound
    contract=SimpleNamespace(state_len=6, start=(4,4,1,7,9,7),
        generators=((1,2,0,4,3,5),))
    assert orbit_bound(contract)==(6,[3,2,1])
