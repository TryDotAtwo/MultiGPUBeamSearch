import pytest
from multigpubeamsearch.pipeline_probe import parse_plan, parse_depths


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
        def receipt(self):return {'throttled':False}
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


def test_slow_candidate_has_own_timeout_and_cleans_every_rank(tmp_path,monkeypatch):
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
    monkeypatch.setattr(module, '_rust_probe_runtime', lambda: None)
    monkeypatch.setattr(module.subprocess,'Popen',Process)
    monkeypatch.setattr(backend,'_stop_process_tree',lambda process:stopped.append(process))
    probe=module.NativePipelineProbe('runner',{},8192,2,tmp_path,
        [tmp_path/'rank0.bin',tmp_path/'rank1.bin'],16,
        deadline=time.monotonic()+600,verify=lambda *args:True)
    probe.fastest_measure_wall_seconds=.2
    with pytest.raises(ValueError,match='timed out'):
        probe._run({},planning=False)
    assert len(launched)==2 and stopped==launched
    assert 0<timeouts[0]<=30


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
        def receipt(self):return {}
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
    monkeypatch.setattr(module, '_rust_probe_runtime', lambda: None)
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


def test_installed_public_pipeline_probe_rank_lifecycle(tmp_path, monkeypatch):
    import json
    import os
    import subprocess
    import sys
    import time
    from pathlib import Path

    from multigpubeamsearch import pipeline_probe as module, rust_control
    from multigpubeamsearch.errors import NativeUnavailable

    if os.name != "posix":
        pytest.skip("pipeline helper fixture uses an executable shebang")
    try:
        extension = rust_control.extension()
    except NativeUnavailable:
        extension = None
    if not callable(getattr(extension, "run_pipeline_probe_ranks", None)):
        if os.getenv("REQUIRE_RUST_PIPELINE_PROBE") == "1":
            pytest.fail("installed Rust pipeline process owner is absent")
        pytest.skip("compiled Rust pipeline process owner is unavailable")

    runner = tmp_path / "pipeline-runner"
    runner.write_text(
        f"#!{sys.executable}\n"
        """import json, os, sys, time
from pathlib import Path

puzzle, depth, beam, world, rank = map(int, sys.argv[1:])
env = os.environ
assert (puzzle, beam, world) == (23, 7, 2)
assert [int(env[name]) for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE")] == [rank, rank, 2]
assert env["CUDA_VISIBLE_DEVICES"] == "5,3"
assert not sys.stdin.read()
assert Path("test_results").is_dir()
assert Path(env["BEAM_NCCL_ID_FILE"]) == Path.cwd() / "nccl-id.bin"
identity = {"pid": os.getpid(), "id": env["BEAM_NCCL_RUN_ID"]}
identity_file = Path(f"rank-{rank}.json")
temporary = identity_file.with_suffix(".tmp")
temporary.write_text(json.dumps(identity))
temporary.replace(identity_file)
limit = time.monotonic() + 3
while not Path(f"rank-{1-rank}.json").exists():
    assert time.monotonic() < limit
    time.sleep(.005)
if env.get("FAIL_RANK") == "1":
    if rank:
        time.sleep(20)
    else:
        print("production_runner_error=fixture admission refused", file=sys.stderr, flush=True)
    sys.exit(0)
if env.get("TIMEOUT_RANK") == "1":
    if not rank:
        time.sleep(20)
    sys.exit(7)
plan = env.get("BEAM_BENCHMARK_PLAN_ONLY")
component = env.get("BEAM_CALIBRATION_COMPONENT_ONLY")
grow = env.get("BEAM_BENCHMARK_GROW_STEPS")
fixture = env.get("BEAM_BENCHMARK_FRONTIER_FILE")
assert sum(value is not None for value in (plan, component, grow, fixture)) == 1
parents = 4 - rank
if plan:
    assert plan == "1" and depth == 1
    for name, value in dict(GLOBAL_BEAM_WIDTH_EFFECTIVE=7, WORLD_SIZE=2, LOCAL_RANK=rank,
        BEAM_WIDTH_ALIGNMENT=1, SHARD_COUNT=2, B_MICRO=2, STREAM4_BATCH_ALIGNMENT=1,
        frontier_state_capacity=4, estimated_required_device_bytes=10, gpu_budget_bytes=20,
        SHARD_CAPACITY_CANDIDATES=8, STREAM3_RING_SLOTS=2).items():
        print(f"{name}={value}")
elif component:
    assert component == "1" and depth == 6
    print(json.dumps(dict(component_calibration=True, rank=rank, correctness_passed=True,
        full_step_verified=False, shard_capacity=8, outer_candidates=12,
        stream3_seconds=[1.] * 5, stream4_group_seconds=[2.] * 5, union_seconds=[3.] * 5)))
else:
    assert env["BEAM_BENCHMARK_FRONTIER_REPEATS"] == "6"
    assert env["BEAM_HISTORY_DIR"] == env["BEAM_HISTORY_DISK_PATH"] == str(Path.cwd() / "history")
    if grow:
        assert grow == "6" and depth == 38
    else:
        assert depth == 6 and Path(fixture).name == f"frontier-{rank}.bin"
        assert Path(fixture).stat().st_size == 16 * parents
    sys.stdout.buffer.write(b"model-ready\\r\\n")
    sys.stdout.flush()
    print("diagnostic=retained", file=sys.stderr, flush=True)
    for idx in range(6):
        print(f"calibration_depth={idx} rank={rank} parents={parents} depth_sec={idx + 1 + rank*10}")
    print("calibration_saturated_steps=6")
""",
        encoding="utf-8",
    )
    runner.chmod(0o700)
    popen = subprocess.Popen

    def guarded_popen(args, *others, **kwargs):
        if isinstance(args, (list, tuple)) and args and str(args[0]) == str(runner):
            pytest.fail("pipeline executable was launched by Python")
        return popen(args, *others, **kwargs)

    class Telemetry:
        throttled = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def receipt(self):
            return {"throttled": False}

    def verify(texts, plans):
        return all("model-ready\ndiagnostic=retained\n" in text for text in texts)

    monkeypatch.setattr(module.subprocess, "Popen", guarded_popen)
    monkeypatch.setattr(module, "CalibrationTelemetry", Telemetry)
    fixtures = [tmp_path / f"frontier-{rank}.bin" for rank in range(2)]
    environment = dict(CUDA_VISIBLE_DEVICES="5,3", RANK="90", LOCAL_RANK="91", WORLD_SIZE="92",
                       BEAM_BENCHMARK_PLAN_ONLY="stale", BEAM_CALIBRATION_COMPONENT_ONLY="stale",
                       BEAM_BENCHMARK_GROW_STEPS="stale", BEAM_BENCHMARK_FRONTIER_FILE="stale")
    root = tmp_path / "probe"
    probe = module.NativePipelineProbe(runner, environment, 7, 2, root, fixtures, 16,
                                       deadline=time.monotonic() + 30, verify=verify, grow=True, puzzle_id=23)
    plans = probe.admit({})
    assert [row["LOCAL_RANK"] for row in plans] == [0, 1]
    assert not any(path.exists() for path in fixtures)
    assert [row["rank"] for row in probe.measure_components({}, plans, move_count=3)] == [0, 1]

    def measure():
        samples = probe.measure({}, plans)
        assert [row.parents for row in samples] == [7] * 5
        assert [row.seconds_by_rank for row in samples] == [(i, i + 10) for i in range(2, 7)]

    measure()
    probe.deadline = time.monotonic() + 5
    with pytest.raises(ValueError) as marker:
        probe.measure({"FAIL_RANK": "1"}, plans)
    assert str(marker.value) == f"native calibration failed: {root / '4' / 'rank-0.log'}"
    assert time.monotonic() < probe.deadline

    probe.deadline = time.monotonic() + 1
    with pytest.raises(ValueError) as timeout:
        probe.measure({"TIMEOUT_RANK": "1"}, plans)
    assert str(timeout.value) == f"native calibration timed out: {root / '5'}"

    for attempt in ("4", "5"):
        for rank in range(2):
            child = json.loads((root / attempt / f"rank-{rank}.json").read_text())
            assert not Path(f"/proc/{child['pid']}").exists()

    probe.deadline = time.monotonic() + 10
    measure()
    identities = []
    for attempt in (1, 2, 3, 4, 5, 6):
        pair = [json.loads((root / str(attempt) / f"rank-{rank}.json").read_text()) for rank in range(2)]
        assert pair[0]["id"] == pair[1]["id"] and pair[0]["pid"] != pair[1]["pid"]
        identities.append(pair[0]["id"])
    assert len(set(identities)) == 6

    legacy = module.NativePipelineProbe(runner, environment, 7, 2, tmp_path / "legacy", fixtures, 16,
                                        deadline=time.monotonic() + 10, verify=verify, puzzle_id=23)
    legacy_plans = legacy.admit({})
    for rank, path in enumerate(fixtures):
        path.write_bytes(bytes(16 * (4 - rank)))
    assert len(legacy.measure({}, legacy_plans)) == 5
