import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from multigpubeamsearch import autotune, calibration_session, plan_session, rust_control
from multigpubeamsearch.beam_capacity import CapacityRejected
from multigpubeamsearch.errors import NativeBackendError, NativeUnavailable
from multigpubeamsearch.options import NativeOptions


@pytest.mark.parametrize('capacity_failure',[True,False])
def test_initial_batch_capacity_failure_falls_back_even_after_coarse_budget(tmp_path,monkeypatch,capacity_failure):
    if os.environ.get("REQUIRE_RUST_INFERENCE_POOL") == "1":
        assert callable(rust_control.extension().sweep_public_inference)

        def forbidden_sweep(*args):
            pytest.fail("the installed Rust Stream 1 sweep was bypassed")

        monkeypatch.setattr(autotune, "_python_inference_sweep", forbidden_sweep)
    clock=[0.];calls=[];closed=[]
    monkeypatch.setattr(autotune,'coarse_batches',lambda cap:[8192,16384,4096,2048])
    monkeypatch.setattr(autotune.time,'monotonic',lambda:clock[0])
    monkeypatch.setattr(autotune,'verify_prepared_model',lambda *args:None)
    monkeypatch.setattr(autotune,'calibration_signature',lambda *args:{'world_size':2})
    monkeypatch.setattr(autotune,'verified_telemetry',lambda *args:True)
    monkeypatch.setattr(autotune,'free_memory_snapshot',lambda signature:{'gpu0':4000,'gpu1':4000})
    class Telemetry:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def receipt(self):return {'throttled':False}
    monkeypatch.setattr(autotune,'CalibrationTelemetry',Telemetry)
    class Pool:
        starts=2
        def __init__(self,*args):
            assert 'BEAM_ENSEMBLE_INFERENCE_MICRO' not in args[5]
        def close(self):closed.append(True)
        def measure(self,batch,parents,deadline):
            assert deadline == 90.0
            calls.append(batch)
            if len(calls)==1:
                clock[0]=65.
                return [],['rank 0: CUDA capacity rejected: exited' if capacity_failure else 'rank 0: numerical oracle failed']
            clock[0]=78.
            return [dict(device=r,batch=batch,parents=parents,seconds=[1.]*7,
                correctness_passed=True,numeric_error=0,torch_reserved_peak_bytes=1000) for r in range(2)],[]
    monkeypatch.setattr(calibration_session,'open_ensemble_probe_pool',Pool)
    helper=tmp_path/'helper';helper.write_bytes(b'test-only executable identity')
    runtime=SimpleNamespace(runner=tmp_path/'runner',build_metadata={
        'calibration_binary_name':helper.name,'calibration_binary_sha256':hashlib.sha256(helper.read_bytes()).hexdigest(),
        'calibration_protocol':'json-session-v1'})
    model=SimpleNamespace(backend='ensemble',weights_dir=tmp_path,manifest={'ensemble':{'models':[]}})
    contract=SimpleNamespace(start=(1,0),generators=((0,1),(1,0)),move_count=2)
    options=NativeOptions(cache_dir=tmp_path/'cache',calibration_seconds=90,calibration_max_batch=65536)
    environment={'BEAM_ENSEMBLE_INFERENCE_MICRO':'64'}
    args=(contract,model,runtime,options,(0,1),131072,tmp_path,environment)
    if not capacity_failure:
        with pytest.raises(NativeBackendError,match='baseline inference calibration failed'):
            autotune.tune_inference(*args)
        assert calls==[8192]
    else:
        result=autotune.tune_inference(*args)
        assert calls==[8192,4096] and result['parent_batch']==4096
        assert result['records'][0]['parents']==65536
        assert '8192' in result['rejected']
    assert closed == [True]
    assert environment['BEAM_ENSEMBLE_INFERENCE_MICRO']=='64'


def test_planner_reserve_initialization_is_capacity_not_protocol_failure(tmp_path,monkeypatch):
    owners=[]
    class Session:
        def __init__(self,command,env,path,deadline):
            self.log=Path(path).open('w');self.log.write('production_runner_error=insufficient blend GPU reserve\n');self.log.flush();self.closed=False;owners.append(self)
        def receive(self):raise RuntimeError('persistent inference probe exited')
        def close(self):self.closed=True;self.log.close()
    monkeypatch.setattr(plan_session,'InferenceSession',Session)
    import time
    with pytest.raises(CapacityRejected,match='measured blend reserve'):
        plan_session.NativePlanSession('runner',{},2,tmp_path/'plan',deadline=time.monotonic()+10)
    assert len(owners)==2 and all(owner.closed for owner in owners)


def test_capacity_limited_cache_retries_when_memory_pressure_lifts(monkeypatch):
    data={'capacity_limited_search':True,'initial_free_memory_mib':{'gpu0':4000,'gpu1':4000}}
    for current,expected in (({'gpu0':3990,'gpu1':4010},True),
            ({'gpu0':8000,'gpu1':4000},False),(None,False)):
        monkeypatch.setattr(autotune,'free_memory_snapshot',lambda signature:current)
        assert autotune.capacity_cache_reusable(data,{}) is expected
    assert autotune.capacity_cache_reusable({}, {})


def test_maximum_bootstrap_measures_one_stable_small_cohort(tmp_path,monkeypatch):
    calls=[]
    monkeypatch.setattr(autotune,'verify_prepared_model',lambda *args:None)
    monkeypatch.setattr(autotune,'calibration_signature',lambda *args:{'world_size':2})
    monkeypatch.setattr(autotune,'verified_telemetry',lambda *args:True)
    monkeypatch.setattr(autotune,'free_memory_snapshot',lambda signature:None)
    class Telemetry:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def receipt(self):return {'throttled':False}
    monkeypatch.setattr(autotune,'CalibrationTelemetry',Telemetry)
    class Pool:
        starts=2
        def __init__(self,*args):assert args[2]==8192
        def close(self):pass
        def measure(self,batch,parents,deadline):
            calls.append(batch)
            return [dict(device=r,batch=batch,parents=parents,seconds=[1.]*7,
                correctness_passed=True,numeric_error=0,torch_reserved_peak_bytes=1000) for r in range(2)],[]
    monkeypatch.setattr(calibration_session,'open_ensemble_probe_pool',Pool)
    helper=tmp_path/'helper';helper.write_bytes(b'test-only executable identity')
    runtime=SimpleNamespace(runner=tmp_path/'runner',build_metadata={
        'calibration_binary_name':helper.name,'calibration_binary_sha256':hashlib.sha256(helper.read_bytes()).hexdigest(),
        'calibration_protocol':'json-session-v1'})
    model=SimpleNamespace(backend='ensemble',weights_dir=tmp_path,manifest={'ensemble':{'models':[]}})
    contract=SimpleNamespace(start=(1,0),generators=((0,1),(1,0)),move_count=2)
    result=autotune.tune_inference(contract,model,runtime,NativeOptions(cache_dir=tmp_path/'cache'),
        (0,1),131072,tmp_path,{},capacity_bootstrap=True)
    assert calls==[32] and result['parent_batch']==32
    assert result['signature']['capacity_bootstrap_only'] is True
    assert result['signature']['max_batch']==32 and result['refinement_candidates']==[]
    assert result['signature']['probe_capacity']==8192
    assert len(result['records'])==2 and all(len(r['seconds'])==7 for r in result['records'])



@pytest.mark.parametrize("session", [True, False], ids=("session", "oneshot"))
def test_installed_public_stream1_probe_lifecycle(tmp_path, monkeypatch, session):
    if os.name != "posix":
        pytest.skip("calibration helper fixture uses a Linux executable script")
    try:
        extension = rust_control.extension()
    except NativeUnavailable:
        extension = None
    if session:
        provider = getattr(getattr(extension, "InferencePool", None), "for_public_session", None)
    else:
        provider = getattr(extension, "run_inference_oneshot", None)
    if not callable(provider) or not callable(getattr(extension, "sweep_public_inference", None)):
        if os.environ.get("REQUIRE_RUST_INFERENCE_POOL") == "1":
            pytest.fail("installed Rust Stream 1 sweep or process owner is missing")
        pytest.skip("compiled Rust Stream 1 process owner is unavailable")

    helper = tmp_path / "helper"
    helper.write_text(
        f"#!{sys.executable}\n"
        """import json, os, stat, sys, time
from pathlib import Path
inputs = Path(sys.argv[1])
capacity, parents, rank = map(int, sys.argv[2:5])
session = len(sys.argv) == 6
assert sys.argv[5:] == (["--session"] if session else [])
assert "BEAM_ENSEMBLE_INFERENCE_MICRO" not in os.environ
if not session:
    assert stat.S_ISCHR(os.fstat(0).st_mode) and not os.read(0, 1)
manifest = inputs / ("ensemble.json" if session else "calibration.json")
if manifest.exists():
    data = json.loads(manifest.read_text())
    assert len(data["calibration_states"]) == 128
    assert all(sorted(state) == [0, 1] for state in data["calibration_states"])
    assert data["generators"] == [[0, 1], [1, 0]]
group = "session" if session else str(capacity)
(inputs / f"started-{group}-{rank}").touch()
while not all((inputs / f"started-{group}-{r}").is_file() for r in range(2)):
    time.sleep(.001)

def measure(batch):
    with (inputs / f"requests-{rank}").open("a") as log:
        print(batch, os.getpid(), file=log)
    if batch == 2 or (rank == 1 and batch == 8):
        time.sleep(20)
    row = dict(batch=batch, parents=parents, device=rank,
        correctness_passed=True, numeric_error=0, seconds=[1.] * 7,
        torch_reserved_peak_bytes=1000, worker_pid=os.getpid())
    if rank == 1 and batch == 32:
        if not session:
            print(json.dumps(row), flush=True)
        print("CUDA out of memory", file=sys.stderr, flush=True)
        sys.exit(7)
    if not session and rank == 0:
        print(json.dumps(dict(message="ignore this diagnostic")), flush=True)
    print(json.dumps(row), flush=True)

if session:
    print(json.dumps(dict(ready=True, device=rank, capacity=capacity)), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        batch = request["batch"]
        assert 0 < batch <= capacity and request["parents"] == parents
        measure(batch)
else:
    measure(capacity)
""",
        encoding="utf-8",
    )
    helper.chmod(0o700)

    def forbidden(*args, **kwargs):
        pytest.fail("Python-owned Stream 1 processes were used")

    class Telemetry:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def receipt(self):
            return {"throttled": False}

    def requests(inputs, rank):
        return [tuple(map(int, row.split())) for row in (inputs / f"requests-{rank}").read_text().splitlines()]

    monkeypatch.setattr(autotune, "_python_inference_sweep", forbidden)
    monkeypatch.setattr(calibration_session, "EnsembleProbePool", forbidden)
    monkeypatch.setattr(calibration_session, "_run_python_oneshot_batch", forbidden)
    monkeypatch.setattr(autotune, "CalibrationTelemetry", Telemetry)
    monkeypatch.setattr(autotune, "verify_prepared_model", lambda *args: None)
    monkeypatch.setattr(autotune, "calibration_signature", lambda *args: {"world_size": 2})
    monkeypatch.setattr(autotune, "verified_telemetry", lambda *args: True)
    monkeypatch.setattr(autotune, "free_memory_snapshot", lambda *args: {"gpu0": 4000, "gpu1": 4000})
    model = SimpleNamespace(backend="ensemble" if session else "mlp", weights_dir=tmp_path,
                            manifest={"ensemble": {"models": []}})
    contract = SimpleNamespace(start=(1, 0), generators=((0, 1), (1, 0)), move_count=2)
    runtime = SimpleNamespace(runner=tmp_path / "runner", build_metadata={
        "calibration_binary_name": helper.name,
        "calibration_binary_sha256": hashlib.sha256(helper.read_bytes()).hexdigest(),
    })
    if session:
        runtime.build_metadata["calibration_protocol"] = "json-session-v1"
    options = NativeOptions(cache_dir=tmp_path / "cache", calibration_seconds=30, calibration_max_batch=32)
    environment = dict(os.environ, BEAM_ENSEMBLE_INFERENCE_MICRO="64")
    args = (contract, model, runtime, options, (0, 1), 64)
    result = autotune.tune_inference(*args, tmp_path, environment, capacity_bootstrap=True)
    assert result["phase"] == "inference_verified" and result["parent_batch"] == 16
    assert result["probe_process_starts"] == 3
    assert result["capacity_limited_search"]
    if session:
        assert "CUDA capacity rejected" in result["rejected"]["32"]
    else:
        assert result["rejected"]["32"] == "rank 1 failed admission or timed out"
        combined = (tmp_path / "calibration" / "batch-32-rank-1.log").read_text().splitlines()
        assert json.loads(combined[0])["correctness_passed"]
        assert combined[1] == "CUDA out of memory"
    assert [(r["device"], r["batch"]) for r in result["records"]] == [(0, 32), (0, 16), (1, 16)]
    inputs = tmp_path / "calibration" / "inputs"
    rank0, rank1 = requests(inputs, 0), requests(inputs, 1)
    assert [batch for batch, _ in rank0] == [32, 16] == [batch for batch, _ in rank1]
    assert (rank0[0][1] == rank0[1][1]) is session
    assert rank1[0][1] != rank1[1][1]
    assert all(not Path(f"/proc/{pid}").exists() for _, pid in rank0 + rank1)
    unused = tmp_path / "cache-hit"
    cached = autotune.tune_inference(*args, unused, environment, capacity_bootstrap=True)
    assert cached["cache_hit"] and cached["records"] == result["records"]
    assert not unused.exists()

    directory = tmp_path / "timeout"
    directory.mkdir()
    if not session:
        run = calibration_session.oneshot_probe_runner()
        environment.pop("BEAM_ENSEMBLE_INFERENCE_MICRO")
        exits = run(helper, directory, 8, 32, 2, environment, directory, time.monotonic() + 1)
        assert exits == [0, -1]
        rows = (directory / "batch-8-rank-0.log").read_text().splitlines()
        assert json.loads(rows[-1])["device"] == 0
        assert all(not Path(f"/proc/{pid}").exists() for rank in range(2) for _, pid in requests(directory, rank))
        _check_installed_oneshot_interrupt(helper, tmp_path)
        return

    # A session retains the healthy process for a later request after timeout.
    pool = calibration_session.open_ensemble_probe_pool(
        helper, directory, 32, 32, 2, environment, directory, time.monotonic() + 15,
    )
    try:
        first, failures = pool.measure(16, 32, time.monotonic() + 5)
        assert not failures and len(first) == 2
        partial, failures = pool.measure(8, 32, time.monotonic() + .5)
        assert [row["device"] for row in partial] == [0]
        assert failures == ["rank 1: persistent inference probe timed out"]
        retry, failures = pool.measure(4, 32, time.monotonic() + 5)
        assert not failures and pool.starts == 3
        assert [row["device"] for row in retry] == [0, 1]
        assert retry[0]["worker_pid"] == first[0]["worker_pid"]
        assert retry[1]["worker_pid"] != first[1]["worker_pid"]
    finally:
        pool.close()
    assert all(not Path(f"/proc/{pid}").exists() for rank in range(2) for _, pid in requests(directory, rank))

    from multigpubeamsearch import NativeSession

    legacy_pool = object()
    monkeypatch.setattr(calibration_session, "EnsembleProbePool", lambda *args: legacy_pool)
    monkeypatch.setattr(rust_control, "extension", forbidden)
    probe = (helper, directory, 32, 32, 2, environment, directory, time.monotonic() + 5)
    with NativeSession(engine="python"):
        assert calibration_session.open_ensemble_probe_pool(*probe) is legacy_pool

    def unavailable_extension():
        raise NativeUnavailable("Rust inference extension is incompatible")

    monkeypatch.setattr(rust_control, "extension", unavailable_extension)
    assert calibration_session.open_ensemble_probe_pool(*probe) is legacy_pool



def _check_installed_oneshot_interrupt(helper, tmp_path):
    directory = tmp_path / "interrupt"
    directory.mkdir()
    code = """
import os, sys
from pathlib import Path
from multigpubeamsearch import rust_control
helper, directory = map(Path, sys.argv[1:])
environment = dict(os.environ)
environment.pop("BEAM_ENSEMBLE_INFERENCE_MICRO", None)
try:
    rust_control.extension().run_inference_oneshot(
        helper, directory, 2, 32, 2, environment, directory, 30,
    )
except KeyboardInterrupt:
    print("interrupted")
else:
    sys.exit(1)
"""
    with subprocess.Popen(
        [sys.executable, "-c", code, str(helper), str(directory)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    ) as process:
        paths = [directory / f"requests-{rank}" for rank in range(2)]
        try:
            deadline = time.monotonic() + 10
            while not all(path.is_file() and path.stat().st_size for path in paths):
                assert process.poll() is None and time.monotonic() < deadline
                time.sleep(.01)
            pids = [int(path.read_text().split()[1]) for path in paths]
            process.send_signal(signal.SIGINT)
            output, _ = process.communicate(timeout=10)
            assert process.returncode == 0 and "interrupted" in output, output
            assert all(not Path(f"/proc/{pid}").exists() for pid in pids)
        finally:
            if process.poll() is None:
                process.kill()
