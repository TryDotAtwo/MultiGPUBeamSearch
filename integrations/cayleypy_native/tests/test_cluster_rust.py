"""Compare the externally scheduled Rust supervisor with the original loop."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time

import pytest
from multigpubeamsearch import cluster
from multigpubeamsearch.errors import NativeUnavailable
from multigpubeamsearch.rust_control import extension, worker_executable


try:
    runtime = extension()
    if getattr(runtime, "CLUSTER_RANK_VERSION", None) != 1:
        raise NativeUnavailable("missing Rust cluster supervisor")
except NativeUnavailable:
    if os.environ.get("REQUIRE_RUST_CLUSTER") == "1":
        raise
    pytest.skip("Rust cluster supervisor is not installed", allow_module_level=True)


def torch_env(rank, world=2, local_world=2):
    env = dict(os.environ, RANK=str(rank), WORLD_SIZE=str(world),
               LOCAL_RANK=str(rank % local_world), LOCAL_WORLD_SIZE=str(local_world),
               GROUP_RANK=str(rank // local_world), TORCHELASTIC_RUN_ID="cluster-test",
               CUDA_VISIBLE_DEVICES="0,1")
    env.pop("TORCHELASTIC_RESTART_COUNT", None)
    return env


RANK_CLI_ENGINES = [
    "python", "rust",
    pytest.param("native", marks=pytest.mark.skipif(sys.platform != "linux", reason="Linux rank CLI")),
]


def rank_cli_args(engine):
    if engine == "native":
        return [worker_executable(), "cluster-rank"]
    return [sys.executable, "-m", "multigpubeamsearch.cluster_worker", "--engine", engine]


@pytest.mark.skipif(sys.platform != "linux", reason="caller path resolution is exposed on Linux")
@pytest.mark.parametrize("entry", ["rust", "native"])
def test_rust_cli_resolves_paths_before_entering_rank_directory(tmp_path, monkeypatch, entry):
    assert runtime.CLUSTER_RANK_PATHS_VERSION == 1
    caller = tmp_path / "caller"
    caller.mkdir()
    blocked = caller / "blocked"
    blocked.mkdir()
    (blocked / "rank-probe").write_text("not executable\n")
    executable = tmp_path / "probe"
    executable.write_text(f"#!{sys.executable}\n" + """
import json, os, pathlib
keys = ('BEAM_PUZZLE_INFO_JSON', 'BEAM_TEST_CSV', 'BEAM_BLEND_DIR', 'BEAM_HISTORY_DIR')
pathlib.Path('probe.json').write_text(json.dumps({key: os.environ[key] for key in keys}))
""")
    executable.chmod(0o755)
    (caller / "rank-probe").symlink_to(executable)
    shared = tmp_path / "shared"
    shared.mkdir()
    (caller / "shared-link").symlink_to(shared, target_is_directory=True)
    model_dir = tmp_path / "models"
    (model_dir / "entry").mkdir(parents=True)
    (caller / "model-link").symlink_to(model_dir / "entry", target_is_directory=True)
    env = dict(torch_env(1), PATH="blocked::badbin", BEAM_BLEND_DIR="",
               BEAM_PUZZLE_INFO_JSON="model-link/../data/puzzle.json",
               BEAM_HISTORY_DIR="relative-history")
    env.pop("BEAM_TEST_CSV", None)

    # The same CLI entry point used by torchrun and Slurm, with legacy lookup disabled.
    cli = """
import runpy
from types import SimpleNamespace
from multigpubeamsearch import cluster
def forbidden(*args, **kwargs):
    raise AssertionError("legacy executable lookup")
cluster.shutil = SimpleNamespace(which=forbidden)
runpy.run_module("multigpubeamsearch.cluster_worker", run_name="__main__")
"""
    env["BEAM_NATIVE_LIBRARY"] = str(tmp_path / "missing.so")
    launcher = rank_cli_args(entry) if entry == "native" else [sys.executable, "-c", cli, "--engine", entry]
    process = subprocess.run(
        [*launcher, "--shared-dir", "shared-link/missing/../runs", "--timeout", "10", "--", "rank-probe"],
        cwd=caller, env=env, check=True, capture_output=True, text=True, timeout=20,
    )
    rank_root = shared / "runs" / "cluster-test" / "attempt-0"
    directory = rank_root / "rank-1"
    assert Path(process.stdout.strip()) == directory
    assert json.loads((directory / "launch.json").read_text())["argv"][0] == str(executable)
    assert json.loads((directory / "probe.json").read_text()) == {
        "BEAM_PUZZLE_INFO_JSON": str(model_dir / "data" / "puzzle.json"),
        "BEAM_TEST_CSV": str(caller / "data" / "test.csv"),
        "BEAM_BLEND_DIR": "",
        "BEAM_HISTORY_DIR": "relative-history",
    }
    # A missing executable still goes through the Rust supervisor and reports failure.
    monkeypatch.chdir(caller)
    with pytest.raises(FileNotFoundError, match="rank-probe"):
        cluster.run_cluster_rank(["rank-probe"], shared_dir="shared-link/runs",
                                 environ=dict(torch_env(0), PATH=""), timeout=10, engine="rust")
    assert "rank 0: cannot find native executable: rank-probe" in (rank_root / "FAILED").read_text()


@pytest.mark.skipif(sys.platform != "linux", reason="caller path resolution is exposed on Linux")
@pytest.mark.parametrize(("target", "error_type", "message"), [
    ("broken-link", OSError, "too many scheduler input symlinks"),
    (os.fsdecode(b"non-utf8-\xff"), ValueError, "resolved BEAM_PUZZLE_INFO_JSON path is not valid UTF-8"),
])
def test_rust_rank_input_preparation_failure_stops_peer(tmp_path, target, error_type, message):
    broken = tmp_path / "broken-link"
    broken.symlink_to(target)
    ready = tmp_path / "child-ready"
    probe = f"import pathlib,time; pathlib.Path({str(ready)!r}).touch(); time.sleep(60)"
    def run(rank, script, puzzle):
        return cluster.run_cluster_rank(
            [sys.executable, "-c", script], shared_dir=tmp_path, timeout=15,
            environ=dict(torch_env(rank), BEAM_PUZZLE_INFO_JSON=puzzle), engine="rust",
        )
    with ThreadPoolExecutor(2) as pool:
        peer = pool.submit(run, 0, probe, "")
        deadline = time.monotonic() + 5
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(.02)
        assert ready.exists(), "the healthy rank did not start"
        failure = pool.submit(run, 1, "raise AssertionError('unexpected child launch')", str(broken))
        with pytest.raises(error_type, match=message):
            failure.result(timeout=5)
        with pytest.raises(RuntimeError, match="a peer failed"):
            peer.result(timeout=5)
    assert f"rank 1: {message}" in (
        tmp_path / "cluster-test" / "attempt-0" / "FAILED"
    ).read_text()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux Rust scheduler entry points")
@pytest.mark.parametrize("entry", ["rust", "native"])
@pytest.mark.parametrize("scheduler", ["torchrun", "slurm"])
def test_invalid_scheduler_placement_stops_peer_in_the_same_attempt(tmp_path, entry, scheduler):
    def environment(rank, retry=False):
        if scheduler == "torchrun":
            env = torch_env(rank, world=2, local_world=1)
            env["TORCHELASTIC_RESTART_COUNT"] = str(int(retry))
            root = "cluster-test/attempt-1" if retry else "cluster-test/attempt-0"
        else:
            env = torch_env(rank, world=2, local_world=1)
            for key in ("TORCHELASTIC_RESTART_COUNT", "TORCHELASTIC_RUN_ID"):
                env.pop(key, None)
            step = "8" if retry else "7"
            env.update(SLURM_JOB_ID="41", SLURM_STEP_ID=step, SLURM_STEP_NUM_TASKS="2",
                       SLURM_PROCID=str(rank), SLURM_LOCALID="0", SLURM_NODEID=str(rank),
                       SLURM_STEP_TASKS_PER_NODE="1(x2)", SLURM_GTIDS=str(rank))
            root = f"slurm-41-{step}/attempt-0"
        return env, tmp_path / root

    if scheduler == "torchrun":
        broken = {"LOCAL_RANK": "1"}
        message = "invalid rank or world size"
    else:
        broken = {"SLURM_GTIDS": "bad"}
        message = "invalid Slurm SLURM_GTIDS task list"

    launch = [*rank_cli_args(entry), "--shared-dir", str(tmp_path), "--timeout",
              "20", "--", sys.executable, "-c"]
    env, attempt = environment(0)
    ready = attempt / "rank-0" / "child-ready"
    worker = subprocess.Popen(
        [*launch, "from pathlib import Path; import time; Path('child-ready').touch(); time.sleep(60)"],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        deadline = time.monotonic() + 5
        while not ready.exists():
            assert worker.poll() is None and time.monotonic() < deadline
            time.sleep(.02)

        def reject(rank):
            env, _ = environment(rank)
            rejected = subprocess.run(
                [*launch, "raise AssertionError('unexpected launch')"], env=dict(env, **broken),
                capture_output=True, text=True, timeout=5,
            )
            assert rejected.returncode != 0 and message in rejected.stderr

        reject(0)
        assert not (attempt / "FAILED").exists()
        assert worker.poll() is None

        reject(1)
        _, stderr = worker.communicate(timeout=5)
        assert worker.returncode != 0 and "a peer failed" in stderr
        assert (attempt / "FAILED").read_text().startswith(f"rank 1: {message}")
        assert not (attempt / "rank-1" / "launch.json").exists()
        assert not (attempt / "nccl-id.bin").exists()
    finally:
        if worker.poll() is None:
            worker.terminate()
            worker.communicate(timeout=5)

    def retry(rank):
        env, fresh = environment(rank, retry=True)
        completed = subprocess.run(
            [*launch, "from pathlib import Path; Path('healthy').touch()"], env=env,
            capture_output=True, text=True, timeout=5,
        )
        assert completed.returncode == 0, completed.stderr
        assert (fresh / f"rank-{rank}" / "healthy").is_file()
        assert not (fresh / "FAILED").exists()

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(retry, (0, 1)))


@pytest.mark.parametrize("changes", [
    {}, {"LOCAL_WORLD_SIZE": "0"}, {"RANK": "2"}, {"LOCAL_RANK": "2"},
    {"WORLD_SIZE": "129"}, {"GROUP_RANK": "1"}, {"LOCAL_RANK": "1.0"},
    {"WORLD_SIZE": "00000000002"},
])
def test_scheduler_validation_matches_python(changes):
    from dataclasses import asdict

    env = torch_env(0)
    env.update(changes)
    try:
        expected = cluster._scheduler_rank_python(env)
    except ValueError as error:
        with pytest.raises(ValueError, match=__import__("re").escape(str(error))):
            runtime.resolve_scheduler_rank(env)
        with pytest.raises(ValueError, match=__import__("re").escape(str(error))):
            runtime.validate_cluster_rank(env)
    else:
        expected_fields = {
            "global_rank", "node_rank", "local_rank", "world_size", "local_world_size",
        }
        assert asdict(expected).keys() == expected_fields
        assert json.loads(runtime.resolve_scheduler_rank(env)) == asdict(expected)
        runtime.validate_cluster_rank(env)

@pytest.mark.parametrize("engine", ["python", "rust"])
def test_two_ranks_share_id_and_preserve_native_environment(tmp_path, engine):
    probe = """
import json, os, pathlib
names = ('RANK','LOCAL_RANK','LOCAL_WORLD_SIZE','WORLD_SIZE','GROUP_RANK',
         'CUDA_VISIBLE_DEVICES','BEAM_NCCL_RUN_ID','BEAM_NCCL_ID_FILE',
         'BEAM_CLUSTER_LAUNCH','BEAM_PUZZLE_INFO_JSON','BEAM_HISTORY_MODE')
pathlib.Path('probe.json').write_text(json.dumps({key:os.environ[key] for key in names}))
"""
    def run(rank):
        return cluster.run_cluster_rank([sys.executable, "-c", probe], shared_dir=tmp_path,
                                        environ=torch_env(rank), timeout=20, engine=engine)
    with ThreadPoolExecutor(2) as pool:
        directories = list(pool.map(run, range(2)))
    rows = [json.loads((directory / "probe.json").read_text()) for directory in directories]
    assert [row["RANK"] for row in rows] == ["0", "1"]
    assert [row["LOCAL_RANK"] for row in rows] == ["0", "1"]
    assert {row["WORLD_SIZE"] for row in rows} == {"2"}
    assert {row["BEAM_NCCL_RUN_ID"] for row in rows} == {"cluster-test"}
    assert rows[0]["BEAM_NCCL_ID_FILE"] == rows[1]["BEAM_NCCL_ID_FILE"]
    assert all(row["CUDA_VISIBLE_DEVICES"] == "0,1" and row["BEAM_HISTORY_MODE"] == "disk" for row in rows)
    assert all(row["BEAM_PUZZLE_INFO_JSON"] == str(Path("data/puzzle_info.json").resolve()) for row in rows)
    for rank, directory in enumerate(directories):
        launch = json.loads((directory / "launch.json").read_text())
        assert (launch["rank"], launch["world_size"], launch["local_rank"]) == (rank, 2, rank)
        assert (directory / "native.log").is_file()
    with pytest.raises(FileExistsError):
        run(0)


@pytest.mark.parametrize("engine", ["python", "rust"])
def test_peer_failure_stops_owned_child(tmp_path, engine):
    marker = tmp_path / "child-ready"
    script = "import pathlib,time; pathlib.Path(%r).write_text('ready'); time.sleep(60)" % str(marker)
    def run(rank, command):
        return cluster.run_cluster_rank([sys.executable, "-c", command], shared_dir=tmp_path,
                                        environ=torch_env(rank), timeout=20, engine=engine)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(run, 0, script)
        deadline = time.monotonic() + 10
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(.02)
        assert marker.exists(), "the first rank did not start"
        second = pool.submit(run, 1, "raise SystemExit(7)")
        with pytest.raises(RuntimeError, match="7"):
            second.result(timeout=10)
        with pytest.raises(RuntimeError, match="peer"):
            first.result(timeout=10)
    assert "rank 1" in (tmp_path / "cluster-test/attempt-0/FAILED").read_text()


@pytest.mark.skipif(
    sys.platform != "linux" or not hasattr(os, "pidfd_open"),
    reason="Linux process groups and pidfds",
)
@pytest.mark.parametrize("engine", ["rust", "native"])
@pytest.mark.parametrize("cause", ["peer", "leader"])
def test_failed_scheduler_rank_stops_owned_descendants(tmp_path, engine, cause):
    ready = tmp_path / "descendant-pid"
    release = tmp_path / "exit-leader"
    descendant = """
import os, pathlib, signal, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
ready = pathlib.Path(sys.argv[1])
staging = ready.with_suffix(".tmp")
staging.write_text(str(os.getpid()))
staging.replace(ready)
while True:
    time.sleep(.02)
"""
    wrapper = """
import pathlib, subprocess, sys, time
subprocess.Popen([sys.executable, "-c", sys.argv[1], sys.argv[2]])
release = pathlib.Path(sys.argv[3])
while not release.exists():
    time.sleep(.02)
raise SystemExit(7)
"""
    command = [*rank_cli_args(engine), "--shared-dir", str(tmp_path), "--timeout", "15",
               "--", sys.executable, "-c"]
    worker = subprocess.Popen(
        [*command, wrapper, descendant, str(ready), str(release)],
        env=torch_env(0 if cause == "peer" else 1),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    pidfd = None
    try:
        deadline = time.monotonic() + 10
        while not ready.exists():
            assert worker.poll() is None and time.monotonic() < deadline
            time.sleep(.02)
        pidfd = os.pidfd_open(int(ready.read_text()))
        poll = select.poll()
        poll.register(pidfd, select.POLLIN)
        if cause == "peer":
            peer = subprocess.run(
                [*command, "raise SystemExit(7)"], env=torch_env(1),
                capture_output=True, text=True, timeout=10,
            )
            assert peer.returncode != 0 and "exited 7" in peer.stderr
        else:
            release.touch()
        _, stderr = worker.communicate(timeout=10)
        assert worker.returncode != 0
        assert ("a peer failed" if cause == "peer" else "exited 7") in stderr
        assert poll.poll(2000), "scheduler rank left a live descendant"
        failure = (tmp_path / "cluster-test/attempt-0/FAILED").read_text()
        assert failure.startswith("rank 1:") and "exited 7" in failure
    finally:
        if pidfd is not None:
            try:
                signal.pidfd_send_signal(pidfd, signal.SIGKILL)
            except ProcessLookupError:
                pass
            finally:
                os.close(pidfd)
        if worker.poll() is None:
            release.touch()
            worker.terminate()
            worker.communicate(timeout=10)

    healthy_env = torch_env(0, 1, 1)
    healthy_env["TORCHELASTIC_RESTART_COUNT"] = "1"
    healthy = subprocess.run(
        [*command, "from pathlib import Path; Path('healthy').touch()"], env=healthy_env,
        capture_output=True, text=True, timeout=10,
    )
    assert healthy.returncode == 0, healthy.stderr
    assert (tmp_path / "cluster-test/attempt-1/rank-0/healthy").is_file()
    assert not (tmp_path / "cluster-test/attempt-1/FAILED").exists()


@pytest.mark.parametrize("engine", ["python", "rust"])
def test_timeout_records_failure(tmp_path, engine):
    with pytest.raises(RuntimeError, match="timed out"):
        cluster.run_cluster_rank([sys.executable, "-c", "import time; time.sleep(60)"],
                                shared_dir=tmp_path, environ=torch_env(0, 1, 1),
                                timeout=.5, engine=engine)
    assert "timed out" in (tmp_path / "cluster-test/attempt-0/FAILED").read_text()


@pytest.mark.parametrize("engine", RANK_CLI_ENGINES)
@pytest.mark.parametrize(("layout", "task_ids", "expected_error"), [
    ("block", None, None),
    ("cyclic", "1,3", None),
    ("cyclic", "0,2", "Slurm rank does not match node/local assignment"),
    ("cyclic", "1,1", "invalid Slurm SLURM_GTIDS task list"),
    ("cyclic", "1,4", "invalid Slurm SLURM_GTIDS task list"),
    ("cyclic", "1", "invalid Slurm SLURM_GTIDS task list"),
])
def test_slurm_step_rank_cli(tmp_path, engine, layout, task_ids, expected_error):
    rank, local, local_size, world, counts = (
        (12, 4, 6, 14, "8,6") if layout == "block" else (1, 0, 2, 4, "2(x2)")
    )
    env = dict(os.environ, SLURM_PROCID=str(rank), SLURM_LOCALID=str(local), SLURM_NODEID="1",
               SLURM_STEP_NUM_TASKS=str(world), SLURM_STEP_TASKS_PER_NODE=counts,
               SLURM_JOB_ID="99", SLURM_STEP_ID="2", CUDA_VISIBLE_DEVICES="GPU-four")
    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "TORCHELASTIC_RUN_ID",
                 "TORCHELASTIC_RESTART_COUNT", "SLURM_RESTART_COUNT", "SLURM_GTIDS"):
        env.pop(name, None)
    if task_ids is not None:
        env["SLURM_GTIDS"] = task_ids
    probe = "import json,os;print(json.dumps([os.environ[k] for k in ('RANK','GROUP_RANK','LOCAL_RANK','LOCAL_WORLD_SIZE','CUDA_VISIBLE_DEVICES')]))"
    command = [*rank_cli_args(engine), "--shared-dir", str(tmp_path),
               "--", sys.executable, "-c", probe]
    worker = subprocess.run(command, env=env, capture_output=True, text=True, timeout=20)
    if expected_error:
        assert worker.returncode != 0 and expected_error in worker.stderr
        if engine == "python":
            assert not (tmp_path / "slurm-99-2").exists()
            with pytest.raises(ValueError, match=expected_error):
                cluster._scheduler_rank_python(env)
        else:
            attempt = tmp_path / "slurm-99-2" / "attempt-0"
            assert (attempt / "FAILED").read_text() == f"rank {rank}: {expected_error}\n"
            assert not (attempt / f"rank-{rank}" / "native.log").exists()
            assert not (attempt / "nccl-id.bin").exists()
        return
    assert worker.returncode == 0, worker.stderr
    worker_placement = cluster.ScheduledRank(rank, 1, local, world, local_size)
    if engine == "python":
        assert cluster._scheduler_rank_python(env) == worker_placement
    rank_dir = tmp_path / f"slurm-99-2/attempt-0/rank-{rank}"
    first_log = (rank_dir / "native.log").read_text()
    assert json.loads(first_log) == [str(rank), "1", str(local), str(local_size), "GPU-four"]
    if layout == "block":
        # Requeue can reuse both the job ID and its first step ID.
        retried = subprocess.run(
            command, env=dict(env, SLURM_RESTART_COUNT="1"),
            capture_output=True, text=True, timeout=20,
        )
        assert retried.returncode == 0, retried
        retry_dir = tmp_path / "slurm-99-2" / "attempt-1" / f"rank-{rank}"
        assert Path(retried.stdout.strip()) == retry_dir
        assert (retry_dir / "native.log").read_text() == first_log
        assert (rank_dir / "native.log").read_text() == first_log


@pytest.mark.parametrize("engine", RANK_CLI_ENGINES)
@pytest.mark.parametrize("local_rank_flag", ["--local-rank", "--local_rank"])
def test_torchrun_local_rank_flag_aliases_preserve_scheduler_assignment(tmp_path, engine, local_rank_flag):
    env = torch_env(1)
    probe = "import json,os;print(json.dumps([os.environ['RANK'],os.environ['LOCAL_RANK'],os.environ['WORLD_SIZE']]))"
    worker = subprocess.run(
        [*rank_cli_args(engine), "--shared-dir", str(tmp_path), f"{local_rank_flag}=1",
         "--", sys.executable, "-c", probe],
        env=env, capture_output=True, text=True, timeout=20,
    )
    assert worker.returncode == 0, worker.stderr
    log = tmp_path / "cluster-test/attempt-0/rank-1/native.log"
    assert json.loads(log.read_text()) == ["1", "1", "2"]


@pytest.mark.skipif(sys.platform != "linux", reason="Linux rank CLI")
def test_native_rank_cli_requires_shared_dir_value(tmp_path):
    worker = subprocess.run(
        [*rank_cli_args("native"), "--shared-dir", "--local-rank=1", "--", sys.executable, "-c", "pass"],
        cwd=tmp_path, env=torch_env(0, 1, 1), capture_output=True, text=True, timeout=20,
    )
    assert worker.returncode != 0
    assert "missing value for --shared-dir" in worker.stderr
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(os.name != "posix", reason="POSIX SIGTERM semantics")
@pytest.mark.parametrize("engine", [
    *RANK_CLI_ENGINES,
    *(pytest.param(f"{engine}-group", marks=pytest.mark.skipif(
        not hasattr(os, "pidfd_open"), reason="Linux pidfd needed to order process exits",
    )) for engine in ("native", "rust")),
])
def test_worker_sigterm_publishes_failure_and_reaps_child(tmp_path, engine):
    signal_group = engine.endswith("-group")
    engine = engine.removesuffix("-group")
    command = rank_cli_args(engine)
    if signal_group and engine == "rust":
        # Wait inside the installed CLI's Python signal handler until the scoped
        # Rust thread has returned the successful native child result.
        command = [sys.executable, "-c", """
import os, signal, time
from multigpubeamsearch.cluster_worker import main
from multigpubeamsearch.rust_control import extension

extension()
original_signal = signal.signal
threads = set(os.listdir('/proc/self/task'))

def intercept(signum, handler):
    if signum != signal.SIGTERM:
        return original_signal(signum, handler)

    def delayed(*args):
        deadline = time.monotonic() + 5
        while set(os.listdir('/proc/self/task')) - threads:
            if time.monotonic() >= deadline:
                raise TimeoutError('Rust rank request did not complete during the signal')
            time.sleep(.01)
        handler(*args)

    return original_signal(signum, delayed)

signal.signal = intercept
raise SystemExit(main())
""", "--engine", engine]
    ready = tmp_path / "ready"
    terminated = tmp_path / "terminated"
    probe = """
import os, pathlib, signal, sys, time
def stop(*_):
    pathlib.Path(sys.argv[2]).write_text('terminated')
    raise SystemExit(0)
signal.signal(signal.SIGTERM, stop)
ready = pathlib.Path(sys.argv[1])
staging = ready.with_suffix(".tmp")
staging.write_text(str(os.getpid()))
staging.replace(ready)
while True: time.sleep(.02)
"""
    worker = subprocess.Popen([*command,
        "--shared-dir", str(tmp_path), "--", sys.executable,
        "-c", probe, str(ready), str(terminated)], env=torch_env(0, 1, 1),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=signal_group)
    try:
        deadline = time.monotonic() + 15
        while not ready.exists() and time.monotonic() < deadline and worker.poll() is None:
            time.sleep(.02)
        assert ready.exists(), worker.communicate(timeout=2) if worker.poll() is not None else "worker did not start"
        if signal_group:
            # Order a Torch Elastic supervisor signal and an independently
            # terminating native rank before the supervisor can observe either.
            child = int(ready.read_text())
            pidfd = os.pidfd_open(child)
            try:
                worker.send_signal(signal.SIGSTOP)
                _, status = os.waitpid(worker.pid, os.WUNTRACED)
                assert os.WIFSTOPPED(status)
                os.killpg(worker.pid, signal.SIGTERM)
                signal.pidfd_send_signal(pidfd, signal.SIGTERM)
                poll = select.poll()
                poll.register(pidfd, select.POLLIN)
                assert poll.poll(5000), "the native child did not exit"
                worker.send_signal(signal.SIGCONT)
            finally:
                os.close(pidfd)
        else:
            worker.send_signal(signal.SIGTERM)
        worker.communicate(timeout=10)
        assert worker.returncode == 128 + signal.SIGTERM
        assert terminated.read_text() == "terminated"
        failure = tmp_path / "cluster-test/attempt-0/FAILED"
        assert failure.is_file()
        if engine == "native" or signal_group:
            assert "native rank cancelled" in failure.read_text()
    finally:
        if worker.poll() is None:
            if signal_group:
                os.killpg(worker.pid, signal.SIGKILL)
            else:
                worker.kill()
            worker.wait()

def test_installed_rust_scheduler_rank_resolves_torchrun_and_slurm():
    resolver = getattr(runtime, "resolve_scheduler_rank", None)
    assert callable(resolver), "the installed Rust runtime does not return its scheduler rank"

    torchrun = torch_env(1)
    assert json.loads(resolver(torchrun)) == {
        "global_rank": 1,
        "node_rank": 0,
        "local_rank": 1,
        "world_size": 2,
        "local_world_size": 2,
    }

    slurm = {
        "SLURM_PROCID": "12",
        "SLURM_LOCALID": "4",
        "SLURM_NODEID": "1",
        "SLURM_STEP_NUM_TASKS": "14",
        "SLURM_STEP_TASKS_PER_NODE": "8,6",
    }
    assert json.loads(resolver(slurm)) == {
        "global_rank": 12,
        "node_rank": 1,
        "local_rank": 4,
        "world_size": 14,
        "local_world_size": 6,
    }
    with pytest.raises(ValueError, match="rank or world size"):
        resolver(dict(torchrun, RANK="2"))


def test_public_scheduler_rank_uses_installed_rust_then_legacy_fallback(monkeypatch):
    from multigpubeamsearch import rust_control

    native_resolver = rust_control.resolve_scheduler_rank
    observed = []

    def observe(environment):
        observed.append(dict(environment))
        return native_resolver(environment)

    monkeypatch.setattr(rust_control, "resolve_scheduler_rank", observe)
    python_fallback = cluster._scheduler_rank_python

    def forbidden_fallback(*_args, **_kwargs):
        pytest.fail("the installed Rust scheduler path fell back to Python")

    monkeypatch.setattr(cluster, "_scheduler_rank_python", forbidden_fallback)
    environment = torch_env(1)
    assert cluster.scheduler_rank(environment) == cluster.ScheduledRank(1, 0, 1, 2, 2)
    assert observed == [environment]

    monkeypatch.setattr(rust_control, "resolve_scheduler_rank", lambda _environment: None)
    monkeypatch.setattr(cluster, "_scheduler_rank_python", python_fallback)
    assert cluster.scheduler_rank(environment) == python_fallback(environment)


@pytest.mark.parametrize(
    "local_rank,visible_devices,expected",
    [(7, 1, 0), (0, 4, 0), (3, 4, 3), (-1, 4, -1)],
)
def test_installed_rust_cuda_ordinal_matches_scheduler_mapping(
    local_rank, visible_devices, expected
):
    resolver = getattr(runtime, "resolve_cuda_ordinal", None)
    assert callable(resolver), "the installed Rust runtime lacks CUDA ordinal resolution"
    assert getattr(runtime, "CLUSTER_DEVICE_BINDING_VERSION", None) == 1
    assert resolver(local_rank, visible_devices) == expected


def test_installed_rust_cuda_ordinal_rejects_invalid_visibility_and_rank():
    resolver = getattr(runtime, "resolve_cuda_ordinal", None)
    assert callable(resolver)
    with pytest.raises(ValueError, match="no visible CUDA devices"):
        resolver(0, 0)
    with pytest.raises(ValueError, match="LOCAL_RANK exceeds the visible CUDA devices"):
        resolver(4, 4)


def test_public_cuda_ordinal_uses_rust_and_preserves_legacy_fallback(monkeypatch):
    from multigpubeamsearch import rust_control

    observed = []
    native_resolver = rust_control.resolve_cuda_ordinal
    python_fallback = cluster._cuda_ordinal_python

    def observe(local_rank, visible_devices):
        observed.append((local_rank, visible_devices))
        return native_resolver(local_rank, visible_devices)

    def forbidden_fallback(*_args, **_kwargs):
        pytest.fail("the installed Rust CUDA ordinal path fell back to Python")

    monkeypatch.setattr(rust_control, "resolve_cuda_ordinal", observe)
    monkeypatch.setattr(cluster, "_cuda_ordinal_python", forbidden_fallback)
    assert cluster.ScheduledRank(3, 0, 3, 4, 4).cuda_ordinal(4) == 3
    assert cluster.ScheduledRank(0, 0, 9, 9, 1).cuda_ordinal(1) == 0
    assert observed == [(3, 4), (9, 1)]

    monkeypatch.setattr(rust_control, "resolve_cuda_ordinal", lambda *_args: None)
    monkeypatch.setattr(cluster, "_cuda_ordinal_python", python_fallback)
    assert cluster.ScheduledRank(1, 0, 1, 2, 2).cuda_ordinal(2) == 1

    monkeypatch.setattr(
        rust_control, "resolve_cuda_ordinal",
        lambda *_args: (_ for _ in ()).throw(NativeUnavailable("incompatible resolver")),
    )
    with pytest.raises(ValueError, match="incompatible resolver"):
        cluster.ScheduledRank(1, 0, 1, 2, 2).cuda_ordinal(2)


def test_installed_rust_cuda_visibility_drives_public_mapping_and_fallback(monkeypatch):
    from multigpubeamsearch import backend, rust_control

    native_resolver = rust_control.resolve_cuda_visibility
    python_fallback = backend._cuda_visibility_python
    observed = []

    def observe(devices, inherited):
        observed.append((tuple(devices), inherited))
        return native_resolver(devices, inherited)

    def forbidden_fallback(*_args, **_kwargs):
        pytest.fail("installed Rust CUDA visibility path fell back to Python")

    monkeypatch.setattr(rust_control, "resolve_cuda_visibility", observe)
    monkeypatch.setattr(backend, "_cuda_visibility_python", forbidden_fallback)
    source = {
        "PATH": "safe",
        "CUDA_VISIBLE_DEVICES": " GPU-a, GPU-b ,GPU-c ",
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "RANK": "3",
        "NCCL_DEBUG": "TRACE",
    }
    mapped = backend.cuda_visibility((2, 0), source)
    assert mapped == "GPU-c,GPU-a"
    assert observed == [((2, 0), source["CUDA_VISIBLE_DEVICES"])]

    monkeypatch.setattr(rust_control, "resolve_cuda_visibility", lambda *_args: None)
    monkeypatch.setattr(backend, "_cuda_visibility_python", python_fallback)
    legacy = backend.cuda_visibility((1, 1), source)
    assert legacy == "GPU-b,GPU-b"

    monkeypatch.setattr(rust_control, "resolve_cuda_visibility", native_resolver)
    with pytest.raises(NativeUnavailable, match="cannot map selected devices"):
        backend.cuda_visibility((1,), {
            "CUDA_VISIBLE_DEVICES": "GPU-a,-1",
        })


def test_installed_rust_child_environment_controls_public_child_setup_and_fallback(monkeypatch):
    from multigpubeamsearch import backend, rust_control

    native_resolver = rust_control.resolve_child_environment
    python_fallback = backend._child_environment_python
    observed = []

    def observe(environment, devices, nccl_id_file):
        observed.append((dict(environment), tuple(devices), nccl_id_file))
        return native_resolver(environment, devices, nccl_id_file)

    def forbidden_fallback(*_args, **_kwargs):
        pytest.fail("installed Rust child-environment path fell back to Python")

    source = {
        "PATH": "safe",
        "CUDA_VISIBLE_DEVICES": " GPU-a, GPU-b ,GPU-c ",
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "RANK": "3",
        "ROLE_RANK": "2",
        "MASTER_ADDR": "coordinator",
        "NCCL_DEBUG": "TRACE",
        "BEAM_WEIGHT_DIR": "wrong",
        "STREAM4_BATCH_ALIGNMENT": "999",
        "PUBLISH_RESULTS": "1",
        "RESULTS_INGEST_TOKEN": "filtered",
        "CUSTOM_VALUE": "kept",
    }
    monkeypatch.setattr(rust_control, "resolve_child_environment", observe)
    monkeypatch.setattr(backend, "_child_environment_python", forbidden_fallback)
    env = backend.child_environment((2, 0), Path("/rank"), source)
    assert env == {
        "PATH": "safe",
        "CUSTOM_VALUE": "kept",
        "CUDA_VISIBLE_DEVICES": "GPU-c,GPU-a",
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "BEAM_NCCL_ID_FILE": "/rank/nccl-id.bin",
    }
    assert observed == [(source, (2, 0), "/rank/nccl-id.bin")]

    monkeypatch.setattr(rust_control, "resolve_child_environment", lambda *_args: None)
    monkeypatch.setattr(rust_control, "resolve_cuda_visibility", lambda *_args: None)
    monkeypatch.setattr(backend, "_child_environment_python", python_fallback)
    legacy = backend.child_environment((1, 1), Path("/legacy"), source)
    assert legacy["CUDA_VISIBLE_DEVICES"] == "GPU-b,GPU-b"
    assert legacy["BEAM_NCCL_ID_FILE"] == "/legacy/nccl-id.bin"
    assert "RANK" not in legacy and "NCCL_DEBUG" not in legacy

    monkeypatch.setattr(rust_control, "resolve_child_environment", native_resolver)
    with pytest.raises(NativeUnavailable, match="cannot map selected devices"):
        backend.child_environment((1,), Path("/invalid"), {
            "CUDA_VISIBLE_DEVICES": "GPU-a,-1",
        })


def test_installed_rust_runtime_device_plan_controls_public_selection_and_fallback(monkeypatch):
    from types import SimpleNamespace
    import torch
    from multigpubeamsearch import backend, rust_control

    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "TORCHELASTIC_RUN_ID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(backend.platform, "system", lambda: "Linux")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 3)

    native_resolver = rust_control.resolve_runtime_device_plan
    observed = []

    def observe(cuda_available, visible_count, explicit, num_gpus, graph_devices):
        observed.append((cuda_available, visible_count, explicit, num_gpus, graph_devices))
        return native_resolver(cuda_available, visible_count, explicit, num_gpus, graph_devices)

    def forbidden(*_args, **_kwargs):
        pytest.fail("public runtime device selection bypassed the Rust plan")

    monkeypatch.setattr(rust_control, "resolve_runtime_device_plan", observe)
    monkeypatch.setattr(rust_control, "resolve_runtime_devices", forbidden)
    monkeypatch.setattr(backend, "_resolve_runtime_devices_python", forbidden)
    options = SimpleNamespace(devices=(2, 0), num_gpus=None)
    assert backend.runtime_devices(object(), options) == (2, 0)
    assert observed == [(True, 3, (2, 0), None, ())]

    monkeypatch.setattr(rust_control, "resolve_runtime_device_plan", lambda *_args: None)
    monkeypatch.setattr(rust_control, "resolve_runtime_devices", lambda *_args: (1, 0))
    assert backend.runtime_devices(object(), options) == (1, 0)


def test_installed_rust_runtime_device_plan_rejects_missing_cuda_before_count(monkeypatch):
    from types import SimpleNamespace
    import torch
    from multigpubeamsearch import backend

    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "TORCHELASTIC_RUN_ID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(backend.platform, "system", lambda: "Linux")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def forbidden_count():
        pytest.fail("device count should not be queried when CUDA is unavailable")

    monkeypatch.setattr(torch.cuda, "device_count", forbidden_count)
    with pytest.raises(NativeUnavailable, match="native beam requires available CUDA devices"):
        backend.runtime_devices(object(), SimpleNamespace(devices=(0,), num_gpus=None))


def test_installed_rust_search_environment_controls_public_permutation_launch(monkeypatch):
    from multigpubeamsearch import backend, rust_control

    native_resolver = rust_control.resolve_search_environment
    python_fallback = backend._runtime_search_environment_python
    observed = []

    def observe(*args):
        observed.append(args)
        return native_resolver(*args)

    def forbidden(*_args, **_kwargs):
        pytest.fail("installed Rust search environment plan fell back to Python")

    monkeypatch.setattr(rust_control, "resolve_search_environment", observe)
    monkeypatch.setattr(backend, "_runtime_search_environment_python", forbidden)
    values = (
        "/run/puzzle_info.json", "/run/test.csv", "/models/weights",
        "/run", 3, 17,
    )
    expected = {
        "BEAM_GENERATOR_PATH": "/run/puzzle_info.json",
        "BEAM_PUZZLE_INFO_JSON": "/run/puzzle_info.json",
        "BEAM_TEST_CSV": "/run/test.csv",
        "BEAM_WEIGHT_DIR": "/models/weights",
        "BEAM_RUNTIME_CONFIG_MODE": "auto",
        "BEAM_SOLVED_NEIGHBORHOOD_RADIUS": "3",
        "BEAM_SOLVED_NEIGHBORHOOD_MAX_ENTRIES": "17",
        "BEAM_STREAM2_SUFFIX_RADIUS": "0",
        "BEAM_SOLVE_BUCKET_MODE": "0",
        "BEAM_HISTORY_MODE": "disk",
        "BEAM_HISTORY_DIR": "/run/history",
        "BEAM_HISTORY_DISK_PATH": "/run/history",
    }
    assert backend.runtime_search_environment(*values) == expected
    assert observed == [values]

    monkeypatch.setattr(rust_control, "resolve_search_environment", lambda *_args: None)
    monkeypatch.setattr(backend, "_runtime_search_environment_python", python_fallback)
    assert backend.runtime_search_environment(*values) == expected


def test_installed_rust_model_environment_controls_public_permutation_launch_and_fallback(monkeypatch):
    from types import SimpleNamespace
    from pathlib import Path
    from multigpubeamsearch import backend, rust_control

    native_resolver = rust_control.resolve_search_model_environment
    python_fallback = backend._search_model_environment_python
    observed = []

    ensemble = SimpleNamespace(
        backend="ensemble",
        weights_dir=Path("/models/blend"),
        manifest={"ensemble": {"models": [{"weights_dir": "head-a"}]}},
        artifact_hash="a" * 64,
    )
    runtime = SimpleNamespace(build_metadata={"inference_backend": "cutlass"})

    def observe(request):
        observed.append(dict(request))
        return native_resolver(request)

    def forbidden(*_args, **_kwargs):
        pytest.fail("installed Rust model environment path fell back to Python")

    monkeypatch.setattr(rust_control, "resolve_search_model_environment", observe)
    monkeypatch.setattr(backend, "_search_model_environment_python", forbidden)
    assert backend.search_model_environment(
        ensemble, runtime, graph_hash="b" * 64, mlp_host_binding=False
    ) == {
        "BEAM_BLEND_DIR": "/models/blend",
        "BEAM_WEIGHT_DIR": "/models/blend/head-a",
        "BEAM_ENSEMBLE_BACKEND": "cutlass",
        "BEAM_STREAM1_EXECUTOR": "libtorch_eager",
    }
    assert observed == [{
        "model_backend": "ensemble",
        "ensemble_blend_dir": "/models/blend",
        "ensemble_first_weights_dir": "/models/blend/head-a",
        "inference_backend": "cutlass",
        "mlp_host_binding": None,
    }]

    mlp = SimpleNamespace(
        backend="mlp",
        weights_dir=Path("/models/mlp"),
        manifest={},
        artifact_hash="c" * 64,
    )
    mlp_env = backend.search_model_environment(
        mlp, runtime, graph_hash="d" * 64, mlp_host_binding=True
    )
    assert mlp_env == {
        "BEAM_MLP_GRAPH_HASH": "d" * 64,
        "BEAM_MLP_ARTIFACT_HASH": "c" * 64,
    }

    monkeypatch.setattr(rust_control, "resolve_search_model_environment", lambda _request: None)
    monkeypatch.setattr(backend, "_search_model_environment_python", python_fallback)
    assert backend.search_model_environment(
        ensemble, runtime, graph_hash="b" * 64, mlp_host_binding=False
    ) == {
        "BEAM_BLEND_DIR": "/models/blend",
        "BEAM_WEIGHT_DIR": "/models/blend/head-a",
        "BEAM_ENSEMBLE_BACKEND": "cutlass",
        "BEAM_STREAM1_EXECUTOR": "libtorch_eager",
    }

    from multigpubeamsearch.errors import NativeUnavailable

    def rejected(_request):
        raise NativeUnavailable("incompatible Rust model environment")

    monkeypatch.setattr(rust_control, "resolve_search_model_environment", rejected)
    with pytest.raises(NativeUnavailable, match="incompatible Rust model environment"):
        backend.search_model_environment(
            ensemble, runtime, graph_hash="b" * 64, mlp_host_binding=False
        )


def test_installed_rust_search_policy_environment_controls_public_launch_and_fallback(monkeypatch):
    from types import SimpleNamespace
    from multigpubeamsearch import backend, rust_control
    from multigpubeamsearch.errors import NativeUnavailable

    native_resolver = rust_control.resolve_search_policy_environment
    python_fallback = backend._search_policy_environment_python
    observed = []

    def observe(request):
        observed.append(dict(request))
        return native_resolver(request)

    def forbidden(*_args, **_kwargs):
        pytest.fail("installed Rust search policy path fell back to Python")

    monkeypatch.setattr(rust_control, "resolve_search_policy_environment", observe)
    monkeypatch.setattr(backend, "_search_policy_environment_python", forbidden)
    collect = SimpleNamespace(
        solution_mode="collect",
        collect_extra_depths=4,
        max_collected_solutions=123,
    )
    assert backend.search_policy_environment(collect) == {
        "BEAM_SOLVE_BUCKET_MODE": "1",
        "BEAM_SOLVE_BUCKET_EXTRA_DEPTHS": "4",
        "BEAM_SOLVE_BUCKET_MAX_SOLUTIONS": "123",
        "BEAM_SOLVE_BUCKET_RESULT_TSV": "collected-solutions.tsv",
    }
    assert observed == [{
        "solution_mode": "collect",
        "collect_extra_depths": 4,
        "max_collected_solutions": 123,
    }]
    with pytest.raises(NativeUnavailable, match="solution_mode must be first or collect"):
        rust_control.resolve_search_policy_environment({
            "solution_mode": "invalid",
            "collect_extra_depths": 4,
            "max_collected_solutions": 123,
        })

    first = SimpleNamespace(
        solution_mode="first",
        collect_extra_depths=1,
        max_collected_solutions=2000,
    )
    monkeypatch.setattr(rust_control, "resolve_search_policy_environment", lambda _request: None)
    monkeypatch.setattr(backend, "_search_policy_environment_python", python_fallback)
    assert backend.search_policy_environment(first) == {
        "BEAM_SOLVE_BUCKET_MODE": "0",
        "BEAM_SOLVE_BUCKET_EXTRA_DEPTHS": "1",
        "BEAM_SOLVE_BUCKET_MAX_SOLUTIONS": "2000",
        "BEAM_SOLVE_BUCKET_RESULT_TSV": "collected-solutions.tsv",
    }

    def rejected(_request):
        raise NativeUnavailable("incompatible Rust search policy environment")

    monkeypatch.setattr(rust_control, "resolve_search_policy_environment", rejected)
    with pytest.raises(NativeUnavailable, match="incompatible Rust search policy environment"):
        backend.search_policy_environment(first)


def test_installed_rust_local_rank_launcher_preserves_rank_contract_and_reaps_failed_peer(tmp_path, monkeypatch):
    from multigpubeamsearch import backend, local_launcher
    from multigpubeamsearch.errors import NativeBackendError

    assert getattr(extension(), "CLUSTER_LOCAL_RANKS_VERSION", None) == 1
    monkeypatch.setattr(
        local_launcher.subprocess,
        "Popen",
        lambda *_args, **_kwargs: pytest.fail("installed Rust local launcher fell back to Python"),
    )
    code = (
        "import json, os, pathlib, sys; "
        "world, rank = map(int, sys.argv[1:3]); "
        "pathlib.Path(os.environ['MARKER_DIR'], str(rank)).write_text(json.dumps({"
        "'rank': int(os.environ['RANK']), 'world': int(os.environ['WORLD_SIZE']), "
        "'local_rank': int(os.environ['LOCAL_RANK']), 'threads': os.environ['OMP_NUM_THREADS'], "
        "'run_id': os.environ['BEAM_NCCL_RUN_ID']})); "
        "print('rank', rank, flush=True)"
    )
    markers = tmp_path / "markers"
    markers.mkdir()
    worker_logs = tmp_path / "worker-logs"
    worker_logs.mkdir()
    log_path = tmp_path / "launcher.log"
    elapsed = local_launcher.run_local_ranks(
        [sys.executable, "-c", code],
        world_size=2,
        cwd=tmp_path,
        env=dict(os.environ, MARKER_DIR=str(markers)),
        timeout=10,
        log_path=log_path,
        worker_logs=worker_logs,
    )
    assert elapsed >= 0
    observations = [json.loads((markers / str(rank)).read_text()) for rank in range(2)]
    assert [(row["rank"], row["world"], row["local_rank"], row["threads"]) for row in observations] == [
        (0, 2, 0, "1"), (1, 2, 1, "1")
    ]
    assert len({row["run_id"] for row in observations}) == 1
    assert observations[0]["run_id"].startswith("native-local-")
    for rank in range(2):
        row_dir = worker_logs / "native" / "attempt_0" / str(rank)
        assert json.loads((row_dir / "command.json").read_text()) == [
            sys.executable, "-c", code, "2", str(rank)
        ]

    from multigpubeamsearch.backend import collect_worker_logs
    metadata = collect_worker_logs(
        worker_logs, log_path, tmp_path / "native.log", 2, strict=True
    )
    assert metadata["worker_logs_complete"] is True

    failing_logs = tmp_path / "failing-worker-logs"
    failing_logs.mkdir()
    failure_code = (
        "import sys, time; "
        "rank = int(sys.argv[2]); "
        "sys.exit(7) if rank == 0 else time.sleep(30)"
    )
    started = time.monotonic()
    with pytest.raises(NativeBackendError, match="native local ranks failed"):
        local_launcher.run_local_ranks(
            [sys.executable, "-c", failure_code],
            world_size=2,
            cwd=tmp_path,
            env=dict(os.environ),
            timeout=10,
            log_path=tmp_path / "failing-launcher.log",
            worker_logs=failing_logs,
        )
    assert time.monotonic() - started < 5


@pytest.mark.skipif(sys.platform != "linux", reason="Linux scheduled permutation job")
@pytest.mark.parametrize("mismatch", [
    "beam", "input", "inline-start", "missing-input", "job-fifo",
    "weights-bytes", "weights-override", "unlisted-model", "ensemble-escape", "overlap",
])
def test_installed_scheduled_permutation_checks_agreement_before_launch(tmp_path, mismatch):
    from hashlib import sha256

    def artifact(path):
        content = path.read_bytes()
        return {"path": str(path), "sha256": sha256(content).hexdigest(), "bytes": len(content)}

    runner = tmp_path / "rank-probe"
    runner.write_text(r"""#!/bin/sh
: > started
set -eu
printf '%s\n' "$#" "$1" "$2" "$3" "$RANK" "$WORLD_SIZE" "$LOCAL_RANK" \
    "$CUDA_VISIBLE_DEVICES" "$BEAM_B_MICRO" "$BEAM_START_STATE_FILE" >> started
cat "$BEAM_START_STATE_FILE" >> started
printf '%s\n' "$BEAM_WEIGHT_DIR" "$BEAM_BLEND_DIR" >> started
cat "$BEAM_WEIGHT_DIR/input_bias.fp16" "$BEAM_BLEND_DIR/member/output_bias.fp16" >> started
""", encoding="utf-8")
    runner.chmod(0o755)
    start = tmp_path / "start.txt"
    start.write_text("1 0 2\n", encoding="utf-8")
    inputs = {"BEAM_START_STATE_FILE": artifact(start)}
    for key, name in (
        ("BEAM_PUZZLE_INFO_JSON", "center.json"),
        ("BEAM_TEST_CSV", "puzzles.csv"),
        ("BEAM_GENERATOR_PATH", "generators.json"),
    ):
        fixture = tmp_path / name
        fixture.write_text("scheduler input fixture\n", encoding="utf-8")
        inputs[key] = artifact(fixture)
    blend = tmp_path / "blend"
    weights = blend / "member"
    weights.mkdir(parents=True)
    weight = weights / "input_bias.fp16"
    weight.write_bytes(b"base\n")
    blend_weight = weights / "output_bias.fp16"
    blend_weight.write_bytes(b"head\n")
    ensemble = blend / "ensemble.json"
    ensemble.write_text(json.dumps({"models": [{"weights_dir": "member"}]}), encoding="utf-8")

    def model_directory(directory, *paths):
        return {"directory": str(directory), "files": [
            dict(artifact(path), path=path.relative_to(directory).as_posix()) for path in paths
        ]}

    job = {
        "version": 1,
        "world_size": 2,
        "puzzle_id": 17,
        "forward_depth": 7,
        "beam_width": 4096,
        "runner": artifact(runner),
        "weights": model_directory(weights, weight, blend_weight),
        "blend": model_directory(blend, blend_weight, ensemble, weight),
        "environment": {"BEAM_B_MICRO": "1234"},
        "inputs": inputs,
    }
    rank_jobs = [tmp_path / f"job-rank-{rank}.json" for rank in range(2)]
    launchers = [
        [sys.executable, "-m", "multigpubeamsearch.cluster_worker"],
        [worker_executable(), "cluster-rank"],
    ]
    shared = tmp_path / "shared"

    def launch(attempt, override, prepared=None, *, second_job=None):
        paths = [prepared, prepared] if prepared is not None else rank_jobs.copy()
        if prepared is None:
            for rank, path in enumerate(paths):
                payload = job if rank == 0 else dict(job, **override)
                path.write_text(json.dumps(payload), encoding="utf-8")
        if second_job is not None:
            paths[1] = second_job

        def invoke(rank):
            env = dict(torch_env(rank, local_world=1),
                       TORCHELASTIC_RESTART_COUNT=str(attempt), CUDA_VISIBLE_DEVICES=str(rank),
                       BEAM_B_MICRO="777", BEAM_START_STATE_FILE="ambient-start.txt",
                       BEAM_WEIGHT_DIR="ambient-weights", BEAM_BLEND_DIR="ambient-blend")
            return subprocess.run(
                [*launchers[rank], "--shared-dir", str(shared), "--timeout", "10",
                 "--job", str(paths[rank])],
                cwd=tmp_path, env=env, capture_output=True, text=True,
                timeout=8 if second_job is not None else 20,
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            return list(pool.map(invoke, range(2)))

    prepared = None
    second_job = None
    if mismatch == "beam":
        override, message = {"beam_width": 4100}, "scheduled jobs disagree"
    elif mismatch == "input":
        changed = dict(inputs["BEAM_START_STATE_FILE"], sha256="0" * 64)
        override = {"inputs": dict(inputs, BEAM_START_STATE_FILE=changed)}
        message = "artifact changed"
    elif mismatch == "inline-start":
        override = {"environment": dict(job["environment"], BEAM_START_STATE_TEXT="0 1 2")}
        message = "scheduled job cannot set environment variable BEAM_START_STATE_TEXT"
    elif mismatch == "missing-input":
        override = {"inputs": {key: pin for key, pin in inputs.items() if key != "BEAM_GENERATOR_PATH"}}
        message = "scheduled job requires pinned input BEAM_GENERATOR_PATH"
    elif mismatch == "job-fifo":
        second_job = tmp_path / "rank-job.fifo"
        os.mkfifo(second_job)
        override, message = {}, "scheduled job must be a regular file"
    elif mismatch == "weights-bytes":
        spec = tmp_path / "paths.json"
        spec.write_text(json.dumps(dict(
            job,
            runner=runner.name,
            weights=weights.relative_to(tmp_path).as_posix(),
            blend=blend.name,
            inputs={key: Path(pin["path"]).name for key, pin in inputs.items()},
        )), encoding="utf-8")
        cwd = tmp_path / "prepare-cwd"
        cwd.mkdir()
        prepared = cwd / "prepared.json"
        cli = Path(sys.executable).with_name("multigpubeamsearch")
        args = [str(cli), "cluster-prepare", "--spec", "../paths.json", "--output"]

        def prepare(output):
            return subprocess.run(
                [*args, str(output)], cwd=cwd, capture_output=True, text=True, timeout=20,
            )

        written = prepare(prepared.name)
        assert written.returncode == 0, written
        original_job = prepared.read_bytes()
        existing = prepare(prepared.name)
        assert existing.returncode != 0 and "already exists" in existing.stderr, existing
        assert prepared.read_bytes() == original_job

        model_alias = cwd / "model"
        model_alias.symlink_to(weights, target_is_directory=True)
        inside_model = prepare("model/other.json")
        assert inside_model.returncode != 0 and "outside the model directories" in inside_model.stderr
        assert not (weights / "other.json").exists()
        weight.write_bytes(b"swap\n")
        override, message = {}, "scheduled model artifact: artifact changed"
    elif mismatch == "weights-override":
        override = {"environment": dict(job["environment"], BEAM_WEIGHT_DIR=str(blend))}
        message = "scheduled job cannot set environment variable BEAM_WEIGHT_DIR"
    elif mismatch == "unlisted-model":
        extra = weights / "unlisted.fp16"
        extra.write_bytes(b"unbound")
        override, message = {}, "unlisted scheduled model file: member/unlisted.fp16"
    elif mismatch == "overlap":
        changed = dict(job["weights"]["files"][0], sha256="0" * 64)
        override = {"weights": dict(job["weights"], files=[changed, job["weights"]["files"][1]])}
        message = "overlapping scheduled model pins disagree"
    else:
        # Both manifests bind exactly the bytes on disk. The model reference,
        # rather than the bytes or world agreement, must be rejected.
        good_ensemble = ensemble.read_bytes()
        external = tmp_path / "external"
        external.mkdir()
        ensemble.write_text(json.dumps({"models": [{"weights_dir": str(external)}]}), encoding="utf-8")
        good_blend = job["blend"]
        job["blend"] = model_directory(blend, blend_weight, ensemble, weight)
        override, message = {}, "scheduled ensemble member must be a directory inside its pinned blend"
    rejected = launch(0, override, prepared, second_job=second_job)
    rejected_root = shared / "cluster-test" / "attempt-0"
    assert all(row.returncode != 0 for row in rejected), rejected
    assert message in (rejected_root / "FAILED").read_text(encoding="utf-8")
    assert not (rejected_root / "ADMITTED.json").exists()
    assert not list(rejected_root.glob("rank-*/started"))

    if mismatch == "weights-bytes":
        weight.write_bytes(b"base\n")
    elif mismatch == "unlisted-model":
        extra.unlink()
    elif mismatch == "ensemble-escape":
        ensemble.write_bytes(good_ensemble)
        job["blend"] = good_blend

    accepted = launch(1, {}, prepared)
    accepted_root = shared / "cluster-test" / "attempt-1"
    assert all(row.returncode == 0 for row in accepted), accepted
    assert not (accepted_root / "FAILED").exists()
    digest = json.loads((accepted_root / "ADMITTED.json").read_text(encoding="utf-8"))
    for rank, row in enumerate(accepted):
        directory = accepted_root / f"rank-{rank}"
        assert Path(row.stdout.strip()) == directory
        settings = json.loads((directory / "launch.json").read_text(encoding="utf-8"))
        assert settings["scheduled_job_sha256"] == digest
        assert (directory / "started").read_text(encoding="utf-8").splitlines() == [
            "3", "17", "7", "4096", str(rank), "2", "0", str(rank),
            "1234", str(start), "1 0 2", str(weights), str(blend), "base", "head",
        ]


def _kill_torchrun_supervisor(launcher, attempt):
    started_files = [attempt / f"rank-{rank}" / "started.json" for rank in (0, 1)]
    deadline = time.monotonic() + 30
    while not all(path.is_file() for path in started_files):
        assert launcher.poll() is None and time.monotonic() < deadline, "old ranks never started"
        time.sleep(0.02)

    old = json.loads(started_files[1].read_text())
    child = os.pidfd_open(old["pid"])
    try:
        supervisor = os.pidfd_open(old["supervisor_pid"])
        try:
            signal.pidfd_send_signal(supervisor, signal.SIGKILL)
        finally:
            os.close(supervisor)
        exited = select.poll()
        exited.register(child, select.POLLIN)
        if not exited.poll(4000):
            # Reap the fixture's resource use even when testing a regressed launcher.
            signal.pidfd_send_signal(child, signal.SIGKILL)
            pytest.fail("native rank survived SIGKILL of its Rust supervisor")
    finally:
        os.close(child)
    return old["pid"]


@pytest.mark.skipif(sys.platform != "linux", reason="Linux scheduled permutation job")
@pytest.mark.parametrize("failure", ["native", "supervisor"])
def test_installed_torchrun_restarts_prepared_permutation_job(tmp_path, failure):
    runner = tmp_path / "rank-probe"
    runner.write_text(f"#!{sys.executable}\n" + """\
import json
import os
from pathlib import Path
import sys
import time

rank = int(os.environ["RANK"])
attempt = int(os.environ["TORCHELASTIC_RESTART_COUNT"])
rendezvous = Path(os.environ["BEAM_NCCL_ID_FILE"])
started = {
    "rank": rank, "attempt": attempt, "pid": os.getpid(),
    "supervisor_pid": os.getppid(), "argv": sys.argv[1:], "rendezvous": str(rendezvous),
}
Path("starting.json").write_text(json.dumps(started))
Path("starting.json").rename("started.json")
if attempt == 0:
    if rank == 1 and os.environ["MGBS_TEST_TORCHRUN_FAILURE"] == "native":
        peer = rendezvous.parent / "rank-0" / "started.json"
        deadline = time.monotonic() + 8
        while not peer.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        sys.exit(37 if peer.exists() else 38)
    # Wait for the Rust supervisor to terminate this peer.
    time.sleep(30)
Path("completed").touch()
""", encoding="utf-8")
    runner.chmod(0o755)
    (tmp_path / "weights").mkdir()
    (tmp_path / "weights" / "fixture").write_bytes(b"weights")
    (tmp_path / "graph").write_text("permutation probe input")
    spec = {
        "version": 1, "world_size": 2, "puzzle_id": 17, "forward_depth": 7, "beam_width": 19,
        "runner": "rank-probe", "weights": "weights",
        "inputs": dict.fromkeys((
            "BEAM_PUZZLE_INFO_JSON", "BEAM_TEST_CSV", "BEAM_GENERATOR_PATH",
        ), "graph"),
    }
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    cli = Path(sys.executable).with_name("multigpubeamsearch")
    prepared = subprocess.run(
        [str(cli), "cluster-prepare", "--spec", "spec.json", "--output", "job.json"],
        cwd=tmp_path, capture_output=True, text=True, timeout=15,
    )
    assert prepared.returncode == 0, prepared
    command = [
        sys.executable, "-m", "torch.distributed.run", "--nnodes=1", "--nproc-per-node=2",
        "--rdzv-backend=c10d", "--rdzv-endpoint=localhost:0", "--rdzv-id=permutation-probe",
        "--max-restarts=1", "--monitor-interval=0.1",
        "--module", "multigpubeamsearch.cluster_worker", "--shared-dir", "shared",
        "--timeout", "12", "--job", "job.json",
    ]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", MGBS_TEST_TORCHRUN_FAILURE=failure)
    root = tmp_path / "shared" / "permutation-probe"
    confirmed_exit = None
    if failure == "native":
        launched = subprocess.run(command, cwd=tmp_path, env=env,
                                  capture_output=True, text=True, timeout=60)
        assert launched.returncode == 0, launched
        assert "native rank 1 exited 37" in (root / "attempt-0" / "FAILED").read_text()
    else:
        log_path = tmp_path / "torchrun.log"
        with log_path.open("w") as log:
            launcher = subprocess.Popen(command, cwd=tmp_path, env=env, stdout=log,
                                        stderr=subprocess.STDOUT, start_new_session=True)
            try:
                confirmed_exit = _kill_torchrun_supervisor(launcher, root / "attempt-0")
                assert launcher.wait(timeout=45) == 0, log_path.read_text()
            finally:
                if launcher.poll() is None:
                    launcher.terminate()
                    try:
                        launcher.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        launcher.kill()
                        launcher.wait()

    assert sorted(path.name for path in root.iterdir()) == ["attempt-0", "attempt-1"]
    assert not (root / "attempt-1" / "FAILED").exists()
    digests = set()
    for attempt in (0, 1):
        attempt_dir = root / f"attempt-{attempt}"
        digest = json.loads((attempt_dir / "ADMITTED.json").read_text())
        digests.add(digest)
        pids = set()
        for rank in (0, 1):
            rank_dir = attempt_dir / f"rank-{rank}"
            launch = json.loads((rank_dir / "launch.json").read_text())
            assert (
                launch["rank"], launch["node"], launch["local_rank"],
                launch["world_size"], launch["local_world_size"],
            ) == (rank, 0, rank, 2, 2)
            assert launch["scheduled_job_sha256"] == digest
            started = json.loads((rank_dir / "started.json").read_text())
            pids.add(started.pop("pid"))
            assert started.pop("supervisor_pid") > 1
            assert started == {
                "rank": rank, "attempt": attempt, "argv": ["17", "7", "19"],
                "rendezvous": str(attempt_dir / "nccl-id.bin"),
            }
            assert (rank_dir / "completed").exists() == (attempt == 1)
        assert len(pids) == 2
        # A killed supervisor cannot reap the direct child. Its pidfd above
        # proves kernel exit even if a zombie survives until reparenting.
        for pid in pids - ({confirmed_exit} if attempt == 0 else set()):
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)
    assert len(digests) == 1
