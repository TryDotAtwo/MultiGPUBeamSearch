"""Exercise distributed admission through the installed torchrun rank supervisor."""

import json
import os
from pathlib import Path
import subprocess
import sys

from multigpubeamsearch.backend import child_environment, runtime_search_environment
from multigpubeamsearch.rust_control import parse_search_terminal
from permutation_acceptance import read_torchrun_device, validate_torchrun_devices


_WORLD = 2
_BEAM = 64
_REJECT = "production_runner_error=cluster ranks disagree on the loaded permutation inputs: rank 1"
_ADMITTED = "cluster_plan_admitted=1 "
# Use the same executable on both ranks. Only the selected nonzero rank
# gets a different, valid start on the rejection attempt.
_START_SHIM = """
import os, sys
override, *command = sys.argv[1:]
if override and os.environ["RANK"] == "1":
    os.environ["BEAM_START_STATE_TEXT"] = override
os.execv(command[0], command)
"""


def _launch(root, name, environment, worker_args, *, prepared_runner=None):
    shared = root / "runs"
    status_dir = root / (name + "-status")
    attempt = shared / name / "attempt-0"
    launch = [
        "timeout", "--signal=TERM", "--kill-after=10s", "100s",
        sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
        "--nproc-per-node=2", "--max-restarts=0", "-m", "multigpubeamsearch.cluster_worker",
        "--shared-dir", str(shared), "--run-id", name, "--timeout", "65", *worker_args,
    ]
    launcher_log = root / (name + "-torchrun.log")
    with launcher_log.open("wb") as output:
        result = subprocess.run(launch, cwd=root, env=environment, stdout=output,
                                stderr=subprocess.STDOUT, check=False)
    if result.returncode in (124, 137):
        raise AssertionError(f"{name}: deadline expired; logs: {launcher_log}")
    admitted = attempt / "ADMITTED.json"
    job_sha = None
    if prepared_runner is not None:
        if result.returncode or (attempt / "FAILED").exists():
            raise AssertionError(f"{name}: prepared torchrun recovery failed; logs: {launcher_log}")
        job_sha = json.loads(admitted.read_text())
        if not isinstance(job_sha, str) or len(job_sha) != 64:
            raise AssertionError(f"{name}: invalid Rust job admission: {admitted}")
    elif admitted.exists():
        raise AssertionError(f"{name}: the native rejection must use the raw command path")
    logs = []
    for rank in range(_WORLD):
        directory = attempt / f"rank-{rank}"
        manifest = json.loads((directory / "launch.json").read_text())
        placement = (manifest.get("rank"), manifest.get("world_size"),
                     manifest.get("local_rank"), manifest.get("local_world_size"))
        if placement != (rank, _WORLD, rank, _WORLD):
            raise AssertionError(f"{name}: wrong placement for rank {rank}: {placement}")
        if prepared_runner is not None and (
            manifest.get("scheduled_job_sha256") != job_sha
            or manifest["argv"][0] != prepared_runner
        ):
            raise AssertionError(f"{name}: rank {rank} did not launch the admitted runner")
        path = directory / "native.log"
        logs.append((path, path.read_text(encoding="utf-8", errors="replace").splitlines()))
    return result.returncode, attempt / "FAILED", status_dir, logs, job_sha


def _prepare_job(root, spec, expected_binary):
    spec_path = root / "search-paths.json"
    job = root / "search-job.json"
    spec_path.write_text(json.dumps(spec))
    cli = Path(sys.executable).with_name("multigpubeamsearch")
    result = subprocess.run(
        [str(cli), "cluster-prepare", "--spec", str(spec_path), "--output", str(job)],
        cwd=root, capture_output=True, text=True, timeout=60,
    )
    if result.returncode:
        raise AssertionError(f"could not prepare the installed torchrun job: {result.stderr}")
    runner = json.loads(job.read_text())["runner"]
    if expected_binary is not None and runner["sha256"] != expected_binary:
        raise AssertionError("external torchrun runner does not match the prepared build")
    return job, runner["path"]


def verify_torchrun(root, spec, environment, contract, *,
                    device_attempt=None, expected_binary=None):
    """Reject rank 1's different start, then use the prepared job and replay."""
    root = root.resolve()
    root.mkdir()
    job, runner = _prepare_job(root, dict(spec, environment=dict(
        spec["environment"], BEAM_RANK_STATUS_DIR=str(root / "common-start-status"),
    )), expected_binary)
    exact_distance = spec["forward_depth"]
    alternate = next(
        child for generator in contract.generators
        if (child := tuple(contract.start[source] for source in generator))
        not in (contract.start, contract.center)
    )
    if sorted(alternate) != sorted(contract.start):
        raise AssertionError("the mismatched start is not a legal state")
    raw_env = dict(environment)
    raw_env.update(spec["environment"])
    raw_env.update(spec["inputs"], BEAM_WEIGHT_DIR=spec["weights"],
                   BEAM_RANK_STATUS_DIR=str(root / "mismatched-start-status"))
    rejected, failed, status, logs, _ = _launch(root, "mismatched-start", raw_env, [
        "--engine", "rust", "--", sys.executable, "-c", _START_SHIM,
        json.dumps(alternate), runner, str(spec["puzzle_id"]), str(exact_distance), str(_BEAM),
    ])
    rejected_lines = [line for _, lines in logs for line in lines]
    if (rejected == 0 or not failed.is_file() or not failed.read_text().strip()
            or _REJECT not in rejected_lines or list(status.glob("rank-*.json"))
            or any(line.startswith((_ADMITTED, "puzzle_solved=")) for line in rejected_lines)):
        raise AssertionError(f"the mismatch did not fail at cluster admission; logs: {root}")

    healthy_env = dict(environment)
    if device_attempt is not None:
        healthy_env["MGBS_ACCEPTANCE_CLUSTER_ATTEMPT"] = device_attempt
    _, _, status, logs, job_sha = _launch(
        root, "common-start", healthy_env, ["--job", str(job)], prepared_runner=runner,
    )
    terminals, rank_devices = [], []
    for rank, (path, lines) in enumerate(logs):
        communicator = (
            f"communicator_rank={rank} world_size={_WORLD} "
            f"node_local_rank={rank} local_world_size={_WORLD} cuda_ordinal={rank}"
        )
        if (communicator not in lines or f"GLOBAL_BEAM_WIDTH_EFFECTIVE={_BEAM}" not in lines
                or sum(line.startswith(_ADMITTED) for line in lines) != 1):
            raise AssertionError(f"healthy rank {rank} has no matching native admission; log: {path}")
        outcome = json.loads((status / f"rank-{rank}.json").read_text())
        if (outcome.get("rank"), outcome.get("puzzle_id"), outcome.get("exit_code"),
                outcome.get("status")) != (rank, 0, 0, "solved"):
            raise AssertionError(f"healthy rank {rank} has no solved completion: {outcome}")
        terminals.extend(path for line in lines if line.startswith("puzzle_solved="))
        if device_attempt is not None:
            rank_devices.append(read_torchrun_device(lines, rank=rank))
    if len(terminals) != 1:
        raise AssertionError(f"expected exactly one terminal from the recovered search; logs: {root}")

    terminal = parse_search_terminal(terminals[0], contract, max_steps=exact_distance)
    if terminal is None:
        raise AssertionError("the installed wheel lacks the Rust terminal parser")
    path, beam, _ = terminal
    if beam != _BEAM or path is None or len(path) != exact_distance:
        raise AssertionError("recovered torchrun search did not produce an exact solution")
    state = tuple(contract.start)
    for move in path:
        state = tuple(state[source] for source in contract.generators[move])
    if state != tuple(contract.center):
        raise AssertionError("recovered torchrun search failed independent replay")
    proof = {
        "world_size": _WORLD,
        "rejected_stage": "cluster_admission",
        "different_start_rank": 1,
        "recovered_ranks": [0, 1],
        "scheduled_job_sha256": job_sha,
        "effective_beam_width": beam,
        "recovered_path": list(path),
        "replay_valid": True,
    }
    if device_attempt is not None:
        validate_torchrun_devices(rank_devices, attempt=device_attempt)
        proof["rank_devices"] = rank_devices
    return proof


def physical_torchrun(root, prepared, contract, exact_distance, *, identity=None):
    """Reuse the first two-device public launch's verified files."""
    source = Path(prepared["run_dir"]).resolve()
    env = child_environment((0, 1), root)
    runtime = runtime_search_environment(
        source / "puzzle_info.json", source / "test.csv", source / "weights", root,
        0, 1048576,
    )
    inputs = {key: runtime.pop(key) for key in (
        "BEAM_GENERATOR_PATH", "BEAM_PUZZLE_INFO_JSON", "BEAM_TEST_CSV",
    )}
    weights = runtime.pop("BEAM_WEIGHT_DIR")
    for key in ("BEAM_HISTORY_DIR", "BEAM_HISTORY_DISK_PATH"):
        runtime.pop(key)
    profile = json.loads((source / "runtime-config.json").read_text())
    runtime["BEAM_B_MICRO"] = str(profile["microbatch"]["configured_row_budget"])
    if prepared["build"]["inference_backend"] == "libtorch":
        runtime["BEAM_STREAM1_EXECUTOR"] = "libtorch_eager"

    inherited = env.get("LD_LIBRARY_PATH")
    env["LD_LIBRARY_PATH"] = str(source / "runtime-libs") + (
        os.pathsep + inherited if inherited else "")
    env.pop("MGBS_ACCEPTANCE_CLUSTER_ATTEMPT", None)
    spec = {
        "version": 1, "world_size": _WORLD, "puzzle_id": 0, "forward_depth": exact_distance,
        "beam_width": _BEAM, "runner": str(source / "production_runner"), "weights": weights,
        "inputs": inputs, "environment": runtime,
    }
    if identity is None:
        return verify_torchrun(root, spec, env, contract)

    digest = prepared["build"]["binary_sha256"]
    proof = verify_torchrun(
        root, spec, env, contract, expected_binary=digest,
        device_attempt=identity["acceptance_run_id"] + ".common-start",
    )
    return dict(proof, **identity, binary_sha256=digest)


# A hosted CPU runner exercises the same installed scheduler, paths and log
# consumer. Native admission itself is checked separately and needs NCCL.
_CPU_RUNNER = """#!/usr/bin/env python3
import csv
import json
import os
from pathlib import Path
import sys
import time

puzzle, depth, beam = map(int, sys.argv[1:])
rank = int(os.environ["RANK"])
assert puzzle == 0 and os.environ["BEAM_CLUSTER_LAUNCH"] == "1"
assert os.environ["WORLD_SIZE"] == os.environ["LOCAL_WORLD_SIZE"] == "2"
assert os.environ["LOCAL_RANK"] == str(rank)
assert Path(os.environ["BEAM_GENERATOR_PATH"]).is_file()
assert os.environ["BEAM_B_MICRO"] == "12"
assert (Path(os.environ["BEAM_WEIGHT_DIR"]) / "manifest.json").is_file()
assert Path(os.environ["LD_LIBRARY_PATH"].split(os.pathsep)[0]).name == "runtime-libs"
with open(os.environ["BEAM_TEST_CSV"], newline="") as stream:
    start = tuple(map(int, next(csv.DictReader(stream))["initial_state"].split(",")))
if "BEAM_START_STATE_TEXT" in os.environ:
    start = tuple(json.loads(os.environ["BEAM_START_STATE_TEXT"]))
attempt = Path(os.environ["BEAM_NCCL_ID_FILE"]).parent
ready = attempt / f"fixture-start-{rank}.json"
staging = ready.with_suffix(".tmp")
staging.write_text(json.dumps(start))
staging.replace(ready)
peer = attempt / f"fixture-start-{1 - rank}.json"
deadline = time.monotonic() + 10
while not peer.is_file():
    if time.monotonic() >= deadline:
        raise RuntimeError("the fixture peer did not start")
    time.sleep(0.01)
print(f"communicator_rank={rank} world_size=2 node_local_rank={rank} local_world_size=2 cuda_ordinal={rank}",
      flush=True)
print(f"GLOBAL_BEAM_WIDTH_EFFECTIVE={beam}", flush=True)
if list(start) != json.loads(peer.read_text()):
    if rank == 1:
        print(__REJECT__, flush=True)
        sys.exit(1)
    # The actual Rust supervisor must stop the still-living peer.
    time.sleep(90)
    sys.exit(1)
print(f"cluster_plan_admitted=1 planning_free_bytes=4096 global_beam={beam}", flush=True)
status = Path(os.environ["BEAM_RANK_STATUS_DIR"])
status.mkdir(exist_ok=True)
(status / f"rank-{rank}.json").write_text(json.dumps(dict(
    rank=rank, puzzle_id=puzzle, exit_code=0, status="solved", completed_depths=depth)))
if rank == 0:
    print(f"puzzle_solved=1 puzzle_id={puzzle} seconds=0.1 solution_length={depth} solution=" + __PATH__,
          flush=True)
"""


def stage_cpu_torchrun(prepared_dir, solution):
    runtime = {"microbatch": {"configured_row_budget": 12}}
    (prepared_dir / "runtime-config.json").write_text(json.dumps(runtime))
    (prepared_dir / "runtime-libs").mkdir()
    runner = prepared_dir / "production_runner"
    runner.write_text(_CPU_RUNNER.replace("__REJECT__", repr(_REJECT)).replace(
        "__PATH__", repr(".".join(f"m{move}" for move in solution))))
    runner.chmod(0o700)
    return {"run_dir": str(prepared_dir), "build": {"inference_backend": "cutlass"}}
