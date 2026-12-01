"""Exercise distributed admission through the installed torchrun rank supervisor."""

import json
import os
from pathlib import Path
import subprocess
import sys

from multigpubeamsearch.backend import child_environment, runtime_search_environment
from multigpubeamsearch.build import file_sha256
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


def _launch(root, name, runner, environment, exact_distance, alternate_start):
    shared = root / "runs"
    status_dir = root / (name + "-status")
    attempt = shared / name / "attempt-0"
    launch = [
        "timeout", "--signal=TERM", "--kill-after=10s", "100s",
        sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
        "--nproc-per-node=2", "--max-restarts=0", "-m", "multigpubeamsearch.cluster_worker",
        "--engine", "rust", "--shared-dir", str(shared), "--run-id", name,
        "--timeout", "65", "--", sys.executable, "-c", _START_SHIM,
        "" if alternate_start is None else json.dumps(alternate_start),
        *runner, "0", str(exact_distance), str(_BEAM),
    ]
    env = dict(environment, BEAM_RANK_STATUS_DIR=str(status_dir))
    launcher_log = root / (name + "-torchrun.log")
    with launcher_log.open("wb") as output:
        result = subprocess.run(launch, cwd=root, env=env, stdout=output,
                                stderr=subprocess.STDOUT, check=False)
    if result.returncode in (124, 137):
        raise AssertionError(f"{name}: deadline expired; logs: {root}")
    logs = []
    for rank in range(_WORLD):
        directory = attempt / f"rank-{rank}"
        manifest = json.loads((directory / "launch.json").read_text())
        placement = (manifest.get("rank"), manifest.get("world_size"),
                     manifest.get("local_rank"), manifest.get("local_world_size"))
        if placement != (rank, _WORLD, rank, _WORLD):
            raise AssertionError(f"{name}: wrong placement for rank {rank}: {placement}")
        path = directory / "native.log"
        logs.append((path, path.read_text(encoding="utf-8", errors="replace").splitlines()))
    return result.returncode, attempt / "FAILED", status_dir, logs


def verify_torchrun(root, runner, environment, contract, exact_distance, *, device_attempt=None):
    """Reject rank 1's different start, then finish the same search in a new world."""
    root = root.resolve()
    root.mkdir()
    alternate = next(
        child for generator in contract.generators
        if (child := tuple(contract.start[source] for source in generator))
        not in (contract.start, contract.center)
    )
    if sorted(alternate) != sorted(contract.start):
        raise AssertionError("the mismatched start is not a legal state")
    rejected, failed, status, logs = _launch(
        root, "mismatched-start", runner, environment, exact_distance, alternate)
    rejected_lines = [line for _, lines in logs for line in lines]
    if (rejected == 0 or not failed.is_file() or not failed.read_text().strip()
            or _REJECT not in rejected_lines or list(status.glob("rank-*.json"))
            or any(line.startswith((_ADMITTED, "puzzle_solved=")) for line in rejected_lines)):
        raise AssertionError(f"the mismatch did not fail at cluster admission; logs: {root}")

    healthy_env = dict(environment)
    if device_attempt is not None:
        healthy_env["MGBS_ACCEPTANCE_CLUSTER_ATTEMPT"] = device_attempt
    recovered, failed, status, logs = _launch(
        root, "common-start", runner, healthy_env, exact_distance, None)
    if recovered != 0 or failed.exists():
        raise AssertionError(f"healthy torchrun recovery failed; logs: {root}")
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
    source = Path(prepared["run_dir"])
    env = child_environment((0, 1), root)
    env.update(runtime_search_environment(
        source / "puzzle_info.json", source / "test.csv", source / "weights", root,
        0, 1048576,
    ))
    for key in ("BEAM_HISTORY_DIR", "BEAM_HISTORY_DISK_PATH"):
        env.pop(key)
    profile = json.loads((source / "runtime-config.json").read_text())
    env["BEAM_B_MICRO"] = str(profile["microbatch"]["configured_row_budget"])
    inherited = env.get("LD_LIBRARY_PATH")
    env["LD_LIBRARY_PATH"] = str(source / "runtime-libs") + (
        os.pathsep + inherited if inherited else "")
    if prepared["build"]["inference_backend"] == "libtorch":
        env["BEAM_STREAM1_EXECUTOR"] = "libtorch_eager"
    runner = source / "production_runner"
    env.pop("MGBS_ACCEPTANCE_CLUSTER_ATTEMPT", None)
    if identity is None:
        return verify_torchrun(root, [str(runner)], env, contract, exact_distance)

    digest = file_sha256(runner)
    if digest != prepared["build"]["binary_sha256"]:
        raise AssertionError("external torchrun runner does not match the prepared build")
    proof = verify_torchrun(
        root, [str(runner)], env, contract, exact_distance,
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
