"""Exercise production_runner's automatic admission on one physical node."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import json
import math
import os
import re
import time
import uuid

from benchmark_owner import VramSampler, write_json
from owner_evidence import replay


@contextmanager
def _sample(devices, row):
    # Optional NVML failures must neither skip the launch nor mask a rank error.
    monitor = ExitStack()
    try:
        if "CUDA_VISIBLE_DEVICES" in os.environ:
            from torch.cuda import _get_nvml_device_index
            devices = tuple(_get_nvml_device_index(d) for d in devices)
        sampler = monitor.enter_context(VramSampler(devices))
    except Exception:
        row["vram_status"] = "unavailable"
        yield
        return
    try:
        yield
    finally:
        try:
            monitor.close()
        except Exception:
            row["vram_status"] = "unavailable"
        else:
            row.update(vram_status="sampled", peak_used_bytes=sampler.peaks, idle_used_bytes=sampler.idle,
                       samples=sampler.samples, interval_seconds=sampler.interval)


def _rank(log, rank, world):
    data = log.read_text(encoding="utf-8", errors="replace")
    placement = re.findall(r"communicator_rank=(\d+) world_size=(\d+) node_local_rank=(\d+) "
                           r"local_world_size=(\d+) cuda_ordinal=(\d+)", data)
    if [tuple(map(int, p)) for p in placement] != [(rank, world, rank, world, rank)]:
        raise ValueError("Unexpected one-node CUDA placement")
    fields = dict(re.findall(r"^native_control_(\w+)=(\S+)$", data, re.M))
    item = {key: int(fields[key]) for key in ("width", "width_upper", "batch", "headroom_bytes",
                                              "probes", "setup_requests")}
    seconds = float(fields["seconds"])
    if not math.isfinite(seconds) or seconds < 0 or not 0 < item["setup_requests"] <= item["probes"]:
        raise ValueError("Missing physical admission or invalid timing")
    effective = re.findall(r"^GLOBAL_BEAM_WIDTH_EFFECTIVE=(\d+)$", data, re.M)
    if effective != [str(item["width"])]:
        raise ValueError("Executed width differs from the native selection")
    if world > 1:
        admitted = re.findall(r"cluster_plan_admitted=1 planning_free_bytes=(\d+) global_beam=(\d+)", data)
        if len(admitted) != 1 or int(admitted[0][1]) != item["width"]:
            raise ValueError("Missing collective agreement on executed width")
        item["planning_free_bytes"] = int(admitted[0][0])
    layers = re.findall(r"runtime_depth_start=(\d+) frontier_size=(\d+)", data)
    if [int(d) for d, _ in layers] != [0, 1, 2]:
        raise ValueError("Incomplete three-step rotation search")
    proof = re.findall(rf"^state_identity rank={rank} status=(\w+)$", data, re.M)
    return dict(item, rank=rank, state_identity=proof, cuda_ordinal=int(placement[0][-1]), effective_width=int(effective[0]),
                control_seconds=seconds, parents=[int(n) for _, n in layers])


def _check(exp, contract, logs, request, row):
    world, m = len(logs), contract.move_count
    ranks = row["ranks"] = [_rank(log, rank, world) for rank, log in enumerate(logs)]
    parents = row["global_parents"] = [sum(layer) for layer in zip(*(r["parents"] for r in ranks))]
    expected = m + 1 if request == "max" else request
    parent_quota = (m + world) // world
    if (parents != [1, min(m, expected), min(m + 1, expected)] or any(r["parents"][-1] == 0 for r in ranks)
            or any(r["width"] != expected or r["width_upper"] != expected for r in ranks)
            or len({r["batch"] for r in ranks}) != 1
            or not 0 < ranks[0]["batch"] <= parent_quota):
        raise ValueError("Incorrect rotation frontier, width or automatic batch")
    row.update(common_width=ranks[0]["width"], common_batch=ranks[0]["batch"])
    # Rank zero emits the collection. Check every path against the original
    # permutations without assuming that equal-score parents agree across worlds.
    path, width, meta = exp.backend.parse_terminal(logs[0], contract, max_steps=3)
    solutions = meta["collected_solutions"]
    owners = [s["owner_rank"] for s in solutions]
    # All but one penultimate residue have a completing move. With one
    # parent per rank the retained pair must still contain a solution.
    narrow = expected == world and expected < m
    covered = (expected - 1 <= len(solutions) <= expected and set(owners) <= set(range(world))
               if narrow else len(solutions) == m and set(owners) == set(range(world)))
    if (width != expected or not path or len(path) != 3 or not covered
            or any(len(s["path"]) != 3 or s["touch_depth"] or
                   not replay(contract.start, list(contract.center), contract.generators, s["path"])
                   for s in solutions)):
        raise ValueError("Missing owners or invalid three-step rotation solutions")
    row.update(native_seconds=meta["native_seconds"], replayed=len(solutions), solution_length=len(path),
               solutions_by_rank=[owners.count(r) for r in range(world)], status="passed")


def native_inputs(exp, prepared, contract):
    """Materialize a graph and Hamming model without changing the built ABI."""
    from benchmark_history_transfer import RANKS
    from multigpubeamsearch import rust_control
    from multigpubeamsearch.models import prepare_model, verify_prepared_model

    work = (prepared.options.cache_dir / "native-admission" / uuid.uuid4().hex).resolve()
    work.mkdir(parents=True)
    model = prepare_model(None, contract, prepared.options, work)
    runtime = exp.backend.prepare_runtime(contract, model, prepared.options, work, RANKS, touch_bfs_radius=0)
    if runtime.build_metadata["binary_sha256"] != prepared.runner_sha256:
        raise ValueError("Input fixture changed the release runner")
    runner = exp.backend.snapshot_runtime_runner(runtime, work)
    nccl = exp.backend.snapshot_runtime_nccl(runtime, work)
    puzzle, inputs = work / "puzzle_info.json", work / "test.csv"
    if not rust_control.write_search_inputs(contract, work):
        puzzle.write_text(json.dumps(contract.to_puzzle_info()) + "\n", encoding="utf-8")
        inputs.write_text('initial_state_id,initial_state\n0,"' + ",".join(map(str, contract.start)) + '"\n',
                          encoding="utf-8")
    verify_prepared_model(model, contract)

    def environment(devices):
        env = exp.original_env(devices, work)
        env.update(NCCL_SOCKET_IFNAME="lo", NCCL_DEBUG="WARN", BEAM_RUNTIME_DEPTH_TIMING="1",
                   LD_LIBRARY_PATH=os.pathsep.join(filter(None, (str(nccl.parent), env.get("LD_LIBRARY_PATH")))),
                   BEAM_GENERATOR_PATH=str(puzzle), BEAM_PUZZLE_INFO_JSON=str(puzzle),
                   BEAM_TEST_CSV=str(inputs), BEAM_WEIGHT_DIR=str(model.weights_dir),
                   BEAM_SOLVED_NEIGHBORHOOD_RADIUS="0", BEAM_STREAM2_SUFFIX_RADIUS="0")
        return env

    return work, runner, environment


def launch_search(exp, runner, work, env, world, run_id, depth, request):
    def launch(rank):
        worker = dict(env, RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(rank),
                      LOCAL_WORLD_SIZE=str(world), GROUP_RANK="0", TORCHELASTIC_RUN_ID=run_id)
        command = [str(runner), "0", str(depth), str(request)]
        directory = exp.beam.run_cluster_rank(command, shared_dir=work, run_id=run_id,
                                              timeout=exp.args.search_timeout, environ=worker)
        return directory / "native.log"

    with ThreadPoolExecutor(max_workers=world) as pool:
        return list(pool.map(launch, range(world)))


def run_native_admission(exp, prepared, report, path, *, placed=False, narrow=False):
    """Use the already built release runner and fresh inputs at the same ABI."""
    from benchmark_history_transfer import RANKS, replay_contract

    calls = report["native_admission_calls"] = []
    contract = replay_contract(exp.contract)
    work, runner, environment = native_inputs(exp, prepared, contract)

    # The full rotation period is twice the reachable layer. Numeric K must
    # survive this distinction even though both calls select their own batch.
    period = 2 * (contract.move_count + 1)
    cases = ((RANKS, len(RANKS)),) if narrow else ((RANKS[:1], "max"), (RANKS, "max"), (RANKS, period))
    for devices, request in cases:
        world = len(devices)
        row = dict(physical_nodes=1, world_size=world, automatic_width=request == "max", status="launch_failed")
        if request != "max":
            row["requested_width"] = request
        calls.append(row)
        run_id = uuid.uuid4().hex
        env = environment(devices)
        if placed and world > 1:
            # Cover both readers of placed donor stripes, including the
            # history-only route followed by in-place materialization.
            env.update(BEAM_FINAL_BIRTH_PLACEMENT="1", BEAM_SINGLE_FRONTIER=str(int(request == "max")))
        env.update(BEAM_SOLVE_BUCKET_MODE="1", BEAM_SOLVE_BUCKET_EXTRA_DEPTHS="0",
                   BEAM_SOLVE_BUCKET_MAX_SOLUTIONS="0", BEAM_SOLVE_BUCKET_RESULT_TSV="collected-solutions.tsv")

        try:
            with _sample(devices, row):
                start = time.monotonic()
                try:
                    logs = launch_search(exp, runner, work, env, world, run_id, 3, request)
                finally:
                    row["launch_wall_seconds"] = time.monotonic() - start
            row["status"] = "validation_failed"
            _check(exp, contract, logs, request, row)
            if placed:
                for rank, log in enumerate(logs):
                    fields = dict(re.findall(r"^(\w+)=(\d+)$", log.read_text(errors="replace"), re.M))
                    layout = {k: int(fields[k]) for k in ("FINAL_DONOR_ENTRY_BYTES",
                              "FINAL_HISTORY_STORAGE_BYTES", "single_frontier", "final_birth_placement")}
                    row["ranks"][rank]["storage"] = layout
                    if (layout["FINAL_DONOR_ENTRY_BYTES"] != (4 if world > 1 else 0)
                            or layout["FINAL_HISTORY_STORAGE_BYTES"] != 4
                            or layout["single_frontier"] != int(world > 1 and request == "max")
                            or layout["final_birth_placement"] != int(world > 1)):
                        raise ValueError("Placement or packed history did not reach the worker")
        finally:
            write_json(path, report)
