"""One production_runner, two ranks, one measured history-transfer A/B.

Run with the benchmark_owner root (source/, cutlass/, inputs/) and PYTHONPATH.
Only BEAM_DIRECT_HISTORY changes within a pair. Both paths use compact D2H
and the runner's regular disk history. No trace build or model downloads.
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
from statistics import median
from types import SimpleNamespace
import time
from unittest.mock import patch
import uuid

import numpy as np

from benchmark_capacity import configure_graph
from benchmark_owner import Experiment, write_json
from owner_evidence import completed_depths, paired_traffic, read_worker, replay, require_matched_pair


RANKS = (0, 1)
# tools/history/candidate_history.hpp::HistoryEntry, after decoding on the host.
ENTRY = np.dtype([("parent", "<u8"), ("route", "<u4"), ("pad", "<u4")])
REQUEST_BYTES = 16  # src/types.hpp::FinalRequest (static_assert)


def prepare(exp, args, report):
    """Keep the ordinary release configuration identity, including its cache key."""
    exp.build.configure_command = exp.original_configure
    run_process = exp.backend.run_process
    phases = report["cmake_seconds"] = {}

    def timed(command, **kwargs):
        name = kwargs["log_path"].name
        if name not in ("cmake-configure.log", "cmake-build.log"):
            return run_process(command, **kwargs)
        if name in phases:
            raise RuntimeError("Unexpected repeated CMake invocation")
        started = time.monotonic()
        try:
            return run_process(command, **kwargs)
        finally:
            phases[name] = time.monotonic() - started

    with patch.object(exp.backend, "run_process", timed):
        if args.observe_auto:
            # One build for both the normal autotuned calls and the forced
            # fixed-profile boundary reproduction. Only the former use the helper.
            options = exp.beam.NativeOptions(
                source_dir=exp.root / "source", cutlass_dir=exp.root / "cutlass",
                cache_dir=exp.root / "cache-release", devices=RANKS, autotune=True,
                inference_backend="cutlass", build_jobs=args.build_jobs,
                timeout_seconds=args.search_timeout, build_timeout_seconds=1800)
            prepared = exp.beam.prepare_native(exp.graph, predictor=exp.predictor, native_options=options)
        elif args.runner is None:
            prepared = exp.prepare(False)
        else:
            options = exp.beam.NativeOptions(runner_path=args.runner, cache_dir=exp.root / "cache-release",
                devices=RANKS, inference_backend="cutlass", autotune=False, timeout_seconds=args.search_timeout)
            prepared = exp.beam.prepare_native(exp.graph, predictor=None, native_options=options)
    build = json.loads((prepared.options.runner_path.parent / "native-build.json").read_text())
    helper = "stream1_native_mlp_benchmark" if args.observe_auto else None
    if (build["target"] != "production_runner" or build.get("calibration_binary_name") != helper
            or prepared.options.autotune != args.observe_auto or prepared.options.inference_backend != "cutlass"):
        raise ValueError("Unexpected CUTLASS runner or calibration helper")
    report.update(prepare_seconds=prepared.preparation_seconds, binary_sha256=prepared.runner_sha256,
                  build_source="prebuilt" if args.runner else "compiled" if phases else "cache",
                  shape=build["shape"], build_key=build["build_key"], cuda_architectures=build["cuda_architectures"])
    print("HISTORY_PREPARED", report["build_source"], prepared.preparation_seconds, phases, flush=True)
    return prepared


def replay_contract(shape):
    """A directed 3-step solution with a guaranteed remote ancestry, at the same ABI.

    Use m odd rotations modulo 2(m+1), omitting -1. Start at +1. One move
    cannot solve; after two moves the frontier is all m+1 odd offsets.
    Every offset except +1 has exactly one finishing move. Both balanced
    ranks therefore supply solutions even when the duplicate tie order varies.
    """
    import cayleypy as cp
    from multigpubeamsearch.contracts import GraphContract

    m, n = shape.move_count, shape.state_len
    period = 2 * (m + 1)
    if m < 3 or period > n:
        raise ValueError("Three-step rotation fixture requires m >= 3 and 2(m+1) <= state_len")
    center = list(range(n))

    def shift(delta):
        return center[delta:period] + center[:delta] + center[period:]

    moves = [shift(2 * i + 1) for i in range(m)]
    graph = cp.CayleyGraph(cp.CayleyGraphDef.create(
        moves, generator_names=[f"m{i}" for i in range(m)], central_state=center), device="cpu")
    return GraphContract.from_graph(graph, shift(1))


def worker(output, rank, mode):
    data = read_worker(output, rank, 1, False, compact=True, single=True)
    fields = dict(re.findall(r"^(\w+)=(\d+)$", output, re.M))
    if "history_mode=disk" not in output.splitlines():
        raise ValueError("Expected the production runner disk history")
    widths = set(re.findall(r"\bFINAL_HISTORY_RECORD_BYTES=(\d+)\b", output))
    if len(widths) != 1:
        raise ValueError(f"Missing or inconsistent final history width on rank {rank}")
    wire = int(widths.pop())
    device = int(fields["candidate_history_gpu_record_bytes"])
    if int(fields["FINAL_HISTORY_STORAGE_BYTES"]) != device:
        raise ValueError("Receiver arena size and D2H width disagree")
    if wire not in ((4, 8) if mode else (64,)) or device not in (4, 8):
        raise ValueError(f"Unexpected history dispatch rank={rank} mode={mode} wire={wire} d2h={device}")
    data.update(wire_bytes=wire, device_bytes=device, last_count=int(fields["last_final_frontier_size"]))
    data["reads"] = []
    for line in output.splitlines():
        kind = line.partition(" ")[0]
        if kind not in ("history_d2h", "history_finalize", "history_read_ok"):
            continue
        row = dict(token.split("=", 1) for token in line.split()[1:])
        if kind == "history_read_ok":
            if int(row["rank"]) != rank or row["tier"] != "disk":
                raise ValueError("Unexpected history read rank or storage")
            data["reads"].append((int(row["depth_index"]), int(row["entry_index"])))
            continue
        layer = data["depths"][row["depth"]]
        elapsed = float(row["ms"])
        if kind in layer or not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError(f"Invalid {kind} profile")
        layer[kind] = elapsed
        if kind == "history_d2h":
            layer["d2h_bytes"] = int(row["bytes"])
    layers = data["depths"]
    if (len(layers) != int(fields["history_depth_count"]) or
            any(not {"history_finalize", "history_d2h"} <= d.keys() for d in layers.values()) or
            sum(d["d2h_bytes"] for d in layers.values()) != int(fields["history_bytes_received"])):
        raise ValueError(f"Incomplete history profile on rank {rank}")
    return data


def observe_auto(exp, prepared, report, path):
    """Two real calls. The warm decision sees only the completed first search."""
    width, depth = exp.args.beam_width, exp.args.depth
    calls = report["ordinary_calls"] = []
    for name in ("cold", "warm"):
        started = time.monotonic()
        result = exp.beam.beam_search(
            exp.graph, native_options=prepared.options, start_state=exp.start,
            predictor=prepared.model, beam_width=width, max_steps=depth,
            beam_mode="simple", use_child_scores=True, return_path=True)
        wall = time.monotonic() - started
        meta = result.native_metadata
        profile = meta["profile"]
        inf = profile["inference_calibration"]
        flow = profile["inference_exploration"]
        control = flow["control"]
        plans = inf["inference_admission"]["plans"]
        ranks = sorted(p["LOCAL_RANK"] for p in plans)
        if (ranks != list(RANKS) or meta["devices"] != list(RANKS)
                or not meta["worker_logs_complete"] or meta["effective_beam_width"] != width
                or meta["build"]["binary_sha256"] != prepared.runner_sha256
                or any(p["GLOBAL_BEAM_WIDTH_EFFECTIVE"] != width for p in plans)):
            raise ValueError("The deployed inference cohort or requested width changed")
        if result.path_found:
            from multigpubeamsearch.results import resolve_move_path
            moves = list(resolve_move_path(exp.graph, result.path))
            if not replay(list(map(int, exp.start)), list(exp.contract.center), exp.contract.generators, moves):
                raise ValueError("Invalid ordinary result path")
        pipeline = profile["pipeline_calibration"]
        purchases = pipeline.get("adaptive_search", {}).get("component_purchase", {})
        opening = purchases.get("opening", {})
        first = {k: opening.get(k) for k in (
            "reason", "paired_protocol", "projected_downstream_seconds", "saving_ceiling_seconds",
            "control_seconds", "challenger_seconds", "deployment_seconds", "net_expected_seconds")}
        call = dict(invocation=name, width=width, depth=depth, ranks=ranks, wall_seconds=wall,
                    component_opening=first, component_stop=purchases.get("stop_reason"),
                    status=meta["status"], batch=inf["parent_batch"], control=control,
                    calibration_seconds=profile["calibration_total_wall_seconds"],
                    admission_seconds=flow["elapsed_admission_seconds"],
                    decisions=flow["decisions"], full_layers=len(profile.get("observed_saturated_depths", [])),
                    pipeline=profile["pipeline_calibration"].get("phase"),
                    shards=[p["SHARD_COUNT"] for p in plans])
        calls.append(call)
        write_json(path, report)
        print("ORDINARY_AUTO", name, json.dumps(call), flush=True)
    if (calls[0]["control"]["cache_hit"] or not calls[0]["control"]["process_starts"]
            or not calls[1]["control"]["cache_hit"] or calls[1]["control"]["process_starts"]):
        raise ValueError("Did not observe cold and reused controls")
    if not any(d.get("previous_calls", 0) or d["reason"] in ("reuse", "no_remaining_work_change")
               for d in calls[1]["decisions"]):
        raise ValueError("The warm decision did not see the preceding search")


def run_boundary(exp, prepared, contract, invocation, report, path):
    """Use the deployed planner and a real grown layer on the same binary."""
    from benchmark_capacity import full_step
    from multigpubeamsearch.maximum_beam import capacity_environment, discover_capacity

    directory = prepared.options.cache_dir / "capacity-check"
    directory.mkdir()
    build = json.loads((prepared.options.runner_path.parent / "native-build.json").read_text())
    env = dict(invocation["env"])
    env.update(capacity_environment())
    # The action runs after the pair. Its elapsed time is outside both arms.
    env.pop("BEAM_PROFILE_HISTORY_COPY", None)
    started = time.monotonic()
    result = discover_capacity(contract, SimpleNamespace(build_metadata=build), RANKS, env,
                               invocation["runner"], directory, seconds=exp.args.search_timeout)
    setup = result["startup"]
    headroom = setup["headroom_bytes"]
    if (setup["beam"] != result["effective_beam"]
            or headroom != max(setup["measured_by_rank"])
            or any(p["gpu_headroom_bytes"] != headroom for p in result["plans"])):
        raise ValueError("Startup charge was not propagated to every sizing worker")
    env["BEAM_GPU_HEADROOM_BYTES"] = str(headroom)
    # Publish exactly the selected geometry as in admitted_control. The
    # worker receives the original row budget even for scalar scorers.
    plan = result["plans"][0]
    result["profile"] = {"BEAM_" + k: str(plan[k]) for k in (
        "SHARD_COUNT", "STREAM3_RING_SLOTS", "STREAM4_ACTIVE_SORT_SLOTS",
        "STREAM4_BATCH_CANDIDATES", "RING_COUNT")}
    data = report["boundary"] = {k: result[k] for k in (
        "effective_beam", "probes", "search_complete", "wall_seconds", "plans", "profile",
        "startup", "upper_rejected_beam", "global_optimum_proven")}
    write_json(path, report)
    print("HISTORY_BOUNDARY", result["effective_beam"], setup["measured_by_rank"], flush=True)
    measured = full_step(exp, invocation, result, env, directory)
    data.update(full_step=measured, total_seconds=time.monotonic()-started)
    for rank in RANKS:
        stdout = directory / "workers" / "native" / "attempt_0" / str(rank) / "stdout.log"
        fields = dict(re.findall(r"^(\w+)=(\d+)$", stdout.read_text(errors="replace"), re.M))
        plan = result["plans"][rank]
        if int(fields["gpu_headroom_bytes"]) != headroom or (
                int(fields["FINAL_HISTORY_STORAGE_BYTES"]) != plan["final_history_entry_bytes"]):
            raise ValueError("Search did not use the observed headroom and history format")
    print("HISTORY_BOUNDARY_LAYER", measured["full_layer_seconds"], flush=True)


def search(exp, prepared, contract, case, mode, depth, invocation):
    from multigpubeamsearch.models import prepare_model

    width = exp.args.beam_width
    options = replace(prepared.options, autotune=False, stream3_owner_tiled=True, stream5_shared_slot=True,
                      stream5_compact_wire=True, single_frontier=True, final_birth_placement=True,
                      solution_mode="collect" if case == "replay" else "first", collect_extra_depths=0)
    exp.fixed = dict(BEAM_COMPACT_HISTORY="1", BEAM_PROFILE_HISTORY_COPY="1", BEAM_DIRECT_HISTORY=str(mode))
    work = options.cache_dir / "runs" / uuid.uuid4().hex
    work.mkdir(parents=True)
    directory = exp.output / f"{case}-mode{mode}"
    directory.mkdir()
    print("HISTORY_START", case, mode, width, depth, flush=True)
    started = time.monotonic()
    # The one-shot adapter runs the verified executable and retains one disk
    # file per rank/depth. A resident Rust session owns a different history.
    model = prepare_model(None if case == "replay" else prepared.model, contract, options, work)
    from multigpubeamsearch import local_launcher
    launch = local_launcher.run_local_ranks

    def capture(command, **kwargs):
        if case == "performance" and mode == 1:
            invocation.update(runner=command[0], env=dict(kwargs["env"]))
        return launch(command, **kwargs)

    with patch.object(local_launcher, "run_local_ranks", capture):
        out = exp.backend.run_native(contract, model, options, width, depth, work, RANKS)
    meta = out.metadata
    if (meta["devices"] != list(RANKS) or not meta["worker_logs_complete"]
            or out.effective_beam_width != width or meta["build"]["binary_sha256"] != prepared.runner_sha256):
        raise ValueError("Incomplete ranks, different K or different executable")
    ranks = {}
    for item in meta["worker_streams"]:
        path = Path(item)
        rank = int(path.parent.name)
        shutil.copyfile(path, directory / f"rank-{rank}-{path.name}")
        if path.name == "stdout.log":
            if str(rank) in ranks:
                raise ValueError("Duplicate worker log")
            ranks[str(rank)] = worker(path.read_text(errors="replace"), rank, mode)
    found = out.path is not None
    if found and not replay(contract.start, list(contract.center), contract.generators, list(out.path)):
        raise ValueError("Invalid terminal solution")
    row = dict(mode=mode, case=case, binary_sha256=prepared.runner_sha256, graph_hash=meta["graph_hash"],
               model_hash=meta["model_artifact_hash"], start_state=list(contract.start), target_state=list(contract.center),
               beam_width=width, devices=meta["devices"], max_steps=depth, path_found=found, path=out.path,
               storage_bytes=meta["build"]["shape"]["storage_len"],
               status="solved" if found else "depth_limit", solutions=meta.get("collected_solutions", []),
               execution_parameters=ranks["0"]["geometry"], ranks=ranks, elapsed_seconds=out.elapsed_seconds,
               wall_seconds=time.monotonic() - started)
    expected = depth - 1 if case == "replay" else depth
    if found != (case == "replay") or completed_depths(row) != list(range(expected)):
        raise ValueError(f"Unexpected stopping point in {case}")
    write_json(directory / "result.json", row)
    return row, work / "history"


def check_history(pair, directories, contract):
    """Compare every logical slot, including owner, source, move and zero pad.

    Identical ordered parent/move entries and the same root imply identical
    reconstructed state order by induction. This does not read back GPU states.
    """
    wide, auto = pair
    require_matched_pair(wide, auto)
    if wide["solutions"] != auto["solutions"]:
        raise ValueError("Collected paths or their ranks changed")
    for row in pair:
        if len({r["wire_bytes"] for r in row["ranks"].values()}) != 1:
            raise ValueError("Ranks disagree on history transfer format")
    layers = paired_traffic(wide, auto)
    stored = {}
    for layer in layers:
        d = layer["depth"]
        parents = [wide["ranks"][str(r)]["depths"][str(d)]["parents"] for r in RANKS]
        if d == 0 and parents != [1, 0]:
            raise ValueError("Unexpected root placement")
        layer.update(parents=parents, ordered_sha256=[], children=[], remote_parent_rx=[], remote_history_tx=[0, 0])
        for rank in RANKS:
            key = str(rank)
            rows = [row["ranks"][key] for row in pair]
            logs = [r["depths"][str(d)] for r in rows]
            if rows[0]["device_bytes"] != rows[1]["device_bytes"]:
                raise ValueError("D2H layout changed in a wire-only comparison")
            files = [base / f"rank-{rank}" / f"depth_{d}.candidate_meta.bin" for base in directories]
            count = files[0].stat().st_size // ENTRY.itemsize
            for path, worker_data, log in zip(files, rows, logs):
                next_layer = worker_data["depths"].get(str(d + 1))
                expected = next_layer["parents"] if next_layer else worker_data["last_count"]
                if (count != expected or path.stat().st_size != count * ENTRY.itemsize or
                        log["d2h_bytes"] != count * worker_data["device_bytes"]):
                    raise ValueError(f"History length, next frontier or D2H mismatch at {d=} {rank=}")
            a, b = (np.fromfile(path, dtype=ENTRY) for path in files)
            if len(a) != count or not np.array_equal(a.view(np.uint8), b.view(np.uint8)):
                raise ValueError(f"Ordered history differs at {d=} {rank=}")
            route = a["route"]
            src, owner = route >> 16, (route >> 8) & 255
            if (np.any(a["pad"]) or np.any((route & 255) >= contract.move_count) or
                    np.any(src >= len(RANKS)) or np.any(owner >= len(RANKS)) or
                    np.any(a["parent"] >= np.asarray(parents, dtype=np.uint64)[src])):
                raise ValueError(f"Invalid move, rank, parent or padding at {d=} {rank=}")
            layer["ordered_sha256"].append(hashlib.sha256(a.view(np.uint8)).hexdigest())
            layer["children"].append(count)
            layer["remote_parent_rx"].append(int(np.count_nonzero(src != rank)))
            # The history donor is the S3 owner. The parent rank controls
            # request/response traffic and can be unrelated to either endpoint.
            layer["remote_history_tx"][1 - rank] = int(np.count_nonzero(owner != rank))
            if wide["case"] == "replay":
                stored[d, rank] = a
        for rank in RANKS:
            rows = [row["ranks"][str(rank)] for row in pair]
            traffic = [r["depths"][str(d)]["traffic"] for r in rows]
            # A different arrival order can change early filtering. Account
            # for any such difference separately from the ordered winner check.
            # Single-frontier requests start on the child rank. Each remote
            # parent returns exactly one State128 in the opposite direction.
            requests = layer["remote_parent_rx"][rank] * REQUEST_BYTES
            responses = layer["remote_parent_rx"][1 - rank] * wide["storage_bytes"]
            for row, counts in zip(rows, traffic):
                history = layer["remote_history_tx"][rank] * row["wire_bytes"]
                if counts["final_payload_tx"] != history + requests + responses:
                    raise ValueError(f"Unexpected final payload at {d=} {rank=}: "
                                     f"{counts['final_payload_tx']=} {history=} {requests=} {responses=}")
        layer["saved_history_bytes"] = layer["baseline"]["final_payload_tx"] - layer["proposed"]["final_payload_tx"]
        layer["saved_peer_bytes"] = sum(
            layer["baseline"][key] - layer["proposed"][key]
            for key in ("candidate_tx", "counts_tx", "final_payload_tx", "final_counts_tx"))
    if wide["case"] == "performance" and not any(x["saved_history_bytes"] for x in layers):
        raise ValueError("No remote history payload exercised")
    return layers, stored


def verify_reconstruction(trial, stored, contract):
    """Follow the actual distributed read indices for every emitted path."""
    reads = [deque(trial["ranks"][str(r)]["reads"]) for r in RANKS]
    witnesses = []
    for solution in trial["solutions"]:
        moves = solution["path"]
        if (len(moves) != 3 or solution["touch_depth"] or
                not replay(contract.start, list(contract.center), contract.generators, moves)):
            raise ValueError("Independent permutation replay failed")
        rank, expected = solution["owner_rank"], None
        chain = []
        for d in range(len(moves) - 2, -1, -1):
            if not reads[rank]:
                raise ValueError(f"Missing distributed history query on rank {rank}")
            depth, index = reads[rank].popleft()
            if depth != d or (expected is not None and index != expected):
                raise ValueError("Distributed reconstruction queried a different parent")
            record = stored[depth, rank][index]
            route = int(record["route"])
            if (route & 255) != moves[d]:
                raise ValueError("Stored history and solution disagree")
            chain.append([rank, index])
            rank, expected = route >> 16, int(record["parent"])
        if (rank, expected) != (0, 0):
            raise ValueError("History did not terminate at the root")
        if any(r != 0 for r, _ in chain):
            witnesses.append(dict(moves=moves, rank_slot_root_to_leaf=[[0, 0]] + chain[::-1]))
    if any(reads) or len(trial["solutions"]) != contract.move_count or not witnesses:
        raise ValueError("Incomplete collection or no solution crossed a rank boundary")
    return dict(independent_replays=len(trial["solutions"]), cross_rank_paths=len(witnesses),
                witness=witnesses[0])


def profile(pair, layers):
    full = [x["depth"] for x in layers if sum(x["parents"]) == pair[0]["beam_width"]]
    if len(full) < 2:
        raise ValueError("Need one warm and at least one subsequent full input frontier; increase --depth")
    report = dict(warm_full=full[0], measured_depths=full[1:])
    for name, trial in zip(("wide", "auto"), pair):
        values = {}
        for key, unit in (("seconds", "layer_seconds"), ("history_finalize", "finalize_host_ms"),
                          ("history_d2h", "d2h_event_ms")):
            slowest = [max(r["depths"][str(d)][key] for r in trial["ranks"].values()) for d in full[1:]]
            values[unit] = dict(slowest_by_depth=slowest, median=median(slowest))
        report[name] = values
    return report


def main():
    from multigpubeamsearch.contracts import GraphContract
    from multigpubeamsearch.options import NativeOptions

    start = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--runner", type=Path, help="Existing production_runner beside native-build.json")
    parser.add_argument("--graph", choices=("cube", "lrx"), default="cube")
    parser.add_argument("--beam-width", type=int, required=True)
    parser.add_argument("--depth", type=int, required=True)
    parser.add_argument("--observe-auto", action="store_true",
                        help="Use the same build to observe an ordinary cold and warm search.")
    parser.add_argument("--observe-native", action="store_true",
                        help="Check scheduler-owned numeric and automatic widths on rotation inputs.")
    parser.add_argument("--boundary-only", action="store_true",
                        help="Initialize the adapter on one layer and measure just the chosen large layer.")
    parser.add_argument("--search-timeout", type=int, required=True)
    parser.add_argument("--build-jobs", type=int, default=NativeOptions.build_jobs)
    args = parser.parse_args()
    args.hamming = True
    if args.observe_native and not args.boundary_only:
        parser.error("--observe-native requires --boundary-only")
    if args.observe_auto and (not args.boundary_only or args.runner is not None):
        parser.error("--observe-auto needs --boundary-only and a fresh build")
    if args.depth <= 0 or args.search_timeout <= 0 or args.beam_width <= 0:
        parser.error("Require positive --depth, --beam-width and --search-timeout")
    exp = Experiment(args.root.resolve(), args)
    path = exp.output / "report.json"
    report = dict(status="running", source_sha=os.environ.get("SOURCE_SHA"), width=args.beam_width,
                  depth=args.depth, scorer="untrained native Hamming",
                  order="Exact decoded disk history in rank/slot order; no GPU state snapshot",
                  traffic="Logical peer payload from owner_exchange_bytes, excluding self",
                  timing="One A/B, maximum over ranks per full depth, excluding first full depth")
    try:
        report["graph"] = configure_graph(exp, args.graph)
        if args.beam_width < exp.contract.move_count + 1:
            raise ValueError("Replay requires K >= move_count + 1")
        short = None if args.boundary_only else replay_contract(exp.contract)
        primary = GraphContract.from_graph(exp.graph, exp.start)
        prepared = prepare(exp, args, report)
        write_json(path, report)
        invocation = {}
        if args.boundary_only:
            report.update(timing="Adapter initialization, capacity discovery and one saturated natural layer",
                          order="No paired history comparison in this invocation",
                          traffic="No paired transfer claim", depth=1)
            auto_error = None
            if args.observe_auto:
                try:
                    observe_auto(exp, prepared, report, path)
                except Exception as exc:
                    auto_error = exc
                    report["ordinary_failure"] = type(exc).__name__
                    print("ORDINARY_AUTO_FAILURE", type(exc).__name__, flush=True)
                    write_json(path, report)
            if args.observe_native:
                from benchmark_native_admission import run_native_admission
                try:
                    run_native_admission(exp, prepared, report, path)
                except Exception as exc:
                    auto_error = auto_error or exc
                    report["native_failure"] = type(exc).__name__
                    print("NATIVE_AUTO_FAILURE", type(exc).__name__, flush=True)
                    write_json(path, report)
            # Exercise real setup and capture the deployed runner environment.
            # The single seed step is outside the saturated layer timing.
            seed, _ = search(exp, prepared, primary, "performance", 1, 1, invocation)
            report["seed"] = {"elapsed_seconds": seed["elapsed_seconds"],
                              "geometry": seed["execution_parameters"]}
            run_boundary(exp, prepared, primary, invocation, report, path)
            if auto_error is not None:
                raise auto_error
            report["status"] = "passed"
            return
        for case, contract, depth in (("replay", short, 3), ("performance", primary, args.depth)):
            data = report[case] = {}
            pair, directories = [], []
            for mode, name in enumerate(("wide", "auto")):
                row, base = search(exp, prepared, contract, case, mode, depth, invocation)
                pair.append(row)
                directories.append(base)
                data[name] = dict(record_bytes=row["ranks"]["0"]["wire_bytes"],
                                  d2h_record_bytes=row["ranks"]["0"]["device_bytes"],
                                  worker_seconds=row["elapsed_seconds"], wall_seconds=row["wall_seconds"],
                                  graph_hash=row["graph_hash"], model_hash=row["model_hash"],
                                  geometry=row["execution_parameters"])
                write_json(path, report)
            layers, stored = check_history(pair, directories, contract)
            data.update(layers=layers, saved_peer_bytes=sum(x["saved_peer_bytes"] for x in layers),
                        saved_history_bytes=sum(x["saved_history_bytes"] for x in layers))
            if case == "replay":
                data["fixture"] = "Odd rotations excluding -1, same executable shape"
                data["reconstruction"] = {name: verify_reconstruction(row, stored, contract)
                                          for name, row in zip(("wide", "auto"), pair)}
            else:
                data["profile"] = profile(pair, layers)
            write_json(path, report)
            print("HISTORY_MATCH", case, data["saved_peer_bytes"],
                  json.dumps(data.get("profile", data.get("reconstruction"))), flush=True)
        run_boundary(exp, prepared, primary, invocation, report, path)
        report["status"] = "passed"
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        try:
            from benchmark_working_width import collect_diagnostics
            collect_diagnostics(exp, report)
        except Exception as failure:
            report["diagnostic_error"] = str(failure)
        raise
    finally:
        report["total_wall_seconds"] = time.monotonic() - start
        write_json(path, report)
        exp.close()


if __name__ == "__main__":
    main()
