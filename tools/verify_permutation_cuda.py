#!/usr/bin/env python3
"""Exercise the installed Rust/CUDA permutation API on one and two physical GPUs."""

from __future__ import annotations

import argparse
from collections import deque
import itertools
import json
import os
import re
import sys
from pathlib import Path
from unittest.mock import patch

import cayleypy as cp
import torch
from multigpubeamsearch import NativeModel, NativeOptions, NativeSession, beam_search
from multigpubeamsearch.bootstrap import prepare_sources
from multigpubeamsearch.contracts import GraphContract
from multigpubeamsearch.models import prepare_model
from multigpubeamsearch.rust_control import write_search_inputs
from multigpubeamsearch.results import resolve_move_path
from multigpubeamsearch.build import shape_contract
from permutation_acceptance import (
    build_saturated_reference_fixture,
    decode_frontier_snapshot,
    execute_prepared_cli,
    hash_state,
    validate_depth_flow_trace,
    validate_resident_rank_images,
    permutation_report_sha256,
)


def move(state, generator):
    return tuple(state[source] for source in generator)


def distance(start, target, generators):
    queue = deque([(tuple(start), 0)])
    seen = {tuple(start)}
    while queue:
        state, depth = queue.popleft()
        if state == tuple(target):
            return depth
        for generator in generators:
            child = move(state, generator)
            if child not in seen:
                seen.add(child)
                queue.append((child, depth + 1))
    return None


def fixture(contract):
    # Select a deterministic reachable state whose exact distance is at least two.
    for length in range(2, 6):
        for sequence in itertools.product(range(contract.move_count), repeat=length):
            state = tuple(contract.center)
            for index in sequence:
                state = move(state, contract.generators[index])
            exact = distance(state, contract.center, contract.generators)
            if exact is not None and 2 <= exact <= 4:
                return state, exact, list(sequence)
    raise AssertionError("the LRX(4) fixture did not provide a distance-2-to-4 state")


def write_zero_mlp(root, contract):
    root.mkdir(parents=True, exist_ok=False)
    manifest = {
        "state_len": contract.state_len,
        "num_classes": contract.num_classes,
        "hd1": 16,
        "hd2": 8,
        "nrd": 1,
        "output_dim": 1,
        "dtype": "fp16",
        "normalization": "batchnorm_folded",
    }
    (root / "manifest.json").write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    sizes = {
        "input_weight_hxk": contract.state_len * contract.num_classes * manifest["hd1"],
        "input_bias": 16,
        "hidden_weight_hxk": 16 * 8,
        "hidden_bias": 8,
        "output_weight_hxk": 8,
        "output_bias": 1,
        "residual0_fc1_weight_hxk": 8 * 8,
        "residual0_fc1_bias": 8,
        "residual0_fc2_weight_hxk": 8 * 8,
        "residual0_fc2_bias": 8,
    }
    for name, count in sizes.items():
        (root / f"{name}.fp16").write_bytes(b"\x00\x00" * count)


def run_layout(graph, contract, model, source_dir, cache_dir, cutlass_dir, devices, exact_distance, scramble):
    options = NativeOptions(
        source_dir=source_dir,
        cache_dir=cache_dir,
        cutlass_dir=cutlass_dir,
        devices=devices,
    )
    with NativeSession(engine="rust") as session:
        if session._engine != "rust":
            raise AssertionError("NativeSession did not select the Rust owner")
        results = []
        worker_pids = None
        for call_index in range(2):
            result = beam_search(
                graph,
                backend="native",
                native_options=options,
                predictor=model,
                start_state=list(contract.start),
                beam_width=64,
                max_steps=exact_distance,
                return_path=True,
            )
            if result.path_found is not True:
                raise AssertionError(f"Rust permutation search did not solve on devices {devices}")
            path = resolve_move_path(graph, result.path)
            replayed = tuple(contract.start)
            for move_index in path:
                replayed = move(replayed, contract.generators[move_index])
            if replayed != tuple(contract.center):
                raise AssertionError("public result path failed independent permutation replay")
            if len(path) != exact_distance:
                raise AssertionError(
                    f"expected exact distance {exact_distance}, received {len(path)}"
                )
            if call_index == 0:
                prepared = result.native_metadata
            metadata_devices = tuple(result.native_metadata.get("devices", ()))
            if metadata_devices != tuple(devices):
                raise AssertionError(
                    f"result reports devices {metadata_devices}, requested {tuple(devices)}"
                )
            workers = getattr(session, "_workers", None)
            pids = tuple(workers.pids) if workers is not None else ()
            if len(pids) != len(devices) or len(set(pids)) != len(pids):
                raise AssertionError(
                    f"expected one distinct Rust rank worker per device: "
                    f"devices={tuple(devices)}, pids={pids}"
                )
            if worker_pids is None:
                worker_pids = pids
            elif worker_pids != pids:
                raise AssertionError("repeated search replaced the Rust rank workers")
            results.append(
                {
                    "call": call_index + 1,
                    "path": list(path),
                    "length": len(path),
                    "replay_valid": True,
                    "backend": result.native_metadata.get("backend"),
                    "inference_backend": result.native_metadata.get("inference_backend"),
                    "devices": list(metadata_devices),
                    "elapsed_seconds": result.native_metadata.get("elapsed_seconds"),
                }
            )
        return {
            "world_size": len(worker_pids),
            "requested_devices": list(devices),
            "devices": list(devices),
            "gpu_names": [torch.cuda.get_device_name(device) for device in devices],
            "engine": "rust",
            "exact_distance": exact_distance,
            "scramble": scramble,
            "worker_pids": list(worker_pids),
            "worker_pids_reused": True,
            "searches": results,
        }, prepared


def rank_trace_environment(case_id, *, source_sha, wheel_sha256, run_id):
    return {
        "MGBS_ACCEPTANCE_RANK_TRACE": "1",
        "MGBS_ACCEPTANCE_RUN_ID": run_id,
        "MGBS_ACCEPTANCE_CASE_ID": case_id,
        "MGBS_ACCEPTANCE_SOURCE_SHA": source_sha,
        "MGBS_ACCEPTANCE_WHEEL_SHA256": wheel_sha256,
    }


def observe_saturated_frontier(log_path, contract, expected, *, source_sha, wheel_sha256,
                               run_id, case_id, call_id, world_size, build_key, binary_sha256):
    rows = validate_depth_flow_trace(
        log_path.read_text(encoding="utf-8", errors="replace"),
        run_id=run_id, case_id=case_id, call_id=call_id,
        world_size=world_size, depth=1, beam_width=3,
        source_sha=source_sha, wheel_sha256=wheel_sha256,
        build_key=build_key, binary_sha256=binary_sha256,
        require_frontier_snapshot=True,
    )
    for field, value in {
        "shard_count": 64,
        "final_global_less": 0,
        "final_global_equal": expected.eligible_distinct,
        "final_total_available": expected.eligible_distinct,
        "final_global_keep": 3,
    }.items():
        if any(int(row[field]) != value for row in rows):
            raise AssertionError(f"rank {field} differs from the independent cutoff oracle")
    if [int(row["next_frontier_size"]) for row in rows] != [len(values) for values in expected.frontier_by_rank]:
        raise AssertionError("rank-local winner counts differ from the CPU partition")
    if [int(row["frontier_size"]) for row in rows] != list(expected.input_counts):
        raise AssertionError("rank input counts differ from the CPU frontier partition")
    if [int(row["generated"]) for row in rows] != [count * contract.move_count for count in expected.input_counts]:
        raise AssertionError("rank expansion counts differ from frontier size times move count")

    storage_len = shape_contract(contract)["storage_len"]
    observed = []
    for rank, row in enumerate(rows):
        raw = Path(str(row["frontier_snapshot"])).read_bytes()
        states = decode_frontier_snapshot(raw, state_len=contract.state_len, storage_len=storage_len)
        expected_states = tuple(candidate.state for candidate in expected.frontier_by_rank[rank])
        if states != expected_states:
            raise AssertionError(f"rank {rank} frontier differs from the independent CPU winner oracle")
        observed.extend(states)
    if tuple(observed) != tuple(candidate.state for candidate in expected.ordered_survivors):
        raise AssertionError("observed rank frontiers do not preserve the global survivor order")
    hashes = [hash_state(state) for state in observed]
    return rows, [{"lo": f"{lo:016x}", "hi": f"{hi:016x}"} for lo, hi in hashes]


def run_saturated_layout(graph, contract, model, source_dir, cache_dir, cutlass_dir, devices, fixture, *, source_sha, wheel_sha256, run_id):
    """Run the B=3 cutoff twice in one Rust session and validate rank-local CUDA evidence."""
    world_size = len(devices)
    case_id = f"permutation-saturated-b3-world-{world_size}"
    with patch.dict(os.environ, rank_trace_environment(
        case_id, source_sha=source_sha, wheel_sha256=wheel_sha256, run_id=run_id,
    )):
        options = NativeOptions(source_dir=source_dir, cache_dir=cache_dir, cutlass_dir=cutlass_dir, devices=devices)
        expected = fixture.worlds[world_size].steps[1]
        if expected.keep_count != 3 or expected.eligible_distinct <= 3:
            raise AssertionError("CPU oracle did not produce a saturated B=3 global cutoff")
        with NativeSession(engine="rust") as session:
            if session._engine != "rust":
                raise AssertionError("saturated search did not select the Rust session owner")
            reports = []
            worker_pids = None
            rank_identities = None
            resident_digests = None
            for call_id in (1, 2):
                result = beam_search(
                    graph, backend="native", native_options=options, predictor=model,
                    start_state=list(fixture.start), beam_width=3, max_steps=2, return_path=True,
                )
                if result.path_found is True or result.path is not None:
                    raise AssertionError("distance-at-least-three fixture unexpectedly solved within two steps")
                metadata = result.native_metadata
                build = metadata.get("build")
                if not isinstance(build, dict) or build.get("acceptance_rank_trace") is not True:
                    raise AssertionError("Rust result lacks acceptance-instrumented runner provenance")
                build_key = build.get("build_key")
                binary_sha256 = build.get("binary_sha256")
                log_value = metadata.get("log_path")
                if not isinstance(log_value, str) or not log_value:
                    run_dir_value = metadata.get("run_dir")
                    if isinstance(run_dir_value, str) and run_dir_value:
                        log_value = str(Path(run_dir_value) / "native.log")
                log_path = Path(log_value or "")
                if not log_path.is_file():
                    raise AssertionError(f"per-rank native log is missing: {log_path}")
                rows, winners = observe_saturated_frontier(
                    log_path, contract, expected, run_id=run_id, case_id=case_id, call_id=call_id,
                    world_size=world_size, source_sha=source_sha, wheel_sha256=wheel_sha256,
                    build_key=build_key, binary_sha256=binary_sha256,
                )
                for candidate in expected.ordered_survivors:
                    replayed = tuple(fixture.start)
                    for move_index in candidate.path:
                        replayed = move(replayed, contract.generators[move_index])
                    if replayed != candidate.state:
                        raise AssertionError("independent replay failed for a retained CPU-oracle candidate")
                workers = getattr(session, "_workers", None)
                pids = tuple(workers.pids) if workers is not None else ()
                if len(pids) != world_size or len(set(pids)) != world_size:
                    raise AssertionError(f"expected one Rust rank worker per device; got {pids}")
                trace_pids = tuple(int(row["pid"]) for row in rows)
                current_rank_identities = tuple((int(row["pid"]), str(row["gpu_uuid"])) for row in rows)
                if trace_pids != pids:
                    raise AssertionError("rank trace PIDs do not match the Rust session worker processes")
                rank_images = metadata.get("resident_rank_images")
                image_digests = validate_resident_rank_images(
                    rank_images, sequence=call_id - 1, rank_pids=trace_pids,
                    label=f"{case_id} call={call_id}",
                )
                if worker_pids is None:
                    worker_pids = pids
                    rank_identities = current_rank_identities
                    resident_digests = image_digests
                elif worker_pids != pids:
                    raise AssertionError("Rust rank workers changed between repeated session calls")
                elif current_rank_identities != rank_identities:
                    raise AssertionError("repeated Rust session calls changed rank-to-device identity")
                elif image_digests != resident_digests:
                    raise AssertionError("reused Rust workers changed their loaded image digests")
                reused = getattr(workers, "_last_reused", None) if workers is not None else None
                if call_id == 2 and reused is not True:
                    raise AssertionError("second saturated search did not reuse the existing Rust workers")
                reports.append({
                    "call_id": call_id, "session_reused": bool(reused),
                    "worker_pids": list(pids), "build_key": build_key,
                    "binary_sha256": binary_sha256, "log_path": str(log_path),
                    "eligible_distinct": expected.eligible_distinct, "beam_width": 3,
                    "cross_source_duplicates": expected.cross_source_duplicate_count,
                    "resident_rank_images": rank_images,
                    "rank_evidence": [
                        {key: row[key] for key in ("rank", "pid", "gpu_uuid", "frontier_size", "generated", "final_global_less", "final_global_equal", "final_total_available", "final_global_keep", "final_candidate_count", "final_request_count", "next_frontier_size", "frontier_snapshot")}
                        for row in rows
                    ],
                    "ordered_survivor_hashes": winners,
                })
            return {
                "case_id": case_id, "world_size": world_size,
                "devices": list(devices), "worker_pids": list(worker_pids or ()),
                "gpu_names": [torch.cuda.get_device_name(device) for device in devices],
                "fixture_start": list(fixture.start), "scramble": list(fixture.scramble),
                "exact_distance": fixture.distance, "input_counts": list(expected.input_counts),
                "eligible_distinct": expected.eligible_distinct, "keep_count": expected.keep_count,
                "cross_source_duplicates": expected.cross_source_duplicate_count,
                "ordered_survivor_hashes": reports[0]["ordered_survivor_hashes"],
                "calls": reports, "independent_replay": True,
            }


def launch_prepared_search(graph, contract, model, options, case_dir, *,
                           case_id, beam_width, max_steps, source_sha, wheel_sha256, run_id):
    from multigpubeamsearch import prepare_search_job

    case_dir.mkdir(parents=True)
    job_path, output_dir = case_dir / "job.json", case_dir / "output"
    with patch.dict(os.environ, rank_trace_environment(
        case_id, source_sha=source_sha, wheel_sha256=wheel_sha256, run_id=run_id,
    )):
        prepare_search_job(
            graph, start_state=list(contract.start), predictor=model, native_options=options,
            beam_width=beam_width, max_steps=max_steps, job_path=job_path, output_dir=output_dir,
        )
    job = json.loads(job_path.read_text(encoding="utf-8"))
    identity = job["identity"]
    build = identity["runtime_build"]
    if (identity["devices"] != list(options.devices) or identity["beam_width"] != beam_width
            or identity["max_steps"] != max_steps or job["start_state"] != list(contract.start)
            or build["acceptance_rank_trace"] is not True):
        raise AssertionError(f"{case_id}: prepared job differs from the requested CUDA search")
    outcome = execute_prepared_cli(
        Path(sys.executable).with_name("multigpubeamsearch"), job_path, output_dir,
        timeout=job["timeout_ms"] / 1000 + 15,
    )
    metadata = outcome["metadata"]
    session = metadata["persistent_session"]
    pids = session["worker_pids"]
    if (outcome["effective_beam_width"] != beam_width or metadata["devices"] != identity["devices"]
            or metadata["graph_hash"] != identity["graph_hash"]
            or metadata["model_artifact_hash"] != identity["model_artifact_hash"]
            or session["request_count"] != 1 or session["reused"] is not False
            or len(pids) != len(options.devices) or len(set(pids)) != len(pids)
            or Path(metadata["log_path"]) != output_dir / "native.log"):
        raise AssertionError(f"{case_id}: CLI outcome differs from the submitted job")
    images = metadata["resident_rank_images"]
    if validate_resident_rank_images(images, sequence=0, rank_pids=pids, label=case_id) != (
        build["rust_worker_sha256"], build["native_library_sha256"],
    ):
        raise AssertionError(f"{case_id}: loaded worker images differ from the prepared build")
    return outcome, build, pids


def run_prepared_cli(smoke, saturated, fixture, exact_distance, options, *,
                     source_sha, wheel_sha256, run_id):
    world_size = len(options.devices)
    case_id = f"permutation-prepared-cli-world-{world_size}"
    case_dir = options.cache_dir / "prepared-cli" / case_id
    binding = {"source_sha": source_sha, "wheel_sha256": wheel_sha256, "run_id": run_id}
    smoke_graph, smoke_contract, smoke_model = smoke
    solved, _, _ = launch_prepared_search(
        smoke_graph, smoke_contract, smoke_model, options, case_dir / "smoke",
        case_id=case_id + "-smoke", beam_width=64, max_steps=exact_distance, **binding,
    )
    path = solved["path"]
    if (not isinstance(path, list) or len(path) != exact_distance
            or any(type(index) is not int or not 0 <= index < smoke_contract.move_count for index in path)):
        raise AssertionError(f"{case_id}: CLI did not return a valid exact-length solution")
    replayed = tuple(smoke_contract.start)
    for move_index in path:
        replayed = move(replayed, smoke_contract.generators[move_index])
    if replayed != tuple(smoke_contract.center):
        raise AssertionError(f"{case_id}: CLI solution failed independent replay")

    graph, contract, model = saturated
    outcome, build, pids = launch_prepared_search(
        graph, contract, model, options, case_dir / "saturated",
        case_id=case_id, beam_width=3, max_steps=2, **binding,
    )
    if outcome["path"] is not None:
        raise AssertionError(f"{case_id}: saturated fixture unexpectedly solved within two steps")
    metadata = outcome["metadata"]
    rows, winners = observe_saturated_frontier(
        Path(metadata["log_path"]), contract, fixture.worlds[world_size].steps[1],
        case_id=case_id, call_id=1, world_size=world_size,
        build_key=build["build_key"], binary_sha256=build["binary_sha256"], **binding,
    )
    if [int(row["pid"]) for row in rows] != pids:
        raise AssertionError(f"{case_id}: CUDA trace PIDs differ from the CLI worker processes")
    return {
        "case_id": case_id, "source_sha": source_sha, "wheel_sha256": wheel_sha256,
        "acceptance_run_id": run_id, "devices": list(options.devices),
        "recovered_path": path, "replay_valid": True,
        "build_key": build["build_key"], "binary_sha256": build["binary_sha256"],
        "rank_devices": [{key: row[key] for key in ("rank", "pid", "gpu_uuid")} for row in rows],
        "resident_rank_images": metadata["resident_rank_images"],
        "ordered_survivor_hashes": winners,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fixture-only", action="store_true",
                      help="check both models through the installed wheel on CPU")
    mode.add_argument("--compile-sm86", action="store_true",
                      help="compile the installed RTX 3060 runner, calibration helper and Rust ABI without a GPU")
    parser.add_argument("--source-dir", type=Path,
                        help="optional checkout override; defaults to verified native sources in the wheel")
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--cutlass-dir", type=Path,
                        help="verified, pinned CUTLASS source prepared before the GPU smoke")
    parser.add_argument("--external-torchrun", action="store_true",
                        help="also check the installed external rank supervisor")
    parser.add_argument("--prepared-cli", action="store_true",
                        help="also check installed Rust CLI submissions on each physical layout")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--source-sha")
    parser.add_argument("--wheel-sha256")
    parser.add_argument("--acceptance-run-id")
    args = parser.parse_args()
    if not (args.fixture_only or args.compile_sm86):
        for name in ("cutlass_dir", "output", "source_sha", "wheel_sha256", "acceptance_run_id"):
            if getattr(args, name) is None:
                parser.error(f"--{name.replace('_', '-')} is required unless --fixture-only is set")
        if re.fullmatch(r"[0-9a-f]{40}", args.source_sha) is None:
            parser.error("--source-sha must be a lowercase 40-digit Git SHA")
        if re.fullmatch(r"[0-9a-f]{64}", args.wheel_sha256) is None:
            parser.error("--wheel-sha256 must be a lowercase SHA256")
        if re.fullmatch(r"[A-Za-z0-9_.-]+", args.acceptance_run_id) is None:
            parser.error("--acceptance-run-id must be a portable nonempty label")
        if not (args.cutlass_dir / "include/cutlass/cutlass.h").is_file():
            parser.error(f"verified CUTLASS headers are missing: {args.cutlass_dir}")
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            parser.error("the acceptance fixture requires the existing two-GPU CUDA instance")

    graph = cp.CayleyGraph(cp.PermutationGroups.lrx(4), device="cpu")
    base = GraphContract.from_graph(graph, graph.definition.central_state)
    start, exact, scramble = fixture(base)
    contract = GraphContract.from_graph(graph, start)

    model_dir = args.cache_dir.resolve() / "zero-mlp"
    model_dir.parent.mkdir(parents=True, exist_ok=True)
    write_zero_mlp(model_dir, contract)
    model = NativeModel(model_dir, contract.graph_hash)
    saturated_graph = cp.CayleyGraph(cp.PermutationGroups.lrx(5), device="cpu")
    saturated_base = GraphContract.from_graph(
        saturated_graph, saturated_graph.definition.central_state
    )
    saturated = build_saturated_reference_fixture(
        saturated_base.center, saturated_base.generators, beam_width=3, shard_count=64
    )
    saturated_contract = GraphContract.from_graph(saturated_graph, saturated.start)
    saturated_model_dir = args.cache_dir.resolve() / "zero-mlp-saturated-lrx5"
    write_zero_mlp(saturated_model_dir, saturated_contract)
    saturated_model = NativeModel(saturated_model_dir, saturated_contract.graph_hash)

    if args.fixture_only:
        for weights, artifact, geometry in (
            (model_dir, model, contract),
            (saturated_model_dir, saturated_model, saturated_contract),
        ):
            run_dir = weights.with_name(weights.name + "-prepared")
            run_dir.mkdir()
            prepared = prepare_model(artifact, geometry, NativeOptions(), run_dir)
            print(f"PERMUTATION_FIXTURE_PREPARED state_len={geometry.state_len} "
                  f"artifact_sha256={prepared.artifact_hash}")
            if args.external_torchrun and geometry.state_len == contract.state_len:
                from permutation_torchrun import physical_torchrun, stage_cpu_torchrun

                if not write_search_inputs(contract, run_dir):
                    raise AssertionError("the installed Rust input writer is required")
                solution = next(path for path in itertools.product(range(contract.move_count), repeat=exact)
                                if contract.replay(path))
                launch = stage_cpu_torchrun(run_dir, solution)
                proof = physical_torchrun(args.cache_dir / "torchrun-fixture", launch, contract, exact)
                print("PERMUTATION_TORCHRUN_CPU_FIXTURE " + json.dumps(proof, sort_keys=True))
        return

    if args.compile_sm86:
        from multigpubeamsearch.backend import prepare_runtime
        from multigpubeamsearch.native_library import ensure_native_library

        if torch.version.cuda != "12.8":
            raise ValueError(f"sm86 compile requires CUDA Torch 12.8, got {torch.version.cuda}")
        run_dir = args.cache_dir / "sm86"
        run_dir.mkdir(parents=True)
        options = prepare_sources(NativeOptions(
            source_dir=args.source_dir, cutlass_dir=args.cutlass_dir, cache_dir=args.cache_dir,
        ))
        model = prepare_model(saturated_model, saturated_contract, options, run_dir)
        # Supply device properties on the CPU runner. The installed planner,
        # CMake build, CUDA Torch and NCCL inputs are all used as shipped.
        with (
            patch.object(torch.cuda, "get_device_capability", return_value=(8, 6)),
            patch.object(torch.cuda, "get_device_name", return_value="NVIDIA GeForce RTX 3060"),
        ):
            runtime = prepare_runtime(saturated_contract, model, options, run_dir, (0,))
        metadata = runtime.build_metadata
        helper = metadata.get("calibration_binary_name")
        if (runtime.architectures != (86,) or metadata.get("inference_backend") != "cutlass"
                or helper != "stream1_native_mlp_benchmark"):
            raise AssertionError(f"unexpected RTX 3060 build {runtime.profile}, calibration helper {helper}")
        _, receipt = ensure_native_library(
            saturated_contract, model, options, runtime.architectures,
            run_dir, runtime.runner, metadata,
        )
        print(json.dumps({
            "cuda_architectures": metadata["cuda_architectures"],
            "inference_backend": metadata["inference_backend"],
            "acceptance_rank_trace": metadata.get("acceptance_rank_trace", False),
            "runner_sha256": metadata["binary_sha256"],
            "calibration_binary_name": helper,
            "calibration_binary_sha256": metadata["calibration_binary_sha256"],
            "torch": metadata["torch"]["version"],
            "torch_cuda": metadata["torch"]["cuda"],
            "library_sha256": receipt["library_sha256"],
            "layout": receipt["layout"],
        }, sort_keys=True))
        return

    cutlass_dir = args.cutlass_dir.resolve()
    selected_sources = prepare_sources(NativeOptions(source_dir=args.source_dir, cutlass_dir=cutlass_dir))
    source_dir = selected_sources.source_dir.resolve()
    cache_dir = args.cache_dir.resolve()

    one, _ = run_layout(graph, contract, model, source_dir, cache_dir, cutlass_dir, (0,), exact, scramble)
    two, prepared = run_layout(graph, contract, model, source_dir, cache_dir, cutlass_dir, (0, 1), exact, scramble)
    reports = [one, two]
    external = None
    if args.external_torchrun:
        from permutation_torchrun import physical_torchrun

        two["binary_sha256"] = prepared["build"]["binary_sha256"]
        external = physical_torchrun(
            cache_dir / "external-torchrun", prepared, contract, exact,
            identity={
                "source_sha": args.source_sha,
                "wheel_sha256": args.wheel_sha256,
                "acceptance_run_id": args.acceptance_run_id,
            },
        )
    saturated_reports = [
        run_saturated_layout(saturated_graph, saturated_contract, saturated_model, source_dir, cache_dir, cutlass_dir, (0,), saturated,
                             source_sha=args.source_sha, wheel_sha256=args.wheel_sha256,
                             run_id=args.acceptance_run_id),
        run_saturated_layout(saturated_graph, saturated_contract, saturated_model, source_dir, cache_dir, cutlass_dir, (0, 1), saturated,
                             source_sha=args.source_sha, wheel_sha256=args.wheel_sha256,
                             run_id=args.acceptance_run_id),
    ]
    if saturated_reports[0]["ordered_survivor_hashes"] != saturated_reports[1]["ordered_survivor_hashes"]:
        raise AssertionError("one- and two-GPU saturated searches selected different ordered survivor hashes")
    report = {
        "fixture": "cayleypy.LRX(4)",
        "saturated_fixture": "cayleypy.LRX(5)",
        "state_len": contract.state_len,
        "move_count": contract.move_count,
        "saturated_state_len": saturated_contract.state_len,
        "saturated_move_count": saturated_contract.move_count,
        "model": "known finite FP16 MLP artifact",
        "source_sha": args.source_sha,
        "wheel_sha256": args.wheel_sha256,
        "acceptance_run_id": args.acceptance_run_id,
        "python": __import__("sys").version.split()[0],
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "runs": reports,
        "saturated_b3": saturated_reports,
    }
    if external is not None:
        report["external_torchrun"] = external
    if args.prepared_cli:
        report["prepared_cli"] = [
            run_prepared_cli(
                (graph, contract, model), (saturated_graph, saturated_contract, saturated_model),
                saturated, exact,
                NativeOptions(source_dir=source_dir, cache_dir=cache_dir, cutlass_dir=cutlass_dir, devices=devices),
                source_sha=args.source_sha, wheel_sha256=args.wheel_sha256, run_id=args.acceptance_run_id,
            )
            for devices in ((0,), (0, 1))
        ]
    report["report_sha256"] = permutation_report_sha256(report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
