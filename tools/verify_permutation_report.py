"""Validate the standalone installed-wheel permutation CUDA acceptance report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from permutation_acceptance import (
    permutation_report_sha256,
    validate_resident_rank_images,
    validate_torchrun_devices,
)


SHA64 = re.compile(r"[0-9a-f]{64}\Z")
UUID32 = re.compile(r"(?:GPU-)?[0-9a-fA-F]{32}\Z")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _is_int(value):
    return type(value) is int


def _validate_hash128_rows(rows, name):
    require(isinstance(rows, list) and len(rows) == 3,
            f"{name}: expected three ordered Hash128 survivors")
    normalized = []
    for index, row in enumerate(rows):
        require(isinstance(row, dict), f"{name}: survivor {index} is malformed")
        lo, hi = row.get("lo"), row.get("hi")
        require(
            isinstance(lo, str) and re.fullmatch(r"[0-9a-f]{16}", lo)
            and isinstance(hi, str) and re.fullmatch(r"[0-9a-f]{16}", hi),
            f"{name}: survivor {index} does not contain both Hash128 halves",
        )
        normalized.append((lo, hi))
    require(len(set(normalized)) == 3, f"{name}: survivor hashes are not distinct")
    return tuple(normalized)


def _validate_prepared_cli(cases, report, source_sha, wheel_sha, run_id):
    require(isinstance(cases, list) and len(cases) == 2,
            "permutation report is missing the one- and two-GPU prepared CLI cases")
    for world, (case, smoke, saturated) in enumerate(
        zip(cases, report["runs"], report["saturated_b3"], strict=True), start=1,
    ):
        name = f"permutation-prepared-cli-world-{world}"
        require(isinstance(case, dict) and case.get("case_id") == name
                and case.get("source_sha") == source_sha and case.get("wheel_sha256") == wheel_sha
                and case.get("acceptance_run_id") == run_id,
                f"{name}: CLI evidence belongs to another case, source, wheel or acceptance run")
        path = case.get("recovered_path")
        require(case.get("devices") == list(range(world)) and case.get("replay_valid") is True
                and isinstance(path, list) and len(path) == smoke["exact_distance"]
                and all(_is_int(move) and 0 <= move < report["move_count"] for move in path),
                f"{name}: CLI did not provide a replayed exact-length solution")
        require(case.get("ordered_survivor_hashes") == saturated["ordered_survivor_hashes"],
                f"{name}: CLI selected a different ordered saturated frontier")
        python_call = saturated["calls"][0]
        require(case.get("build_key") == python_call["build_key"]
                and case.get("binary_sha256") == python_call["binary_sha256"],
                f"{name}: CLI saturated build differs from the public Python search")
        ranks = case.get("rank_devices")
        require(isinstance(ranks, list) and len(ranks) == world,
                f"{name}: CLI is missing rank device evidence")
        pids = []
        for rank, (row, expected) in enumerate(zip(ranks, python_call["rank_evidence"], strict=True)):
            require(isinstance(row, dict) and _is_int(row.get("rank")) and row["rank"] == rank
                    and _is_int(row.get("pid")) and row["pid"] > 0,
                    f"{name}: CLI rank or PID is invalid")
            uuid = row.get("gpu_uuid")
            require(isinstance(uuid, str) and UUID32.fullmatch(uuid)
                    and uuid.lower().removeprefix("gpu-") == expected["gpu_uuid"].lower().removeprefix("gpu-"),
                    f"{name}: CLI used a different physical GPU for rank {rank}")
            pids.append(row["pid"])
        require(len(set(pids)) == world, f"{name}: CLI ranks must have distinct worker PIDs")
        loaded = validate_resident_rank_images(
            case.get("resident_rank_images"), sequence=0, rank_pids=pids, label=name,
        )
        expected_image = python_call["resident_rank_images"][0]["image"]["digests"]
        require(loaded == (expected_image["worker_sha256"], expected_image["library_sha256"]),
                f"{name}: CLI loaded different worker or native library bytes")


def validate_permutation_report(report, source_sha, wheel_sha, run_id, *,
                                require_external_torchrun=False, require_prepared_cli=False):
    """Validate the exact public permutation smoke and saturated B=3 pair."""
    require(isinstance(report, dict), "permutation acceptance report is not an object")
    digest = report.get("report_sha256")
    require(isinstance(digest, str) and SHA64.fullmatch(digest),
            "permutation acceptance report SHA-256 is missing or malformed")
    require(
        digest == permutation_report_sha256(report),
        "permutation acceptance report changed after its canonical digest",
    )
    require(
        report.get("source_sha") == source_sha
        and report.get("wheel_sha256") == wheel_sha
        and report.get("acceptance_run_id") == run_id,
        "permutation report belongs to another source, wheel or acceptance run",
    )
    require(
        report.get("fixture") == "cayleypy.LRX(4)"
        and report.get("saturated_fixture") == "cayleypy.LRX(5)",
        "permutation report is missing the public smoke or saturated LRX fixture",
    )
    require(
        _is_int(report.get("state_len")) and report["state_len"] > 0
        and _is_int(report.get("move_count")) and report["move_count"] > 0
        and _is_int(report.get("saturated_state_len")) and report["saturated_state_len"] > 0
        and _is_int(report.get("saturated_move_count")) and report["saturated_move_count"] > 0,
        "permutation report lacks valid logical geometry",
    )

    smoke_runs = report.get("runs")
    require(isinstance(smoke_runs, list) and len(smoke_runs) == 2,
            "permutation one- and two-GPU public smoke results are missing")
    smoke_distance = None
    for expected_world, run in enumerate(smoke_runs, start=1):
        name = f"permutation LRX(4) world={expected_world}"
        require(isinstance(run, dict), f"{name}: run record is malformed")
        require(
            _is_int(run.get("world_size")) and run["world_size"] == expected_world,
            f"{name}: expected world size {expected_world}",
        )
        devices = run.get("devices")
        pids = run.get("worker_pids")
        require(
            isinstance(devices, list) and devices == list(range(expected_world))
            and run.get("requested_devices") == devices,
            f"{name}: requested and reported device layouts differ",
        )
        require(
            isinstance(pids, list) and len(pids) == expected_world
            and all(_is_int(pid) and pid > 0 for pid in pids)
            and len(set(pids)) == expected_world,
            f"{name}: unique Rust worker PIDs are missing",
        )
        require(run.get("engine") == "rust" and run.get("worker_pids_reused") is True,
                f"{name}: Rust session reuse evidence is missing")
        distance = run.get("exact_distance")
        require(_is_int(distance) and distance > 0,
                f"{name}: exact public-smoke distance is missing")
        if smoke_distance is None:
            smoke_distance = distance
        require(distance == smoke_distance, "one- and two-GPU permutation smoke fixtures differ")
        searches = run.get("searches")
        require(isinstance(searches, list) and len(searches) == 2,
                f"{name}: two calls on the same session are required")
        paths = []
        for expected_call, search in enumerate(searches, start=1):
            require(isinstance(search, dict), f"{name}: search result is malformed")
            path = search.get("path")
            length = search.get("length")
            require(
                search.get("call") == expected_call
                and search.get("replay_valid") is True
                and _is_int(length) and length == distance
                and isinstance(path, list) and len(path) == length
                and all(_is_int(move) and move >= 0 for move in path)
                and search.get("devices") == devices,
                f"{name}: exact path replay or device binding is missing",
            )
            paths.append(tuple(path))
        require(paths[0] == paths[1], f"{name}: repeated session calls changed the replay path")

    saturated = report.get("saturated_b3")
    require(isinstance(saturated, list) and len(saturated) == 2,
            "saturated B=3 one- and two-GPU reports are missing")
    normalized_winners = None
    common_fixture = None
    common_eligible = None
    common_worker_sha = None
    library_by_build = {}
    case_summaries = []
    for expected_world, case in enumerate(saturated, start=1):
        name = f"permutation-saturated-b3-world-{expected_world}"
        require(isinstance(case, dict), f"{name}: case record is malformed")
        require(
            case.get("case_id") == name
            and _is_int(case.get("world_size")) and case["world_size"] == expected_world,
            f"{name}: case identity or world size is invalid",
        )
        devices = case.get("devices")
        worker_pids = case.get("worker_pids")
        require(
            isinstance(devices, list) and devices == list(range(expected_world)),
            f"{name}: requested CUDA ordinal layout is invalid",
        )
        require(
            isinstance(worker_pids, list) and len(worker_pids) == expected_world
            and all(_is_int(pid) and pid > 0 for pid in worker_pids)
            and len(set(worker_pids)) == expected_world,
            f"{name}: unique Rust worker PIDs are missing",
        )
        fixture_start, scramble = case.get("fixture_start"), case.get("scramble")
        distance = case.get("exact_distance")
        require(
            isinstance(fixture_start, list) and len(fixture_start) == report["saturated_state_len"]
            and all(_is_int(value) and value >= 0 for value in fixture_start)
            and isinstance(scramble, list) and scramble
            and all(_is_int(move) and move >= 0 for move in scramble)
            and _is_int(distance) and distance >= 3,
            f"{name}: deterministic saturated fixture definition is incomplete",
        )
        fixture_identity = (tuple(fixture_start), tuple(scramble), distance)
        if common_fixture is None:
            common_fixture = fixture_identity
        require(fixture_identity == common_fixture,
                "one- and two-GPU saturated permutation fixtures differ")
        expected_inputs = [3] if expected_world == 1 else [2, 1]
        input_counts = case.get("input_counts")
        require(
            isinstance(input_counts, list) and input_counts == expected_inputs,
            f"{name}: CPU oracle frontier partition is missing or changed",
        )
        eligible = case.get("eligible_distinct")
        require(
            _is_int(eligible) and eligible > 3
            and _is_int(case.get("keep_count")) and case["keep_count"] == 3,
            f"{name}: B=3 is not an exact saturated global cutoff",
        )
        if common_eligible is None:
            common_eligible = eligible
        require(eligible == common_eligible,
                "one- and two-GPU permutation oracle candidate totals differ")
        duplicates = case.get("cross_source_duplicates")
        require(_is_int(duplicates) and duplicates >= 0,
                f"{name}: independent cross-source dedup count is missing")
        if expected_world == 2:
            require(duplicates > 0,
                    f"{name}: fixture does not cover a cross-rank duplicate")
        case_winners = _validate_hash128_rows(case.get("ordered_survivor_hashes"), name)
        if normalized_winners is None:
            normalized_winners = case_winners
        require(case_winners == normalized_winners,
                "ordered Hash128 survivors differ between one and two GPUs")
        require(case.get("independent_replay") is True,
                f"{name}: independent retained-state replay is missing")
        gpu_names = case.get("gpu_names")
        require(isinstance(gpu_names, list) and len(gpu_names) == expected_world
                and all(isinstance(value, str) and value for value in gpu_names),
                f"{name}: rank GPU descriptions are missing")

        calls = case.get("calls")
        require(isinstance(calls, list) and len(calls) == 2,
                f"{name}: two calls on one persistent Rust session are required")
        prior_call_identity = None
        prior_rank_identity = None
        for expected_call, call in enumerate(calls, start=1):
            call_name = f"{name} call={expected_call}"
            require(isinstance(call, dict), f"{call_name}: call record is malformed")
            require(
                call.get("call_id") == expected_call
                and call.get("eligible_distinct") == eligible
                and call.get("beam_width") == 3
                and call.get("cross_source_duplicates") == duplicates
                and isinstance(call.get("log_path"), str) and bool(call["log_path"]),
                f"{call_name}: run-scoped trace identity is incomplete",
            )
            if expected_call == 2:
                require(call.get("session_reused") is True,
                        f"{call_name}: existing Rust workers were not reused")
            pids = call.get("worker_pids")
            require(pids == worker_pids,
                    f"{call_name}: worker PIDs differ from the saturated case")
            build_key, binary_sha = call.get("build_key"), call.get("binary_sha256")
            require(
                isinstance(build_key, str) and SHA64.fullmatch(build_key)
                and isinstance(binary_sha, str) and SHA64.fullmatch(binary_sha),
                f"{call_name}: native build or binary digest is missing",
            )
            call_winners = _validate_hash128_rows(call.get("ordered_survivor_hashes"), call_name)
            require(call_winners == case_winners,
                    f"{call_name}: ordered survivor hashes differ from its case report")
            rank_rows = call.get("rank_evidence")
            require(isinstance(rank_rows, list) and len(rank_rows) == expected_world,
                    f"{call_name}: per-rank trace evidence is incomplete")
            rank_pids, rank_uuids, rank_identity = [], [], []
            rank_requests = rank_kept = 0
            for expected_rank, row in enumerate(rank_rows):
                require(isinstance(row, dict), f"{call_name}: rank record is malformed")
                require(
                    _is_int(row.get("rank")) and row["rank"] == expected_rank
                    and _is_int(row.get("pid")) and row["pid"] > 0,
                    f"{call_name}: rank number or process ID is invalid",
                )
                gpu_uuid = row.get("gpu_uuid")
                require(isinstance(gpu_uuid, str) and UUID32.fullmatch(gpu_uuid),
                        f"{call_name}: observed physical GPU UUID is missing")
                rank_pids.append(row["pid"])
                rank_uuids.append(gpu_uuid.lower().removeprefix("gpu-"))
                rank_identity.append((row["pid"], rank_uuids[-1]))
                expected_rank_values = {
                    "frontier_size": input_counts[expected_rank],
                    "generated": input_counts[expected_rank] * report["saturated_move_count"],
                    "final_global_less": 0,
                    "final_global_equal": eligible,
                    "final_total_available": eligible,
                    "final_global_keep": 3,
                }
                for field, expected_value in expected_rank_values.items():
                    require(
                        _is_int(row.get(field)) and row[field] == expected_value,
                        f"{call_name}: rank {expected_rank} disagrees on {field}",
                    )
                for field in ("final_candidate_count", "final_request_count", "next_frontier_size"):
                    require(_is_int(row.get(field)) and row[field] >= 0,
                            f"{call_name}: rank {expected_rank} has invalid {field}")
                require(row["next_frontier_size"] > 0,
                        f"{call_name}: rank {expected_rank} retained no frontier work")
                require(
                    isinstance(row.get("frontier_snapshot"), str)
                    and bool(row["frontier_snapshot"]),
                    f"{call_name}: rank {expected_rank} has no frontier snapshot evidence",
                )
                require(
                    row["final_candidate_count"] == row["next_frontier_size"],
                    f"{call_name}: rank {expected_rank} history count differs from retained frontier",
                )
                rank_requests += row["final_request_count"]
                rank_kept += row["next_frontier_size"]
            require(
                len(set(rank_pids)) == expected_world
                and rank_pids == worker_pids
                and len(set(rank_uuids)) == expected_world,
                f"{call_name}: rank records do not prove distinct processes and GPUs",
            )
            require(
                rank_requests == 3 and rank_kept == 3,
                f"{call_name}: per-rank counts do not match the exact global cutoff",
            )
            image_digests = validate_resident_rank_images(
                call.get("resident_rank_images"), sequence=expected_call - 1,
                rank_pids=rank_pids, label=call_name,
            )
            worker_sha, library_sha = image_digests
            if common_worker_sha is None:
                common_worker_sha = worker_sha
            require(worker_sha == common_worker_sha,
                    f"{call_name}: Rust worker digest differs across the paired wheel")
            require(library_by_build.setdefault(build_key, library_sha) == library_sha,
                    f"{call_name}: one native build identifies different resident libraries")
            call_identity = (build_key, binary_sha, image_digests)
            if prior_call_identity is None:
                prior_call_identity = call_identity
                prior_rank_identity = tuple(rank_identity)
            else:
                require(
                    prior_call_identity == call_identity
                    and prior_rank_identity == tuple(rank_identity),
                    f"{call_name}: repeated session changed its binary or rank identities",
                )
        case_summaries.append(
            {
                "case_id": name,
                "world_size": expected_world,
                "worker_pids": worker_pids,
                "rank_uuids": [
                    row["gpu_uuid"] for row in calls[0]["rank_evidence"]
                ],
                "eligible_distinct": eligible,
                "keep_count": 3,
                "cross_source_duplicates": duplicates,
                "ordered_survivor_hashes": [
                    {"lo": lo, "hi": hi} for lo, hi in case_winners
                ],
                "session_reused": calls[1]["session_reused"] is True,
            }
        )
    verdict = {
        "report_sha256": digest,
        "smoke_world_sizes": [1, 2],
        "saturated_world_sizes": [1, 2],
        "saturated_beam_width": 3,
        "eligible_distinct": common_eligible,
        "saturated_survivor_hashes_match": True,
        "independent_replay": True,
        "cases": case_summaries,
    }
    external = report.get("external_torchrun")
    if external is not None or require_external_torchrun:
        require(isinstance(external, dict), "permutation report is missing external torchrun evidence")
        require(
            external.get("source_sha") == source_sha and external.get("wheel_sha256") == wheel_sha
            and external.get("acceptance_run_id") == run_id,
            "external torchrun evidence belongs to another source, wheel or acceptance run",
        )
        runner = external.get("binary_sha256")
        require(isinstance(runner, str) and SHA64.fullmatch(runner)
                and runner == smoke_runs[1].get("binary_sha256"),
                "external torchrun runner differs from the prepared two-GPU runner")
        if require_external_torchrun or "scheduled_job_sha256" in external:
            job_sha = external.get("scheduled_job_sha256")
            require(isinstance(job_sha, str) and SHA64.fullmatch(job_sha),
                    "external torchrun is missing a valid Rust job admission digest")
        path = external.get("recovered_path")
        require(
            _is_int(external.get("world_size")) and external["world_size"] == 2
            and external.get("rejected_stage") == "cluster_admission"
            and _is_int(external.get("different_start_rank")) and external["different_start_rank"] == 1
            and external.get("recovered_ranks") == [0, 1]
            and all(_is_int(rank) for rank in external["recovered_ranks"])
            and _is_int(external.get("effective_beam_width")) and external["effective_beam_width"] == 64
            and external.get("replay_valid") is True
            and isinstance(path, list) and len(path) == smoke_distance
            and all(_is_int(move) and 0 <= move < report["move_count"] for move in path),
            "external torchrun admission failure or replayed recovery evidence is invalid",
        )
        uuids = validate_torchrun_devices(external.get("rank_devices"), attempt=run_id + ".common-start")
        saturated_uuids = [uuid.lower().removeprefix("gpu-") for uuid in case_summaries[1]["rank_uuids"]]
        require(uuids == saturated_uuids, "external torchrun used a different physical GPU pair")
        verdict["external_torchrun"] = external
    if "prepared_cli" in report or require_prepared_cli:
        _validate_prepared_cli(report.get("prepared_cli"), report, source_sha, wheel_sha, run_id)
        verdict["prepared_cli_world_sizes"] = [1, 2]
    return verdict


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--wheel-sha256", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--require-external-torchrun", action="store_true")
    parser.add_argument("--require-prepared-cli", action="store_true")
    args = parser.parse_args(argv)
    try:
        require(re.fullmatch(r"[0-9a-f]{40}", args.source_sha),
                "source SHA must be a 40-character lowercase hexadecimal ID")
        require(SHA64.fullmatch(args.wheel_sha256),
                "wheel SHA must be a 64-character lowercase SHA-256")
        require(re.fullmatch(r"[A-Za-z0-9_.-]+", args.run_id),
                "run ID must be a portable nonempty label")
        report = json.loads(args.report.read_text(encoding="utf-8"))
        verdict = validate_permutation_report(
            report, args.source_sha, args.wheel_sha256, args.run_id,
            require_external_torchrun=args.require_external_torchrun,
            require_prepared_cli=args.require_prepared_cli,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(verdict, separators=(",", ":"), sort_keys=True))


if __name__ == "__main__":
    main()
