"""Related observations on one prepared dual-GPU worker.

All choices that affect the real max launch belong to the public adapter.
Control experiments on the same binary have their own output directories.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import time

from benchmark_capacity import configure_graph
from benchmark_history_transfer import RANKS, prepare
from benchmark_owner import Experiment, VramSampler, write_json
from benchmark_selector import summarize_workers
from owner_evidence import read_worker_depths, replay


def ordinary(exp, prepared, report):
    from multigpubeamsearch.maximum_beam import parallel_plan
    from multigpubeamsearch.results import resolve_move_path

    with VramSampler(RANKS) as sampler:
        start = time.monotonic()
        result = exp.beam.beam_search(
            exp.graph, native_options=prepared.options, start_state=exp.start,
            predictor=prepared.model, beam_width="max", max_steps=exp.args.depth,
            beam_mode="simple", use_child_scores=True, return_path=True)
        report["wall_seconds"] = time.monotonic() - start
    meta = result.native_metadata
    profile = meta["profile"]
    cap = profile["maximum_beam"]
    width = cap["effective_beam"]
    inference = profile["inference_calibration"]
    flow = profile["pipeline_calibration"]
    admission = inference["inference_admission"]
    report.update(peak=sampler.report(), width=width, status=meta["status"],
                  solved=bool(result.path_found), state_identity=meta.get("state_identity"),
                  deployment_phase=flow["phase"], batch=inference["parent_batch"],
                  admission=admission["plans"], startup=admission.get("startup"),
                  calibration_seconds=profile["calibration_total_wall_seconds"],
                  capacity={k: cap.get(k) for k in ("probes", "wall_seconds", "upper_rejected_beam",
                      "global_optimum_proven", "full_step_source", "observed_full_layers",
                      "execution_profile", "maximum_objective", "sizing_checks")})
    if (admission["requested_beam"] != width or not parallel_plan(admission["plans"]) or
            meta["effective_beam_width"] != width or not meta["worker_logs_complete"] or
            meta["devices"] != list(RANKS) or meta["build"]["binary_sha256"] != prepared.runner_sha256):
        raise ValueError("Incomplete or changed public search")
    if (cap.get("working_capacity") or cap["maximum_objective"] != "width"
            or "working_reference_forecast" in cap):
        raise ValueError("Width request purchased an unrelated half-width reference")
    if result.path_found:
        moves = list(resolve_move_path(exp.graph, result.path))
        if not replay(list(map(int, exp.start)), list(exp.contract.center), exp.contract.generators, moves):
            raise ValueError("Public search path did not replay")
        report["solution_length"] = len(moves)
    policy = cap.get("execution_profile", flow["environment"])
    search = report["search"] = summarize_workers(
        meta, exp.output, width, policy, rows_per_parent=exp.contract.move_count)
    if not result.path_found and (cap["full_step_source"] != "live_search" or
            cap["observed_full_layers"] != len(search["full_depths"])):
        raise ValueError("Missing ordinary full-layer observations")
    actual = search["geometry"]
    timing = {}
    for rank in RANKS:
        spec = admission["plans"][rank]
        if (actual["RING_COUNT"] < spec["preferred_ring_count"] or
                actual["STREAM3_RING_SLOTS"] < spec["resident_staging_slots"] or
                actual["STREAM4_ACTIVE_SORT_SLOTS"] < spec["preferred_sort_slots"] or
                actual["SHARD_COUNT"] != spec["SHARD_COUNT"]):
            raise ValueError("Deployed schedule differs from the admission contract")
        log = (exp.output / f"rank-{rank}.log").read_text(errors="replace")
        fields = dict(line.split("=", 1) for line in log.splitlines()
                      if line.startswith(("single_frontier=", "final_birth_placement=")))
        if "single_frontier" in spec:
            if int(fields["single_frontier"]) != spec["single_frontier"] or fields["final_birth_placement"] != "0":
                raise ValueError("automatic storage changed between admission and deployment")
            report.setdefault("storage", []).append(dict(rank=rank, **fields))
        records = read_worker_depths(log)
        for line in log.splitlines():
            if line.startswith("ordinal_reuse "):
                counters = dict(item.split("=") for item in line.split()[1:])
                records[int(counters["depth"])]["ordinal"] = {
                    k: int(counters[k]) for k in ("prepass", "credits", "tail", "staged")}
            if not line.startswith("owner_exchange_bytes "):
                continue
            fields = dict(term.split("=") for term in line.split()[1:])
            depth = int(fields["depth"])
            if depth not in records or int(fields["rank"]) != rank:
                raise ValueError("Inconsistent exchange accounting")
            records[depth].update({key: int(fields[key]) for key in
                ("candidate_tx", "counts_tx", "final_payload_tx", "final_counts_tx")})
        timing[rank] = records
    search["full_layers"] = {depth: [timing[rank][depth] for rank in RANKS]
                             for depth, _ in search["full_depths"]}
    write_json(exp.output / "layers.json", timing)
    print("SESSION_MAX", width, actual, "live_layers", len(search["full_depths"]), flush=True)


def protocol(exp, prepared, report, path):
    from benchmark_native_admission import run_native_admission
    from benchmark_slot_pressure import run_slot_pressure

    # Obtain both independent observations even when a claim fails.
    errors = {}
    for label, check in (("replay", run_native_admission), ("pressure", run_slot_pressure)):
        try:
            check(exp, prepared, report, path)
            if label == "replay" and any(
                    rank["state_identity"] != ["affine_injective"]
                    for call in report["native_admission_calls"] for rank in call["ranks"]):
                raise ValueError("Missing state identity on the rotation orbit")
        except Exception as error:
            import traceback
            traceback.print_exc()
            errors[label] = str(error)[:500]
    if errors:
        report["checks_failed"] = errors
        raise ValueError(f"Protocol checks failed: {list(errors)}")
    report["status"] = "replayed_and_compared"


def main():
    from multigpubeamsearch.options import NativeOptions

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--session-case", choices=["max", "protocol", "projection", "storage", "arena", "narrow", "pages", "allocation", "collect", "ordinal", "ordinal-pair", "ordinal-fast", "scheduled", "trained-local"], required=True)
    parser.add_argument("--width", type=int)
    parser.add_argument("--shards", type=int)
    parser.add_argument("--sort-slots", type=int)
    parser.add_argument("--graph", choices=["lrx", "cube"], required=True)
    parser.add_argument("--depth", type=int, required=True)
    parser.add_argument("--search-timeout", type=int, required=True)
    parser.add_argument("--build-jobs", type=int, default=NativeOptions.build_jobs)
    args = parser.parse_args()
    args.hamming, args.observe_auto, args.runner = args.session_case not in ("scheduled", "trained-local"), True, None
    begin = time.monotonic()
    exp = Experiment(args.root.resolve(), args)
    path = exp.output / "report.json"
    report = dict(status="running", source_sha=os.environ["SOURCE_SHA"], case=args.session_case,
                  depth=args.depth, scorer="untrained native Hamming")
    try:
        report["graph"] = configure_graph(exp, args.graph)
        if args.session_case in ("scheduled", "trained-local"):
            if args.session_case == "scheduled":
                from benchmark_scheduled import run
            else:
                from benchmark_trained_local import run
            report["input_export_seconds"] = time.monotonic() - begin
            run(exp, args, report)
            report.update(search_status=report["status"], status="passed")
            return
        prepared = prepare(exp, args, report)
        write_json(path, report)
        if args.session_case == "storage":
            from benchmark_final_storage import run_storage
            run_storage(exp, prepared, report, path)
        elif args.session_case == "ordinal":
            from benchmark_ordinal import check_ordinal
            check_ordinal(exp, prepared, report, path)
        elif args.session_case == "ordinal-fast":
            from benchmark_final_storage import run_storage
            run_storage(exp, prepared, report, path, single=True)
            if not all(rank["ordinal"]["packet_capacity"] > 0 for rank in report["ranks"]):
                raise ValueError("direct compact packets were not deployed")
        elif args.session_case == "ordinal-pair":
            from benchmark_ordinal import paired
            paired(exp, prepared, report, path)
        elif args.session_case == "pages":
            from benchmark_solution_pages import run_solution_pages
            run_solution_pages(exp, prepared, report, path)
        elif args.session_case == "collect":
            from benchmark_solution_pages import run_public_collection
            run_public_collection(exp, prepared, report)
        elif args.session_case == "allocation":
            from benchmark_final_storage import check_arena
            check_arena(exp, prepared, report, path)
            report["status"] = "arena_passed"
        elif args.session_case == "narrow":
            from benchmark_native_admission import run_native_admission
            run_native_admission(exp, prepared, report, path, placed=True, narrow=True)
            report["status"] = "narrow_replay"
        elif args.session_case == "arena":
            from benchmark_final_storage import check_arena
            from benchmark_native_admission import run_native_admission
            run_native_admission(exp, prepared, report, path, placed=True)
            report["search_status"] = "replayed"
            write_json(path, report)
            check_arena(exp, prepared, report, path)
            report["status"] = "arena_and_replay"
        elif args.session_case == "projection":
            from benchmark_projection_cluster import run_projection
            run_projection(exp, prepared, report, path)
        elif args.session_case == "protocol":
            protocol(exp, prepared, report, path)
        else:
            ordinary(exp, prepared, report)
        report.update(search_status=report["status"], status="passed")
    except Exception as error:
        report.update(status="failed", error=str(error)[:500])
        from benchmark_working_width import collect_diagnostics
        collect_diagnostics(exp, report)
        raise
    finally:
        report["total_wall_seconds"] = time.monotonic() - begin
        write_json(path, report)
        exp.close()


if __name__ == "__main__":
    main()
