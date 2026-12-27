"""Run the public maximum-width request and record both sides of its decision."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import time

from benchmark_capacity import configure_graph
from benchmark_owner import Experiment, VramSampler, write_json
from benchmark_reference import pipeline_observations, summarize_calibration
from benchmark_selector import summarize_workers
from owner_evidence import replay


def collect_diagnostics(exp, report):
    """Retain compact native diagnostics even if no profile is selected."""
    report["inference_observations"] = summarize_calibration(exp.root)
    report["pipeline_observations"] = pipeline_observations(exp.root)
    keep = ("maximum-beam.json", "selection.json", "inference-selection.json",
            "rank-0.log", "rank-1.log", "stdout.log", "stderr.log", "gpu-telemetry.json")
    archive = exp.output / "controller"
    for path in exp.root.glob("cache-*/**/*"):
        if path.name not in keep or not path.is_file():
            continue
        dest = archive / path.relative_to(exp.root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
        if path.name == "maximum-beam.json":
            cap = json.loads(path.read_text())
            report["admission"] = dict(
                effective=cap["effective_beam"], complete=cap["search_complete"],
                probes=cap["probes"], planning_seconds=cap["wall_seconds"],
                memory_width=(cap.get("memory_ceiling") or {}).get("effective_beam"),
                full_boundary=cap.get("full_step_boundary_beam"),
                working=cap.get("working_capacity"))


def run_max(exp, args, report):
    from multigpubeamsearch.results import resolve_move_path

    from multigpubeamsearch import working_capacity

    deferred = []
    choose = working_capacity.choose_working_capacity

    def retain_measurement(*inputs, objective="working", measure, **kw):
        # Keep the admitted profile and real callback for a separate,
        # post-search comparison. The regular call runs to completion
        # before the diagnostic observes any half-width time.
        if objective != "width" or deferred:
            raise ValueError("Unexpected capacity decision")
        deferred.append((inputs, measure))
        return choose(*inputs, objective=objective, measure=measure, **kw)

    options = exp.beam.NativeOptions(
        maximum_objective=args.objective, calibration_full_frontier=args.diagnostic_half,
        source_dir=exp.root / "source", cutlass_dir=exp.root / "cutlass",
        cache_dir=exp.root / "cache-width", devices=(0, 1),
        build_jobs=args.build_jobs, timeout_seconds=args.search_timeout,
        calibration_pipeline_seconds=args.search_timeout,
        single_frontier=args.single_frontier, final_birth_placement=args.single_frontier)
    # Build the inference helper as part of the normal autotuned runner.
    prepared = exp.beam.prepare_native(exp.graph, predictor=exp.predictor, native_options=options)
    report.update(prepare_seconds=prepared.preparation_seconds,
                  backend=prepared.options.inference_backend)
    print("OWNER_START", report["graph"], "max", flush=True)
    if args.diagnostic_half:
        working_capacity.choose_working_capacity = retain_measurement
    try:
        with VramSampler(range(2)) as sampler:
            started = time.monotonic()
            result = exp.beam.beam_search(
                exp.graph, native_options=prepared.options, start_state=exp.start,
                predictor=prepared.model, beam_width="max", max_steps=args.depth,
                beam_mode="simple", use_child_scores=True, return_path=True)
            elapsed = time.monotonic() - started
    finally:
        working_capacity.choose_working_capacity = choose
    meta = result.native_metadata
    if meta["devices"] != [0, 1] or not meta["worker_logs_complete"]:
        raise ValueError("Incomplete native cohort")
    profile = meta["profile"]
    cap = profile["maximum_beam"]
    policy = cap["working_capacity"]
    width = cap["effective_beam"]
    inf = profile["inference_calibration"]
    chosen = profile["pipeline_calibration"]
    measured = args.diagnostic_half or args.objective == "working"
    if measured:
        if (not cap["full_step_verified"] or not chosen["pipeline_verified"]
                or chosen["requested_beam_effective"] != width):
            raise ValueError("No full-step evidence for the deployed width")
    else:
        if (chosen.get("pipeline_verified") or cap["full_step_source"] != "live_search"
                or not cap["observed_full_layers"] or policy is not None):
            raise ValueError("Ordinary automatic width needs live evidence, no forced full trials")
        fields = ("B_MICRO","STREAM4_ACTIVE_SORT_SLOTS","STREAM3_RING_SLOTS","SHARD_COUNT",
                  "RING_COUNT","STREAM1_CONCURRENCY","preferred_sort_slots","preferred_ring_count",
                  "preferred_staging_slots","resident_staging_slots","rank_mark_candidates",
                  "cohort_mark_candidates","SHARD_CAPACITY_CANDIDATES",
                  "estimated_required_device_bytes","gpu_budget_bytes")
        admission = inf["inference_admission"]
        if admission["requested_beam"] != width:
            raise ValueError("Resolved K did not reach ordinary admission")
        from multigpubeamsearch.maximum_beam import parallel_plan
        if not parallel_plan(admission["plans"]):
            raise ValueError("Fresh admission lost parallelism")
        report["ordinary_plans"] = [{k: row[k] for k in fields} for row in admission["plans"]]
        report["sizing_path"] = cap["sizing_checks"]
        report["width_probe_seconds"] = cap["wall_seconds"]
        report["first_observation"] = cap["first_observed_layer"]
        report["observed_layers"] = cap["observed_full_layers"]
        report["phase"] = chosen["phase"]
        report["live_probe_reuse"] = inf.get("probe_reuse")
        report["component_trials"] = len(chosen.get("tested", ()))
    report["objective"] = cap["maximum_objective"]
    if report["objective"] != args.objective:
        raise ValueError("Requested objective did not reach the planner")
    if args.objective == "width":
        if ((policy and (policy["efficiency_verified"] or policy["comparisons"])) or
                cap["full_step_boundary_beam"] != width or "working_reference_forecast" in cap or
                any(options.cache_dir.rglob("working-reference-*"))):
            raise ValueError("Unrequested downshift or reference")
    elif not policy["efficiency_verified"] or policy["efficient_working_beam"] != width:
        raise ValueError("No working comparison for the deployed width")
    for row in (policy or {}).get("comparisons", ()):
        if (row["reference_source"] != "fresh_half_width"
                or row["reference"]["beam"] != row["tested_beam"] // 2):
            raise ValueError("Missing fresh paired measurement")
    if inf["signature"]["requested_beam_width"] != cap["full_step_boundary_beam"]:
        raise ValueError("Unbound inference profile")
    report.update(
        calibration_seconds=profile["calibration_total_wall_seconds"],
        batch=inf["parent_batch"], inference_policy=inf["signature"]["search_policy"],
        measured=inf["measured_candidates"], rejected=sorted(inf["rejected"]),
        refined=inf["refinement_candidates"], planning_rounds=cap["inference_refinement"],
        search_status=meta["status"], solved=bool(result.path_found),
        wall_seconds=elapsed, vram=sampler.report(), width=width)
    # This probe always constructs the native scalar Hamming model. Its
    # public NativeModel stores the directory, not an in-memory manifest.
    output_dim = json.loads((prepared.model.weights_dir / "manifest.json").read_text())["output_dim"]
    verify_deployment(report, meta, exp.output, chosen, inf, args.verify_projection,
                      exp.contract.move_count if output_dim == 1 else 1)
    if not measured:
        geometry = report["search"]["geometry"]
        if (len(report["search"]["full_depths"]) != report["observed_layers"] or
                geometry["STREAM4_ACTIVE_SORT_SLOTS"] < report["ordinary_plans"][0]["preferred_sort_slots"]
                or geometry["RING_COUNT"] < report["ordinary_plans"][0]["preferred_ring_count"]
                or geometry["STREAM3_RING_SLOTS"] < report["ordinary_plans"][0]["resident_staging_slots"]):
            raise ValueError("Workers did not preserve ordinary parallelism")
    if result.path_found:
        moves = list(resolve_move_path(exp.graph, result.path))
        if not replay(list(map(int, exp.start)), list(exp.contract.center), exp.contract.generators, moves):
            raise ValueError("Invalid path")
        report["solution_length"] = len(moves)
    if args.compare_staging:
        # Keep a complete first-arm record even if the second search fails.
        write_json(exp.output / "report.json", dict(report, status="primary_complete"))
        print("PRIMARY_WIDTH", width, report["wall_seconds"], report["calibration_seconds"],
              report["search"]["median_full_seconds"], flush=True)
    # Both diagnostics consume only the completed primary observation.
    # Preserve either result if the other comparison turns out to be invalid.
    failures=[]
    if args.compare_staging:
        try:
            compare_staging(exp, prepared, args, report, chosen, inf,
                            exp.contract.move_count if output_dim == 1 else 1)
        except Exception as error:
            report["staging_error"]=type(error).__name__+": "+str(error)[:250]
            failures.append(error)
    if args.check_process_lifetime:
        write_json(exp.output / "report.json", dict(report,status="search_complete"))
        from benchmark_mlp_lifetime import compare_process_lifetime
        compare_process_lifetime(exp,prepared,args,report)
    if failures:
        raise failures[0]
    if args.diagnostic_half:
        # This diagnostic reuses the measured full boundary on the same
        # workers' devices. It has its own clock outside both search and
        # calibration. It does not simulate any earlier optional purchases.
        (inputs, measure), = deferred
        started = time.monotonic()
        selected, _, comparison = choose(*inputs, measure=measure, objective="working")
        report["after_search"] = dict(seconds=time.monotonic()-started,
            selected=selected, comparisons=comparison["comparisons"])
        print("POST_SEARCH_REFERENCE", width, selected, report["after_search"]["seconds"], flush=True)


def compare_staging(exp, prepared, args, report, chosen, inf, rows_per_parent):
    """One paired diagnostic after the normal search, outside its clock.

    Hold K, both banks, the measured projection, launch lanes and all other
    scheduling settings constant. Only change the number of submissions
    grouped in a Stream3 transaction. Never feed this result to the tuner.
    """
    from dataclasses import replace
    from multigpubeamsearch.results import resolve_move_path

    width = report["width"]
    plan = report["ordinary_plans"][0]
    slots = plan["STREAM1_CONCURRENCY"]
    regular = report["search"]["geometry"]
    if regular["STREAM3_RING_SLOTS"] <= slots:
        report["paired"] = dict(skipped="ordinary group already at the lane count")
        return
    control = dict(width=width, control="minimum legal staging at matched K")
    report["paired"] = control
    directory = exp.output / "control"
    directory.mkdir()
    # A new work-history database prevents exposure to the first outcome.
    opts = replace(prepared.options, cache_dir=exp.root / "cache-control")
    if opts.runner_path is None:
        raise ValueError("The control requires the same prepared runner")
    saved = dict(exp.fixed)
    exp.fixed.update(chosen["environment"])
    exp.fixed.update(BEAM_STREAM3_RING_SLOTS=str(slots),
                     BEAM_SHARD_CAPACITY_CANDIDATES=str(plan["SHARD_CAPACITY_CANDIDATES"]))
    # Move only the verified helper evidence. The control must read it
    # through the ordinary cache path and repeat admission at this exact K.
    # No prior work counts or downstream measurements cross the comparison.
    shutil.copytree(prepared.options.cache_dir / "profiles", opts.cache_dir / "profiles")
    try:
        with VramSampler(range(2)) as sampler:
            started = time.monotonic()
            result = exp.beam.beam_search(
                exp.graph, native_options=opts, start_state=exp.start, predictor=prepared.model,
                beam_width=width, max_steps=args.depth, beam_mode="simple",
                use_child_scores=True, return_path=True)
            control.update(wall_seconds=time.monotonic()-started, solved=bool(result.path_found))
    finally:
        exp.fixed.clear()
        exp.fixed.update(saved)
    meta = result.native_metadata
    if not meta["worker_logs_complete"] or meta["devices"] != [0, 1]:
        raise ValueError("Missing control ranks")
    profile = meta["profile"]
    downstream = profile["pipeline_calibration"]
    calibration = profile["inference_calibration"]
    if (not calibration["cache_hit"] or calibration["signature"] != inf["signature"]
            or calibration["records"] != inf["records"]
            or calibration["inference_admission"]["requested_beam"] != width):
        raise ValueError("Integer call did not recover the identical sweep and admit its exact K")
    control["exact_cache_hit"] = True
    plans = calibration["inference_admission"]["plans"]
    control.update(calibration_seconds=profile["calibration_total_wall_seconds"],
                   phase=downstream["phase"], vram=sampler.report())
    verify_deployment(control, meta, directory, downstream, calibration,
                      args.verify_projection, rows_per_parent)
    if (dict(regular, STREAM3_RING_SLOTS=slots) != control["search"]["geometry"]
            or any(p["SHARD_CAPACITY_CANDIDATES"] != plan["SHARD_CAPACITY_CANDIDATES"] for p in plans)
            or control["projections"] != report["projections"]):
        raise ValueError("Unmatched control geometry or projection")
    if result.path_found:
        moves = list(resolve_move_path(exp.graph, result.path))
        if not replay(list(map(int, exp.start)), list(exp.contract.center), exp.contract.generators, moves):
            raise ValueError("Invalid control path")
        control["solution_length"] = len(moves)
    control["matched"] = True


def verify_deployment(report, meta, directory, chosen, inf, verify_projection, rows_per_parent):
    """Also callable on a completed trial's archived worker and selection logs."""
    width = report["width"]
    report["search"] = summarize_workers(meta, directory, width, chosen["environment"],
                                         rows_per_parent=rows_per_parent)
    layouts = []
    for row in sorted((r for r in inf["records"] if r["batch"] == inf["parent_batch"]),
                      key=lambda r: r["device"]):
        obs = row.get("folded_input")
        if obs is None:
            continue
        rank = row["device"]
        worker = (directory / f"rank-{rank}.log").read_text(errors="replace")
        actual = next(int(line.split("=", 1)[1]) for line in worker.splitlines()
                      if line.startswith("STREAM1_FOLDED_ROWS_PER_BLOCK="))
        matched = report["search"]["geometry"]["B_MICRO"] == row["batch"]
        expected = obs["candidate_rows"] if matched and obs["packed"] else 1
        if actual != expected:
            raise ValueError("Admitted projection did not reach worker")
        layouts.append(dict(rank=rank, batch=row["batch"], matched=matched,
                            actual_rows=actual, **obs))
    report["projections"] = layouts
    if verify_projection and (len(layouts) != 2 or not all(r["matched"] for r in layouts)):
        raise ValueError("Missing measured input projection on an admitted rank")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--verify-projection", action="store_true")
    parser.add_argument("--check-process-lifetime", action="store_true")
    parser.add_argument("--compare-staging", action="store_true",
                        help="After ordinary automatic sizing, isolate Stream3 grouping at the same integer K.")
    parser.add_argument("--objective", choices=("width", "working"), default="width")
    parser.add_argument("--diagnostic-half", action="store_true",
                        help="Time a fresh working comparison after dispatch of the width objective.")
    parser.add_argument("--graph", choices=("cube", "lrx"), required=True)
    parser.add_argument("--depth", type=int, required=True)
    parser.add_argument("--search-timeout", type=int, required=True)
    parser.add_argument("--single-frontier", action="store_true", default=None)
    parser.add_argument("--build-jobs", type=int, default=4)
    args = parser.parse_args()
    if args.diagnostic_half and args.objective != "width":
        parser.error("Use --diagnostic-half only with --objective width")
    if args.compare_staging and (args.objective != "width" or args.diagnostic_half):
        parser.error("Staging comparison requires ordinary width admission")
    args.hamming = True

    import pynvml
    pynvml.nvmlInit()
    if pynvml.nvmlDeviceGetCount() != 2:
        raise RuntimeError("Expected two GPUs")
    exp = Experiment(args.root.resolve(), args)
    path = exp.output / "report.json"
    report = dict(status="running", source_sha=os.environ["SOURCE_SHA"], scorer="Hamming",
                  graph=configure_graph(exp, args.graph), depth=args.depth, single=bool(args.single_frontier))
    if args.check_process_lifetime:
        # Paired key files live in the two remote calibration directories.
        os.environ["MGB_CAPTURE_PROBE_KEYS"] = "1"
    try:
        run_max(exp, args, report)
        report["status"] = "passed"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"[:500]
        raise
    finally:
        try:
            collect_diagnostics(exp, report)
        finally:
            write_json(path, report)
            exp.close()
            pynvml.nvmlShutdown()


if __name__ == "__main__":
    main()
