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
from benchmark_reference import summarize_calibration
from benchmark_selector import summarize_workers
from owner_evidence import replay


def collect_diagnostics(exp, report):
    """Retain compact native diagnostics even if no profile is selected."""
    report["inference_observations"] = summarize_calibration(exp.root)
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

    options = exp.beam.NativeOptions(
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
    with VramSampler(range(2)) as sampler:
        started = time.monotonic()
        result = exp.beam.beam_search(
            exp.graph, native_options=prepared.options, start_state=exp.start,
            predictor=prepared.model, beam_width="max", max_steps=args.depth,
            beam_mode="simple", use_child_scores=True, return_path=True)
        elapsed = time.monotonic() - started
    meta = result.native_metadata
    if meta["devices"] != [0, 1] or not meta["worker_logs_complete"]:
        raise ValueError("Incomplete native cohort")
    profile = meta["profile"]
    cap = profile["maximum_beam"]
    policy = cap["working_capacity"]
    width = cap["effective_beam"]
    inf = profile["inference_calibration"]
    chosen = profile["pipeline_calibration"]
    if (not cap["full_step_verified"] or not policy["efficiency_verified"]
            or policy["efficient_working_beam"] != width or not chosen["pipeline_verified"]
            or chosen["requested_beam_effective"] != width):
        raise ValueError("No full-step evidence for the deployed width")
    for row in policy["comparisons"]:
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
    if result.path_found:
        moves = list(resolve_move_path(exp.graph, result.path))
        if not replay(list(map(int, exp.start)), list(exp.contract.center), exp.contract.generators, moves):
            raise ValueError("Invalid path")
        report["solution_length"] = len(moves)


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
    parser.add_argument("--graph", choices=("cube", "lrx"), required=True)
    parser.add_argument("--depth", type=int, required=True)
    parser.add_argument("--search-timeout", type=int, required=True)
    parser.add_argument("--single-frontier", action="store_true", default=None)
    parser.add_argument("--build-jobs", type=int, default=4)
    args = parser.parse_args()
    args.hamming = True

    import pynvml
    pynvml.nvmlInit()
    if pynvml.nvmlDeviceGetCount() != 2:
        raise RuntimeError("Expected two GPUs")
    exp = Experiment(args.root.resolve(), args)
    path = exp.output / "report.json"
    report = dict(status="running", source_sha=os.environ["SOURCE_SHA"], scorer="Hamming",
                  graph=configure_graph(exp, args.graph), depth=args.depth, single=bool(args.single_frontier))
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
