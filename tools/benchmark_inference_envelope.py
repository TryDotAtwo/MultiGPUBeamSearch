"""Observe an automatic search and the old explicit inference budget at matched K."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import time

from benchmark_capacity import configure_graph
from benchmark_owner import Experiment, VramSampler, write_json
from benchmark_working_width import collect_diagnostics, verify_deployment
from owner_evidence import replay


def search(exp, prepared, args, label, options, request):
    from multigpubeamsearch.results import resolve_move_path
    from multigpubeamsearch.maximum_beam import parallel_plan

    directory = exp.output / label
    directory.mkdir()
    print("ENVELOPE_START", label, request, flush=True)
    with VramSampler(range(2)) as sampler:
        started = time.monotonic()
        result = exp.beam.beam_search(exp.graph, native_options=options, start_state=exp.start,
            predictor=prepared.model, beam_width=request, max_steps=args.depth,
            beam_mode="simple", use_child_scores=True, return_path=True)
        elapsed = time.monotonic() - started
    meta = result.native_metadata
    if meta["devices"] != [0, 1] or not meta["worker_logs_complete"]:
        raise ValueError("Incomplete native cohort")
    profile = meta["profile"]
    cap = profile.get("maximum_beam") or {}
    width = cap["effective_beam"] if request == "max" else request
    inf = profile["inference_calibration"]
    chosen = profile["pipeline_calibration"]
    admission = inf["inference_admission"]
    signature = inf["signature"]
    if admission["requested_beam"] != width or signature["requested_beam_width"] != width:
        raise ValueError("Mismatched width")
    fields = ("B_MICRO", "STREAM4_ACTIVE_SORT_SLOTS", "STREAM3_RING_SLOTS", "SHARD_COUNT",
              "RING_COUNT", "STREAM1_CONCURRENCY", "preferred_sort_slots", "preferred_ring_count",
              "preferred_staging_slots", "resident_staging_slots", "rank_mark_candidates",
              "cohort_mark_candidates", "SHARD_CAPACITY_CANDIDATES",
              "estimated_required_device_bytes", "gpu_budget_bytes")
    report = dict(width=width, batch=inf["parent_batch"], measured=inf["measured_candidates"],
                  rejected=sorted(inf["rejected"]), planning=cap.get("inference_refinement"),
                  domain=signature["inference_domain"], probe=signature["probe_parents"],
                  exploration=profile.get("inference_exploration"), reuse=inf.get("probe_reuse"),
                  width_probe_seconds=cap.get("wall_seconds"), sizing_path=cap.get("sizing_checks"),
                  parallel=parallel_plan(admission["plans"]),
                  plans=[{k: row.get(k) for k in fields} for row in admission["plans"]],
                  calibration_seconds=profile["calibration_total_wall_seconds"],
                  phase=chosen["phase"], search_status=meta["status"], solved=bool(result.path_found),
                  wall_seconds=elapsed, vram=sampler.report())
    report["timings"] = {str(b): [
        round(max(pair), 9) for pair in zip(*(row["seconds"] for row in inf["records"] if row["batch"] == b))]
        for b in inf["measured_candidates"]}
    report["inference_seconds"] = inf["calibration_wall_seconds"]
    report["cache_hit"] = inf.get("cache_hit")
    report["uncapped_batch"] = admission["unconstrained_batch"]
    report["stat_rejected"] = inf.get("stat_rejected")
    write_json(directory / "deploy.json", report)
    output_dim = json.loads((prepared.model.weights_dir / "manifest.json").read_text())["output_dim"]
    verify_deployment(report, meta, directory, chosen, inf, True,
                      exp.contract.move_count if output_dim == 1 else 1)
    if request == "max" and (not report["parallel"] or not cap.get("observed_full_layers")):
        raise ValueError("Missing complete ordinary deployment or parallelism")
    if result.path_found:
        moves = list(resolve_move_path(exp.graph, result.path))
        if not replay(list(map(int, exp.start)), list(exp.contract.center), exp.contract.generators, moves):
            raise ValueError("Invalid path")
        report["solution_length"] = len(moves)
    print("ENVELOPE_RESULT", label, width, report["batch"], elapsed,
          report["calibration_seconds"], report["search"]["median_full_seconds"], flush=True)
    return report


def matched(exp, prepared, report):
    from multigpubeamsearch.autotune import tune_inference, valid_comparison
    from multigpubeamsearch.backend import PreparedRuntime, child_environment
    from multigpubeamsearch.models import prepare_model

    primary, control = report["automatic"], report["control"]
    width = primary["width"]
    pair = tuple(sorted({primary["batch"], control["batch"]}))
    if len(pair) < 2:
        pair = tuple(sorted({primary["probe"], primary["batch"]}))
    if len(pair) < 2:
        return dict(status="same_request")
    root = exp.root / "paired"
    root.mkdir()
    runner = prepared.options.runner_path
    meta = json.loads((runner.parent / "native-build.json").read_text())
    runtime = PreparedRuntime(runner, meta, tuple(meta["cuda_architectures"]))
    opts = replace(prepared.options, cache_dir=root / "cache")
    snapshot = prepare_model(prepared.model, exp.contract, opts, root)
    domain = dict(primary["domain"], source="priced_launch_comparison", probe_cap=pair[1])
    if pair[1] > domain["legal"]:
        raise ValueError("Illegal comparison")
    env = child_environment((0, 1), root)
    started = time.monotonic()
    evidence = tune_inference(exp.contract, snapshot, runtime, opts, (0, 1), width, root, env,
                              domain=domain, pair=pair)
    seconds = time.monotonic() - started
    counts = evidence["signature"]["paired_counts"]
    return dict(status=evidence.get("comparison_status"), passed=valid_comparison(evidence, pair),
                pairs=pair, counts=counts, seconds=seconds, chosen=evidence.get("parent_batch"),
                rejected=sorted(evidence.get("rejected", {})),
                keys=2 * exp.contract.move_count * sum(sum(v) for v in counts.values()),
                records=[dict(device=r["device"], batch=r["batch"], seconds=r["seconds"],
                              oracle_error=r.get("backbone_oracle_max_key_error"))
                         for r in evidence.get("records", ())])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--graph", choices=("cube", "lrx"), required=True)
    parser.add_argument("--depth", type=int, required=True)
    parser.add_argument("--search-timeout", type=int, required=True)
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
                  graph=configure_graph(exp, args.graph), depth=args.depth, single=True)
    try:
        options = exp.beam.NativeOptions(
            source_dir=exp.root / "source", cutlass_dir=exp.root / "cutlass",
            cache_dir=exp.root / "cache-width", devices=(0, 1),
            build_jobs=args.build_jobs, timeout_seconds=args.search_timeout,
            calibration_pipeline_seconds=args.search_timeout,
            single_frontier=True, final_birth_placement=True)
        prepared = exp.beam.prepare_native(exp.graph, predictor=exp.predictor, native_options=options)
        report.update(prepare_seconds=prepared.preparation_seconds,
                      backend=prepared.options.inference_backend)
        report["automatic"] = search(exp, prepared, args, "automatic", prepared.options, "max")
        write_json(path, report)
        # 8192 is the previous public default, held only for this comparison.
        limited = replace(prepared.options, cache_dir=exp.root / "cache-control",
                          calibration_max_batch=8192)
        report["control"] = search(exp, prepared, args, "control", limited, report["automatic"]["width"])
        write_json(path, report)
        report["matched"] = matched(exp, prepared, report)
        report["status"] = "passed"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"[:500]
        raise
    finally:
        try:
            diagnostics = {}
            collect_diagnostics(exp, diagnostics)
            write_json(exp.output / "diagnostics.json", diagnostics)
        finally:
            write_json(path, report)
            exp.close()
            pynvml.nvmlShutdown()


if __name__ == "__main__":
    main()
