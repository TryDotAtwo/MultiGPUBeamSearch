"""Matched public searches after the same terminal seed, with or without its control."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import time

from benchmark_owner import Experiment, write_json
from benchmark_selector import summarize_workers
from owner_evidence import replay


def run_arm(experiment, prepared, args, label, cache):
    from multigpubeamsearch.bayesian_selector import POLICY, full_step_limit
    from multigpubeamsearch.results import resolve_move_path

    directory = experiment.output / label
    directory.mkdir()
    options = replace(prepared.options, cache_dir=cache, autotune=True,
                      calibration_full_frontier=True)
    print("OWNER_START", label, flush=True)
    started = time.monotonic()
    result = experiment.beam.beam_search(experiment.graph, native_options=options,
        start_state=experiment.start, predictor=prepared.model, beam_width=args.beam_width,
        max_steps=args.depth, beam_mode="simple", use_child_scores=True, return_path=True)
    wall = time.monotonic() - started
    meta = result.native_metadata
    if meta["devices"] != [0, 1] or not meta["worker_logs_complete"]:
        raise ValueError("Incomplete native search")
    profile = meta["profile"]
    inference = profile["inference_calibration"]
    pipeline = profile["pipeline_calibration"]
    if (pipeline.get("phase") != "pipeline_measured" or not pipeline.get("pipeline_verified")
            or pipeline.get("measurement_scope") != "full_requested_frontier"):
        raise ValueError("The adapter did not verify the requested full frontier")
    adaptive = pipeline["adaptive_search"]
    selector = adaptive["selector"]
    if (selector["policy"] != POLICY or
            selector["full_step_limit"] != full_step_limit(args.beam_width,
                experiment.contract.move_count, meta["native_forward_depth_limit"])):
        raise ValueError("Missing workload evidence")
    config = dict(pipeline["environment"], **pipeline.get("owner_environment", {}))
    search = summarize_workers(meta, directory, args.beam_width, config)
    moves = None
    if result.path_found:
        moves = list(resolve_move_path(experiment.graph, result.path))
        if not replay(list(map(int, experiment.start)), list(experiment.contract.center),
                      experiment.contract.generators, moves):
            raise ValueError("Invalid solution")
    # Count actual rank logs independently of selector decisions, including
    # a repeated reference if a new comparison was worth buying.
    root = Path(meta["log_path"]).parent / "pipeline-calibration"
    if not root.is_dir():
        raise ValueError("Missing public trial directory")
    copies = []
    for path in sorted(root.rglob("rank-0.log")):
        if "calibration_saturated_steps=" in path.read_text(errors="replace"):
            rank1 = path.with_name("rank-1.log")
            if "calibration_saturated_steps=" not in rank1.read_text(errors="replace"):
                raise ValueError("Single-rank calibration")
            copies.append(path.parent)
    for i, source in enumerate(copies):
        for rank in (0, 1):
            shutil.copy2(source / f"rank-{rank}.log", directory / f"full-{i}-rank-{rank}.log")
    write_json(directory / "selector.json", selector)
    write_json(directory / "acquisition.json", adaptive.get("component_purchase", {}))
    prior = selector["prior_calls"]
    purchase = adaptive.get("component_purchase", {})
    record = dict(label=label, status=meta["status"], moves=moves, search=search, wall_seconds=wall,
        calibrated_seconds=profile["calibration_total_wall_seconds"],
        inference_cache_hit=inference["cache_hit"], parent_batch=inference["parent_batch"],
        prior_calls=prior, prior_layers=selector["prior_full_steps"], policy=POLICY,
        expected_full_steps=selector["expected_full_steps"], full_limit=selector["full_step_limit"],
        basis=selector.get("reference_source", "live"),
        full_transactions=len(copies), grid_complete=pipeline.get("full_grid_complete"),
        component_stop=purchase.get("stop_reason"), component_trials=len(purchase.get("observations", [])),
        owner_stop=pipeline.get("owner_calibration", {}).get("stop"),
        selection=pipeline["selection"], geometry_cache_hit=pipeline["cache_hit"],
        control_seconds=selector["observations"][0]["wall_seconds"])
    print("OWNER_ARM", label, record["basis"], record["full_transactions"], wall, flush=True)
    return record



def summarize_calibration(root):
    """Keep rejection classes, not raw hardware identifiers, on the controller."""
    from multigpubeamsearch.calibration_telemetry import verified_telemetry

    diagnostics = []
    for path in sorted(root.glob("cache-*/**/batch-*-receipt.json")):
        try:
            row = json.loads(path.read_text())
            t, sig = row["gpu_telemetry"], row["signature"]
            samples = t["samples"]
            thermal = [v["temperature"] for s in samples for v in s]
            event_counts = [sum(v["throttled"] for v in s) for s in samples]
            data = dict(batch=int(path.name.split("-")[1]),
                ranks=len(row["rank_measurements"]), samples=len(samples),
                complete=verified_telemetry(t,sig), by_index=verified_telemetry(t,dict(sig,gpu_uuids=[])),
                errors=[v for v in t["errors"] if v.isidentifier()],
                sample_widths=sorted({len(s) for s in samples}),
                active_events=sum(event_counts), peak_celsius=max(thermal,default=None),
                rank_failure=bool(row.get("failure")))
        except (KeyError, ValueError, TypeError, OSError):
            continue
        diagnostics.append(data)
        print("INFERENCE_OBSERVATION",json.dumps(data),flush=True)
    return diagnostics


def pipeline_observations(root):
    observations = []
    for path in sorted(root.glob("cache-*/**/gpu-telemetry.json")):
        telemetry = json.loads(path.read_text())
        samples = telemetry["samples"]
        record = dict(arm=path.relative_to(root).parts[0].removeprefix("cache-"),
            stage="full" if (path.parent / "rank-0.log").is_file() and
                "calibration_saturated_steps=" in (path.parent / "rank-0.log").read_text(errors="replace")
                else "component",
            sample_widths=[len(s) for s in samples],
            errors=[v for v in telemetry["errors"] if v.isidentifier()],
            peak_celsius=max((r["temperature"] for s in samples for r in s),default=None),
            active_events=sum(r["throttled"] for s in samples for r in s))
        observations.append(record)
        print("PIPELINE_OBSERVATION", json.dumps(record), flush=True)
    return observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--beam-width", type=int, required=True)
    parser.add_argument("--depth", type=int, required=True)
    parser.add_argument("--search-timeout", type=int, required=True)
    parser.add_argument("--build-jobs", type=int, default=4)
    args = parser.parse_args()
    args.hamming = False
    experiment = Experiment(args.root.resolve(), args)
    path = experiment.output / "report.json"
    sha = os.environ["SOURCE_SHA"]
    order = ["repeat", "reuse"]
    if int(sha, 16) % 2:
        order.reverse()  # Fixed before seeing either timing.
    report = dict(graph="Cube555", start_id=1020, status="running", source_sha=sha,
                  width=args.beam_width, depth=args.depth, order=order, arms={})
    try:
        prepared = experiment.prepare(False)
        root = prepared.options.cache_dir
        arms = report["arms"]
        seed = arms["seed"] = run_arm(experiment, prepared, args, "seed", root)
        write_json(path, report)
        if (seed["prior_calls"] or seed["full_transactions"] != 1
                or not list((root / "pipeline-references").glob("*.json"))):
            raise ValueError("The cold search failed to establish a verified control")
        for label in order:
            # Two independent copies of the same completed call's evidence.
            # No history editing or calibrated batch/geometry overrides.
            cache = root.parent / ("cache-" + label)
            cache.mkdir()
            shutil.copytree(root / "profiles", cache / "profiles")
            shutil.copy2(root / "full-step-work-v1.sqlite", cache)
            if label == "reuse":
                shutil.copytree(root / "pipeline-references", cache / "pipeline-references")
            row = arms[label] = run_arm(experiment, prepared, args, label, cache)
            write_json(path, report)
            if (row["prior_calls"] != 1 or row["prior_layers"] != len(seed["search"]["full_depths"])
                    or not row["inference_cache_hit"] or row["geometry_cache_hit"]):
                raise ValueError("The repeat did not start with the stipulated evidence")
        a, b = arms["repeat"], arms["reuse"]
        if a["full_transactions"] < 1 or b["basis"] == "live":
            raise ValueError("No contrast between reference policies")
        for field in ("moves", "status", "parent_batch", "expected_full_steps"):
            if a[field] != b[field]:
                raise ValueError(f"Unmatched {field}")
        ds = lambda r: [d for d, _ in r["search"]["full_depths"]]
        report["matched_work"] = (ds(a) == ds(b)
            and a["search"]["completed"] == b["search"]["completed"]
            and a["search"]["geometry"] == b["search"]["geometry"])
        report["status"] = "passed"
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        try:
            report["inference_observations"] = summarize_calibration(experiment.root)
            report["pipeline_observations"] = pipeline_observations(experiment.root)
        finally:
            write_json(path, report)
            experiment.close()


if __name__ == "__main__":
    main()
