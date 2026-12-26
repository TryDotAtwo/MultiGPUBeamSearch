"""Exercise optional pilot pricing through the ordinary two-GPU search API."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import re
import shutil
from statistics import median
import time

from benchmark_owner import Experiment, write_json
from owner_evidence import read_worker_depths, replay


def summarize_workers(meta, directory, width, policy, *, rows_per_parent=1):
    tables = {}
    geometry = {}
    keys = ("B_MICRO", "SHARD_COUNT", "STREAM3_RING_SLOTS", "STREAM4_ACTIVE_SORT_SLOTS",
            "STREAM4_BATCH_CANDIDATES", "RING_COUNT", "STREAM3_OWNER_TILED", "STREAM5_SHARED_SLOT")
    for name in meta["worker_streams"]:
        path = Path(name)
        if path.name != "stdout.log":
            continue
        rank = int(path.parent.name)
        text = path.read_text(errors="replace")
        fields = {k: int(v) for k, v in re.findall(r"^(\w+)=(\d+)$", text, re.M)}
        if (rank in tables or fields.get("LOCAL_RANK") != rank or fields.get("WORLD_SIZE") != 2
                or fields.get("GLOBAL_BEAM_WIDTH_EFFECTIVE") != width):
            raise ValueError("Invalid rank or width")
        geometry[rank] = {k: fields[k] for k in keys}
        tables[rank] = read_worker_depths(text)
        shutil.copy2(path, directory / f"rank-{rank}.log")
    if set(tables) != {0, 1} or tables[0].keys() != tables[1].keys() or geometry[0] != geometry[1]:
        raise ValueError("Missing or conflicting two-rank evidence")
    for key, value in policy.items():
        if key.startswith("BEAM_") and key[5:] in keys:
            actual = geometry[0][key[5:]]
            if key == "BEAM_B_MICRO":
                # Runner prints parents. The scalar input budget counts child rows.
                actual *= rows_per_parent
            if int(value) != actual:
                raise ValueError(f"Control did not reach workers: {key}")
    depths = []
    for d in tables[0]:
        counts = [tables[r][d]["parents"] for r in (0, 1)]
        if sum(counts) == width and min(counts) > 0:
            depths.append((d, max(tables[r][d]["seconds"] for r in (0, 1))))
    if not depths and not meta.get("replay_valid"):
        raise ValueError("The real search did not reach a full layer")
    return dict(geometry=geometry[0], full_depths=depths, completed=len(tables[0]),
                median_full_seconds=median(t for _, t in depths) if depths else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--beam-width", type=int, required=True)
    parser.add_argument("--depth", type=int, required=True)
    parser.add_argument("--search-timeout", type=int, required=True)
    parser.add_argument("--build-jobs", type=int, default=4)
    args = parser.parse_args()
    args.hamming = False
    from multigpubeamsearch.bayesian_selector import POLICY, full_step_limit
    from multigpubeamsearch.results import resolve_move_path

    experiment = Experiment(args.root.resolve(), args)
    path = experiment.output / "report.json"
    report = dict(graph="Cube555 1020, transformer 0.8 + residual MLP 0.2", status="running",
                  source_sha=os.environ["SOURCE_SHA"], width=args.beam_width, depth=args.depth)
    try:
        print("OWNER_START preparing public adapter", flush=True)
        prepared = experiment.prepare(False)
        options = replace(prepared.options, autotune=True, calibration_full_frontier=True)
        print("OWNER_CALIBRATION", POLICY, flush=True)
        start = time.monotonic()
        result = experiment.beam.beam_search(experiment.graph, native_options=options,
            start_state=experiment.start, predictor=prepared.model, beam_width=args.beam_width,
            max_steps=args.depth, beam_mode="simple", use_child_scores=True, return_path=True)
        report["wall_after_build"] = time.monotonic() - start
        meta = result.native_metadata
        if meta["devices"] != [0, 1] or not meta["worker_logs_complete"]:
            raise ValueError("Missing workers")
        profile = meta["profile"]
        pipeline = profile["pipeline_calibration"]
        if (pipeline.get("phase") != "pipeline_measured" or not pipeline.get("pipeline_verified")
                or pipeline.get("measurement_scope") != "full_requested_frontier"):
            raise ValueError("Public call did not verify the requested full frontier")
        trace = pipeline["adaptive_search"]["selector"]
        observation = trace["observations"]
        if (trace["policy"] != POLICY or not observation or observation[0]["name"] != "baseline"
                or trace["full_step_limit"] != full_step_limit(args.beam_width,
                        experiment.contract.move_count, meta["native_forward_depth_limit"])):
            raise ValueError("Public selector did not see the forward work budget")
        chosen = pipeline["selection"]
        if chosen not in [r["name"] for r in observation]:
            raise ValueError("Unmeasured selection")
        env = dict(pipeline["environment"], **pipeline.get("owner_environment", {}))
        report["search"] = summarize_workers(meta, experiment.output, args.beam_width, env)
        if result.path_found:
            moves = list(resolve_move_path(experiment.graph, result.path))
            if not replay(list(map(int, experiment.start)), list(experiment.contract.center),
                          experiment.contract.generators, moves):
                raise ValueError("Solution replay mismatch")
            report["verified_moves"] = moves
        report.update(calibration_seconds=profile["calibration_total_wall_seconds"],
            inference_seconds=profile["inference_calibration"].get("calibration_wall_seconds"),
            selector=trace, selected=chosen, full_grid_complete=pipeline["full_grid_complete"],
            owner_winner=pipeline.get("owner_calibration", {}).get("winner"),
            owner_stop=pipeline.get("owner_calibration", {}).get("stop"),
            status="passed", search_status=meta["status"])
        print("OWNER_SUMMARY", chosen, report["search"]["median_full_seconds"], flush=True)
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(path, report)
        experiment.close()


if __name__ == "__main__":
    main()
