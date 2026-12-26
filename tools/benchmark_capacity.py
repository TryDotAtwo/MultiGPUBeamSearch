"""Check dual-rank frontier capacity by growing real searches to a full layer.

Hamming makes reaching both boundaries practical. This is a capacity test of
the native planner, not a claim about auto-tuned model speed or success rate.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import re
from types import SimpleNamespace
from unittest.mock import patch

from benchmark_owner import Experiment, VramSampler, write_json


def configure_graph(experiment, graph):
    if graph == "cube":
        return "Cube555, input 1020"
    import cayleypy as cp
    from multigpubeamsearch.contracts import GraphContract

    n = 120
    center = list(range(n))
    generators = [center[1:] + center[:1], center[-1:] + center[:-1], [1, 0] + center[2:]]
    experiment.graph = cp.CayleyGraph(cp.CayleyGraphDef.create(
        generators, generator_names=["L", "R", "X"], central_state=center),
        device="cpu", random_seed=42)
    experiment.start = center[::-1]
    experiment.contract = GraphContract.from_graph(experiment.graph, experiment.start)
    return "LRX on S120, reversed permutation"


def initialize(experiment, prepared):
    """Keep runner and input paths from the ordinary public adapter invocation."""
    from multigpubeamsearch import local_launcher

    launch = local_launcher.run_local_ranks
    invocation = {}

    def capture(command, **kwargs):
        invocation.update(runner=command[0], env=dict(kwargs["env"]))
        return launch(command, **kwargs)

    options = replace(prepared.options, stream3_owner_tiled=False, stream5_shared_slot=False)
    with patch.object(local_launcher, "run_local_ranks", capture):
        result = experiment.beam.beam_search(
            experiment.graph, native_options=options, start_state=experiment.start, predictor=prepared.model,
            beam_width=experiment.args.beam_width, max_steps=1, beam_mode="simple",
            use_child_scores=True, return_path=True)
    if result.native_metadata["devices"] != [0, 1] or not result.native_metadata["worker_logs_complete"]:
        raise ValueError("Expected both launch ranks")
    # Exactly the native default when the adapter omitted the unchanged budget.
    invocation["env"].setdefault("BEAM_B_MICRO", "8192")
    return invocation


def capacity_plan(experiment, prepared, invocation, runtime, mode, directory, *, retired=None):
    from multigpubeamsearch.maximum_beam import discover_capacity
    from multigpubeamsearch.options import owner_environment
    from multigpubeamsearch.working_capacity import maximum_options

    reuse = experiment.args.frontier_only
    requested = replace(prepared.options, stream3_owner_tiled=False,
                        stream5_shared_slot=None if (mode or reuse) else False,
                        stream5_compact_wire=True if reuse else None,
                        final_birth_placement=True if reuse else None,
                        single_frontier=bool(mode) if reuse else None)
    options = maximum_options(requested)
    env = dict(invocation["env"], **owner_environment(options, 2))
    # Bound physical graph instances using the existing eager ring pool.
    # Both arms still process all logical rings and use the same parent count.
    env.update(BEAM_RING_COUNT_LIMIT="16",
               BEAM_SOLVED_NEIGHBORHOOD_RADIUS="0", BEAM_STREAM2_SUFFIX_RADIUS="0",
               BEAM_SOLVE_BUCKET_MODE="0")
    if retired is not None:
        env["BEAM_REUSE_RETIRED_SURVIVORS"] = str(retired)
    result = discover_capacity(experiment.contract, runtime, (0, 1), env, invocation["runner"],
                               directory, seconds=180, working=True)
    for plan in result["plans"]:
        if retired is not None and plan["reuse_retired_survivors"] != retired:
            raise ValueError("Planner did not apply the bank lifetime")
        if plan["STREAM5_SHARED_SLOT"] != int(mode or reuse) or plan["STREAM3_OWNER_TILED"] != 0:
            raise ValueError("Native planning mode mismatch")
        if reuse and (plan["single_frontier"], plan["final_birth_placement"], plan["STREAM5_COMPACT_WIRE"]) != (mode, 1, 1):
            raise ValueError("Native planning changed frontier placement or transport")
    return result, env


def rank_receipt(output, plan):
    fields = {k: int(v) for k, v in re.findall(r"^(\w+)=(\d+)$", output, re.M)}
    for key in ("WORLD_SIZE", "LOCAL_RANK", "GLOBAL_BEAM_WIDTH_EFFECTIVE", "B_MICRO",
                "STREAM5_SHARED_SLOT", "STREAM3_OWNER_TILED", "SHARD_COUNT", "RING_COUNT",
                "STREAM3_RING_SLOTS", "STREAM4_BATCH_CANDIDATES", "STREAM4_ACTIVE_SORT_SLOTS",
                "SHARD_CAPACITY_CANDIDATES", "single_frontier", "final_birth_placement", "STREAM5_COMPACT_WIRE",
                "reuse_retired_survivors", "survivor_overlap_bytes"):
        if fields.get(key) != plan[key]:
            raise ValueError(f"Rank execution disagreed with plan on {key}: {fields.get(key)} vs {plan[key]}")
    layers = [dict(s.split("=", 1) for s in line.split()) for line in output.splitlines()
              if line.startswith("calibration_depth=")]
    if len(layers) != 1 or fields.get("calibration_saturated_steps") != 1:
        raise ValueError("A full input layer was not observed")
    layer = layers[0]
    if int(layer["rank"]) != plan["LOCAL_RANK"] or int(layer["calibration_depth"]) != 0:
        raise ValueError("Invalid full-layer rank or ordinal")
    seconds = float(layer["depth_sec"])
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Invalid layer timing")
    return dict(rank=int(layer["rank"]), parents=int(layer["parents"]),
                next_frontier_size=int(layer["next_frontier_size"]), depth=int(layer["search_depth"]),
                seconds=seconds, static_bytes=fields["static_allocation_bytes"],
                overlap_bytes=fields["survivor_overlap_bytes"],
                scratch_bytes=fields["scratch_pool_bytes"],
                materialize_bytes=fields["layout_phase3_materialize_bytes"],
                current_frontier_bytes=fields["current_frontier_bytes"],
                exchange_slots=fields["STREAM5_SLOT_COUNT"],
                send_slot_candidates=fields["STREAM5_SEND_SLOT_CANDIDATES"],
                receive_slot_candidates=fields["STREAM5_RECV_SLOT_CANDIDATES"])


def full_step(experiment, invocation, result, environment, directory):
    from multigpubeamsearch.local_launcher import run_local_ranks

    width = result["effective_beam"]
    history = experiment.root / ("history-" + directory.name)
    history.mkdir(exist_ok=True)
    logs = directory / "workers"
    env = dict(environment, **result["profile"])
    env.update(BEAM_HISTORY_DIR=str(history), BEAM_HISTORY_DISK_PATH=str(history),
               BEAM_NCCL_ID_FILE=str(directory / "id.bin"), BEAM_BENCHMARK_GROW_STEPS="1")
    with VramSampler(range(2)) as sampler:
        elapsed = run_local_ranks([invocation["runner"], "0", "64", str(width)],
            world_size=2, cwd=directory, env=env, timeout=experiment.args.search_timeout,
            log_path=directory / "launcher.log", worker_logs=logs)
    ranks = []
    for rank in range(2):
        path = logs / "native" / "attempt_0" / str(rank) / "stdout.log"
        ranks.append(rank_receipt(path.read_text(errors="replace"), result["plans"][rank]))
    if [row["rank"] for row in ranks] != [0, 1] or ranks[0]["depth"] != ranks[1]["depth"]:
        raise ValueError("Wrong ranks or different depths")
    for key in ("parents", "next_frontier_size"):
        if sum(row[key] for row in ranks) != width or min(row[key] for row in ranks) <= 0:
            raise ValueError(f"Expected a complete global frontier for {key}")
    return dict(width=width, ranks=ranks, vram=sampler.report(), elapsed_seconds=elapsed,
                full_layer_seconds=max(row["seconds"] for row in ranks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--graph", required=True, choices=["cube", "lrx"])
    parser.add_argument("--frontier-only", action="store_true",
                        help="Compare frontier storage at fixed placement, shared slots and compact exchange.")
    parser.add_argument("--beam-width", type=int, default=2097152,
                        help="Initialization width and optional warmed full-layer comparison width.")
    parser.add_argument("--paired-depth", type=int, default=0, help="Also verify replay and time matched layers on Cube555.")
    parser.add_argument("--search-timeout", type=int, default=2400)
    parser.add_argument("--build-jobs", type=int, default=4)
    args = parser.parse_args()
    args.hamming = True
    import pynvml

    pynvml.nvmlInit()
    if pynvml.nvmlDeviceGetCount() != 2:
        raise RuntimeError("Expected two GPUs")
    exp = Experiment(args.root.resolve(), args)
    path = exp.output / "report.json"
    report = dict(status="running", source_sha=os.environ["SOURCE_SHA"], modes=[],
                  scope="Hamming, fixed parent batch, first fully saturated natural layer per layout")
    try:
        report["graph"] = configure_graph(exp, args.graph)
        print("OWNER_START", report["graph"], flush=True)
        if args.frontier_only:
            report["scope"] = "Hamming, fixed birth placement and compact wire, two frontiers vs one"
        if args.paired_depth:
            if args.graph != "cube" or not args.frontier_only:
                raise ValueError("Use --paired-depth for the Cube555 frontier comparison")
            report["correctness"] = []
            traced = exp.prepare(True)
            for case in ("replay", "frontier"):
                report["correctness"].append(exp.check(traced, case))
                write_json(path, report)
                print("OWNER_TRACE_PASS", case, flush=True)
        exp.fixed = {}
        prepared = exp.prepare(False)
        if args.paired_depth:
            from owner_evidence import summarize_performance
            a, b = exp.pair(prepared, case="performance", start=exp.start,
                            width=args.beam_width, depth=args.paired_depth)
            report["performance"] = summarize_performance(a, b)
            print("OWNER_SUMMARY", json.dumps(report["performance"]), flush=True)
            write_json(path, report)
            exp.fixed = {}
        runtime = SimpleNamespace(build_metadata=json.loads((exp.output / "release-build.json").read_text()))
        invocation = initialize(exp, prepared)
        queue = []
        for mode in (0, 1):
            directory = exp.output / (("reuse-" if args.frontier_only else "shared-") + str(mode))
            directory.mkdir()
            result, env = capacity_plan(exp, prepared, invocation, runtime, mode, directory)
            row = dict(shared=int(mode or args.frontier_only), single=int(args.frontier_only and mode),
                       working_width=result["effective_beam"],
                       memory_width=result["memory_ceiling"]["effective_beam"],
                       search_complete=result["search_complete"], probes=result["probes"],
                       planning_seconds=result["wall_seconds"], profile=result["profile"], plans=result["plans"])
            print("OWNER_PLAN", mode, row["memory_width"], row["working_width"], row["profile"], flush=True)
            report["modes"].append(row)
            write_json(path, report)
            queue.append((row, result, env, directory))
        if len({p["B_MICRO"] for m in report["modes"] for p in m["plans"]}) != 1:
            raise ValueError("Layouts must use the same parent batch")
        for row, result, env, directory in queue:
            print("OWNER_GROW", row["single"] if args.frontier_only else row["shared"], row["working_width"], flush=True)
            row["measured"] = full_step(exp, invocation, result, env, directory)
            print("OWNER_FULL", row["single"] if args.frontier_only else row["shared"], json.dumps(row["measured"]), flush=True)
            write_json(path, report)
        report["status"] = "passed"
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(path, report)
        exp.close()
        pynvml.nvmlShutdown()


if __name__ == "__main__":
    main()
