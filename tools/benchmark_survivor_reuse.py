"""Exercise the survivor lifetime boundary on two GPUs with identical search semantics."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

from benchmark_capacity import capacity_plan, configure_graph, full_step, initialize
from benchmark_owner import Experiment, write_json


def verify_trace(exp, report, path):
    traced = exp.prepare(True)
    for single in (0, 1):
        exp.args.bank_single = single
        # Use the sharding selected at the physical ceiling. Hold it fixed across the pair.
        exp.args.bank_shards = max(p["SHARD_COUNT"] for row in report["modes"]
                                   if row["single"] == single for p in row["plans"])
        result = exp.check(traced, f"banks-{single}")
        layers = result["ordered_layers"]
        if len(layers) != exp.args.depth or not any(x["states"] == exp.args.beam_width for x in layers):
            raise ValueError("Need an ordered comparison through a full frontier")
        old, new = result["overlap_by_mode_and_rank"]
        if any(old) or min(new) <= 0:
            raise ValueError(f"Lifetime change not exercised in both workers: {old} -> {new}")
        result["shards"] = exp.args.bank_shards
        report["correctness"].append(result)
        write_json(path, report)
        print("OWNER_TRACE_PASS", single, len(layers), old, new, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--graph", required=True, choices=["cube", "lrx"])
    parser.add_argument("--beam-width", type=int, default=2097152)
    parser.add_argument("--depth", type=int, default=10)
    parser.add_argument("--search-timeout", type=int, default=2200)
    parser.add_argument("--build-jobs", type=int, default=4)
    args = parser.parse_args()
    args.frontier_only = args.hamming = args.trace_requested_only = True
    if not 0 < args.beam_width <= 2 * 1048576:
        parser.error("Snapshot capacity is 1,048,576 states per rank")
    import pynvml
    pynvml.nvmlInit()
    if pynvml.nvmlDeviceGetCount() != 2:
        raise RuntimeError("Expected two physical GPUs")
    exp = Experiment(args.root.resolve(), args)
    path = exp.output / "report.json"
    report = dict(status="running", source_sha=os.environ["SOURCE_SHA"], modes=[], correctness=[],
                  scope="Hamming with compact wire and birth placement. Four capacity plans, grow the two new maxima.")
    try:
        report["graph"] = configure_graph(exp, args.graph)
        print("OWNER_START", report["graph"], flush=True)
        prepared = exp.prepare(False)
        runtime = SimpleNamespace(build_metadata=json.loads((exp.output / "release-build.json").read_text()))
        invocation = initialize(exp, prepared)
        queue = []
        for single in (0, 1):
            for retired in (0, 1):
                directory = exp.output / f"reuse-{single}-{retired}"
                directory.mkdir()
                result, env = capacity_plan(exp, prepared, invocation, runtime, single, directory, retired=retired)
                row = dict(single=single, retired=retired, working_width=result["effective_beam"],
                           memory_width=result["memory_ceiling"]["effective_beam"],
                           search_complete=result["search_complete"], profile=result["profile"], plans=result["plans"])
                if not row["search_complete"]:
                    raise ValueError("Incomplete capacity search")
                overlap = [p["survivor_overlap_bytes"] for p in row["plans"]]
                if not retired and any(overlap):
                    raise ValueError("Legacy plan is not disjoint")
                print("OWNER_PLAN", single, retired, row["working_width"], overlap, row["profile"], flush=True)
                if retired:
                    if row["working_width"] < report["modes"][-1]["working_width"]:
                        raise ValueError("Reusing dead records lowered the working ceiling")
                    queue.append((row, result, env, directory))
                report["modes"].append(row)
                write_json(path, report)
        if len({p["B_MICRO"] for m in report["modes"] for p in m["plans"]}) != 1:
            raise ValueError("Parent batch changed")
        if args.graph == "cube":
            verify_trace(exp, report, path)
        for row, result, env, directory in queue:
            print("OWNER_GROW", row["single"], row["working_width"], flush=True)
            row["measured"] = full_step(exp, invocation, result, env, directory)
            print("OWNER_FULL", row["single"], json.dumps(row["measured"]), flush=True)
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
