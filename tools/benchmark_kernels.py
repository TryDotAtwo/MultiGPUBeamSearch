"""Compare native input packing and hash sharing on the same GPU pair."""
from __future__ import annotations

import argparse
import re
import subprocess
import os
from pathlib import Path
from statistics import median

from benchmark_capacity import configure_graph
from benchmark_owner import Experiment, write_json
from owner_evidence import compare_snapshots, completed_depths, require_matched_pair


class FixedBatch(Experiment):
    def child_environment(self, *args, **kwargs):
        env = super().child_environment(*args, **kwargs)
        # Scalar Hamming scores one row per child. Fix the row budget for
        # all modes and both ranks, including the partial last batch.
        env["BEAM_B_MICRO"] = str(self.args.parent_batch * self.contract.move_count)
        return env


def cohort(exp, prepared, case, start, width, depth, order):
    result = {}
    exp.fixed = {}
    for label in order:
        exp.args.folded_rows = label == "original"
        exp.args.delta_hash = not exp.args.folded_rows
        mode = int(label == "packed_delta")
        exp.fixed.pop("BEAM_TEST_PRESSURE_UNION", None)
        if case == "ordered" and label == "packed_delta":
            exp.fixed["BEAM_TEST_PRESSURE_UNION"] = "1"
        row = exp.run(prepared, mode=mode, case=f"{case}-{label}",
                      start=start, width=width, depth=depth)
        folder = exp.output / f"{case}-{label}-mode{mode}"
        row["pressure"] = []
        for rank in (0, 1):
            log = (folder / f"rank-{rank}-stdout.log").read_text(errors="replace")
            records = [dict((k, int(v)) for k, v in re.findall(r"(\w+)=(\d+)", line))
                       for line in log.splitlines() if line.startswith("exact_pressure_union ")]
            if any(x.get("rank") != rank or x.get("blocked_after") != 0 for x in records):
                raise ValueError("Incomplete exact pressure recovery")
            row["pressure"].append(records)
            print("PRESSURE", label, case, rank, len(records), records[:1], flush=True)
        if case == "ordered" and label == "packed_delta" and not all(row["pressure"]):
            raise ValueError("Trace did not exercise pressure rebuild")
        actual = row["execution_parameters"]
        if actual["B_MICRO"] != exp.args.parent_batch:
            raise ValueError("Parent batch changed")
        if case == "short" and not row["replay_valid"]:
            raise ValueError("No replayable path")
        if case != "short" and len(completed_depths(row)) != depth:
            raise ValueError("Incomplete search")
        if not result:
            for key in ("STREAM3_RING_SLOTS", "SHARD_COUNT", "STREAM4_BATCH_CANDIDATES",
                        "STREAM4_ACTIVE_SORT_SLOTS"):
                exp.fixed["BEAM_" + key] = str(actual[key])
        result[label] = row
    # Each control is mode 0 and differs from the shared candidate in
    # either one or two switches. The pair check includes per-rank work.
    for label in ("original", "packed"):
        require_matched_pair(result[label], result["packed_delta"])
    return result


def correctness(rows, width, full):
    common = rows["packed"]
    depths = completed_depths(common)
    for label in ("original", "packed_delta"):
        other = rows[label]
        layers = compare_snapshots(Path(common["snapshot_dir"]), Path(other["snapshot_dir"]),
            ranks=2, state_len=common["shape"]["state_len"],
            storage_len=common["shape"]["storage_len"], depths=depths)
        if full and not any(layer["states"] == width for layer in layers):
            raise ValueError("Ordered trace never reached the requested width")
    return dict(width=width, checked_ordered_layers=len(depths),
                last_states=layers[-1]["states"], path=common["path"],
                replay=common["replay_valid"], all_modes_equal=True, padding_zero=True,
                pressure_count={k:[len(r) for r in v["pressure"]] for k,v in rows.items()})


def performance(rows):
    common = rows["packed"]
    depths = [d for d in completed_depths(common)
              if sum(rank["depths"][str(d)]["parents"] for rank in common["ranks"].values())
              == common["beam_width"]]
    if len(depths) < 6:
        raise ValueError("Need one full warmup and at least five more depths")
    result = {}
    for label, row in rows.items():
        measured = [[row["ranks"][str(rank)]["depths"][str(d)]["seconds"]
                     for rank in (0, 1)] for d in depths]
        result[label] = dict(seconds=measured, wall_seconds=row["elapsed_seconds"],
            peak_bytes=row["vram"]["peak_used_bytes"], rows=row["folded_rows_per_block"],
            median_warmed=median(max(pair) for pair in measured[1:]),
            pressure_count=[len(r) for r in row["pressure"]],
            first_pressure=[r[0] if r else None for r in row["pressure"]])
    return dict(depths=depths, geometry=common["execution_parameters"], arms=result,
                changed_positions=rows["packed_delta"]["changed_positions"],
                change_table_bytes=rows["packed_delta"]["change_table_bytes"],
                storage_positions=common["shape"]["storage_len"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--graph", choices=("lrx", "cube"), required=True)
    parser.add_argument("--parent-batch", type=int, required=True)
    parser.add_argument("--beam-width", type=int, required=True)
    parser.add_argument("--depth", type=int, required=True)
    parser.add_argument("--trace-depth", type=int, required=True)
    parser.add_argument("--trace-width", type=int, required=True)
    parser.add_argument("--scramble", type=int, nargs="+", required=True)
    parser.add_argument("--search-timeout", type=int, required=True)
    parser.add_argument("--build-jobs", type=int, default=4)
    parser.add_argument("--hamming", action="store_true", required=True)
    args = parser.parse_args()
    import pynvml
    pynvml.nvmlInit()
    if pynvml.nvmlDeviceGetCount() != 2:
        raise ValueError("Requires a two-GPU cohort")
    exp = FixedBatch(args.root.resolve(), args)
    graph = configure_graph(exp, args.graph)
    report = dict(status="running", graph=graph, source_sha=os.environ["SOURCE_SHA"],
                  width=args.beam_width, depth=args.depth, moves=exp.contract.move_count,
                  scorer="Hamming", batch=args.parent_batch)
    file = exp.output / "report.json"
    # Reverse the previous full-before-delta order, with the common
    # packed control between the other two. Decide before seeing times.
    order = ["packed_delta", "packed", "original"]
    report["order"] = order
    try:
        trace = exp.prepare(True)
        cache, = (trace.options.cache_dir / "builds").glob("*/CMakeCache.txt")
        target = "stream4_logical_union_cuda_tests"
        subprocess.run(["cmake", "--build", str(cache.parent), "--target", target], check=True)
        oracle = subprocess.check_output([str(cache.parent / target)], text=True)
        report["device_oracles"] = oracle.count("PRESSURE_ORACLE_PASS")
        print(oracle, flush=True)
        if report["device_oracles"] != 2:
            raise ValueError("Missing GPU bank oracle")
        short = list(exp.contract.center)
        for move in args.scramble:
            short = [short[i] for i in exp.contract.generators[move]]
        report["short"] = correctness(cohort(exp, trace, "short", short, args.trace_width,
            2 * len(args.scramble), order), args.trace_width, False)
        write_json(file, report)
        report["ordered"] = correctness(cohort(exp, trace, "ordered", exp.start, args.trace_width,
            args.trace_depth, order), args.trace_width, True)
        write_json(file, report)
        release = exp.prepare(False)
        report["performance"] = performance(cohort(exp, release, "performance", exp.start,
            args.beam_width, args.depth, order))
        report["status"] = "passed"
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}"[:300])
        raise
    finally:
        write_json(file, report)
        exp.close()
        pynvml.nvmlShutdown()


if __name__ == "__main__":
    main()
