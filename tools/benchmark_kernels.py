"""Compare native input packing and hash sharing on the same GPU pair."""
from __future__ import annotations

import argparse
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
        row = exp.run(prepared, mode=mode, case=f"{case}-{label}",
                      start=start, width=width, depth=depth)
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
                replay=common["replay_valid"], all_modes_equal=True, padding_zero=True)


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
            median_warmed=median(max(pair) for pair in measured[1:]))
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
