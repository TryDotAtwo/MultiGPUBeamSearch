"""Compare full sort with a direct merge of certified clean Stream 4 banks."""
import argparse
import os
from pathlib import Path
import re
from statistics import median

from benchmark_capacity import configure_graph
from benchmark_kernels import FixedBatch
from benchmark_owner import write_json
from owner_evidence import compare_snapshots, completed_depths, require_matched_pair


def pair(exp, prepared, name, start, width, depth):
    exp.fixed.clear()
    trials = {}
    # Interleave the order across trace and performance. Both arms use
    # the same executable, parent batch and projection on this host.
    for mode in ((0, 1) if exp.trace else (1, 0)):
        row = exp.run(prepared, mode=mode, case=name, start=start, width=width, depth=depth)
        if not trials:
            for key in ("STREAM3_RING_SLOTS", "SHARD_COUNT", "STREAM4_BATCH_CANDIDATES",
                        "STREAM4_ACTIVE_SORT_SLOTS"):
                exp.fixed["BEAM_" + key] = str(row["execution_parameters"][key])
        trials[mode] = row
    require_matched_pair(trials[0], trials[1])
    depths = completed_depths(trials[0])
    if name == "short":
        if not all(x["replay_valid"] for x in trials.values()):
            raise ValueError("Both paths must replay")
    elif len(depths) != depth:
        raise ValueError("Search ended early")
    if exp.trace:
        layers = compare_snapshots(*(Path(t["snapshot_dir"]) for t in trials.values()),
            ranks=2, state_len=trials[0]["shape"]["state_len"],
            storage_len=trials[0]["shape"]["storage_len"], depths=depths)
        if name == "ordered" and not any(layer["states"] == width for layer in layers):
            raise ValueError("Ordered frontiers did not saturate")
        return dict(ordered_equal=True, padding_zero=True, width=width, layers=len(layers),
                    path=trials[0]["path"], replay=trials[0]["replay_valid"])
    full = [d for d in depths if sum(t["depths"][str(d)]["parents"] for t in
                                    trials[0]["ranks"].values()) == width]
    if len(full) < 2:
        raise ValueError("No warmed full depth")
    arms = {}
    for mode, trial in trials.items():
        finals, pairs, rows = [], [], []
        folder = exp.output / f"{name}-mode{mode}"
        for rank in (0, 1):
            data = (folder / f"rank-{rank}-stdout.log").read_text(errors="replace")
            times = {int(d): float(ms) for d, ms in re.findall(
                r"history_finalize depth=(\d+) ms=([\d.eE+-]+)", data)}
            active = {int(d): (int(control), int(p), int(n)) for d, control, p, n in re.findall(
                r"history_sorted_union depth=(\d+) active=(\d+) pairs=(\d+) live=(\d+)", data)}
            if any(active[d][0] != mode for d in full):
                raise ValueError("Worker did not run requested union")
            finals.append([times[d] for d in full])
            pairs.append([active[d][1] for d in full])
            rows.append([active[d][2] for d in full])
        if not any(any(x) for x in rows):
            raise ValueError("No pair with two occupied banks")
        seconds = [[trial["ranks"][str(r)]["depths"][str(d)]["seconds"] for r in (0, 1)]
                   for d in full]
        finalize = list(zip(*finals))
        arms["merge" if mode else "sort"] = dict(
            rank_seconds=seconds, rank_finalize_ms=finalize, pairs=list(zip(*pairs)), live=list(zip(*rows)),
            wall_seconds=trial["elapsed_seconds"], peak_bytes=trial["vram"]["peak_used_bytes"],
            median_seconds=median(max(x) for x in seconds[1:]),
            median_finalize_ms=median(max(x) for x in finalize[1:]))
    return dict(depths=full, geometry=trials[0]["execution_parameters"], arms=arms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--graph", choices=("lrx", "cube"), required=True)
    for name in ("parent-batch", "beam-width", "depth", "trace-depth", "trace-width", "search-timeout"):
        parser.add_argument("--" + name, type=int, required=True)
    parser.add_argument("--scramble", type=int, nargs="+", required=True)
    parser.add_argument("--build-jobs", type=int, default=4)
    parser.add_argument("--hamming", action="store_true", required=True)
    args = parser.parse_args()
    args.sorted_union = True
    import pynvml
    pynvml.nvmlInit()
    if pynvml.nvmlDeviceGetCount() != 2:
        raise ValueError("Requires a two-GPU cohort")
    exp = FixedBatch(args.root.resolve(), args)
    report = dict(status="running", graph=configure_graph(exp, args.graph), source_sha=os.environ["SOURCE_SHA"],
                  width=args.beam_width, depth=args.depth, scorer="Hamming", parent_batch=args.parent_batch)
    file = exp.output / "report.json"
    try:
        trace = exp.prepare(True)
        start = list(exp.contract.center)
        for move in args.scramble:
            start = [start[i] for i in exp.contract.generators[move]]
        report["short"] = pair(exp, trace, "short", start, args.trace_width, 2 * len(args.scramble))
        report["ordered"] = pair(exp, trace, "ordered", exp.start, args.trace_width, args.trace_depth)
        write_json(file, report)
        report["performance"] = pair(exp, exp.prepare(False), "performance", exp.start,
                                     args.beam_width, args.depth)
        report["status"] = "passed"
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}"[:260])
        raise
    finally:
        write_json(file, report)
        exp.close()
        pynvml.nvmlShutdown()


if __name__ == "__main__":
    main()
