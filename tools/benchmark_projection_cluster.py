"""Compare direct cluster launches, with automatic B in both arms."""
import re
import statistics
import time
import uuid

from benchmark_history_transfer import RANKS
from benchmark_native_admission import launch_search, native_inputs
from benchmark_owner import VramSampler, write_json
from benchmark_slot_pressure import compare_ordered, ENTRY
from owner_evidence import read_worker_depths


def worker(log, rank, automatic, width, depth):
    text = log.read_text(errors="replace")
    raw = {k: int(v) for k, v in re.findall(r"^(\w+)=(\d+)$", text, re.M)}
    layout = {k: raw[k] for k in (
        "B_MICRO", "GLOBAL_BEAM_WIDTH_EFFECTIVE", "SHARD_COUNT", "STREAM3_RING_SLOTS",
        "STREAM4_ACTIVE_SORT_SLOTS", "RING_COUNT", "STREAM5_SHARED_SLOT",
        "STREAM4_BATCH_CANDIDATES", "FINAL_HISTORY_STORAGE_BYTES")}
    rows = raw["STREAM1_FOLDED_ROWS_PER_BLOCK"]
    if (raw["LOCAL_RANK"] != rank or raw["WORLD_SIZE"] != len(RANKS) or
            raw["native_control_width"] != width or layout["GLOBAL_BEAM_WIDTH_EFFECTIVE"] != width or
            raw["native_control_batch"] != layout["B_MICRO"]):
        raise ValueError("Control or width mismatch")
    measured = [dict(pair.split("=") for pair in line.split()[1:])
                for line in text.splitlines() if line.startswith("projection_residency ")]
    if automatic:
        if (len(measured) != 1 or int(measured[0]["rank"]) != rank or
                int(measured[0]["rows"]) != rows or int(measured[0]["parents"]) != layout["B_MICRO"]):
            raise ValueError("Did not execute rank-local specialization")
    elif measured or rows != 1:
        raise ValueError("Explicit reference not preserved")
    timings = read_worker_depths(text)
    if len(timings) != depth or "puzzle_solved=0 " not in text:
        raise ValueError("Expected a complete depth-limited search")
    traffic = [dict(x.split("=") for x in line.split()[1:])
               for line in text.splitlines() if line.startswith("owner_exchange_bytes ")]
    if len(traffic) != depth:
        raise ValueError("Missing exchange accounting")
    tx = {k: sum(int(l[k]) for l in traffic) for k in
          ("candidate_tx", "counts_tx", "final_payload_tx", "final_counts_tx")}
    control = float(re.search(r"^native_control_seconds=(\S+)$", text, re.M)[1])
    wall = float(re.search(r"^puzzle_solved=0 .* seconds=(\S+) ", text, re.M)[1])
    return dict(rank=rank, rows=rows, layout=layout, control_seconds=control, search_seconds=wall,
                traffic_bytes=tx, residency={k: int(v) for k, v in measured[0].items()}
                if measured else None), timings


def run_projection(exp, prepared, report, path):
    work, runner, environment = native_inputs(exp, prepared, exp.contract)
    width, depth = exp.args.width, exp.args.depth
    if not width or width < 1:
        raise ValueError("Supply an explicit frontier for matched execution")
    traces, files, layouts = {}, {}, []
    report.update(width=width, physical_nodes=1, world_size=len(RANKS))
    steps = report["projection"] = {}
    for label in ("one_row", "auto"):
        row = steps[label] = dict(ranks=[])
        env = environment(RANKS)
        env.update(BEAM_SOLVE_BUCKET_MODE="0", BEAM_HISTORY_MODE="disk")
        if label == "one_row":
            env.update(BEAM_STREAM1_PACK_FOLDED_ROWS="0")
        with VramSampler(RANKS) as sampler:
            started = time.monotonic()
            logs = launch_search(exp, runner, work, env, len(RANKS), uuid.uuid4().hex, depth, width)
            row.update(wall_seconds=time.monotonic()-started)
        row.update(peak=sampler.report())
        times = []
        for r, log in enumerate(logs):
            stats, timings = worker(log, r, label == "auto", width, depth)
            row["ranks"].append(stats)
            layouts.append(stats["layout"])
            times.append(timings)
            history = files[label, r] = log.parent / "history" / f"rank-{r}"
            last = history / f"depth_{depth - 1}.candidate_meta.bin"
            traces[label, r] = [t["parents"] for t in timings.values()] + [last.stat().st_size // ENTRY.itemsize]
            write_json(exp.output / f"{label}-rank-{r}.json", timings)
        cohorts = [traces[label, r] for r in RANKS]
        if sum(seq[-1] for seq in cohorts) != width:
            raise ValueError("Incomplete terminal layer")
        full = [d for d in range(depth) if sum(seq[d] for seq in cohorts) == width]
        row.update(full_depths=full, full_seconds=[max(dt[d]["seconds"] for dt in times) for d in full])
        if full:
            row.update(full_median_seconds=statistics.median(row["full_seconds"]))
        write_json(path, report)
    if not steps["auto"]["full_depths"] or any(row != layouts[0] for row in layouts):
        raise ValueError("Lack a matched full layer")
    report["identity"] = compare_ordered(exp.contract, traces, files, reference="one_row")
    report["status"] = "depth_limit"
    print("DIRECT_PROJECTION", report["identity"], flush=True)
