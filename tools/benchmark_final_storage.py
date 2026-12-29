"""Use an identical solved-free search to compare isolated worker revisions.

Each revision emits one digest per ordered rank/depth after D2H decoding.
The stream of row counts delimits the digests. Equal links from the same
initial state and generators imply equal ordered frontiers by induction.
"""
from __future__ import annotations

import hashlib
import re
import statistics
import subprocess
import time
import uuid

import numpy as np

from benchmark_history_transfer import ENTRY, RANKS
from benchmark_native_admission import launch_search, native_inputs
from benchmark_owner import VramSampler, native_test_build, write_json
from benchmark_projection_cluster import worker


def fingerprint(contract, logs, times, width):
    parents = [1] + [0] * (len(logs) - 1)
    layers = []
    checked = remote = 0
    for d in range(len(times[0])):
        if parents != [row[d]["parents"] for row in times]:
            raise ValueError(f"History and live parents disagree before layer {d}")
        children, hashes = [], []
        for r, log in enumerate(logs):
            record = log.parent / "history" / f"rank-{r}" / f"depth_{d}.candidate_meta.bin"
            n, tail = divmod(record.stat().st_size, ENTRY.itemsize)
            if tail:
                raise ValueError("Incomplete link")
            arr = np.memmap(record, mode="r", dtype=ENTRY) if n else np.empty(0, ENTRY)
            route = arr["route"]
            source, owner = route >> 16, (route >> 8) & 255
            if (np.any(arr["pad"]) or np.any((route & 255) >= contract.move_count)
                    or np.any(source >= len(logs)) or np.any(owner >= len(logs))
                    or np.any(arr["parent"] >= np.asarray(parents, dtype=np.uint64)[source])):
                raise ValueError(f"Invalid parent or route at {d=} {r=}")
            children.append(n)
            checked += n
            remote += int(np.count_nonzero(source != r))
            hashes.append(hashlib.sha256(arr).hexdigest())
        if sum(children) > width:
            raise ValueError("Width exceeded")
        parents = children
        layers.append(dict(depth=d, lengths=children, sha256=hashes))
    if sum(parents) != width or not remote:
        raise ValueError("Expected saturation and inter-rank ancestry")
    return dict(entries=checked, remote_parents=remote, layers=layers)


def run_storage(exp, prepared, report, path, *, single=None):
    args = exp.args
    if not args.width or not args.shards or not args.sort_slots:
        raise ValueError("Supply a matching width, logical shard count and sort concurrency")
    work, runner, environment = native_inputs(exp, prepared, exp.contract)
    env = environment(RANKS)
    env.update(BEAM_SOLVE_BUCKET_MODE="0", BEAM_HISTORY_MODE="disk",
               BEAM_SHARD_COUNT=str(args.shards), BEAM_STREAM4_ACTIVE_SORT_SLOTS=str(args.sort_slots))
    if single is not None:
        env.update(BEAM_SINGLE_FRONTIER=str(int(single)), BEAM_FINAL_BIRTH_PLACEMENT="0",
                   BEAM_PROFILE_HISTORY_COPY="1")
    with VramSampler(RANKS) as sampler:
        start = time.monotonic()
        logs = launch_search(exp, runner, work, env, len(RANKS), uuid.uuid4().hex, args.depth, args.width)
        report.update(wall_seconds=time.monotonic()-start)
    report.update(peak=sampler.report(), width=args.width, physical_nodes=1, ranks=[])
    times = []
    for rank, log in enumerate(logs):
        stats, timings = worker(log, rank, True, args.width, args.depth)
        layout = stats["layout"]
        if layout["SHARD_COUNT"] != args.shards or layout["STREAM4_ACTIVE_SORT_SLOTS"] != args.sort_slots:
            raise ValueError("Requested paired geometry was lost")
        values = dict(re.findall(r"^(\w+)=(\d+)$", log.read_text(errors="replace"), re.M))
        # Older runners do not report a donor stride.
        stats["donor_bytes"] = int(values["FINAL_DONOR_ENTRY_BYTES"]) if "FINAL_DONOR_ENTRY_BYTES" in values else None
        stats["wire_bytes"] = int(values["FINAL_HISTORY_RECORD_BYTES"])
        if single is not None:
            from benchmark_ordinal import read_ordinal
            stats["ordinal"] = read_ordinal(log, timings, single)
        report["ranks"].append(stats)
        times.append(timings)
    full = [d for d in range(args.depth) if sum(t[d]["parents"] for t in times) == args.width]
    elapsed = [max(t[d]["seconds"] for t in times) for d in full]
    if not full:
        raise ValueError("Missing complete beam")
    report.update(full_depths=full, full_seconds=elapsed, full_median_seconds=statistics.median(elapsed))
    write_json(path, report)
    name = "layers.json" if single is None else f"layers-{int(single)}.json"
    write_json(exp.output / name, times)
    if single is not None:
        report["timed_full_layers"] = [[t[d] for t in times] for d in full]
    report["ordered"] = fingerprint(exp.contract, logs, times, args.width)
    report["status"] = "depth_limit"
    print("FINAL_STORAGE", report["ordered"]["entries"], elapsed, flush=True)


def check_arena(exp, prepared, report, path):
    # Share the already prepared CMake directory, objects and driver.
    build = native_test_build(prepared)
    targets = ["static_memory_cuda_tests", "union_memory_cuda_tests"]
    checks = report["arena_checks"] = []
    report["arena_stage"] = "build"
    write_json(path, report)
    subprocess.run(["cmake", "--build", str(build), "--target", *targets,
                    "--parallel", str(exp.args.build_jobs)], check=True)
    for target in targets:
        report["arena_stage"] = target
        write_json(path, report)
        subprocess.run([str(build / target)], cwd=exp.root, check=True)
        checks.append(target)
        write_json(path, report)
    report["arena_stage"] = "passed"
    write_json(path, report)
