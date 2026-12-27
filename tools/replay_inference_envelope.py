"""Replay a recorded envelope on CPU. No CUDA launch or model files are required."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import statistics
import tarfile

from multigpubeamsearch.calibration_stats import select, Measurement
from multigpubeamsearch.forward_work import WorkHistory
from multigpubeamsearch.inference_admission import measured_candidates
from multigpubeamsearch.inference_extension import offer
from multigpubeamsearch.runtime_report import observed_depths


def replay(archive, report, arm):
    data = report[arm]
    width, batch = data["width"], data["batch"]
    world = len(data["plans"])
    root = "test_results/owner/" + arm
    output = []
    ranks = []
    traffic = []
    placements = {}
    for rank in range(world):
        log = archive.extractfile(f"{root}/rank-{rank}.log").read().decode(errors="replace")
        output.append(f"[rank {rank}]\n" + log + "\n")
        items = {k:int(v) for k,v in re.findall(r"(?m)^([\w]+)=(\d+)$",log) if k.startswith(("gpu_", "estimated_", "static_", "GLOBAL_", "RING_", "SHARD_", "cuda_", "runtime_ring_", "STREAM4_", "threshold_update"))}
        print("RESIDENCE",arm,rank,json.dumps(items))
        transfers = {}
        if rank == 0 and report.get("placed_single_abi"):
            # The placement summary precedes that depth's byte counters.
            pending = None
            for line in log.splitlines():
                m = re.match(r"final_birth_placement winners=(\d+) moved=(\d+)\b", line)
                if m:
                    if pending is not None:
                        raise ValueError("ambiguous placement sequence")
                    pending = tuple(map(int, m.groups()))
                m = re.match(r"owner_exchange_bytes depth=(\d+)\b", line)
                if m and pending is not None:
                    placements[int(m.group(1))] = pending
                    pending = None
        for payload in re.findall(r"(?m)^owner_exchange_bytes (.+)$", log):
            fields = dict((k, int(v)) for k, v in re.findall(r"(\w+)=(\d+)", payload))
            if fields["rank"] != rank or fields["depth"] in transfers:
                raise ValueError("ambiguous rank counters")
            transfers[fields["depth"]] = fields
        traffic.append(transfers)
        ranks.append({int(d): float(t) for d, t in re.findall(
            r"(?m)^runtime_depth_done=(\d+).*?depth_sec=([0-9.eE+-]+)", log)})
    evidence = []
    for member in archive:
        if not member.isfile() or not member.name.endswith("/inference-selection.json"):
            continue
        item = json.load(archive.extractfile(member))
        if (item['signature']['requested_beam_width'] == width and
                item['parent_batch'] == batch and item['signature']['probe_parents'] == data["probe"]):
            evidence.append(item)
    if len(evidence) != 1:
        raise ValueError(f"{arm} has {len(evidence)} matching profiles")
    record, = evidence
    series = []
    valid = {row["parent_batch"] for row in measured_candidates(record)}
    for size in valid:
        rows = [r for r in record["records"] if r["batch"] == size]
        for times in zip(*(row["seconds"] for row in rows)):
            series.append(Measurement(str(size), world * data["probe"], times, True, True))
    baseline = str(record["coarse_candidates"][0])
    current, _ = select(series, baseline=baseline)
    status = {}
    depths = observed_depths("".join(output), world, width, record["estimate"]["median"],
                             exposure=status, solved=data["solved"], depth_limit=report["depth"])
    if not status["complete"] or data["search"]["full_depths"] != [
            [d["depth"], d["full_step_seconds"]] for d in depths]:
        raise ValueError("the slowest rank or the completed exposure changed")
    full = [d["full_step_seconds"] for d in depths]
    slowest = max(depths, key=lambda row: row["full_step_seconds"])["depth"]
    print("OBSERVED", arm, json.dumps(dict(
        timings=len(valid), original=batch, observed_support_choice=int(current.profile),
        sum_full_seconds=sum(full), maximum_depth_index=slowest,
        rank_seconds=[t[slowest] for t in ranks],
        total_by_rank=[sum(rows.values()) for rows in ranks],
        wall_outside_depth_maxima=data["wall_seconds"]-sum(max(t[d] for t in ranks) for d in ranks[0]))))
    for row in depths:
        d = row["depth"]
        totals = {k: sum(t[d][k] for t in traffic) for k in (
            "sent", "received", "candidate_tx", "counts_tx", "final_payload_tx", "final_counts_tx")}
        if totals["sent"] != totals["received"]:
            raise ValueError("unbalanced candidate traffic")
        if report.get("placed_single_abi"):
            if not report["single"] or d not in placements:
                raise ValueError("missing single-arena placement for the full depth")
            winners, moved = placements[d]
            state, request, record_bytes = report["placed_single_abi"]
            # A state leaving its birth rank induces one remote request in
            # the opposite direction. Everything else is donor history.
            residual = totals["final_payload_tx"] - moved * (state + request)
            records, remainder = divmod(residual, record_bytes)
            if remainder or not 0 <= records <= winners or winners != width:
                raise ValueError("final history does not reconcile with placement")
            totals.update(moved=moved, history_records=records, history_bytes=residual)
        print("TRAFFIC", json.dumps(dict(arm=arm, depth=d, rank_s=[t[d] for t in ranks], **totals)))
    if arm == "automatic" and int(current.profile) == batch:
        price = offer(record, width, report["moves"], report["depth"],
                      WorkHistory(1, int(bool(full)), len(full)),
                      {"full_step_seconds": statistics.mean(full),
                       "admission_seconds": data["exploration"]["elapsed_admission_seconds"]},
                      remaining=float("inf"))
        print("NEXT_CALL", json.dumps(price))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--moves", type=int, required=True)
    parser.add_argument("--placed-single-abi", type=int, nargs=3,
                        metavar=("STATE_BYTES", "REQUEST_BYTES", "RECORD_BYTES"))
    args = parser.parse_args()
    if args.placed_single_abi and min(args.placed_single_abi) <= 0:
        parser.error("the layout must have positive byte counts")
    report = json.loads((args.artifact/"report.json").read_text())
    report["moves"] = args.moves
    report["placed_single_abi"] = args.placed_single_abi
    with tarfile.open(args.artifact/"remote-evidence.tar.gz") as archive:
        for arm in ("automatic", "control"):
            replay(archive, report, arm)
