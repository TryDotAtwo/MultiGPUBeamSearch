"""Compare native two-rank owner routing evidence without importing a GPU runtime."""
from __future__ import annotations

import math
import hashlib
from pathlib import Path
import re
from statistics import median


# Only the owner implementation and allocation policy may differ.
GEOMETRY = ("WORLD_SIZE", "GLOBAL_BEAM_WIDTH_EFFECTIVE", "B_MICRO", "RING_COUNT",
            "RING_SLOT_COUNT", "STREAM3_BATCH_CANDIDATES", "STREAM1_CONCURRENCY",
            "SHARD_COUNT", "STREAM4_BATCH_CANDIDATES", "STREAM4_ACTIVE_SORT_SLOTS",
            "STREAM4_TRIGGER_CANDIDATES", "STREAM3_RING_SLOTS", "FINAL_MATERIALIZE_CHUNK_CANDIDATES")
MEMORY = ("static_allocation_bytes", "layout_phase1_streams_bytes", "scratch_pool_bytes",
          "SHARD_CAPACITY_CANDIDATES", "STREAM5_SLOT_COUNT", "STREAM5_SEND_SLOT_CANDIDATES",
          "STREAM5_RECV_SLOT_CANDIDATES")


def read_worker(output, rank, mode, trace, *, compact=None, single=None, banks=None):
    values = {k: int(v) for k, v in re.findall(r"^([a-zA-Z0-9_]+)=(\d+)$", output, re.M)}
    expected = {"STREAM3_OWNER_TILED": mode, "STREAM5_SHARED_SLOT": mode,
                "LOCAL_RANK": rank, "WORLD_SIZE": 2}
    if banks is not None:
        expected["reuse_retired_survivors"] = int(banks)
        if banks == 0 and values["survivor_overlap_bytes"] != 0:
            raise ValueError("Retired banks overlap the legacy path")
    if single is not None:
        expected.update(single_frontier=int(single), final_birth_placement=1)
    if compact is not None:
        expected.update(STREAM5_COMPACT_WIRE=int(compact), STREAM5_RECORD_BYTES=24 if compact else 32)
    for key, value in expected.items():
        if values.get(key) != value:
            raise ValueError(f"Rank {rank} expected {key}={value}, got {values.get(key)}")
    depths = {str(i): d for i, d in read_worker_depths(output).items()}
    summaries, timings = set(), set()
    for line in output.splitlines():
        if line.startswith("depth_flow_trace ") and " phase=summary " in line:
            fields = dict(token.split("=", 1) for token in line.split()[1:] if "=" in token)
            depth = fields["depth"]
            if depth in summaries or int(fields["rank"]) != rank:
                raise ValueError("Invalid rank or repeated layer summary")
            summaries.add(depth)
            depths[depth].update({k: int(fields[k]) for k in (
                "generated", "stream3_threshold_pass", "stream3_unique",
                "stream3_remote_send", "stream5_recv", "next_frontier_size")})
        if line.startswith("depth_done="):
            fields = dict(token.split("=", 1) for token in line.split() if "=" in token)
            depth = fields["depth_done"]
            if depth in timings:
                raise ValueError("Repeated layer timing")
            timings.add(depth)
            depths[depth].update({k: float(fields[k]) for k in
                                  ("stream3_ring_ms", "stream5_ms", "stream12_ms")})
    if compact is not None:
        transferred = set()
        for line in output.splitlines():
            if not line.startswith("owner_exchange_bytes "):
                continue
            fields = {k: int(v) for k, v in (token.split("=", 1) for token in line.split()[1:])}
            d = str(fields["depth"])
            if d in transferred or fields["rank"] != rank or d not in depths:
                raise ValueError("Inconsistent byte counter")
            if fields["sent"] * expected["STREAM5_RECORD_BYTES"] != fields["candidate_tx"]:
                raise ValueError("Wire length disagrees with the transmitted count")
            if trace and (fields["sent"] != depths[d]["stream3_remote_send"]
                          or fields["received"] != depths[d]["stream5_recv"]):
                raise ValueError("Wire slices disagree with the independent CUDA flow trace")
            transferred.add(d)
            depths[d]["traffic"] = fields
        if transferred != set(depths):
            raise ValueError("Missing transmitted byte totals")
    if trace and not (summaries == timings == set(depths)):
        raise ValueError("Trace counters/timers missing from completed layers")
    if not trace and (summaries or timings):
        raise ValueError("Trace enabled in release run")
    return dict(geometry={k: values[k] for k in GEOMETRY}, effective=expected,
                memory={k: values[k] for k in (MEMORY + ("survivor_overlap_bytes",) if banks is not None else MEMORY)},
                depths=depths)


def read_worker_depths(output: str) -> dict[int, dict]:
    starts = {}
    done = {}
    for depth, count in re.findall(r"^runtime_depth_start=(\d+) frontier_size=(\d+)", output, re.M):
        if int(depth) in starts:
            raise ValueError("Duplicate depth-start record")
        starts[int(depth)] = int(count)
    for depth, seconds in re.findall(r"^runtime_depth_done=(\d+) depth_sec=(\S+)", output, re.M):
        value = float(seconds)
        if int(depth) in done or not math.isfinite(value) or value <= 0:
            raise ValueError("Invalid or duplicate completed-layer timing")
        done[int(depth)] = value
    if not done or not set(done).issubset(starts):
        raise ValueError("Missing native full-layer timing records")
    if set(done) != set(range(max(done) + 1)):
        raise ValueError("Completed native layers are not contiguous from zero")
    return {depth: {"parents": starts[depth], "seconds": seconds}
            for depth, seconds in sorted(done.items())}


def replay(start: list[int], target: list[int], moves: list[list[int]], path: list[int]) -> bool:
    state = list(start)
    for action in path:
        if type(action) is not int or not 0 <= action < len(moves):
            return False
        state = [state[position] for position in moves[action]]
    return state == target


def require_matched_pair(baseline: dict, candidate: dict) -> None:
    for field in ("binary_sha256", "graph_hash", "model_hash", "beam_width", "devices",
                  "max_steps", "start_state", "target_state", "execution_parameters"):
        if baseline[field] != candidate[field]:
            raise ValueError(f"A/B input or runtime geometry changed: {field}")
    if baseline["execution_parameters"]["GLOBAL_BEAM_WIDTH_EFFECTIVE"] != baseline["beam_width"]:
        raise ValueError("Actual width does not match request")
    for rank, left in baseline["ranks"].items():
        right = candidate["ranks"][rank]
        if left["geometry"] != right["geometry"] or left["geometry"] != baseline["execution_parameters"]:
            raise ValueError(f"Geometry mismatch across workers: {left['geometry']} vs {right['geometry']}")
        if {d: x["parents"] for d, x in left["depths"].items()} != {
                d: x["parents"] for d, x in right["depths"].items()}:
            raise ValueError(f"Different per-rank parent work on rank {rank}")
    if baseline["mode"] != 0 or candidate["mode"] != 1:
        raise ValueError("Expected baseline mode 0 and candidate mode 1")
    if baseline["status"] != candidate["status"] or baseline["path_found"] != candidate["path_found"]:
        raise ValueError("A/B stopping status or solution coverage changed")
    if baseline["path_found"] and len(baseline["path"]) != len(candidate["path"]):
        raise ValueError("A/B replayed solution lengths changed")
    if baseline["path_found"] and baseline["path"] != candidate["path"]:
        raise ValueError("A/B exact move sequences differ despite equal verified lengths")


def compare_snapshots(baseline: Path, candidate: Path, *, ranks: int,
                      state_len: int, storage_len: int, depths: list[int]) -> list[dict]:
    """Require exact ordered bytes per rank, including canonical zero padding."""
    expected = {f"depth_{depth}_rank_{rank}.bin" for depth in depths for rank in range(ranks)}
    for directory in (baseline, candidate):
        if {path.name for path in directory.glob("*.bin")} != expected:
            raise ValueError("Frontier snapshots have missing or extra layers/ranks")
    rows = []
    for depth in depths:
        counts = []
        digests = []
        for rank in range(ranks):
            name = f"depth_{depth}_rank_{rank}.bin"
            left = (baseline / name).read_bytes()
            right = (candidate / name).read_bytes()
            if len(left) % storage_len or len(right) % storage_len:
                raise ValueError(f"Truncated packed frontier at {name}")
            for content in (left, right):
                for offset in range(0, len(content), storage_len):
                    if any(content[offset + state_len:offset + storage_len]):
                        raise ValueError(f"Nonzero persistent frontier padding at {name}")
            if left != right:
                raise ValueError(f"Ordered logical frontier differs at {name}")
            counts.append(len(left) // storage_len)
            digests.append(hashlib.sha256(left).hexdigest())
        rows.append({"depth": depth, "states_by_rank": counts, "states": sum(counts),
                     "ordered_state_bytes_equal": True, "padding_zero": True,
                     "snapshot_sha256_by_rank": digests})
    return rows


def completed_depths(row: dict) -> list[int]:
    expected_ranks = {str(rank) for rank in range(len(row["devices"]))}
    if set(row["ranks"]) != expected_ranks:
        raise ValueError("Incomplete physical worker rank coverage")
    depth_sets = [{int(depth) for depth in rank["depths"]} for rank in row["ranks"].values()]
    if not depth_sets or any(depths != depth_sets[0] for depths in depth_sets):
        raise ValueError("Workers completed different layer counts")
    return sorted(depth_sets[0])


def trace_flow(trial, layers):
    """Payload counts in the CUDA trace. No inference about physical PCIe traffic."""
    result = []
    for layer in layers:
        depth = str(layer["depth"])
        rows = [trial["ranks"][r]["depths"][depth] for r in ("0", "1")]
        if [r["next_frontier_size"] for r in rows] != layer["states_by_rank"]:
            raise ValueError(f"Snapshot count mismatch at layer {depth}")
        if any(r["stream3_remote_send"] != rows[1-i]["stream5_recv"] for i, r in enumerate(rows)):
            raise ValueError(f"Unmatched Stream5 candidate counts at layer {depth}")
        stride = trial["ranks"]["0"].get("effective", {}).get("STREAM5_RECORD_BYTES", 32)
        result.append(dict(depth=int(depth),
            threshold_pass_by_rank=[r["stream3_threshold_pass"] for r in rows],
            unique_by_rank=[r["stream3_unique"] for r in rows],
            tx_bytes_by_rank=[r["stream3_remote_send"]*stride for r in rows],
            rx_bytes_by_rank=[r["stream5_recv"]*stride for r in rows],
            stream3_ring_ms_by_rank=[r["stream3_ring_ms"] for r in rows],
            stream5_ms_by_rank=[r["stream5_ms"] for r in rows]))
    if trial["case"] == "frontier" and not any(sum(r["tx_bytes_by_rank"]) for r in result):
        raise ValueError("No remote candidates observed")
    return result


def summarize_performance(baseline: dict, candidate: dict) -> dict:
    require_matched_pair(baseline, candidate)
    depths = completed_depths(baseline)
    if depths != completed_depths(candidate) or len(depths) != baseline["max_steps"]:
        raise ValueError("Performance pair did not finish the same requested depth budget")
    full = []
    for depth in depths:
        counts = []
        for row in (baseline, candidate):
            counts.append([rank["depths"][str(depth)]["parents"]
                           for _, rank in sorted(row["ranks"].items(), key=lambda item: int(item[0]))])
        if counts[0] != counts[1]:
            raise ValueError(f"Different useful parent work at depth {depth}")
        if sum(counts[0]) == baseline["beam_width"]:
            full.append(depth)
    measured = full[1:4]
    if len(measured) < 3:
        raise ValueError("Need at least three matched full layers after one warm full layer")
    result = {"matched_depths": measured, "warm_full_depths": full[:1],
              "beam_width": baseline["beam_width"], "ranks": len(baseline["devices"])}
    for name, row in (("baseline", baseline), ("proposed", candidate)):
        seconds = [max(rank["depths"][str(depth)]["seconds"] for rank in row["ranks"].values())
                   for depth in measured]
        peaks = row["vram"]["peak_used_bytes"]
        if len(peaks) != len(row["devices"]) or row["vram"]["samples"] < 2:
            raise ValueError("Missing sampled VRAM high-water observations")
        result[name] = {"slowest_rank_full_layer_seconds": seconds,
                        "memory_per_rank": [row["ranks"][k]["memory"] for k in ("0", "1")],
                        "geometry": row["execution_parameters"],
                        "median_full_layer_seconds": median(seconds),
                        "observed_peak_vram_bytes_by_device": peaks,
                        "observed_peak_vram_total_bytes": sum(peaks),
                        "vram_sample_interval_seconds": row["vram"]["interval_seconds"],
                        "search_wall_seconds": row["elapsed_seconds"]}
    result["full_layer_speedup"] = (result["baseline"]["median_full_layer_seconds"] /
                                      result["proposed"]["median_full_layer_seconds"])
    result["observed_peak_vram_saved_bytes"] = (
        result["baseline"]["observed_peak_vram_total_bytes"] -
        result["proposed"]["observed_peak_vram_total_bytes"])
    return result

def paired_traffic(baseline, candidate):
    """Validate both directions and sum actual logical remote slices, excluding self."""
    report = []
    for depth in completed_depths(baseline):
        row = {"depth": depth}
        for name, trial in (("baseline", baseline), ("proposed", candidate)):
            parts = [trial["ranks"][str(k)]["depths"][str(depth)]["traffic"] for k in range(2)]
            if any(v["sent"] != parts[1 - k]["received"] for k, v in enumerate(parts)):
                raise ValueError("Mismatched sent and received item counts")
            row[name] = {key: sum(v[key] for v in parts) for key in (
                "sent", "candidate_tx", "counts_tx", "final_payload_tx", "final_counts_tx")}
        report.append(row)
    if not any(r["proposed"]["candidate_tx"] for r in report):
        raise ValueError("No remote payload to compare")
    return report
