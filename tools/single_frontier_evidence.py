"""Compare native single-frontier evidence without importing a GPU runtime."""
from __future__ import annotations

import math
import hashlib
from pathlib import Path
import re
from statistics import median


def classify_failure(text: str) -> str:
    if re.search(r"out of memory|cudaErrorMemoryAllocation|CUDA error[^\n]*memory allocation", text, re.I):
        return "oom"
    if re.search(r"timed out|TimeoutExpired", text, re.I):
        return "timeout"
    return "failed"


def read_worker_depths(output: str, mode: int) -> dict[int, dict]:
    observed = re.findall(r"\bsingle_frontier=([01])\b", output)
    if not observed or set(observed) != {str(mode)}:
        raise ValueError("Worker did not report the requested effective frontier mode")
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
    measured = full[2:]
    if len(measured) < 3:
        raise ValueError("Need at least three matched full layers after two warm full layers")
    result = {"matched_depths": measured, "warm_full_depths": full[:2],
              "beam_width": baseline["beam_width"], "ranks": len(baseline["devices"])}
    for name, row in (("baseline", baseline), ("single_frontier", candidate)):
        seconds = [max(rank["depths"][str(depth)]["seconds"] for rank in row["ranks"].values())
                   for depth in measured]
        peaks = row["vram"]["peak_used_bytes"]
        if len(peaks) != len(row["devices"]) or row["vram"]["samples"] < 2:
            raise ValueError("Missing sampled VRAM high-water observations")
        result[name] = {"slowest_rank_full_layer_seconds": seconds,
                        "median_full_layer_seconds": median(seconds),
                        "observed_peak_vram_bytes_by_device": peaks,
                        "observed_peak_vram_total_bytes": sum(peaks),
                        "vram_sample_interval_seconds": row["vram"]["interval_seconds"],
                        "search_wall_seconds": row["elapsed_seconds"]}
    result["full_layer_speedup"] = (result["baseline"]["median_full_layer_seconds"] /
                                      result["single_frontier"]["median_full_layer_seconds"])
    result["observed_peak_vram_saved_bytes"] = (
        result["baseline"]["observed_peak_vram_total_bytes"] -
        result["single_frontier"]["observed_peak_vram_total_bytes"])
    return result
