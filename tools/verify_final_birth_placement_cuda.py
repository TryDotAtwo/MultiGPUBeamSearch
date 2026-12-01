#!/usr/bin/env python3
"""Compare both final placement modes in a two-rank production CUDA runner."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import time
from uuid import uuid4


STATE_LEN, STORAGE_LEN, MOVES = 120, 128, 7
DEPTHS, BEAM, QUOTAS = 2, 5, (3, 2)
HISTORY_ENTRY = struct.Struct("<QII")
NCCL_DEVICE = re.compile(r"\brank (\d+) nranks (\d+) cudaDev (\d+) .*?\bbusId ([0-9a-fA-F]+)\b")
KV = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)")


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def move(state, generator):
    return bytes(state[source] for source in generator)


def fixture():
    # Independent flips on seven disjoint pairs give seven distinct children
    # and place the center four moves away. No solved-neighborhood shortcut
    # can bypass the two finalizations under test.
    center = bytes(range(STATE_LEN))
    generators = []
    for index in range(MOVES):
        generator = list(range(STATE_LEN))
        generator[index], generator[index + 60] = generator[index + 60], generator[index]
        generators.append(generator)
    start = center
    for generator in generators[:4]:
        start = move(start, generator)
    return center, start, generators


def children(frontiers, generators):
    return {move(state, generator) for rank in frontiers for state in rank for generator in generators}


def write_fixture(root, center, start, generators):
    puzzle = root / "puzzle.json"
    puzzle.write_text(json.dumps({
        "central_state": list(center),
        "generators": {f"m{index}": generator for index, generator in enumerate(generators)},
    }) + "\n", encoding="utf-8")
    states = root / "states.csv"
    with states.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("initial_state_id", "initial_state"))
        writer.writerow((0, ",".join(map(str, start))))
    weights = root / "weights"
    weights.mkdir()
    (weights / "manifest.json").write_text(json.dumps({
        "state_len": STATE_LEN, "num_classes": STATE_LEN, "hd1": 16, "hd2": 8,
        "nrd": 1, "output_dim": 1, "dtype": "fp16",
        "normalization": "batchnorm_folded",
    }) + "\n", encoding="utf-8")
    for name, count in {
        "input_weight_hxk": STATE_LEN * STATE_LEN * 16, "input_bias": 16,
        "hidden_weight_hxk": 16 * 8, "hidden_bias": 8,
        "output_weight_hxk": 8, "output_bias": 1,
        "residual0_fc1_weight_hxk": 8 * 8, "residual0_fc1_bias": 8,
        "residual0_fc2_weight_hxk": 8 * 8, "residual0_fc2_bias": 8,
    }.items():
        (weights / f"{name}.fp16").write_bytes(bytes(2 * count))
    return puzzle, states, weights


def physical_devices():
    rows = subprocess.check_output([
        "nvidia-smi", "--query-gpu=uuid,pci.bus_id,name", "--format=csv,noheader,nounits",
    ], text=True, timeout=15)
    devices = []
    for uuid, bus, name in csv.reader(rows.splitlines(), skipinitialspace=True):
        domain, number, slot_function = bus.split(":")
        slot, function = slot_function.split(".")
        bus_id = (int(domain, 16) << 20) | (int(number, 16) << 12) | (int(slot, 16) << 4) | int(function, 16)
        devices.append({"uuid": uuid, "pci_bus_id": bus_id, "name": name})
    require(len(devices) == 2 and all(device["name"] == "NVIDIA GeForce RTX 3060" for device in devices),
            "requires exactly two desktop RTX 3060 GPUs")
    require(len({device["pci_bus_id"] for device in devices}) == 2, "GPU PCI addresses must be distinct")
    devices.sort(key=lambda device: device["pci_bus_id"])
    return devices


def launch(runner, directory, inputs, devices, *, birth_placement, deadline):
    directory.mkdir()
    (directory / "frontier").mkdir()
    puzzle, states, weights = inputs
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("BEAM_", "NCCL_", "TORCHELASTIC_"))}
    env.update(
        BEAM_GENERATOR_PATH=str(puzzle), BEAM_PUZZLE_INFO_JSON=str(puzzle),
        BEAM_TEST_CSV=str(states), BEAM_WEIGHT_DIR=str(weights),
        BEAM_RUNTIME_CONFIG_MODE="manual", BEAM_B_MICRO="128",
        BEAM_SHARD_COUNT="64", BEAM_STREAM3_RING_SLOTS="1", BEAM_RING_COUNT="2",
        BEAM_STREAM4_ACTIVE_SORT_SLOTS="1", BEAM_STREAM4_BATCH_CANDIDATES="1024",
        BEAM_SHARD_CAPACITY_CANDIDATES="2048",
        BEAM_SOLVED_NEIGHBORHOOD_RADIUS="0", BEAM_STREAM2_SUFFIX_RADIUS="0",
        BEAM_SOLVE_BUCKET_MODE="0", BEAM_FINAL_MATERIALIZE_CHUNK_CANDIDATES="1",
        BEAM_FINAL_MATERIALIZE_EXCHANGE_SCALE_PPM="1000000" if birth_placement else "2000000",
        BEAM_FINAL_BIRTH_PLACEMENT=str(int(birth_placement)),
        BEAM_FINAL_PHYSICAL_NODE_ID="0",
        BEAM_NCCL_ID_FILE=str(directory / "nccl.id"), BEAM_NCCL_RUN_ID=uuid4().hex,
        BEAM_DEBUG_FRONTIER_DUMP_DIR=str(directory / "frontier"),
        BEAM_HISTORY_MODE="disk", BEAM_HISTORY_DIR=str(directory / "history"),
        BEAM_PREDICT_STATS_VERBOSE="10",
        NCCL_DEBUG="INFO", NCCL_DEBUG_SUBSYS="INIT",
        WORLD_SIZE="2", LOCAL_WORLD_SIZE="2",
        CUDA_VISIBLE_DEVICES=",".join(device["uuid"] for device in devices),
    )
    processes = []
    try:
        with ExitStack() as files:
            for rank in range(len(devices)):
                rank_env = dict(env, RANK=str(rank), LOCAL_RANK=str(rank))
                log = files.enter_context((directory / f"rank-{rank}.log").open("wb"))
                processes.append(subprocess.Popen(
                    [str(runner), "0", str(DEPTHS), str(BEAM), "2", str(rank)],
                    cwd=directory, env=rank_env, stdout=log, stderr=subprocess.STDOUT,
                ))
            while any(process.poll() is None for process in processes):
                codes = [process.poll() for process in processes]
                if any(code is not None and code != 0 for code in codes):
                    raise RuntimeError(f"native rank failure {codes}; logs under {directory}")
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"native ranks timed out; logs under {directory}")
                time.sleep(0.1)
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
        for process in processes:
            process.wait()
    require(all(process.returncode == 0 for process in processes), f"native rank failure under {directory}")
    return [process.pid for process in processes]


def parse_rank(log, rank, device, exchange_capacity, birth_placement):
    require((str(rank), "2", str(rank), device["pci_bus_id"]) in {
        (r, world, ordinal, int(bus, 16)) for r, world, ordinal, bus in NCCL_DEVICE.findall(log)
    }, f"NCCL did not observe expected GPU PCI address for rank {rank}")
    require("puzzle_solved=0" in log and "puzzle_solved=1" not in log,
            "fixture must finish both depths without solving")
    placements, summaries, scores, exchanges, bounds = [], [], [], [], []
    current = {"history": [], "request": [], "source_work": [], "state_send": [], "state_recv": []}
    for line in log.splitlines():
        if line.startswith("final_birth_placement "):
            placements.append(dict(KV.findall(line)))
        elif line.startswith("depth_flow_trace ") and " phase=summary " in line:
            summaries.append(dict(KV.findall(line)))
            exchanges.append(current)
            current = {field: [] for field in current}
        elif line.startswith("predict_stats_detail "):
            scores.append(dict(KV.findall(line)))
        elif line.startswith("final_exchange_trace "):
            fields = dict(KV.findall(line))
            label = fields.get("label")
            if label == "selected_summary":
                bounds.append((int(fields["chunk_capacity"]), int(fields["exchange_capacity"])))
            elif fields.get("phase") == "recv_ready":
                destination = {"history_chunk": "history", "request_chunk": "request",
                               "response_chunk": "state_recv"}.get(label)
                if destination:
                    current[destination].append(int(fields["recv_total"]))
            elif label == "response_chunk_send_counts":
                current["source_work"].append(int(fields["offset2"]))
            elif label == "response_chunk_send_snapshot":
                current["state_send"].append(int(fields["count0"]) + int(fields["count1"]))
    require(bounds == [(1, exchange_capacity)] * DEPTHS,
            "runner did not use requested exchange bounds")
    require(len(summaries) == len(scores) == DEPTHS, f"missing native snapshots or score stats on rank {rank}")
    require(len(placements) == (DEPTHS if birth_placement and rank == 0 else 0),
            "runner placement dispatch does not match the selected mode")
    for exchange in exchanges:
        counts = {len(items) for items in exchange.values()}
        require(len(counts) == 1 and min(counts) > 1 and
                all(max(items) <= exchange_capacity for items in exchange.values()),
                "did not observe bounded multi-round history, request and response exchanges")
    for depth, (summary, score) in enumerate(zip(summaries, scores)):
        require(int(summary["depth"]) == int(score["depth"]) == depth and int(summary["rank"]) == rank,
                "depth/rank diagnostic mismatch")
        # Zero weights plus the production single-output offset (3.0)
        # place every generated non-goal candidate in one exact score bin.
        require(int(summary["final_threshold"]) == 3072 and int(summary["final_global_less"]) == 0 and
                float(score["frontier_p01"]) == float(score["frontier_max"]) == 3.0,
                "observed retained scores disagree with constant FP16 scorer")
    return summaries, placements, exchanges


def read_layer(directory, rank, depth, count):
    raw = (directory / "frontier" / f"depth_{depth}_rank_{rank}.bin").read_bytes()
    require(len(raw) == count * STORAGE_LEN, f"incorrect rank {rank} frontier size")
    frontier = []
    for offset in range(0, len(raw), STORAGE_LEN):
        require(not any(raw[offset + STATE_LEN:offset + STORAGE_LEN]), "nonzero persistent state padding")
        frontier.append(raw[offset:offset + STATE_LEN])
    history = (directory / "history" / f"rank-{rank}" / f"depth_{depth}.candidate_meta.bin").read_bytes()
    require(len(history) == count * HISTORY_ENTRY.size, f"incorrect rank {rank} history size")
    return frontier, HISTORY_ENTRY.iter_unpack(history)


def validate(directory, start, generators, devices, *, birth_placement):
    capacity = 1 if birth_placement else 2
    evidence = [parse_rank((directory / f"rank-{rank}.log").read_text(encoding="utf-8", errors="replace"),
                           rank, device, capacity, birth_placement)
                for rank, device in enumerate(devices)]
    rounds = [[len(exchange["history"]) for exchange in rank[2]] for rank in evidence]
    require(rounds[0] == rounds[1], "ranks executed different numbers of exchange rounds")
    previous = ([start], [])
    layers = []
    for depth in range(DEPTHS):
        eligible = children(previous, generators)
        require(len(eligible) > BEAM, "fixture did not saturate its global cutoff")
        frontiers, births = [], [0, 0]
        actual_moves = 0
        for rank, (rows, _, exchanges) in enumerate(evidence):
            row = rows[depth]
            require(int(row["frontier_size"]) == len(previous[rank]) and
                    int(row["generated"]) == len(previous[rank]) * MOVES and
                    int(row["next_frontier_size"]) == QUOTAS[rank] and
                    int(row["final_global_keep"]) == BEAM and int(row["final_global_equal"]) == len(eligible) and
                    int(row["final_total_available"]) == len(eligible),
                    f"incorrect expansion, dedup, cutoff or quota at rank {rank}, depth {depth}")
            frontier, history = read_layer(directory, rank, depth, QUOTAS[rank])
            frontiers.append(frontier)
            actual_workers = sum(exchanges[depth]["source_work"])
            require(actual_workers == int(row["final_request_count"]),
                    "materialization requests did not match the recorded source work")
            for state, (parent, route, padding) in zip(frontier, history):
                source, owner, move_id = route >> 16, (route >> 8) & 255, route & 255
                require(source < 2 and owner < 2 and move_id < MOVES and padding == 0 and
                        parent < len(previous[source]) and
                        move(previous[source][parent], generators[move_id]) == state,
                        f"rank {rank} history edge cannot replay depth {depth}")
                births[source] += 1
                actual_moves += int(source != rank)
        selected = set().union(*map(set, frontiers))
        require(len(selected) == BEAM and selected <= eligible and
                [int(rank[0][depth]["final_request_count"]) for rank in evidence] == births,
                "duplicate/missing winner or materialization on wrong birth rank")
        for field in ("state_send", "state_recv"):
            require(sum(sum(rank[2][depth][field]) for rank in evidence) == actual_moves,
                    "observed NCCL state transfers disagree with destination history")
        if depth == 0:
            require(births == [BEAM, 0], "initial rank did not produce a skewed materialization load")
        if birth_placement:
            placement = evidence[0][1][depth]
            moved = sum(max(births[rank] - QUOTAS[rank], 0) for rank in range(2))
            require(actual_moves == moved and
                    placement == {"winners": str(BEAM), "moved": str(moved), "inter_node": "0"},
                    "one-node placement did not reach the movement minimum")
            if depth == 0:
                require(rounds[0][depth] == BEAM, "did not serialize the skewed birth work at capacity one")
        layers.append({
            "depth": depth, "eligible_distinct": len(eligible), "quotas": list(QUOTAS),
            "materialization_by_birth": births, "rounds": rounds[0][depth],
            "state_transfers": actual_moves,
            "rank_frontiers": [[state.hex() for state in frontier] for frontier in frontiers],
            "selected": [[state.hex(), 3072] for state in sorted(selected)],
            "independent_native_history_replay": True,
        })
        previous = frontiers
    return layers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixture-only", action="store_true", help="generate and check inputs without CUDA")
    parser.add_argument("--timeout", type=float, default=120.0, help="seconds for both native launches")
    args = parser.parse_args()
    if not args.fixture_only and args.runner is None:
        parser.error("--runner is required for CUDA acceptance")
    if not 0 < args.timeout <= 600:
        parser.error("--timeout must be in (0, 600]")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    inputs_root = root / "fixture"
    inputs_root.mkdir()
    center, start, generators = fixture()
    layer_one = children(([start], []), generators)
    require(len(layer_one) == MOVES and center not in layer_one and center not in children((layer_one,), generators),
            "fixture can solve before both finalizations")
    inputs = write_fixture(inputs_root, center, start, generators)
    if args.fixture_only:
        print(f"FINAL_PLACEMENT_FIXTURE_OK realizable_children={len(layer_one)}")
        return

    runner = args.runner.resolve(strict=True)
    shape = json.loads(subprocess.check_output([str(runner), "--build-info"], text=True, timeout=15))
    require((shape["state_len"], shape["state_storage_len"], shape["move_count"], shape["candidate_meta_bytes"]) ==
            (STATE_LEN, STORAGE_LEN, MOVES, 32) and shape["debug_enabled"],
            "runner must be the debug build for the 120/128-byte, seven-move fixture")
    devices = physical_devices()
    deadline = time.monotonic() + args.timeout
    runs = {}
    for name, birth_placement in (("legacy", False), ("birth_aware", True)):
        directory = root / name
        pids = launch(runner, directory, inputs, devices, birth_placement=birth_placement, deadline=deadline)
        runs[name] = {"pids": pids, "layers": validate(directory, start, generators, devices,
                                                      birth_placement=birth_placement)}
    require([layer["selected"] for layer in runs["legacy"]["layers"]] ==
            [layer["selected"] for layer in runs["birth_aware"]["layers"]],
            "legacy and birth-aware runners retained different states or score keys")
    legacy_first = sum(runs["legacy"]["layers"][0]["rank_frontiers"], [])
    for frontier in runs["birth_aware"]["layers"][0]["rank_frontiers"]:
        require(frontier == [state for state in legacy_first if state in frontier],
                "birth-aware slots changed relative order at the shared first finalization")
    with runner.open("rb") as binary:
        binary_sha = hashlib.file_digest(binary, "sha256").hexdigest()
    (root / "result.json").write_text(json.dumps({
        "status": "passed", "devices": devices, "runner_sha256": binary_sha,
        "runs": runs, "frontier_scores_equal": True,
    }, indent=2) + "\n", encoding="utf-8")
    print("FINAL_BIRTH_PLACEMENT_CUDA_OK", flush=True)


if __name__ == "__main__":
    main()
