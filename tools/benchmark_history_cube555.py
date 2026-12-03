"""Compare only the CUDA history staging format with the real Cube555 scorer."""
import json
from pathlib import Path
import re
from statistics import median
import sys

import cayleypy as cp
import multigpubeamsearch as beam
import multigpubeamsearch.backend as backend
from multigpubeamsearch.contracts import GraphContract
from tools.cube555.export import export_native_models

WORLD = 8
WIDTH = 1_048_576
PUZZLE = 1020
DEPTH = 14


def read_depths(metadata, expected_width, trial):
    streams = {int(path.parent.name): path for item in metadata["worker_streams"]
               if (path := Path(item)).name == "stdout.log"}
    if not metadata["worker_logs_complete"] or set(streams) != set(range(WORLD)):
        raise RuntimeError("Native launcher did not report one stdout stream per GPU")
    samples = []
    for rank, path in sorted(streams.items()):
        output = path.read_text(errors="replace")
        for line in output.splitlines():
            if line.startswith(("runtime_depth_", "history_finalize ", "history_d2h ",
                                "candidate_history_gpu_record_bytes=")):
                print("CUBE555_RANK", trial, expected_width, rank, line)
        frontiers = {int(depth): int(size) for depth, size in re.findall(
            r"^runtime_depth_start=(\d+) frontier_size=(\d+)", output, re.M)}
        depth_ms = {int(depth): 1000 * float(seconds) for depth, seconds in re.findall(
            r"^runtime_depth_done=(\d+) depth_sec=(\S+)", output, re.M)}
        finalize = {int(depth): float(ms) for depth, ms in re.findall(
            r"^history_finalize depth=(\d+) ms=(\S+)", output, re.M)}
        copies = {int(depth): (int(size), float(ms)) for depth, size, ms in re.findall(
            r"^history_d2h depth=(\d+) bytes=(\d+) ms=(\S+)", output, re.M)}
        samples.append({depth: {"step_ms": depth_ms[depth], "finalize_ms": finalize[depth],
                                "d2h_ms": copies[depth][1], "d2h_bytes": copies[depth][0]}
                        for depth in frontiers.keys() & depth_ms.keys() & finalize.keys() & copies.keys()
                        if frontiers[depth] == WIDTH // WORLD and copies[depth][0] == WIDTH // WORLD * expected_width})
    depths = sorted(set.intersection(*(set(sample) for sample in samples)))
    return {depth: {metric: max(sample[depth][metric] for sample in samples)
                    for metric in ("step_ms", "finalize_ms", "d2h_ms")} |
                   {"d2h_bytes": sum(sample[depth]["d2h_bytes"] for sample in samples)} for depth in depths}


def main(root):
    inputs = root / "inputs"
    puzzle_info = next(inputs.rglob("puzzle_info.json"))
    model_root = puzzle_info.parent
    info = json.loads(puzzle_info.read_text(encoding="utf-8"))
    moves = info["generators"]
    graph = cp.CayleyGraph(cp.CayleyGraphDef.create(
        list(moves.values()), generator_names=list(moves), central_state=info["central_state"]),
        device="cpu", random_seed=42)
    csv = next(path for path in inputs.rglob("test.csv") if path.parent.name == "competition")
    starts = beam.read_states(csv, id_column="initial_state_id", state_column="initial_state")
    start = starts[PUZZLE] if PUZZLE in starts else starts[str(PUZZLE)]
    models = export_native_models(model_root / "q555_f1_bell2k.pt", model_root / "q555_2k_BEST.pt",
                                  model_root / "piece_layout_555.json", puzzle_info, root / "models",
                                  contract=GraphContract.from_graph(graph, graph.definition.central_state))
    predictor = beam.NativeEnsemble(models, (0.8, 0.2))
    options = beam.NativeOptions(source_dir=root / "source", cutlass_dir=root / "cutlass",
                                 cache_dir=root / "cache", num_gpus=WORLD, inference_backend="libtorch",
                                 autotune=False, build_jobs=4, timeout_seconds=420, build_timeout_seconds=1300)
    # The public adapter strips caller BEAM_ variables. Instrument the
    # benchmark process only, at the boundary that launches the native worker.
    child_env = backend.child_environment
    history_mode = 0

    def experiment_env(*args, **kwargs):
        env = child_env(*args, **kwargs)
        env.update(BEAM_COMPACT_HISTORY=str(history_mode), BEAM_PROFILE_HISTORY_COPY="1",
                   BEAM_RUNTIME_DEPTH_TIMING="1", NCCL_SOCKET_IFNAME="lo", NCCL_DEBUG="WARN")
        return env

    backend.child_environment = experiment_env
    trials = {0: [], 1: []}
    identity = set()
    for trial, history_mode in enumerate((0, 1, 1, 0), start=1):
        result = beam.beam_search(graph, native_options=options, start_state=start, predictor=predictor,
                                  beam_width=WIDTH, max_steps=DEPTH, beam_mode="simple",
                                  use_child_scores=True, return_path=True)
        meta = result.native_metadata
        identity.add((meta["graph_hash"], meta["model_hash"], meta["effective_beam_width"], tuple(meta["devices"])))
        print("CUBE555_SEARCH", json.dumps({"trial": trial, "compact": history_mode,
                                             "wall_seconds": meta["elapsed_seconds"],
                                             "status": meta["status"], "replay_valid": meta["replay_valid"]}), flush=True)
        sample = read_depths(meta, 4 if history_mode else 32, trial)
        trials[history_mode].append(sample)
        print("CUBE555_TRIAL", json.dumps({"compact": history_mode, "wall_seconds": meta["elapsed_seconds"],
                                           "status": meta["status"], "replay_valid": meta["replay_valid"],
                                           "depths": sample}), flush=True)
    if len(identity) != 1 or next(iter(identity))[2:] != (WIDTH, tuple(range(WORLD))):
        raise RuntimeError("Real A/B changed graph, model, effective width, or device coverage")
    saturated = sorted(set.intersection(*(set(sample) for mode in trials.values() for sample in mode)))
    matched = saturated[2:]
    if len(matched) < 3:
        raise RuntimeError("Too few matched warmed full-width depths")
    metrics = {}
    for name, mode in (("raw32", 0), ("backref4", 1)):
        metrics[name] = {field: median(sample[depth][field] for sample in trials[mode] for depth in matched)
                         for field in ("step_ms", "finalize_ms", "d2h_ms", "d2h_bytes")}
    print("CUBE555_AB_SUMMARY", json.dumps({"puzzle": PUZZLE, "beam_width": WIDTH, "depths": matched,
                                           "graph_hash": next(iter(identity))[0],
                                           "model_hash": next(iter(identity))[1], **metrics}), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
