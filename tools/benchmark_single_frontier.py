"""Run single-frontier acceptance on the remote eight-GPU guest.

The Cube555 inputs, scorer and provisioning recipe follow the history benchmark
at f106b3a1f2ce3d68905dd89ae3f60dd1f78db564. Each A/B pair uses one
prepared executable. A separate trace build supplies ordered frontier snapshots.
The release pair measures full layers with snapshots and trace counters off.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import threading
import time

from single_frontier_evidence import (
    classify_failure, compare_snapshots, completed_depths, read_worker_depths, replay,
    require_matched_pair, summarize_performance,
)


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


class TrialFailure(RuntimeError):
    def __init__(self, record):
        self.record = record
        super().__init__(record["error"])


class VramSampler:
    """Observed device-used high water, including native cudaMalloc allocations."""

    def __init__(self, devices, interval=0.02):
        import pynvml

        self.nvml = pynvml
        self.interval = interval
        self.handles = [pynvml.nvmlDeviceGetHandleByIndex(device) for device in devices]
        self.stop = threading.Event()
        self.peaks = [0] * len(devices)
        self.samples = 0
        self.error = None

    def sample(self):
        for index, handle in enumerate(self.handles):
            self.peaks[index] = max(self.peaks[index], self.nvml.nvmlDeviceGetMemoryInfo(handle).used)
        self.samples += 1

    def poll(self):
        try:
            while not self.stop.wait(self.interval):
                self.sample()
        except Exception as error:
            self.error = error

    def __enter__(self):
        self.sample()
        self.idle = list(self.peaks)
        self.thread = threading.Thread(target=self.poll, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.sample()
        if self.error is not None:
            raise RuntimeError("VRAM observer failed") from self.error

    def report(self):
        return {"peak_used_bytes": self.peaks, "idle_used_bytes": self.idle,
                "samples": self.samples, "interval_seconds": self.interval,
                "scope": "device used memory sampled over the complete native search"}


class Experiment:
    def __init__(self, root, args):
        import cayleypy as cp
        import multigpubeamsearch as beam
        import multigpubeamsearch.backend as backend
        import multigpubeamsearch.build as build
        from multigpubeamsearch.contracts import GraphContract
        from tools.cube555.export import export_native_models

        self.beam, self.backend, self.build = beam, backend, build
        self.root, self.args = root, args
        self.output = root / "test_results" / "single-frontier"
        self.output.mkdir(parents=True, exist_ok=False)
        info_path = next((root / "inputs").rglob("puzzle_info.json"))
        info = json.loads(info_path.read_text(encoding="utf-8"))
        moves = info["generators"]
        self.graph = cp.CayleyGraph(cp.CayleyGraphDef.create(
            list(moves.values()), generator_names=list(moves), central_state=info["central_state"]),
            device="cpu", random_seed=42)
        self.contract = GraphContract.from_graph(self.graph, info["central_state"])
        csv = next(path for path in (root / "inputs").rglob("test.csv") if path.parent.name == "competition")
        starts = beam.read_states(csv, id_column="initial_state_id", state_column="initial_state")
        self.start = starts[1020] if 1020 in starts else starts["1020"]
        model_root = info_path.parent
        members = export_native_models(
            model_root / "q555_f1_bell2k.pt", model_root / "q555_2k_BEST.pt",
            model_root / "piece_layout_555.json", info_path, root / "models", contract=self.contract)
        self.predictor = beam.NativeEnsemble(members, (0.8, 0.2))
        self.mode, self.snapshot_dir, self.trace = 0, None, False
        self.original_env = backend.child_environment
        self.original_configure = build.configure_command
        backend.child_environment = self.child_environment
        build.configure_command = self.configure_command

    def child_environment(self, *args, **kwargs):
        # The public adapter intentionally strips caller BEAM_* variables.
        # Inject only inside this benchmark's actual native-launch boundary.
        env = self.original_env(*args, **kwargs)
        env.update(BEAM_SINGLE_FRONTIER=str(self.mode), BEAM_FINAL_BIRTH_PLACEMENT="1", BEAM_RUNTIME_DEPTH_TIMING="1",
                   NCCL_SOCKET_IFNAME="lo", NCCL_DEBUG="WARN")
        if self.snapshot_dir is not None:
            env["BEAM_DEBUG_FRONTIER_DUMP_DIR"] = str(self.snapshot_dir)
        return env

    def configure_command(self, *args, **kwargs):
        command = self.original_configure(*args, **kwargs)
        command.append("-DBEAM_DEBUG_DEPTH_FLOW_TRACE=" + ("ON" if self.trace else "OFF"))
        return command

    def prepare(self, trace):
        self.trace = trace
        name = "trace" if trace else "release"
        options = self.beam.NativeOptions(
            source_dir=self.root / "source", cutlass_dir=self.root / "cutlass",
            cache_dir=self.root / ("cache-" + name), devices=tuple(range(8)),
            inference_backend="libtorch", autotune=False, build_jobs=4,
            timeout_seconds=self.args.search_timeout, build_timeout_seconds=1800)
        prepared = self.beam.prepare_native(self.graph, predictor=self.predictor, native_options=options)
        build = json.loads((prepared.options.runner_path.parent / "native-build.json").read_text())
        write_json(self.output / (name + "-build.json"), dict(build, frontier_trace_compiled=trace))
        for path in prepared.preparation_dir.glob("*.log"):
            shutil.copy2(path, self.output / (name + "-" + path.name))
        return prepared

    def run(self, prepared, *, world, mode, case, start, width, depth, snapshots=False,
            require_solution=False, timeout=None):
        from multigpubeamsearch.results import resolve_move_path

        directory = self.output / f"{case}-{world}gpu-mode{mode}"
        directory.mkdir()
        self.mode = mode
        self.snapshot_dir = directory / "frontier" if snapshots else None
        if self.snapshot_dir is not None:
            self.snapshot_dir.mkdir()
        options = replace(prepared.options, devices=tuple(range(world)))
        if timeout is not None:
            options = replace(options, timeout_seconds=timeout)
        old_runs = set((options.cache_dir / "runs").glob("*"))
        try:
            with VramSampler(range(world)) as sampler:
                result = self.beam.beam_search(
                    self.graph, native_options=options, start_state=start, predictor=prepared.model,
                    beam_width=width, max_steps=depth, beam_mode="simple", use_child_scores=True, return_path=True)
        except Exception as error:
            # Only this invocation's newly created run directories are collected.
            output = f"{type(error).__name__}: {error}\n"
            partial_ranks = {}
            for run in set((options.cache_dir / "runs").glob("*")) - old_runs:
                for source in run.rglob("*"):
                    if source.is_file() and source.suffix in (".log", ".json", ".tsv"):
                        target = directory / "failed-run" / run.name / source.relative_to(run)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(source, target)
                        if source.suffix == ".log":
                            text = source.read_text(errors="replace")
                            output += text
                            rank = source.parent.name if source.name == "stdout.log" else "0"
                            if ((source.name == "stdout.log" and rank.isdigit()) or
                                    (world == 1 and source.name == "native.log")):
                                try:
                                    partial_ranks[rank] = read_worker_depths(text, mode)
                                except ValueError:
                                    pass
            row = {"case": case, "mode": mode, "devices": list(range(world)), "beam_width": width,
                   "max_steps": depth, "status": classify_failure(output), "error": str(error),
                   "binary_sha256": prepared.runner_sha256, "partial_completed_layers_by_rank": partial_ranks}
            write_json(directory / "failure.json", row)
            raise TrialFailure(row) from error
        meta = result.native_metadata
        if meta["devices"] != list(range(world)) or meta["effective_beam_width"] != width:
            raise ValueError("Native runtime changed the requested devices or beam width")
        if world > 1 and not meta.get("worker_logs_complete"):
            raise ValueError("Native launcher could not collect every worker's logs")
        ranks = {}
        for item in meta.get("worker_streams", []):
            path = Path(item)
            rank = int(path.parent.name)
            shutil.copy2(path, directory / f"rank-{rank}-{path.name}")
            if path.name == "stdout.log":
                if str(rank) in ranks:
                    raise ValueError("Duplicate stdout stream for a physical worker")
                ranks[str(rank)] = {"depths": {str(k): value for k, value in
                    read_worker_depths(path.read_text(errors="replace"), mode).items()}}
        if world == 1:
            ranks["0"] = {"depths": {str(k): value for k, value in
                read_worker_depths(Path(meta["log_path"]).read_text(errors="replace"), mode).items()}}
        shutil.copy2(meta["log_path"], directory / "native.log")
        found = bool(result.path_found)
        path = list(resolve_move_path(self.graph, result.path)) if found else None
        moves = [list(move) for move in self.contract.generators]
        initial = list(map(int, start))
        target = list(self.contract.center)
        if found and not replay(initial, target, moves, path):
            raise ValueError("Returned native path failed independent permutation replay")
        for solution in result.solutions:
            if not replay(initial, target, moves, list(solution)):
                raise ValueError("Collected native path failed independent permutation replay")
        if require_solution and not found:
            raise ValueError("The three-move replay fixture did not produce a solution")
        row = {"mode": mode, "case": case, "binary_sha256": meta["build"]["binary_sha256"],
               "graph_hash": meta["graph_hash"], "model_hash": meta["model_artifact_hash"],
               "beam_width": width, "devices": meta["devices"], "max_steps": depth,
               "start_state": initial, "target_state": target, "path": path, "path_found": found,
               "replay_valid": True if found else None, "status": meta["status"],
               "elapsed_seconds": meta["elapsed_seconds"], "ranks": ranks, "vram": sampler.report(),
               "execution_parameters": {key: value for key, value in meta["execution_parameters"].items()
                                        if key != "BEAM_SINGLE_FRONTIER"},
               "snapshot_dir": str(self.snapshot_dir) if snapshots else None,
               "shape": meta["build"]["shape"]}
        completed_depths(row)
        write_json(directory / "result.json", row)
        print("SINGLE_FRONTIER_TRIAL", json.dumps({key: row[key] for key in
              ("case", "mode", "devices", "status", "replay_valid", "elapsed_seconds")}), flush=True)
        return row

    def correctness(self, prepared, world):
        pairs = []
        short_start = list(self.contract.center)
        for move in (0, self.contract.move_count // 3, 2 * self.contract.move_count // 3):
            short_start = [short_start[index] for index in self.contract.generators[move]]
        if short_start == list(self.contract.center):
            raise ValueError("Replay fixture unexpectedly cancels to the target")
        for case, start, depth, required in (("frontier", self.start, 8, False),
                                             ("replay", short_start, 6, True)):
            width = 8192 if required else 65536 * world
            baseline, candidate = [self.run(
                prepared, world=world, mode=mode, case=case, start=start,
                width=width, depth=depth, snapshots=True, require_solution=required) for mode in (0, 1)]
            require_matched_pair(baseline, candidate)
            depths = completed_depths(baseline)
            if depths != completed_depths(candidate):
                raise ValueError("Correctness modes completed different layers")
            layers = compare_snapshots(Path(baseline["snapshot_dir"]), Path(candidate["snapshot_dir"]),
                ranks=world, state_len=baseline["shape"]["state_len"],
                storage_len=baseline["shape"]["storage_len"], depths=depths)
            if case == "frontier" and (len(layers) < 3 or not any(row["states"] == width for row in layers)):
                raise ValueError("Frontier case did not cross a full beam layer")
            if case == "frontier" and not any(all(count > 32768 for count in row["states_by_rank"]) for row in layers):
                raise ValueError("Correctness case did not exercise multiple parent chunks on every rank")
            pairs.append({"case": case, "ranks": world, "beam_width": width, "layers": layers,
                          "replay_valid": baseline["replay_valid"], "path": baseline["path"],
                          "exact_move_sequence_equal": baseline["path_found"]})
        return pairs

    def close(self):
        self.backend.child_environment = self.original_env
        self.build.configure_command = self.original_configure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--beam-width", type=int, default=1_048_576)
    parser.add_argument("--depth", type=int, default=14)
    parser.add_argument("--search-timeout", type=int, default=2700)
    parser.add_argument("--large-beams", default="8388608,4194304",
                        help="Ordered 8-GPU large-width candidates, lower width used after OOM or timeout")
    args = parser.parse_args()
    if args.beam_width < 65536 or args.beam_width % 8 or args.depth < 8:
        parser.error("Use a large beam divisible by eight and at least eight layers")
    large_beams = [int(value) for value in args.large_beams.split(",")]
    if not large_beams or any(width < max(4_194_304, args.beam_width + 8) or width % 8 for width in large_beams):
        parser.error("Large widths must exceed the base width, be at least 4M and be divisible by eight")
    if large_beams != sorted(set(large_beams), reverse=True):
        parser.error("List unique large widths in descending order")
    import pynvml

    pynvml.nvmlInit()
    if pynvml.nvmlDeviceGetCount() != 8:
        raise RuntimeError("Acceptance requires exactly eight physical GPUs on the leased host")
    experiment = Experiment(args.root.resolve(), args)
    report = {"status": "running", "source_sha": os.environ["SOURCE_SHA"],
              "correctness": [], "performance": [], "failed_trials": [], "large_width_candidates": large_beams,
              "protocol": "same-binary modes, fixed Cube555 inputs, birth placement enabled for both modes, trace parity then release measurements",
              "vram_scope": "20 ms sampled device high water over identical complete depth budgets"}
    try:
        trace = experiment.prepare(True)
        for world in (1, 8):
            report["correctness"].extend(experiment.correctness(trace, world))
            write_json(experiment.output / "report.json", report)
        release = experiment.prepare(False)
        for world in (1, 8):
            try:
                baseline, candidate = [experiment.run(
                    release, world=world, mode=mode, case=f"performance-{args.beam_width}", start=experiment.start,
                    width=args.beam_width, depth=args.depth, timeout=300 if world == 1 else None) for mode in (0, 1)]
            except TrialFailure as error:
                report["failed_trials"].append(error.record)
                write_json(experiment.output / "report.json", report)
                if world == 1 and error.record["status"] in ("oom", "timeout"):
                    continue
                raise
            report["performance"].append(summarize_performance(baseline, candidate))
            write_json(experiment.output / "report.json", report)
        for width in large_beams:
            pair = []
            for mode in (0, 1):
                try:
                    pair.append(experiment.run(release, world=8, mode=mode, case=f"performance-{width}",
                                              start=experiment.start, width=width, depth=args.depth))
                except TrialFailure as error:
                    report["failed_trials"].append(error.record)
                    write_json(experiment.output / "report.json", report)
                    if error.record["status"] not in ("oom", "timeout"):
                        raise
                    break
            if len(pair) == 2:
                report["performance"].append(summarize_performance(*pair))
                report["largest_common_tested_width"] = width
                break
        else:
            raise RuntimeError("No requested width of at least 4M completed in both modes")
        report["status"] = "passed"
        print("SINGLE_FRONTIER_SUMMARY", json.dumps(report), flush=True)
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(experiment.output / "report.json", report)
        experiment.close()
        pynvml.nvmlShutdown()


if __name__ == "__main__":
    main()
