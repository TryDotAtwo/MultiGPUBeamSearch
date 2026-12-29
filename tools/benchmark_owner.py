"""Two-rank Cube555 A/B for tiled owner grouping plus shared Stream5 slots.

Based on codex/single-frontier-chunks at 15317a4c. Each pair uses the same
binary, puzzle, weights and scheduling geometry. A separate trace build
checks ordered state bytes and records candidate counts and CUDA event times.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
import re
from pathlib import Path
import shutil
import threading
import time

from owner_evidence import (
    compare_snapshots, completed_depths, read_worker, replay, trace_flow,
    require_matched_pair, summarize_performance,
)


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def native_test_build(prepared):
    """Return the CMake tree for this activation, even on a shared worker."""
    # Preparation copies the executables and sidecar to prepared/<id>/bin.
    # This directory has no generator. Multiple builds can coexist on a host.
    sidecar = prepared.options.runner_path.parent / "native-build.json"
    key = json.loads(sidecar.read_text(encoding="utf-8"))["build_key"]
    if not isinstance(key, str) or not re.fullmatch(r"[0-9a-f]{64}", key):
        raise ValueError("Expected a native build key")
    directory = prepared.options.cache_dir / "builds" / key
    if not (directory / "CMakeCache.txt").is_file():
        raise FileNotFoundError(f"No CMake build tree for prepared runner {key}")
    return directory


class VramSampler:
    """Observed device-used high water, including native cudaMalloc allocations."""

    def __init__(self, devices, interval=0.02):
        import pynvml

        self.nvml = pynvml
        self.interval = interval
        self.devices = tuple(devices)
        self.stop = threading.Event()
        self.peaks = [0] * len(self.devices)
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
        # NVML counts clients. Hold one reference through the last poll,
        # including when the parent benchmark never acquired its own.
        self.nvml.nvmlInit()
        try:
            self.handles = [self.nvml.nvmlDeviceGetHandleByIndex(d) for d in self.devices]
            self.sample()
            self.idle = list(self.peaks)
            self.thread = threading.Thread(target=self.poll, daemon=True)
            self.thread.start()
            return self
        except BaseException:
            self.nvml.nvmlShutdown()
            raise

    def __exit__(self, *_):
        try:
            self.stop.set()
            self.thread.join()
            self.sample()
            if self.error is not None:
                raise RuntimeError("VRAM observer failed") from self.error
        finally:
            self.nvml.nvmlShutdown()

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
        self.output = root / "test_results" / "owner"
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
        if args.hamming:
            # Native fixed-width Hamming is a separate workload. Both sides
            # see the same integer scores, including the large boundary ties.
            self.predictor = None
        else:
            model_root = info_path.parent
            members = export_native_models(
                model_root / "q555_f1_bell2k.pt", model_root / "q555_2k_BEST.pt",
                model_root / "piece_layout_555.json", info_path, root / "models", contract=self.contract)
            self.predictor = beam.NativeEnsemble(members, (0.8, 0.2))
        self.mode, self.snapshot_dir, self.trace = 0, None, False
        self.fixed = {}
        self.original_env = backend.child_environment
        self.original_configure = build.configure_command
        backend.child_environment = self.child_environment
        build.configure_command = self.configure_command

    def child_environment(self, *args, **kwargs):
        # The public adapter intentionally strips caller BEAM_* variables.
        # Inject only inside this benchmark's actual native-launch boundary.
        env = self.original_env(*args, **kwargs)
        env.update(self.fixed)
        env.update(BEAM_RUNTIME_DEPTH_TIMING="1", BEAM_DEPTH_LOG_EVERY="1",
                   NCCL_SOCKET_IFNAME="lo", NCCL_DEBUG="WARN")
        if self.snapshot_dir is not None:
            env["BEAM_DEBUG_FRONTIER_DUMP_DIR"] = str(self.snapshot_dir)
        return env

    def configure_command(self, *args, **kwargs):
        command = self.original_configure(*args, **kwargs)
        diagnostic = ("BEAM_DEBUG_DEPTH_FLOW_TRACE", "BEAM_ENABLE_DEPTH_LOGS", "BEAM_DEBUG_STREAM_TIMING")
        command = [flag for flag in command if not any(flag.startswith("-D" + key + "=") for key in diagnostic)]
        command.extend("-D" + key + "=" + ("ON" if self.trace else "OFF") for key in diagnostic)
        if getattr(self.args, "typed_input", False):
            command.append("-DCMAKE_CXX_FLAGS=-DBEAM_BENCHMARK_CATEGORICAL_INPUT=1")
        return command

    def prepare(self, trace):
        self.trace = trace
        name = "trace" if trace else "release"
        options = self.beam.NativeOptions(
            source_dir=self.root / "source", cutlass_dir=self.root / "cutlass",
            cache_dir=self.root / ("cache-" + name), devices=(0, 1),
            inference_backend=("cutlass" if self.args.hamming and
                               not getattr(self.args, "typed_input", False) else "libtorch"),
            autotune=False, build_jobs=self.args.build_jobs,
            timeout_seconds=self.args.search_timeout, build_timeout_seconds=1800)
        prepared = self.beam.prepare_native(self.graph, predictor=self.predictor, native_options=options)
        build = json.loads((prepared.options.runner_path.parent / "native-build.json").read_text())
        write_json(self.output / (name + "-build.json"), dict(build, frontier_trace_compiled=trace))
        for path in prepared.preparation_dir.glob("*.log"):
            shutil.copy2(path, self.output / (name + "-" + path.name))
        return prepared

    def run(self, prepared, *, mode, case, start, width, depth):
        from multigpubeamsearch.results import resolve_move_path

        directory = self.output / f"{case}-mode{mode}"
        directory.mkdir()
        self.mode = mode
        self.snapshot_dir = directory / "frontier" if self.trace else None
        if self.trace:
            self.snapshot_dir.mkdir()
        wire = getattr(self.args, "wire_only", False)
        reuse = getattr(self.args, "frontier_only", False)
        bank = getattr(self.args, "bank_single", None)
        if bank is not None:
            self.fixed["BEAM_REUSE_RETIRED_SURVIVORS"] = str(mode)
            self.fixed["BEAM_SHARD_COUNT"] = str(self.args.bank_shards)
        fold = getattr(self.args, "folded_rows", False)
        delta = getattr(self.args, "delta_hash", False)
        if fold or delta:
            self.fixed["BEAM_STREAM1_PACK_FOLDED_ROWS"] = str(mode if fold else 1)
            self.fixed["BEAM_STREAM2_SHARE_PARENT_HASH"] = str(mode if delta else 0)
        typed = getattr(self.args, "typed_input", False)
        if typed:
            self.fixed["BEAM_BENCHMARK_LONG_INPUT"] = str(1 - mode)
        layout = 1 if (wire or reuse or fold or delta or typed or bank is not None) else mode
        options = replace(prepared.options, stream3_owner_tiled=bool(layout), stream5_shared_slot=bool(layout),
                          stream5_compact_wire=bool(mode) if wire else reuse,
                          single_frontier=bool(mode) if reuse else None,
                          final_birth_placement=True if reuse else None)
        if bank is not None:
            options = replace(options, single_frontier=bool(bank), final_birth_placement=True,
                              stream5_compact_wire=True)
        runs = options.cache_dir / "runs"
        before = set(runs.glob("*"))
        print(f"OWNER_START {case=} {mode=} {width=} {depth=}", flush=True)
        try:
            with VramSampler(range(2)) as sampler:
                result = self.beam.beam_search(
                    self.graph, native_options=options, start_state=start, predictor=prepared.model,
                    beam_width=width, max_steps=depth, beam_mode="simple", use_child_scores=True, return_path=True)
        except Exception:
            for run in set(runs.glob("*")) - before:
                for source in run.rglob("*.log"):
                    target = directory / "failure" / run.name / source.relative_to(run)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)
            raise
        meta = result.native_metadata
        if meta["devices"] != [0, 1] or meta["effective_beam_width"] != width:
            raise ValueError("Native runtime changed devices or width")
        if not meta.get("worker_logs_complete"):
            raise ValueError("Incomplete worker logs")
        ranks = {}
        for item in meta["worker_streams"]:
            path = Path(item)
            rank = int(path.parent.name)
            shutil.copy2(path, directory / f"rank-{rank}-{path.name}")
            if path.name == "stdout.log":
                if str(rank) in ranks:
                    raise ValueError("Duplicate rank stdout")
                output = path.read_text(errors="replace")
                if typed and case != "replay":
                    if f"MLP_CATEGORICAL_CONTROL={1 - mode}" not in output.splitlines():
                        raise ValueError("Missing categorical input dispatch on worker")
                    print("INPUT_WORKER", case, rank, mode, flush=True)
                if fold or delta:
                    rows = next(int(line.split("=", 1)[1]) for line in output.splitlines()
                                if line.startswith("STREAM1_FOLDED_ROWS_PER_BLOCK="))
                    if (rows > 1) != bool(mode or delta):
                        raise ValueError("Folded projection layout missing on a worker")
                    changed = int(mode if delta else 0)
                    if f"STREAM2_SHARE_PARENT_HASH={changed}" not in output.splitlines():
                        raise ValueError("Unexpected hash mode")
                    if delta and mode:
                        change_count = next(int(line.split("=",1)[1]) for line in output.splitlines()
                                            if line.startswith("stream2_changed_positions="))
                        table_bytes = next(int(line.split("=",1)[1]) for line in output.splitlines()
                                           if line.startswith("stream2_change_table_bytes="))
                    print("FOLD_WORKER", case, mode, rank, rows, changed, flush=True)
                ranks[str(rank)] = read_worker(output, rank, layout, self.trace,
                    compact=bool(mode) if wire else (True if reuse or bank is not None else None),
                    single=bank if bank is not None else (mode if reuse else None), banks=mode if bank is not None else None)
        require_solution = case == "replay"
        snapshots = self.trace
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
               "execution_parameters": ranks["0"]["geometry"],
               "snapshot_dir": str(self.snapshot_dir) if snapshots else None,
               "shape": meta["build"]["shape"]}
        if fold or delta:
            row["folded_rows_per_block"] = rows
            if delta and mode:
                row["changed_positions"] = change_count
                row["change_table_bytes"] = table_bytes
        completed_depths(row)
        write_json(directory / "result.json", row)
        print("OWNER_TRIAL", json.dumps({key: row[key] for key in
              ("case", "mode", "devices", "status", "replay_valid", "elapsed_seconds")}), flush=True)
        return row

    def pair(self, prepared, *, case, start, width, depth):
        self.fixed = {}
        args = dict(case=case, start=start, width=width, depth=depth)
        a = self.run(prepared, mode=0, **args)
        # Fix the same legal scheduling choices. The changed staging and shard
        # capacities are part of the implementation under test.
        for key in ("STREAM3_RING_SLOTS", "SHARD_COUNT", "STREAM4_BATCH_CANDIDATES",
                    "STREAM4_ACTIVE_SORT_SLOTS"):
            self.fixed["BEAM_" + key] = str(a["execution_parameters"][key])
        b = self.run(prepared, mode=1, **args)
        require_matched_pair(a, b)
        return a, b

    def check(self, prepared, case):
        if case == "replay":
            start = list(self.contract.center)
            for move in (0, 10, 20):
                start = [start[i] for i in self.contract.generators[move]]
            width, depth = 8192, 6
        else:
            if getattr(self.args, "trace_requested_only", False):
                start, width, depth = self.start, self.args.beam_width, self.args.depth
            else:
                start, width, depth = self.start, 131072, 8
        a, b = self.pair(prepared, case=case, start=start, width=width, depth=depth)
        depths = completed_depths(a)
        if case == "frontier" and len(depths) != depth:
            raise ValueError("Incomplete frontier trace")
        layers = compare_snapshots(Path(a["snapshot_dir"]), Path(b["snapshot_dir"]),
            ranks=2, state_len=a["shape"]["state_len"], storage_len=a["shape"]["storage_len"], depths=depths)
        if case == "frontier" and not any(r["states"] == width for r in layers):
            raise ValueError("Trace did not saturate the requested beam")
        return dict(case=case, width=width, ordered_layers=layers, path=a["path"],
                    overlap_by_mode_and_rank=[[t["ranks"][str(r)]["memory"].get("survivor_overlap_bytes", 0)
                                               for r in range(2)] for t in (a, b)],
                    independent_replay=a["replay_valid"], baseline=trace_flow(a, layers),
                    proposed=trace_flow(b, layers))

    def close(self):
        self.backend.child_environment = self.original_env
        self.build.configure_command = self.original_configure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--beam-width", type=int, default=262144)
    parser.add_argument("--depth", type=int, default=10)
    parser.add_argument("--search-timeout", type=int, default=900)
    parser.add_argument("--build-jobs", type=int, default=4)
    parser.add_argument("--hamming", action="store_true", help="Measure the cheap native heuristic separately")
    parser.add_argument("--trace-requested-only", action="store_true",
                        help="Compare ordered bytes on the requested width/depth, with no release timings.")
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument("--typed-input", action="store_true",
                        help="Compare int64-to-dtype and direct one-hot storage in the LibTorch MLP.")
    layout.add_argument("--delta-hash", action="store_true",
                        help="Compare per-child recomputation with parent hash sharing at fixed projection.")
    layout.add_argument("--folded-rows", action="store_true",
                        help="Compare one and multiple rows per folded-input CTA at fixed routing.")
    layout.add_argument("--frontier-only", action="store_true",
                        help="Compare two buffers with one at fixed birth placement and compact exchange.")
    layout.add_argument("--wire-only", action="store_true",
                        help="Hold tiled routing and shared staging fixed. Compare 32 and 24 bytes.")
    args = parser.parse_args()
    if (args.folded_rows or args.delta_hash or args.typed_input) and not args.hamming:
        parser.error("The built-in native MLP for this test is selected with --hamming")
    if args.trace_requested_only and not 0 < args.beam_width <= 2 * 1048576:
        parser.error("Ordered snapshots support at most 1,048,576 states per rank")
    import pynvml

    pynvml.nvmlInit()
    if pynvml.nvmlDeviceGetCount() != 2:
        raise RuntimeError("Expected two physical GPUs")
    experiment = Experiment(args.root.resolve(), args)
    report = dict(status="running", source_sha=os.environ["SOURCE_SHA"], correctness=[],
        input="Cube555 1020, native Hamming" if args.hamming else "Cube555 1020, transformer 0.8 + residual MLP 0.2",
        timing="Untraced full-layer wall seconds by slowest rank. Exclude first full layer.",
        trace="Candidate payload per direction, excluding control/finalization. CUDA event totals in trace build only.")
    path = experiment.output / "report.json"
    try:
        trace = experiment.prepare(True)
        if args.delta_hash:
            import subprocess

            build = native_test_build(trace)
            target = "stream2_cuda_tests"
            subprocess.run(["cmake", "--build", str(build), "--target", target], check=True)
            for flags in ([], ["--changes"]):
                subprocess.run([str(build / target), *flags], check=True)
            report["hash_checks"] = ["full", "delta"]
        if args.folded_rows:
            import subprocess

            build = native_test_build(trace)
            target = "stream1_folded_rows_cuda_tests"
            subprocess.run(["cmake", "--build", str(build), "--target", target], check=True)
            oracle = subprocess.check_output([str(build / target)], text=True)
            report["projection_cases"] = [list(map(int, line.split()[1:]))
                for line in oracle.splitlines() if line.startswith("FOLD_CASE ")]
            print(oracle, flush=True)
        for case in (("frontier",) if args.trace_requested_only else ("replay", "frontier")):
            report["correctness"].append(experiment.check(trace, case))
            write_json(path, report)
            print("OWNER_TRACE_PASS", case, flush=True)
        if args.trace_requested_only:
            report.update(status="passed", timing="Traced correctness only",
                          trace="Compare all ranks, ordered states, padding and peer flow at the requested width")
            return
        release = experiment.prepare(False)
        a, b = experiment.pair(release, case="performance", start=experiment.start,
                               width=args.beam_width, depth=args.depth)
        report["performance"] = performance = summarize_performance(a, b)
        if args.folded_rows or args.delta_hash:
            report["projection_rows"] = [a["folded_rows_per_block"], b["folded_rows_per_block"]]
            report["trace"] = "One versus multiple rows per folded block. Same downstream geometry."
            if args.delta_hash:
                report["trace"] = "Full hash versus parent delta. Same input projection and downstream geometry."
                report["changed_positions"] = b["changed_positions"]
                report["change_table_bytes"] = b["change_table_bytes"]
                report["storage_positions"] = b["shape"]["storage_len"]
                report["moves"] = experiment.contract.move_count
        if args.typed_input:
            report["input"] = "Cube555 1020, LibTorch FP16 scalar Hamming"
            report["trace"] = "Dense int64 then FP16 vs direct FP16 input. Same model and fixed downstream."
            report["rows_per_parent"] = experiment.contract.move_count
            report["state_len"] = experiment.contract.state_len
            report["classes"] = json.loads(
                (release.model.weights_dir / "manifest.json").read_text())["num_classes"]
        if args.folded_rows or args.delta_hash or args.typed_input:
            import subprocess
            from statistics import median
            # Keep all warmed depths and both devices' durations beside the
            # historical first-three-depth comparison.
            measured = []
            for d in completed_depths(a):
                key = str(d)
                if sum(r["depths"][key]["parents"] for r in a["ranks"].values()) == args.beam_width:
                    measured.append(dict(depth=d, seconds=[
                        [row["ranks"][str(rank)]["depths"][key]["seconds"] for rank in (0, 1)]
                        for row in (a, b)]))
            report["all_full"] = measured
            report["warmed_medians"] = [
                median(max(r["seconds"][arm]) for r in measured[1:]) for arm in (0, 1)]
            if not args.typed_input and shutil.which("cuobjdump"):
                dump = subprocess.run(["cuobjdump", "--dump-resource-usage", str(release.options.runner_path)],
                                       capture_output=True, text=True)
                if dump.returncode == 0:
                    report["compiled_folded"] = [part.splitlines()[:2] for part in dump.stdout.split("Function ")
                        if part and any(name in part.splitlines()[0] for name in
                                        ("folded_input", "stream2_hash_goal", "stream2_delta"))]
        if args.wire_only:
            from owner_evidence import paired_traffic
            report["wire"] = paired_traffic(a, b)
            report["trace"] = "32 vs 24 bytes. Same tiled partition and shared slots. Logical peer bytes."
        if args.frontier_only:
            report["trace"] = "Two vs one frontier, fixed birth placement, compact exchange and shared staging."
        report["status"] = "passed"
        print("OWNER_SUMMARY", json.dumps(performance), flush=True)
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(path, report)
        experiment.close()
        pynvml.nvmlShutdown()


if __name__ == "__main__":
    main()
