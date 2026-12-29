"""Observe a cold and a reused local public call with the same trained scorer."""
from __future__ import annotations

import time
from unittest.mock import patch


def run(exp, args, report):
    from benchmark_history_transfer import RANKS
    from benchmark_owner import VramSampler, write_json
    from multigpubeamsearch.inference_admission import matches_probe_work
    from multigpubeamsearch.inference_observations import valid_readings

    exp.close()  # Restore ordinary env, flags and target selection.
    if not args.width or args.width < 1 or args.depth < 1 or args.graph != "cube":
        raise ValueError("Expected the supplied trained model, K and horizon")
    group = tuple(RANKS)
    options = exp.beam.NativeOptions(
        source_dir=exp.root / "source", cutlass_dir=exp.root / "cutlass",
        cache_dir=exp.root / "cache-release", devices=group,
        build_jobs=args.build_jobs, timeout_seconds=args.search_timeout)
    report.update(scorer="trained Cube555 FP16 distance ensemble", group_size=len(group),
                  launch="local source adapter, automatic backend", calls={},
                  graph_hash=exp.contract.graph_hash, cmake_seconds={})
    execute = exp.backend.run_process

    def timed(cmd, **kw):
        path = kw.get("log_path")
        before = time.monotonic()
        try:
            return execute(cmd, **kw)
        finally:
            if path and path.name.startswith("cmake-"):
                compilation[path.name] = time.monotonic() - before

    for label in ("first", "reuse"):
        compilation = {}
        with VramSampler(group) as sampler, patch.object(exp.backend, "run_process", timed):
            start = time.monotonic()
            result = exp.beam.beam_search(exp.graph, predictor=exp.predictor, backend="auto",
                native_options=options, beam_width=args.width, max_steps=args.depth,
                start_state=exp.start, use_child_scores=True, return_path=True)
            elapsed = time.monotonic() - start
        m = result.native_metadata
        profile = m["profile"]
        search = profile["inference_calibration"]
        sig = search["signature"]
        batch = search["parent_batch"]
        records = [r for r in search["records"] if r["batch"] == batch]
        choice = profile.get("inference_exploration", {})
        keep = ("device", "batch", "parents", "key_protocol", "executor", "readout",
                "sample_protocol", "repeats", "seconds", "readout_oracle_max_key_error")
        report["cmake_seconds"].update(compilation)
        report.update(build_key=m["build"]["build_key"], binary_sha256=m["build"]["binary_sha256"])
        report["calls"][label] = dict(
            width=m["effective_beam_width"], status=m["status"], path=result.path,
            replay=m["replay_valid"], wall_seconds=elapsed, cmake_seconds=compilation,
            model_hash=m["model_artifact_hash"], binary_sha256=report["binary_sha256"],
            vram=sampler.report(), state_identity=m.get("state_identity"), devices=m["devices"],
            batch=batch, cache_hit=search.get("cache_hit"), control=choice.get("control"),
            decisions=choice.get("decisions"), admission=search["inference_admission"]["plans"],
            calibration_seconds=profile["calibration_total_wall_seconds"],
            full_layers=profile["observed_saturated_depths"], actual=m["execution_parameters"],
            observations=[{k:r[k] for k in keep if k in r} for r in records])
        write_json(exp.output / "report.json", report)
        if (m["effective_beam_width"] != args.width or not m["worker_logs_complete"] or
                m["devices"] != list(group) or not profile["observed_saturated_depths"] or
                sig.get("inference_key_protocol") != "scorer-keys-v1" or
                sig.get("inference_sample_protocol") != "observed-range-v1" or
                sorted(r["device"] for r in records) != list(range(len(group))) or
                not matches_probe_work(sig, batch, records) or not all(map(valid_readings, records))):
            raise ValueError("The measured workload or scorer differs from the selected plan")
        print("TRAINED", label, batch, elapsed, search.get("cache_hit"), flush=True)
    first, second = report["calls"].values()
    for key in ("model_hash", "binary_sha256", "width", "path", "status", "replay"):
        if first[key] != second[key]:
            raise ValueError(f"changed {key} on the same trained request")
    report["status"] = "trained_local_complete"
