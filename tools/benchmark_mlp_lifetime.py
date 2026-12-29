"""Check both MLP calibration protocols without changing production dispatch."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import time

from benchmark_owner import native_test_build


def compare_process_lifetime(exp, prepared, args, report):
    from multigpubeamsearch.autotune import tune_inference
    from multigpubeamsearch.models import prepare_model
    from multigpubeamsearch.backend import PreparedRuntime, child_environment
    from multigpubeamsearch.calibration_session import EnsembleProbePool

    root = exp.root / "lifetime"
    root.mkdir()
    meta = json.loads((prepared.options.runner_path.parent / "native-build.json").read_text())
    if meta["calibration_protocol"] != "json-session-v1":
        raise RuntimeError("New build did not expose persistent inference")
    live = []
    for path in prepared.options.cache_dir.rglob("inference-selection.json"):
        obs = json.loads(path.read_text())
        if not obs.get("probe_reuse") and obs.get("probe_process_starts"):
            live.append((path, obs))
    if not live:
        raise RuntimeError("No live sweep to compare")
    path, primary = min(live, key=lambda pair: pair[1]["signature"]["requested_beam_width"])
    device_ids = tuple(primary["signature"]["device_indices"])
    env = child_environment(device_ids, root)
    # The same immutable helper has a one-shot CLI. Change only the caller's
    # choice of transport, with a fresh cache, outside the primary clock.
    control = PreparedRuntime(prepared.options.runner_path,
        dict(meta,calibration_protocol="oneshot"), tuple(meta["cuda_architectures"]))
    opts = replace(prepared.options,cache_dir=root/"control-cache")
    # prepare_native exposes a public NativeModel descriptor. The internal
    # tuner consumes the same validated snapshot type as ordinary search.
    snapshot = prepare_model(prepared.model, exp.contract, opts, root)
    one = tune_inference(exp.contract, snapshot, control, opts, device_ids,
        primary["signature"]["requested_beam_width"], root, env)
    def summary(data):
        rows=data["records"]
        return dict(probes=data["probe_process_starts"], seconds=data["calibration_wall_seconds"],
            batches=[r["batch"] for r in rows if r["device"]==0], winner=data["parent_batch"],
            max_error=max(r["backbone_oracle_max_key_error"] for r in rows),
            complete=not data["rejected"] and all(r["correctness_passed"] and not r["numeric_error"] for r in rows))
    def normalized(signature):
        return {k:v for k,v in signature.items() if k!="probe_protocol"}
    original, session = summary(one), summary(primary)
    matched=(original["batches"]==session["batches"] and
             normalized(one["signature"])==normalized(primary["signature"]))
    result=dict(oneshot=original, session=session, matched=matched,
                same_winner=original["winner"]==session["winner"])
    report["process_comparison"]=result
    def emitted(directory, batch):
        parts = [(directory / f"keys-{device}-{batch}.bin").read_bytes()
                 for device in range(len(device_ids))]
        if any(len(row)!=batch*exp.contract.move_count*4 for row in parts):
            raise RuntimeError("Incomplete integer key evidence")
        return b"".join(parts)

    common = sorted(set(original["batches"]) & set(session["batches"]))
    compared = 0
    primary_inputs = path.parent / "inputs"
    for size in common:
        a = emitted(root / "calibration" / "inputs", size)
        b = emitted(primary_inputs, size)
        if a != b:
            raise RuntimeError(f"Process lifetime changed score keys at batch {size}")
        compared += len(b)//4
    if not compared:
        raise RuntimeError("No comparable emitted MLP keys")
    result.update(common_batches=common,identical_keys=compared)
    print("PROCESS_TIME",json.dumps(result),flush=True)
    if not session["complete"] or session["probes"]!=len(device_ids):
        raise RuntimeError("Missing complete persistent cohort")

    # The independent eager implementation shares the session protocol.
    # Reuse the same CMake configuration. Exercise growth then shrinkage
    # to expose stale state and high-water measurements between requests.
    build = native_test_build(prepared)
    helper = build / "stream1_libtorch_mlp_benchmark"
    t=time.monotonic()
    subprocess.run(["cmake","--build",str(build),"--target",helper.name,
                    "--parallel",str(args.build_jobs)],check=True,timeout=opts.build_timeout_seconds)
    result["eager_build_seconds"]=time.monotonic()-t
    lo,hi=min(session["batches"]),max(session["batches"])
    counts=[lo,hi,lo]
    samples=[]
    parents=primary["signature"]["probe_parents"]
    deadline=time.monotonic()+opts.calibration_seconds
    pool=EnsembleProbePool(helper,primary_inputs,hi,parents,len(device_ids),env,root,deadline)
    first = None
    try:
        for batch in counts:
            rows,err=pool.measure(batch,parents,deadline)
            if err or len(rows)!=len(device_ids):
                raise RuntimeError("Incomplete eager observation")
            if batch==lo:
                keys=emitted(primary_inputs,batch)
                if first is None:
                    first=keys
                elif keys!=first:
                    raise RuntimeError("Eager keys changed after workspace regrowth")
            samples.append(dict(batch=batch,peak=[r["torch_reserved_peak_bytes"] for r in rows],
                **(dict(repeat_max_error=max(r["repeat_max_key_error"] for r in rows))
                   if "repeat_max_key_error" in rows[0] else
                   dict(max_error=max(r["batch_invariance_max_key_error"] for r in rows)))))
    finally:
        pool.close()
    result.update(eager=samples,eager_starts=pool.starts,eager_identical_keys=len(first)//4)
    print("EAGER_SESSION",json.dumps(samples),flush=True)
