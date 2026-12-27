"""Check both MLP calibration protocols without changing production dispatch."""
from dataclasses import replace
import json
from pathlib import Path
import time


def compare_process_lifetime(exp, prepared, args, report):
    from multigpubeamsearch.autotune import tune_inference
    from multigpubeamsearch.models import prepare_model
    from multigpubeamsearch.backend import PreparedRuntime, child_environment
    from multigpubeamsearch.calibration_session import EnsembleProbePool

    root = exp.root / "lifetime"
    root.mkdir()
    build = prepared.options.runner_path.parent
    meta = json.loads((build / "native-build.json").read_text())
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


def check_prepared_eager(exp, prepared, report):
    """Use the eager binary exported by prepare_native and the same input producer."""
    from multigpubeamsearch.autotune import graph_samples
    from multigpubeamsearch.backend import child_environment
    from multigpubeamsearch.calibration_session import EnsembleProbePool

    root = exp.root / "eager-lifetime"
    root.mkdir()
    build = prepared.options.runner_path.parent
    meta = json.loads((build / "native-build.json").read_text())
    if (meta["calibration_binary_name"] != "stream1_libtorch_mlp_benchmark"
            or meta["calibration_protocol"] != "json-session-v1"):
        raise ValueError("Wrong prepared eager executable")
    helper = build / meta["calibration_binary_name"]
    (root / "calibration.json").write_text(json.dumps(dict(
        weights_dir=str(prepared.model.weights_dir),
        calibration_states=graph_samples(exp.contract),
        generators=[list(g) for g in exp.contract.generators])))
    devices=prepared.options.devices
    env=child_environment(devices,root)
    hi=prepared.options.calibration_max_batch
    deadline=time.monotonic()+prepared.options.calibration_seconds
    pool=EnsembleProbePool(helper,root,hi,hi,len(devices),env,root,deadline)
    def emitted(batch):
        parts = [(root / f"keys-{device}-{batch}.bin").read_bytes()
                 for device in range(len(devices))]
        if any(len(row)!=batch*exp.contract.move_count*4 for row in parts):
            raise RuntimeError("Incomplete integer key evidence")
        return b"".join(parts)
    samples=[]
    first=None
    try:
        # One warp's worth of rows is the bounded eager reference batch.
        lo=min(32,hi)
        for batch in (lo, hi, lo):
            rows,err=pool.measure(batch,hi,deadline)
            if err or len(rows)!=len(devices):
                raise RuntimeError(f"Incomplete eager observation {err}")
            keys=emitted(batch)
            for device in range(len(devices)):
                (root / f"keys-{device}-{batch}.bin").unlink()
            if batch==lo:
                if first is None:
                    first=keys
                elif keys!=first:
                    raise RuntimeError("Eager keys changed after workspace regrowth")
            samples.append(dict(batch=batch,peak=[r["torch_reserved_peak_bytes"] for r in rows],
                max_error=max(r["batch_invariance_max_key_error"] for r in rows)))
    finally:
        pool.close()
    if pool.starts!=len(devices):
        raise RuntimeError("Eager worker restarted")
    report.update(eager=samples,eager_starts=pool.starts,eager_identical_keys=len(first)//4)
    print("EAGER_SESSION",json.dumps(samples),flush=True)
