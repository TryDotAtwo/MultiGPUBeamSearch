"""One real torchrun group, one installed package, two different search contracts."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def short_source(contract):
    """A legal distance-two state, with neither a zero- nor a one-step solution."""
    target, moves = tuple(contract.center), contract.generators
    def apply(state, order):
        return tuple(state[i] for i in order)
    def undo(state, order):
        result = [None]*len(state)
        for i, source in enumerate(order):
            result[source] = state[i]
        return tuple(result)
    direct = {undo(target, g) for g in moves}
    for g in moves:
        for h in moves:
            start = undo(undo(target, h), g)
            if start != target and start not in direct:
                assert apply(apply(start, g), h) == target
                return start
    raise ValueError("This input has no distance-two probe")


def read_trace(log, rank):
    rows = {}
    for line in log.read_text(errors="replace").splitlines():
        if line.startswith("runtime_depth_start="):
            parts = dict(x.split("=") for x in line.split())
            rows[int(parts["runtime_depth_start"])] = dict(parents=int(parts["frontier_size"]))
        if line.startswith("owner_exchange_bytes "):
            parts = dict(x.split("=") for x in line.split()[1:])
            if int(parts.pop("rank")) != rank:
                raise ValueError("trace rank mismatch")
            rows[int(parts.pop("depth"))].update({key: int(value) for key, value in parts.items()})
        if line.startswith("runtime_depth_done="):
            parts = dict(x.split("=") for x in line.split())
            rows[int(parts["runtime_depth_done"])]["seconds"] = float(parts["depth_sec"])
    return list(rows.values())


def worker(request):
    import cayleypy as cp
    import multigpubeamsearch as beam
    from multigpubeamsearch import backend, _beam_runtime
    from multigpubeamsearch.contracts import GraphContract
    import torch
    from benchmark_owner import VramSampler, write_json

    data = json.loads(request.read_text())
    root = request.parent
    out = root / "test_results" / "owner"
    placement = beam.scheduler_rank()
    rank, world = placement.global_rank, placement.world_size
    ordinal = placement.cuda_ordinal(torch.cuda.device_count())
    if "site-packages" not in Path(beam.__file__).parts or _beam_runtime.CLUSTER_RANK_VERSION != 1:
        raise RuntimeError("The scheduled rank is not using the installed PyO3 wheel")
    graph = cp.CayleyGraph(cp.CayleyGraphDef.create(
        data["moves"], generator_names=data["names"], central_state=data["center"]),
        device="cpu", random_seed=42)
    model = beam.NativeEnsemble(tuple(beam.NativeModel(**row) for row in data["models"]),
                                tuple(data["coefficients"]))
    options = beam.NativeOptions(source_dir=root/"source", cutlass_dir=root/"cutlass",
        cache_dir=root/"cache-release", cluster_shared_dir=root/"scheduled",
        build_jobs=data["build_jobs"], timeout_seconds=data["timeout"])
    if GraphContract.from_graph(graph, data["center"]).graph_hash != data["graph_hash"]:
        raise ValueError("generator order changed on the scheduler rank")
    # Instrument builds only, without overriding any search control.
    original = backend.run_process
    compilation = {}
    def timed(command, **kw):
        started = time.monotonic()
        try:
            return original(command, **kw)
        finally:
            path = kw.get("log_path")
            if path and path.name.startswith("cmake-"):
                compilation[path.name] = time.monotonic() - started
    backend.run_process = timed
    for name, start, width, depth in data["calls"]:
        compilation.clear()
        with VramSampler([ordinal]) as sampler:
            begin = time.monotonic()
            result = beam.beam_search(graph, backend="auto", native_options=options,
                start_state=start, predictor=model, beam_width=width, max_steps=depth,
                use_child_scores=True, return_path=True)
            wall = time.monotonic() - begin
        m = result.native_metadata
        cluster = m["cluster"]
        actual = m["effective_beam_width"]
        plan = m["profile"]["native_plans"][rank]
        log = Path(cluster["rank_dir"])/"native.log"
        record = dict(rank=rank, local=placement.local_rank, world=world, cuda=ordinal,
                      gpu=torch.cuda.get_device_name(ordinal), supervisor=cluster["supervisor"],
                      width=actual, requested=width, status=m["status"], path=result.path,
                      replay=m["replay_valid"], state_identity=m["state_identity"],
                      model_hash=m["model_hash"], build_key=m["build"]["build_key"],
                      binary_sha256=m["build"]["binary_sha256"], cmake_seconds=dict(compilation),
                      backend=m["inference_backend"], plan=plan, vram=sampler.report(),
                      search_seconds=m["native_seconds"], wall_seconds=wall,
                      worker_seconds=m["elapsed_seconds"], depths=read_trace(log, rank))
        write_json(out/f"{name}-{rank}.json", record)
        if (cluster["supervisor"] != "rust" or not plan["native_cold_forwards"] or
                plan["native_control_width"] != actual or plan["native_control_batch"] != plan["B_MICRO"] or
                (width != "max" and actual != width) or
                (width == "max" and (not m["replay_valid"] or len(result.path) != 2))):
            raise ValueError("The installed dispatch did not execute its selected plan")


def collect(exp, calls, group, report):
    for name, _, width, _ in calls:
        rows = [json.loads((exp.output/f"{name}-{rank}.json").read_text()) for rank in group]
        entry = report.setdefault("calls", {})[name] = dict(ranks=rows)
        for key in ("width", "path", "status", "model_hash", "binary_sha256", "build_key"):
            if any(r[key] != rows[0][key] for r in rows[1:]):
                raise ValueError(f"homogeneous ranks disagree on {key}")
        if len({r["cuda"] for r in rows}) != len(group):
            raise ValueError("expected one distinct device per rank")
        for row in rows:
            if not any(d["parents"] for d in row["depths"]):
                raise ValueError("rank did not participate in expansion")
            report.setdefault("cmake_seconds", {}).update(row["cmake_seconds"])
        report["build_key"] = rows[0]["build_key"]
        report["binary_sha256"] = rows[0]["binary_sha256"]
        entry["width"] = rows[0]["width"]
        entry["wall_seconds"] = max(r["wall_seconds"] for r in rows)
        if width != "max":
            full = entry["full_layers"] = []
            for i, states in enumerate(zip(*(r["depths"] for r in rows))):
                if sum(item["parents"] for item in states) != width:
                    continue
                if sum(d["sent"] - d["received"] for d in states) or not all(d["parents"] for d in states):
                    raise ValueError("incomplete saturated exchange")
                full.append(dict(index=i, seconds=max(d["seconds"] for d in states),
                    **{key: sum(d[key] for d in states) for key in
                       ("candidate_tx","counts_tx","final_payload_tx","final_counts_tx")}))
            if not full:
                raise ValueError("This graph did not produce a complete saturated step")
        print("SCHEDULED", name, entry["width"], entry["wall_seconds"], flush=True)


def run(exp, args, report):
    from benchmark_owner import write_json
    from benchmark_history_transfer import RANKS
    exp.close()
    if args.graph != "cube" or not args.width or not args.depth:
        raise ValueError("expected the supplied trained model, positive control K and depth")
    # The same model must finish a saturated step and reconstruct a known
    # shortest path. The horizon for the second request must allow a
    # capacity decision beyond the fixed reference, even on early success.
    group = tuple(RANKS)
    calls = [("fixed", list(map(int, exp.start)), args.width, args.depth),
             ("max", list(short_source(exp.contract)), "max", args.depth + 1)]
    data = dict(calls=calls, graph_hash=exp.contract.graph_hash,
                moves=[list(m) for m in exp.contract.generators],
                names=list(exp.graph.definition.generator_names), center=list(exp.contract.center),
                models=[dict(weights_dir=str(m.weights_dir), graph_hash=m.graph_hash,
                             expected_artifact_hash=m.expected_artifact_hash, backend=m.backend)
                        for m in exp.predictor.models],
                coefficients=list(exp.predictor.coefficients),
                build_jobs=args.build_jobs, timeout=args.search_timeout)
    request = exp.root/"request.json"
    write_json(request, data)
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    report.update(scorer="trained Cube555 FP16 distance ensemble", group_size=len(group),
                  launch="one physical host, torchrun, installed PyO3", graph_hash=data["graph_hash"])
    write_json(exp.output/"report.json", report)
    begin = time.monotonic()
    try:
        subprocess.run([sys.executable, "-u", "-m", "torch.distributed.run", "--standalone",
            "--nproc-per-node", str(len(group)), "--max-restarts", "0",
            str(Path(__file__).resolve()), str(request)], cwd=exp.root, env=env,
            check=True, timeout=args.search_timeout)
        collect(exp, calls, group, report)
        report["status"] = "scheduled_and_replayed"
    finally:
        report["group_wall_seconds"] = time.monotonic() - begin
        for log in (exp.root/"scheduled").glob("**/rank-*/native.log"):
            shutil.copy2(log, exp.output/(log.parents[3].name+"-"+log.parent.name+".log"))
        # If a peer failed, preserve any completed calls in the early report.
        if "calls" not in report:
            report["completed"] = {f.stem: json.loads(f.read_text())
                for f in exp.output.glob("*-*.json") if f.stem.startswith(("fixed-", "max-"))}


if __name__ == "__main__":
    worker(Path(sys.argv[1]))
