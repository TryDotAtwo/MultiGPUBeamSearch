"""Verify the deployed eager path and action bound on inverse generators."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import time

import cayleypy as cp
import pynvml
from benchmark_mlp_lifetime import check_prepared_eager
from benchmark_owner import Experiment, write_json
from multigpubeamsearch.contracts import GraphContract
from multigpubeamsearch.results import resolve_move_path
from owner_evidence import replay


def check(exp, args, report):
    # Two coprime, odd cycles. At depth d the possible exponents are
    # -d,-d+2,...,d. Every one is distinct until they wrap modulo the order.
    lengths=(59,61)
    order=math.lcm(*lengths)
    center=list(range(sum(lengths)))
    def advance(amount):
        result=[]
        for size in lengths:
            first=len(result)
            result.extend(first+(k+amount)%size for k in range(size))
        return result
    exp.graph=cp.CayleyGraph(cp.CayleyGraphDef.create(
        [advance(1),advance(-1)],generator_names=["forward","backward"],
        central_state=center),device="cpu",random_seed=42)
    exp.start=advance(5)
    exp.contract=GraphContract.from_graph(exp.graph,exp.start)
    expected=min(order,args.depth+1)
    report.update(expected=expected,action_order=order)
    opts=exp.beam.NativeOptions(
        source_dir=exp.root/"source",cutlass_dir=exp.root/"cutlass",
        cache_dir=exp.root/"cache-eager",devices=(0,1),inference_backend="libtorch",
        build_jobs=args.build_jobs,timeout_seconds=args.search_timeout,
        single_frontier=True,final_birth_placement=True)
    prepared=exp.beam.prepare_native(exp.graph,predictor=None,native_options=opts)
    report.update(prepare_seconds=prepared.preparation_seconds)
    os.environ["MGB_CAPTURE_PROBE_KEYS"]="1"
    try:
        check_prepared_eager(exp,prepared,report)
    finally:
        del os.environ["MGB_CAPTURE_PROBE_KEYS"]
    write_json(exp.output/"report.json",dict(report,status="eager_complete"))
    t=time.monotonic()
    result=exp.beam.beam_search(exp.graph,native_options=prepared.options,start_state=exp.start,
        predictor=prepared.model,beam_width="max",max_steps=args.depth,
        beam_mode="simple",use_child_scores=True,return_path=True)
    report["wall_seconds"]=time.monotonic()-t
    meta=result.native_metadata
    profile=meta["profile"]
    cap=profile["maximum_beam"]
    inf=profile["inference_calibration"]
    width=cap["effective_beam"]
    report.update(calibration_seconds=profile["calibration_total_wall_seconds"],width=width,
        admission_seconds=cap["wall_seconds"],probes=cap["probes"],domain=cap.get("layer_domain"),
        global_optimum_proven=cap.get("global_optimum_proven"),batch=inf["parent_batch"],
        starts=inf.get("probe_process_starts"),observed_full_layers=cap.get("observed_full_layers",0),
        search_status=meta["status"],solved=bool(result.path_found))
    if not meta["worker_logs_complete"] or meta["devices"]!=[0,1]:
        raise RuntimeError("Missing eager worker evidence")
    geometry={}
    for name in meta["worker_streams"]:
        path=Path(name)
        if path.name!="stdout.log":
            continue
        rank=int(path.parent.name)
        shutil.copy2(path,exp.output/f"rank-{rank}.log")
        fields={k:int(v) for k,v in re.findall(r"^(\w+)=(\d+)$",path.read_text(errors="replace"),re.M)}
        if fields["LOCAL_RANK"]!=rank or fields["WORLD_SIZE"]!=2 or fields["GLOBAL_BEAM_WIDTH_EFFECTIVE"]!=width:
            raise RuntimeError("Rank or width mismatch")
        geometry[rank]={k:fields[k] for k in ("B_MICRO","SHARD_COUNT","STREAM3_RING_SLOTS","RING_COUNT")}
    report["ranks"]=geometry
    if set(geometry)!={0,1} or geometry[0]!=geometry[1]:
        raise RuntimeError("Disagreeing geometry")
    g=geometry[0]
    rounds=math.ceil(math.ceil(width/2)/(g["B_MICRO"]*g["STREAM3_RING_SLOTS"]))
    report["live_rounds"]=rounds
    if result.path_found:
        moves=list(resolve_move_path(exp.graph,result.path))
        report.update(path_length=len(moves),replay=replay(exp.start,center,exp.contract.generators,moves))
    if not report.get("replay") or width!=expected or cap["probes"]!=1 or g["RING_COUNT"]>rounds:
        raise RuntimeError("Incorrect eager path, graph bound or ring allocation")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--depth",type=int,required=True)
    p.add_argument("--search-timeout",type=int,required=True)
    p.add_argument("--build-jobs",type=int,default=4)
    args=p.parse_args()
    args.hamming=True
    pynvml.nvmlInit()
    exp=Experiment(args.root.resolve(),args)
    report=dict(status="running",source_sha=os.environ["SOURCE_SHA"],graph="inverse shifts on cycles 59 and 61",
                scorer="Hamming",backend="libtorch",depth=args.depth)
    try:
        check(exp,args,report)
        report["status"]="passed"
    except Exception as exc:
        report.update(status="failed",error=f"{type(exc).__name__}: {exc}"[:500])
        raise
    finally:
        write_json(exp.output/"report.json",report)
        exp.close()
        pynvml.nvmlShutdown()


if __name__=="__main__":
    main()
