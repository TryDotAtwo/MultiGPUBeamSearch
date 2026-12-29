"""Paired ordinal storage at identical K, model, solver and tie geometry."""

import math
import re
import subprocess
import uuid

from benchmark_history_transfer import RANKS, replay_contract
from benchmark_native_admission import _check, launch_search, native_inputs
from benchmark_owner import native_test_build, write_json


def read_ordinal(log, timing, single):
    text = log.read_text(errors="replace")
    fields = dict(re.findall(r"^(\w+)=(\d+)$", text, re.M))
    if fields.get("single_frontier") != str(int(single)) or fields.get("final_birth_placement") != "0":
        raise ValueError("runner changed storage or placement")
    counters = dict(prepass=0, credits=0, tail=0, staged=0)
    for line in text.splitlines():
        kind = line.partition(" ")[0]
        if kind not in ("ordinal_reuse", "history_finalize", "history_d2h", "owner_exchange_bytes"):
            continue
        row = dict(token.split("=", 1) for token in line.split()[1:])
        layer = timing[int(row["depth"])]
        if kind == "ordinal_reuse":
            for field in counters:
                counters[field] += int(row[field])
                layer[field] = int(row[field])
        elif kind == "owner_exchange_bytes":
            layer["payload"] = int(row["final_payload_tx"])
            layer["control"] = int(row["final_counts_tx"])
        else:
            ms = float(row["ms"])
            if not math.isfinite(ms) or ms < 0 or kind in layer:
                raise ValueError("invalid finalization measurement")
            layer[kind] = ms
    if any(not {"history_finalize", "history_d2h", "payload"} <= t.keys() for t in timing.values()):
        raise ValueError("incomplete finalization or history timing")
    if bool(counters["prepass"]) != single:
        raise ValueError("did not exercise the expected parent retirement path")
    return dict(single=single, packet_capacity=int(fields.get("ordinal_packet_capacity", 0)), **counters)


def check_ordinal(exp, prepared, report, path):
    build = native_test_build(prepared)
    target = "ordinal_exchange_cuda_test"
    subprocess.run(["cmake", "--build", str(build), "--target", target,
                    "--parallel", str(exp.args.build_jobs)], check=True)
    test = subprocess.run([str(build / target)], cwd=exp.root, text=True,
                          stdout=subprocess.PIPE, timeout=exp.args.search_timeout, check=True)
    match = re.search(r"^ordinal devices=(\d+) states=(\d+) staged=(\d+)$", test.stdout, re.M)
    if not match:
        raise ValueError("device fixture did not reach the end")
    report["cycle"] = dict(zip(("devices", "states", "staged"), map(int, match.groups())))
    write_json(path, report)
    contract = replay_contract(exp.contract)
    work, runner, environment = native_inputs(exp, prepared, contract)
    env = environment(RANKS)
    # Cover the staged history path. The large pair uses direct compact history.
    env.update(BEAM_SINGLE_FRONTIER="1", BEAM_FINAL_BIRTH_PLACEMENT="0", BEAM_DIRECT_HISTORY="0",
               BEAM_SOLVE_BUCKET_MODE="1", BEAM_SOLVE_BUCKET_EXTRA_DEPTHS="0",
               BEAM_SOLVE_BUCKET_MAX_SOLUTIONS="0", BEAM_SOLVE_BUCKET_RESULT_TSV="collected-solutions.tsv")
    logs = launch_search(exp, runner, work, env, len(RANKS), uuid.uuid4().hex, 3, "max")
    item = report["rotation"] = {}
    _check(exp, contract, logs, "max", item)
    for log in logs:
        output = log.read_text(errors="replace").splitlines()
        if not {"single_frontier=1", "final_birth_placement=0"} <= set(output):
            raise ValueError("missing ordinal deployment on the rotation graph")
    report["status"] = "replayed"


def paired(exp, prepared, report, path):
    from benchmark_final_storage import run_storage

    runs = report["runs"] = []
    for single in (False, True):
        row = {"single": single}
        runs.append(row)
        write_json(path, report)
        run_storage(exp, prepared, row, exp.output / f"storage-{int(single)}.json", single=single)
        write_json(path, report)
    baseline, reuse = runs
    if baseline["ordered"] != reuse["ordered"]:
        first = next((i for i, (a, b) in enumerate(zip(
            baseline["ordered"]["layers"], reuse["ordered"]["layers"])) if a != b), None)
        raise ValueError(f"ordinal ancestry changed, first differing layer {first}")
    if (baseline["full_depths"] != reuse["full_depths"] or
            any(a["layout"] != b["layout"] or a["rows"] != b["rows"]
                for a, b in zip(baseline["ranks"], reuse["ranks"]))):
        raise ValueError("compared executions used different geometries")
    report["ordered"] = reuse.pop("ordered")
    baseline.pop("ordered")
    report["status"] = "equal_ordered_history"
