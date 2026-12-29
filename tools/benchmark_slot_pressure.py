"""Isolate the Stream5 layout decision at an equal, synthetic byte limit."""

import re
import time

import numpy as np

from benchmark_capacity import full_step
from benchmark_history_transfer import ENTRY, RANKS
from benchmark_native_admission import native_inputs
from benchmark_owner import write_json


def _compare(root, contract, steps):
    # Depth d histories are stored by target rank, not by hash owner. Matching
    # parent, move and placement through d implies the same ordered state list
    # by induction from this single shared root, without a debug binary.
    traces = {}
    for mode, result in steps.items():
        for r in RANKS:
            log = result["directory"] / "workers/native/attempt_0" / str(r) / "stdout.log"
            depths = re.findall(r"runtime_depth_start=(\d+) frontier_size=(\d+)",
                                log.read_text(errors="replace"))
            worker = result["step"]["ranks"][r]
            if [int(d) for d, _ in depths] != list(range(worker["depth"] + 1)):
                raise ValueError("Incomplete parent trace")
            traces[mode, r] = [int(n) for _, n in depths] + [worker["next_frontier_size"]]
    counts = [traces["private", r] for r in RANKS]
    if ([t[0] for t in counts] != [1, 0] or len(counts[0]) != len(counts[1]) or
            any(traces["auto", r] != counts[r] for r in RANKS)):
        raise ValueError("Rank or depth dimensions differ")
    checked = remote = 0
    for d in range(len(counts[0]) - 1):
        parents = np.array([t[d] for t in counts], dtype=np.uint64)
        for r in RANKS:
            n = counts[r][d + 1]
            arrays = []
            for mode in ("private", "auto"):
                entry = root / f"history-{mode}/rank-{r}/depth_{d}.candidate_meta.bin"
                if entry.stat().st_size != n * ENTRY.itemsize:
                    raise ValueError(f"Invalid history length at {d=} {r=} {mode=}")
                arrays.append(np.fromfile(entry, dtype=ENTRY))
            a, b = arrays
            if len(a) != n or not np.array_equal(a.view(np.uint8), b.view(np.uint8)):
                raise ValueError(f"Ordered history changed at {d=} {r=}")
            route = a["route"]
            source, owner = route >> 16, (route >> 8) & 255
            if (np.any(a["pad"]) or np.any((route & 255) >= contract.move_count) or
                    np.any(source >= len(RANKS)) or np.any(owner >= len(RANKS)) or
                    np.any(a["parent"] >= parents[source])):
                raise ValueError(f"Invalid move, rank or parent at {d=} {r=}")
            checked += n
            remote += int(np.count_nonzero(source != r))
    return dict(ordered_records=checked, remote_parents=remote, layers=len(counts[0]) - 1)


def run_slot_pressure(exp, prepared, report, path):
    from multigpubeamsearch.maximum_beam import capacity_environment
    from multigpubeamsearch.plan_session import NativePlanSession

    work, runner, environment = native_inputs(exp, prepared, exp.contract)
    env = environment(RANKS)
    env.update(capacity_environment(), BEAM_SOLVE_BUCKET_MODE="0", BEAM_HISTORY_MODE="disk",
               BEAM_RUNTIME_CONFIG_MODE="auto")
    # The fixed-flush isolation fixture in runtime_arithmetic_tests.cpp. Keep
    # all sort lanes live and freeze the shard/tie order. B is in parents,
    # whereas the native Hamming CLI takes child rows.
    width, batch = 16384, 256
    params = dict(BEAM_B_MICRO=str(batch * exp.contract.move_count),
                  BEAM_STREAM3_RING_SLOTS="2", BEAM_SHARD_COUNT="8",
                  BEAM_STREAM4_BATCH_CANDIDATES="262144", BEAM_STREAM4_ACTIVE_SORT_SLOTS="8")
    pressure = report["slot_pressure"] = dict(requested_width=width, synthetic_budget=True)
    plans = {}
    with NativePlanSession(runner, env, len(RANKS), work / "pressure",
                           deadline=time.monotonic() + exp.args.search_timeout) as session:
        base = session.admit(width, dict(params, BEAM_RING_COUNT="1"))
        if any(p["STREAM5_SHARED_SLOT"] or p["RING_COUNT"] != 1 for p in base):
            raise ValueError("No private baseline")
        free = min(p["gpu_budget_bytes"] + p["gpu_headroom_bytes"] for p in base)
        bound = max(p["estimated_required_device_bytes"] for p in base)
        pressure.update(physical_planning_free=free, common_device_budget=bound)
        fixed = dict(params, BEAM_GPU_HEADROOM_BYTES=str(free - bound))
        # Exercise actual allocation and graph upload on both ranks. Explicit
        # private is a control. The other query leaves exchange selection free.
        for mode in ("private", "auto"):
            request = dict(fixed, BEAM_STREAM5_SHARED_SLOT="0") if mode == "private" else fixed
            rows = plans[mode] = session._query(width, request, measure=True)
            keys = ("LOCAL_RANK", "B_MICRO", "SHARD_COUNT", "RING_COUNT", "preferred_ring_count",
                    "STREAM5_SHARED_SLOT", "STREAM4_ACTIVE_SORT_SLOTS", "STREAM3_RING_SLOTS",
                    "estimated_required_device_bytes", "gpu_budget_bytes", "startup_overhead_bytes")
            pressure[mode] = dict(plans=[{k: p[k] for k in keys} for p in rows])
            write_json(path, report)
            expected = dict(B_MICRO=batch, GLOBAL_BEAM_WIDTH_EFFECTIVE=width, SHARD_COUNT=8,
                            STREAM4_BATCH_CANDIDATES=262144, STREAM4_ACTIVE_SORT_SLOTS=8,
                            STREAM3_RING_SLOTS=2, preferred_ring_count=2, gpu_budget_bytes=bound,
                            RING_COUNT=1 if mode == "private" else 2,
                            STREAM5_SHARED_SLOT=int(mode == "auto"))
            if any(p["startup_overhead_bytes"] > free - bound or
                   any(p[k] != v for k, v in expected.items()) for p in rows):
                raise ValueError(f"Unexpected equal-budget {mode} plan")
    steps = {}
    for mode, rows in plans.items():
        # Free bytes can differ after restarting the ranks. Pin exactly the
        # negotiated geometry here, without repeating the artificial haircut.
        profile = dict(params, BEAM_RING_COUNT=str(rows[0]["RING_COUNT"]),
                       BEAM_STREAM5_SHARED_SLOT=str(rows[0]["STREAM5_SHARED_SLOT"]))
        directory = exp.output / mode
        directory.mkdir()
        result = dict(effective_beam=width, plans=rows, profile=profile)
        step = full_step(exp, {"runner": str(runner)}, result, env, directory)
        pressure[mode]["step"] = step
        steps[mode] = dict(step=step, directory=directory)
        write_json(path, report)
    pressure["identity"] = _compare(exp.root, exp.contract, steps)
    print("SESSION_PRESSURE", bound, pressure["identity"], flush=True)
