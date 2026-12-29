"""Compare paged and complete goal capture on the prepared rotation runner."""

from itertools import product
import re
import uuid

from benchmark_history_transfer import RANKS, replay_contract
from benchmark_native_admission import launch_search, native_inputs
from benchmark_owner import write_json
from owner_evidence import replay


def run_solution_pages(exp, prepared, report, path):
    """Hold the runner and search fixed within each capacity comparison."""
    contract = replay_contract(exp.contract)
    m = contract.move_count
    if m != 3:
        raise ValueError("Use the three-move LRX build for a 2+1 split across ranks")
    work, runner, environment = native_inputs(exp, prepared, contract)
    calls = report["solution_page_calls"] = []

    # Start at +1 with moves +1,+3,+5 modulo 8. At most four states
    # have the parity of a given layer. First mode uses one job per
    # occupied rank so early termination cannot skip a later job.
    width = m + 1
    words = {word for word in product(range(m), repeat=3)
             if (1 + sum(2 * i + 1 for i in word)) % (2 * width) == 0}
    for devices, radius in ((RANKS[:1], 1), (RANKS, 0)):
        world = len(devices)
        depth = 3 - radius
        # Radius one finds each successful two-move prefix with its unique
        # suffix. Direct search deduplicates those prefixes first, leaving
        # one parent per finishing move. These totals bound every rank.
        total = len(words) if radius else m
        expected_hits = []
        collected = set()
        for mode in ("collect", "first"):
            # Exercise multiple recovery pages without changing the set
            # of active parents under first-mode early termination.
            split = mode == "collect" and world == 1
            batch = 1 if split else (width + world - 1) // world
            # First and collect use different cross-rank tie orders.
            control = None
            for capacity in (total, 1):
                row = dict(world_size=world, mode=mode, capacity=capacity,
                           touch_radius=radius, width=width, status="launch_failed")
                calls.append(row)
                env = environment(devices)
                if split:
                    env["BEAM_STREAM3_RING_SLOTS"] = "1"
                if world > 1:
                    env.update(BEAM_FINAL_BIRTH_PLACEMENT="1", BEAM_SINGLE_FRONTIER="1")
                env.update(BEAM_B_MICRO=str(batch * m), BEAM_SOLVED_RESULT_CAPACITY=str(capacity),
                           BEAM_SOLVED_NEIGHBORHOOD_RADIUS=str(radius),
                           BEAM_SOLVE_BUCKET_MODE=str(int(mode == "collect")),
                           BEAM_SOLVE_BUCKET_EXTRA_DEPTHS="0", BEAM_SOLVE_BUCKET_MAX_SOLUTIONS="0",
                           BEAM_SOLVE_BUCKET_RESULT_TSV="collected-solutions.tsv")
                try:
                    logs = launch_search(exp, runner, work, env, world, uuid.uuid4().hex, depth, width)
                    row["status"] = "validation_failed"
                    terminal, actual_width, meta = exp.backend.parse_terminal(logs[0], contract, max_steps=3)
                    solutions = meta.get("collected_solutions", [])
                    paths = [tuple(s["path"]) for s in solutions]
                    if actual_width != width or terminal is None:
                        raise ValueError("Missing solution or changed rotation width")
                    for moves in [terminal, *paths]:
                        if moves not in words or not replay(contract.start, list(contract.center),
                                                            contract.generators, moves):
                            raise ValueError("Invalid rotation solution replay")
                    if mode == "collect":
                        owners = [s["owner_rank"] for s in solutions]
                        counts = [owners.count(rank) for rank in range(world)]
                        complete = set(paths) == words if radius else sorted(p[-1] for p in paths) == list(range(m))
                        if (not complete or sorted(counts) != ([total] if radius else [1, 2])
                                or any(s["solved_depth"] != depth or s["touch_depth"] != radius for s in solutions)):
                            raise ValueError("Incomplete rotation solutions or unexpected rank ownership")
                        if capacity == total:
                            expected_hits, collected = counts, set(paths)
                    elif "collected_solutions" in meta or terminal not in collected:
                        raise ValueError("First mode must emit one of the control's solutions")

                    recovered = row["recovery_hits_by_rank"] = []
                    row["recovery_pages_by_rank"] = []
                    for rank, log in enumerate(logs):
                        text = log.read_text(encoding="utf-8", errors="replace")
                        fields = dict(re.findall(r"^(\w+)=(\d+)$", text, re.M))
                        for key, value in (("LOCAL_RANK", rank), ("WORLD_SIZE", world), ("B_MICRO", batch),
                                           ("SOLVED_RESULT_CAPACITY", capacity), ("solved_neighborhood_radius", radius)):
                            if fields.get(key) != str(value):
                                raise ValueError(f"Unexpected {key} on rank {rank}")
                        if rank == 0 and mode == "first" and f"found_depth={depth} touch_depth={radius} " not in text:
                            raise ValueError("First mode changed the solved prefix or suffix depth")
                        events = re.findall(r"^solved_recovery=1 depth_index=(\d+) rank=(\d+) hits=(\d+)\b",
                                            text, re.M)
                        spans = re.findall(r"^solved_recovery=1 .*? parents=(\d+) page_parents=(\d+)$",
                                           text, re.M)
                        pages = sum((int(n) + int(step) - 1) // int(step) for n, step in spans)
                        row["recovery_pages_by_rank"].append(pages)
                        if len(spans) != len(events) or (split and capacity == 1 and pages != m):
                            raise ValueError(f"Unexpected recovered page count {pages}")
                        hits = expected_hits[rank]
                        expected = [(depth - 1, rank, hits)] if hits > capacity else []
                        recovered.append(sum(int(hit) for _, _, hit in events))
                        if [tuple(map(int, event)) for event in events] != expected:
                            raise ValueError(f"Recovery mismatch on rank {rank}: {events} vs {expected}")
                    row.update(terminal=list(terminal), ordered_solutions=solutions, hits_by_rank=expected_hits,
                               replayed=len(paths) or 1, native_seconds=meta["native_seconds"])
                    if capacity == total:
                        control = terminal, solutions
                    elif (terminal, solutions) != control:
                        raise ValueError("Paging changed the winner, ordered paths, depths or owners")
                    row["status"] = "passed"
                finally:
                    write_json(path, report)
    report["status"] = "solution_pages"
