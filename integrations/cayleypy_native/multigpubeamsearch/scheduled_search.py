"""One CayleyPy call by all scheduler ranks, with one global native beam."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
from itertools import count
import json
import math
import os
from pathlib import Path
import time

from .cluster import SUPERVISOR_POLL, launch_identity, run_cluster_rank, scheduler_rank
from .errors import NativeBackendError, NativeUnavailable
from .options import NativeOutcome


# All ranks execute the same ordered public calls. A restarted job has a
# different attempt. Reusing a claimed rank directory must fail closed.
_calls = {}


def supervisor_engine(session):
    if session is not None:
        return session._engine
    from .rust_control import extension
    try:
        return "rust" if getattr(extension(), "CLUSTER_RANK_VERSION", None) == 1 else "python"
    except NativeUnavailable:
        return "python"


class ScheduledSearch:
    def __init__(self, options, engine):
        self.rank = scheduler_rank()
        self.world = self.rank.world_size
        self.engine = engine
        job, attempt = launch_identity(os.environ, options.cluster_run_id)
        key = options.cluster_shared_dir, job, attempt, self.rank.global_rank
        serial = next(_calls.setdefault(key, count()))
        self.shared = options.cluster_shared_dir / job / f"call-{serial}"
        self.root = self.shared / "search" / f"attempt-{attempt}"
        self.failed = self.root / "FAILED"
        self.slot = self.root / f"adapter-{self.rank.global_rank}"
        self.slot.mkdir(exist_ok=False, parents=True)
        self.deadline = time.monotonic() + options.build_timeout_seconds + options.timeout_seconds

    def __enter__(self):
        return self

    def __exit__(self, typ, exc, tb):
        if typ is not None:
            try:
                with self.failed.open("x") as status:
                    status.write(f"rank {self.rank.global_rank} failed in CayleyPy: {typ.__name__}\n")
            except OSError:
                pass  # retain the original failure or cancellation

    def remaining(self):
        if self.failed.exists():
            raise NativeBackendError(f"a scheduled rank failed, see {self.failed}")
        seconds = self.deadline - time.monotonic()
        if seconds <= 0:
            raise NativeBackendError(f"scheduled beam exceeded its deadline in {self.root}")
        return seconds

    def exchange(self, phase, row):
        """Publish only complete rows. Readers cannot see a partial terminal."""
        self.remaining()
        staging = self.slot / (phase + ".tmp")
        staging.write_text(json.dumps(row, allow_nan=False), encoding="utf-8")
        staging.replace(self.slot / phase)
        paths = [self.root / f"adapter-{i}" / phase for i in range(self.world)]
        while not all(path.is_file() for path in paths):
            time.sleep(min(SUPERVISOR_POLL, self.remaining()))
        self.remaining()
        return [json.loads(path.read_text(encoding="utf-8")) for path in paths]

    def request(self, contract, params, options, skip):
        from .inference_backend import device_observations
        from .options import owner_environment
        if options.num_gpus is not None and options.num_gpus != self.world:
            raise ValueError("num_gpus differs from the scheduler world size")
        devices, local = (), []
        if not skip:
            if options.calibration_full_frontier or options.calibration_discover_capacity:
                raise NativeUnavailable("local calibration experiments cannot be run independently by scheduled ranks")
            if params["beam_width"] == "max" and (not options.autotune or options.maximum_objective != "width"):
                raise NativeUnavailable("scheduled max requires automatic native width admission")
            import torch
            if not torch.cuda.is_available():
                raise NativeUnavailable("scheduled search requires a visible CUDA device")
            devices = (self.rank.cuda_ordinal(torch.cuda.device_count()),)
            if options.devices is not None and options.devices != devices:
                raise ValueError("devices must match the rank's assigned CUDA ordinal")
            local = device_observations(devices)
        request = dict(graph=contract.graph_hash, start=list(contract.start), skip=skip,
                       width=params["beam_width"], depth=params["max_steps"],
                       child_scores=params["use_child_scores"], touch=options.touch_bfs_radius,
                       touch_entries=options.touch_bfs_max_entries, solution=options.solution_mode,
                       suffix=options.stream2_suffix_radius, suffix_backend=options.stream2_suffix_backend,
                       extra=options.collect_extra_depths, maximum_solutions=options.max_collected_solutions,
                       layout=owner_environment(options,self.world), tune=options.autotune,
                       inference=options.inference_backend, index_sort=options.experimental_index_sort)
        rows = self.exchange("request.json", dict(request=request, rank=asdict(self.rank), gpu=local))
        if any(row["request"] != request for row in rows):
            raise NativeBackendError("scheduled ranks disagree on the search request")
        self.ranks = [row["rank"] for row in rows]
        nodes = {}
        for i, rank in enumerate(self.ranks):
            if rank["global_rank"] != i or rank["world_size"] != self.world:
                raise NativeBackendError("inconsistent scheduler rank membership")
            nodes.setdefault(rank["node_rank"], []).append(rank)
        if any(sorted(r["local_rank"] for r in group) != list(range(len(group))) or
               any(r["local_world_size"] != len(group) for r in group) for group in nodes.values()):
            raise NativeBackendError("duplicate or missing scheduled local rank")
        self.cohort = local, [gpu for row in rows for gpu in row["gpu"]]
        return devices

    @contextmanager
    def build(self, options):
        # Lock the actual build cache. Different private caches proceed in
        # parallel. Never hold a cache lock while waiting for another rank.
        if options.runner_path is not None:
            yield
            return
        import fcntl
        options.cache_dir.mkdir(parents=True, exist_ok=True)
        with (options.cache_dir / "scheduled-build.lock").open("a") as fd:
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(min(SUPERVISOR_POLL, self.remaining()))
            self.remaining()
            yield

    def launch(self, contract, model, options, width, steps, directory, devices, runtime):
        from . import backend
        from .models import verify_prepared_model
        from .goal_budget import budget
        goal = budget(options, contract, steps)
        depth, radius = goal.forward, goal.k1
        env = backend.search_environment(contract, model, options, directory, devices, self.world,
                                         radius, width == "max")
        # Preserve site transport and launcher identity without leaking local
        # search switches into the scheduler-managed rank. The supervisor
        # sets its own shared NCCL ID file and explicit global/local ranks.
        for key, value in os.environ.items():
            if key.startswith(("NCCL_", "TORCHELASTIC_", "SLURM_")) or key in (
                    "RANK","WORLD_SIZE","LOCAL_RANK","LOCAL_WORLD_SIZE","GROUP_RANK"):
                env[key] = value
        goal.bind(env, options)
        goal.execution(env, options)
        backend.bind_ensemble(env, model, runtime)
        backend.bind_solution_mode(env, options)
        if options.autotune and options.report_calibration:
            env["BEAM_RUNTIME_DEPTH_TIMING"] = "1"
        if not options.autotune:
            fixed, _ = backend.microbatch_environment(contract, model, width, self.world,
                row_limit=runtime.profile["inference_row_limit"],
                inference_backend=runtime.build_metadata["inference_backend"])
            env.update(fixed)
        runner = backend.activate_runner(runtime, model, directory, env)
        verify_prepared_model(model, contract)
        meta = runtime.build_metadata
        # The immutable build source must match, while device-specific
        # architecture sets, binary hashes and absolute paths can differ.
        profile = dict(backend=model.backend, inference=meta.get("inference_backend"),
                       source=meta.get("source_digest"), shape=meta.get("shape"))
        if not profile["source"]:
            raise NativeBackendError("scheduled runner has no native source identity")
        profiles = self.exchange("prepared.json", profile)
        if any(p != profiles[0] for p in profiles):
            raise NativeBackendError("scheduled ranks prepared different scorers or native sources")
        began = time.monotonic()
        self.deadline = min(self.deadline, began + options.timeout_seconds)
        remaining = self.remaining()
        # Keep the supervisor's deadline authoritative, including slow
        # rank-zero startup. The native rendezvous uses integer seconds.
        env["BEAM_NCCL_RENDEZVOUS_TIMEOUT_SECONDS"] = str(min(2**32 - 1, math.ceil(remaining)))
        rank_dir = run_cluster_rank([str(runner), "0", str(depth), str(width)], shared_dir=self.shared,
                                    run_id="search", timeout=remaining, environ=env, engine=self.engine)
        records = self.exchange("terminal.json", _live_record(rank_dir, self.rank, time.monotonic()-began))
        log = directory / "native.log"
        with log.open("w",encoding="utf-8") as output:
            for rank, record in enumerate(records):
                output.write(f"[rank {rank}]\n")
                output.writelines(record["lines"])
        path, actual, details = backend.parse_terminal(log, contract, max_steps=steps)
        if actual is None or (width != "max" and actual != width):
            raise NativeBackendError("scheduled execution changed the requested global beam width")
        if path is None and any(not record["terminal"] for record in records):
            raise NativeBackendError("incomplete scheduled no-solution result")
        details.update(goal.metadata(options))
        details["build"] = dict(meta)
        details["profile"] = dict(runtime.profile, memory_planning="native_common_admission",
                                  native_plans=[r["plan"] for r in records])
        details["cluster"] = dict(world_size=self.world, ranks=self.ranks, devices=self.cohort[1],
            rank=self.rank.global_rank, supervisor=self.engine, rank_dir=str(rank_dir),
            worker_seconds=[r["seconds"] for r in records], planner="native_common_admission")
        return NativeOutcome(path, max(r["seconds"] for r in records), actual, directory, details)


def _live_record(directory, rank, seconds):
    """Only the controller need print a solved path. Every rank must join the same plan."""
    import re
    planned = 0
    lines = []
    sizes = []
    communicator = []
    terminal = False
    agreed = False
    plan = {}
    with (directory / "native.log").open(encoding="utf-8", errors="replace") as log:
        for line in log:
            if line.startswith(("native_control_", "native_cold_", "B_MICRO=", "SHARD_COUNT=",
                                "STREAM1_CONCURRENCY=", "STREAM3_RING_SLOTS=", "RING_COUNT=",
                                "STREAM4_ACTIVE_SORT_SLOTS=", "STREAM5_RECORD_BYTES=", "single_frontier=")):
                name, _, value = line.strip().partition("=")
                plan[name] = float(value) if name.endswith("_seconds") else int(value)
            if line.startswith("communicator_rank="):
                communicator.append(tuple(map(int, re.findall(r"=(\d+)",line)[:4])))
            if line.startswith(("B_MICRO=", "STREAM1_ROWS_PER_JOB=", "STREAM3_BATCH_CANDIDATES=",
                                "GLOBAL_BEAM_WIDTH_EFFECTIVE=")):
                sizes.append(line)
            if line.startswith("cluster_plan_admitted=1 "):
                planned += 1
                match = re.search(r"\bglobal_beam=(\d+)", line)
                if not match or f"GLOBAL_BEAM_WIDTH_EFFECTIVE={match[1]}\n" not in sizes:
                    raise NativeBackendError("global plan disagrees with the rank width")
            if line.strip() == "cluster_scorer_agreed=1":
                agreed = True
            if line.startswith(("puzzle_solved=", "state_identity ", "solve_bucket_solution=",
                                "solve_bucket_summary=", "collection_status=")):
                terminal |= line.startswith("puzzle_solved=")
                lines.append(line)
    expected = rank.global_rank, rank.world_size, rank.local_rank, rank.local_world_size
    if communicator != [expected] or rank.world_size > 1 and (planned != 1 or not agreed):
        raise NativeBackendError(f"rank {rank.global_rank} did not join the common plan and scorer")
    return dict(lines=sizes + lines, terminal=terminal, seconds=seconds, plan=plan)
