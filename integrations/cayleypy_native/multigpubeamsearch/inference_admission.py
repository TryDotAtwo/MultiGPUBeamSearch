"""Keep the requested frontier and admit the fastest measured inference batch."""
from __future__ import annotations
from collections import defaultdict
import math
import time
from pathlib import Path
from .inference_domain import MAX_PROBE_BATCH
from .calibration_stats import estimate
from .inference_observations import matches_timing, timing_samples
from .beam_capacity import CapacityRejected
from .errors import NativeBackendError
from .calibration_telemetry import verified_telemetry


def bind_folded_input(environment, calibration, world):
    """Bind the admitted batch's rank-local native projection to all later launches."""
    key = "BEAM_STREAM1_FOLDED_PROFILE"
    environment.pop(key, None)
    batch = calibration.get("parent_batch")
    rows = [row for row in calibration.get("records", ()) if row.get("batch") == batch]
    if not any(row.get("folded_input") is not None for row in rows):
        return  # Non-native or single-row kernels and older helpers.
    if (type(batch) is not int or batch <= 0 or len(rows) != world or
            any(type(r.get("device")) is not int for r in rows) or
            {r["device"] for r in rows} != set(range(world))):
        raise NativeBackendError("incomplete folded input rank cohort")
    mask = []
    for row in sorted(rows, key=lambda r: r["device"]):
        obs = row.get("folded_input")
        if not isinstance(obs, dict):
            raise NativeBackendError("missing folded input observation")
        packed, reference = obs.get("packed_ms"), obs.get("reference_ms")
        if (any(type(t) not in (float, int) or not math.isfinite(t) or t < 0
                for t in (packed, reference)) or
                obs.get("packed") is not (0 < packed < reference)):
            raise NativeBackendError("invalid folded input decision")
        mask.append("1" if obs["packed"] else "0")
    environment[key] = f"{batch}:" + "".join(mask)


def matches_probe_work(signature, batch, rows):
    """Match the helper workload for every candidate, including fallback batches."""
    if type(batch) is not int or batch < 1 or not rows:
        return False
    expected = signature.get("probe_parents", rows[0].get("parents"))
    capacity = signature.get("probe_capacity", expected)
    if type(expected) is not int or type(capacity) is not int or not batch <= capacity <= expected:
        return False
    limit = signature.get("max_batch", MAX_PROBE_BATCH)
    if type(limit) is not int or not batch <= limit <= MAX_PROBE_BATCH:
        return False
    if not matches_timing(signature, rows):
        return False
    protocol = signature.get("inference_key_protocol")
    if any(k in signature for k in ("inference_key_protocol", "inference_executor", "inference_readout")):
        executor = signature.get("inference_executor")
        readout = signature.get("inference_readout")
        if (protocol != "scorer-keys-v1" or executor not in ("libtorch_eager", "native_cuda_graph")
                or ("inference_readout" in signature and (
                    executor != "libtorch_eager" or readout not in ("libtorch", "cutlass")
                    or readout != signature.get("inference_backend")))
                or any(r.get("key_protocol") != protocol or r.get("executor") != executor
                       or r.get("readout") != readout for r in rows)):
            return False
    elif any("key_protocol" in r for r in rows):
        return False
    return all(type(row.get("parents")) is int and row["parents"] == expected for row in rows)


# The native calibrated Torch interface checks the total, not a margin on
# top of the peak. CUTLASS charges its actual native weights and scratch.
MIN_RUNNER_RESERVE_BYTES = 512 << 20


def cohort_reserve(rows):
    """Worst simultaneous per-rank demand, including observed non-Torch use."""
    if not rows:
        raise ValueError("missing rank memory observations")
    reserve = MIN_RUNNER_RESERVE_BYTES
    for row in rows:
        peak = row.get("torch_reserved_peak_bytes")
        outside = row.get("outside_allocator_bytes", 0)
        if (type(peak) is not int or type(outside) is not int or
                min(peak, outside) < 0 or peak + outside >= 1 << 64):
            raise ValueError("invalid inference memory observation")
        reserve = max(reserve, peak + outside)
    return reserve


def measured_candidates(calibration):
    """Discard incomplete cohorts, unsafe readouts and unstable measurements."""
    world=calibration["signature"]["world_size"]
    groups=defaultdict(list)
    for row in calibration["records"]:
        groups[row["batch"]].append(row)
    candidates=[]
    for batch,rows in groups.items():
        if type(batch) is not int or not 0<batch<=calibration['signature'].get('max_batch',MAX_PROBE_BATCH):
            continue
        if (len(rows) != world or any(type(r["device"]) is not int for r in rows)
                or {r["device"] for r in rows} != set(range(world))):
            continue
        if any(r.get("correctness_passed") is not True or r.get("numeric_error")!=0 for r in rows):
            continue
        telemetry=calibration.get("gpu_telemetry",{}).get(str(batch))
        if calibration["signature"].get("schema",0)>=3 and (
            not telemetry or telemetry.get("throttled") is not False):
            continue
        if calibration['signature'].get('schema',0)>=6 and not verified_telemetry(telemetry,calibration['signature']):
            continue
        if not matches_probe_work(calibration["signature"],batch,rows):
            continue
        try:
            reserve = cohort_reserve(rows)
        except ValueError:
            continue
        try:
            samples=timing_samples(calibration["signature"],rows,batch,rows[0]["parents"]*world)
            value=estimate(str(batch),samples)
        except (ValueError,TypeError,KeyError):
            continue
        candidates.append(dict(parent_batch=batch,reserve_bytes=reserve,estimate=value.__dict__))
    candidates.sort(key=lambda x:(x["parent_batch"]!=calibration["parent_batch"],
                                  x["estimate"]["median"],x["reserve_bytes"]))
    return candidates


def select_admitted(calibration, admit, *, challenger=None, recovery=None):
    """A rejection changes the measured batch, never the requested beam."""
    attempts=[]
    proposals=[]
    trials = (challenger,) if isinstance(challenger, dict) else (challenger or ())
    preferred = trials[-1] if trials else calibration
    # Every earlier winner remains a measured fallback for precisely this K.
    # A rejected C in A -> B -> C must not silently skip an admissible B.
    for evidence in reversed(trials):
        proposals.extend((evidence, dict(c, extended_trial=True))
                         for c in measured_candidates(evidence)
                         if c['parent_batch'] == evidence['parent_batch'])
    proposals.extend((calibration,c) for c in measured_candidates(calibration))
    def offers():
        yield from proposals
        # Reach recovery only after actual capacity rejections. Missing or
        # unverified original evidence is not a reason to launch new probes.
        if attempts and recovery is not None:
            yield from recovery(trials, attempts)

    for evidence,candidate in offers():
        try:
            plans=admit(candidate)
        except CapacityRejected as error:
            if isinstance(error.__cause__, TimeoutError):
                raise error.__cause__
            attempts.append(dict(candidate,admitted=False,reason=str(error)))
            continue
        attempts.append(dict(candidate,admitted=True))
        result=dict(evidence,**candidate,
            inference_admission=dict(unconstrained_batch=preferred["parent_batch"],
                unconstrained_estimate=preferred["estimate"],attempts=attempts))
        return result,plans
    raise NativeBackendError("no measured inference batch admits the requested frontier")


def admit_inference(contract,model,runtime,options,devices,beam,run_dir,environment,runner,calibration,
                    *, retain_session=False, deadline=None, challenger=None,
                    recovery_probe=None, capacity=None, preserve_parallel=False, previous_admission=None):
    """Fresh native memory snapshots use each batch's own calibrated reserve."""
    from .plan_session import NativePlanSession
    from .pipeline_profiles import shared_slot, single_frontier
    from .inference_recovery import (
        check_deadline, check_recovery_plans, recovery_candidates, resident_parents,
    )
    from .models import verify_prepared_model
    verify_prepared_model(model,contract)
    root=Path(run_dir)/"inference-admission"
    root.mkdir()
    if deadline is None:
        deadline=time.monotonic()+options.calibration_pipeline_seconds
    multiplier=contract.move_count if model.backend=="mlp" and model.manifest["output_dim"]==1 else 1
    retained=[]
    recovery_note = {}
    recovered_binding = {}
    verified_startup = {}
    recovery_started = None
    # Only an actually selected maximum can bind the search. A diagnostic
    # capacity probe for an explicit K cannot supply its tie order.
    fixed_shards = environment.get("BEAM_SHARD_COUNT")
    slot_key = "BEAM_STREAM5_SHARED_SLOT"
    original_slot = environment.get(slot_key)
    arena_key = "BEAM_SINGLE_FRONTIER"
    original_arena = environment.get(arena_key)
    # Only the live caller can mark a reserve as the output of this search's
    # first admission. A profile loaded from disk grants no such authority.
    previous = previous_admission or {}
    headroom = "BEAM_GPU_HEADROOM_BYTES"
    prior_setup = previous.get("startup")
    measured_charge = (prior_setup is not None and
                       environment.get(headroom) == str(prior_setup["headroom_bytes"]))
    # A previous automatic control is evidence for that batch. It must not
    # become a user pin when an optional challenger requires readmission.
    if calibration.get("inference_admission", {}).get("automatic_slot"):
        original_slot = None
    if getattr(options, "stream5_shared_slot", None) is not None and len(devices) > 1:
        original_slot = str(int(options.stream5_shared_slot))
    if calibration.get("inference_admission", {}).get("automatic_single_frontier"):
        original_arena = None
    if getattr(options, "single_frontier", None) is not None:
        original_arena = str(int(options.single_frontier))
    sized_slot = sized_arena = None
    if preserve_parallel and capacity and capacity.get("plans"):
        sized = capacity["plans"]
        if (capacity.get("effective_beam") != beam or len(sized) != len(devices)
                or any(p["SHARD_COUNT"] != sized[0]["SHARD_COUNT"] for p in sized)):
            raise ValueError("inconsistent selected maximum partition")
        selected_shards = str(sized[0]["SHARD_COUNT"])
        if fixed_shards is not None and fixed_shards != selected_shards:
            raise ValueError("capacity changed the configured logical partition")
        fixed_shards = selected_shards
        sized_slot = shared_slot(sized, original_slot)
        sized_arena = single_frontier(sized, original_arena)

    # A declined optional probe may still have released all workers. Retain
    # the actual control (including a physical fallback), ahead of a max
    # sizing record. Other batches keep the same tie partition only.
    prior_plans = previous.get("plans")
    same_partition = (prior_plans and previous.get("requested_beam") == beam and
                      len(prior_plans) == len(devices) and
                      all(str(p.get("SHARD_COUNT")) == fixed_shards for p in prior_plans))
    if same_partition:
        sized_slot = shared_slot(prior_plans, original_slot)
        sized_arena = single_frontier(prior_plans, original_arena)
    evidence = previous if same_partition else capacity or {}
    setup = evidence.get("startup")

    def recover(trials, attempts):
        nonlocal recovery_started
        recovery_started = time.monotonic()
        resident = resident_parents(capacity, len(devices), contract.move_count)
        recovery_note.update(resident_mark_verified=resident is not None,
                             resident_parents=resident, prior_attempts=len(attempts),
                             preserve_parallel=preserve_parallel,
                             scope="first admitted sparse batch at fixed width")
        for evidence, candidate in recovery_candidates(
                calibration, trials, attempts, beam=beam, deadline=deadline,
                resident=resident, probe=recovery_probe):
            bind_folded_input(recovered_binding, evidence, len(devices))
            yield evidence, candidate

    def layout_for(candidate, original, sized):
        if original is not None:
            return original
        if not candidate.get("extended_trial") and candidate["parent_batch"] == calibration["parent_batch"]:
            return sized
        return None

    def try_layout(candidate, shared):
        check_deadline(deadline)
        env=dict(environment,BEAM_B_MICRO=str(candidate["parent_batch"]*multiplier),
            BEAM_ENSEMBLE_INFERENCE_MICRO=str(candidate["parent_batch"]),
            BEAM_ENSEMBLE_RESERVE_BYTES=str(candidate["reserve_bytes"]))
        if measured_charge:
            # The plan owner installs a reused charge per request or measures
            # the new form. A process-level reserve disables both mechanisms.
            env.pop(headroom)
        if fixed_shards is not None:
            env["BEAM_SHARD_COUNT"] = fixed_shards
        if candidate.get("recovered"):
            env.pop("BEAM_STREAM1_FOLDED_PROFILE", None)
            env.update(recovered_binding)
        else:
            # A backup can use a different input projection. Bind the actual
            # measured entry before loading its graph pool in the plan worker.
            trials = (challenger,) if isinstance(challenger, dict) else (challenger or ())
            source = calibration
            if candidate.get('extended_trial'):
                source = next(e for e in reversed(trials) if e['parent_batch'] == candidate['parent_batch'])
            bind_folded_input(env, dict(source, parent_batch=candidate["parent_batch"]), len(devices))
        slot = "1" if shared else layout_for(candidate, original_slot, sized_slot)
        arena = layout_for(candidate, original_arena, sized_arena)
        for key, selected in ((slot_key, slot), (arena_key, arena)):
            if selected is None:
                env.pop(key, None)
            else:
                env[key] = selected
        reuse = (setup and setup.get("profile") and setup.get("beam") == beam and
                 headroom not in env and not candidate.get("extended_trial") and
                 (same_partition or preserve_parallel or not setup.get("single_frontier_recovery")) and
                 all(env.get(k) == v for k, v in setup["profile"].items()))
        trial=str(candidate["parent_batch"])+("-shared" if shared else "")
        session=NativePlanSession(runner,env,len(devices),root/trial,
                                  deadline=deadline)
        try:
            if reuse and hasattr(session, "reuse_startup"):
                session.reuse_startup(evidence, beam)
            arm = getattr(session, "arm_startup_measurement", None)
            if arm is not None:
                arm()
            request = {k: env[k] for k in ("BEAM_B_MICRO", "BEAM_ENSEMBLE_INFERENCE_MICRO")}
            if fixed_shards is not None:
                request["BEAM_SHARD_COUNT"] = fixed_shards
            if reuse and setup.get("single_frontier_recovery"):
                from .plan_session import recovery_schedule
                request.update(recovery_schedule(evidence["plans"]))
            plans=session.admit(beam, request)
            if hasattr(session, "confirm_startup"):
                plans=session.confirm_startup(beam, request, plans)
            received = shared_slot(plans, env.get(slot_key))
            single_frontier(plans, arena)
            if hasattr(session, "bind_exchange"):
                session.bind_exchange(plans)
            if received is not None and len(devices) > 1:
                candidate["shared_receive_admitted"] = received == "1"
            if fixed_shards is not None and any(str(p["SHARD_COUNT"]) != fixed_shards for p in plans):
                raise ValueError("fixed-width admission changed the cutoff tie order")
            if candidate.get("recovered"):
                check_recovery_plans(plans, beam, candidate["parent_batch"],
                                     len(devices), preserve_parallel)
            check_deadline(deadline)
            if preserve_parallel or candidate.get('extended_trial'):
                from .maximum_beam import parallel_plan
                if not parallel_plan(plans):
                    raise CapacityRejected('inference layout reduces ordinary parallelism')
        except BaseException:
            session.close()
            raise
        if getattr(session, "startup", None) is not None:
            verified_startup.update(session.startup)
            verified_startup["profile"] = {
                **{k: env.get(k) for k in (
                    "BEAM_B_MICRO", "BEAM_ENSEMBLE_INFERENCE_MICRO", "BEAM_ENSEMBLE_RESERVE_BYTES",
                    "BEAM_STREAM1_FOLDED_PROFILE", "BEAM_COMPACT_HISTORY", "BEAM_FINAL_BIRTH_PLACEMENT")},
                "BEAM_SHARD_COUNT": str(plans[0]["SHARD_COUNT"]),
                arena_key: single_frontier(plans) or arena,
                slot_key: received if len(devices) > 1 and received is not None else slot,
            }
        if headroom in env:
            environment[headroom] = env[headroom]
        elif verified_startup:
            environment[headroom] = str(verified_startup["headroom_bytes"])
        if retain_session:retained.append(session)
        else:session.close()
        return plans
    def admit(candidate):
        try:
            return try_layout(candidate,False)
        except CapacityRejected as error:
            if isinstance(error.__cause__, TimeoutError):
                raise error.__cause__
            check_deadline(deadline)
            if (len(devices) < 2 or original_slot is not None
                    or layout_for(candidate, original_slot, sized_slot) == "1"
                    or candidate.get("shared_receive_admitted")):
                raise
        # An actual rejection justifies trying the smaller layout before
        # changing an empirically selected inference batch. Reopen the plan
        # session because its fixed environment owns the receive policy.
        plans=try_layout(candidate,True)
        candidate["shared_receive_admitted"]=True
        return plans
    try:
        chosen,plans=select_admitted(calibration,admit,challenger=challenger,
            recovery=recover if recovery_probe is not None else None)
        verify_prepared_model(model,contract)
        if recovery_note:
            check_deadline(deadline)
            recovery_note["wall_seconds"] = time.monotonic() - recovery_started
            chosen["inference_admission"]["recovery"] = recovery_note
        chosen["inference_admission"]["requested_beam"]=beam
        chosen["inference_admission"]["plans"]=plans
        if "SHARD_COUNT" in plans[0]:
            environment["BEAM_SHARD_COUNT"] = str(plans[0]["SHARD_COUNT"])
        chosen["inference_admission"]["preserve_parallel"]=preserve_parallel
        if verified_startup:
            chosen["inference_admission"]["startup"] = verified_startup
        arena = single_frontier(plans, original_arena)
        if arena is not None:
            environment[arena_key] = arena
            chosen["inference_admission"]["automatic_single_frontier"] = original_arena is None
        elif original_arena is not None:
            environment[arena_key] = original_arena
        else:
            environment.pop(arena_key, None)
        actual = shared_slot(plans, original_slot)
        if len(devices) > 1 and actual is not None:
            environment[slot_key] = actual
            chosen["inference_admission"]["automatic_slot"] = original_slot is None
        elif chosen["inference_admission"]["attempts"][-1].get("shared_receive_admitted"):
            environment[slot_key] = "1"
        calibration.clear();calibration.update(chosen)
        environment.update(BEAM_B_MICRO=str(chosen["parent_batch"]*multiplier),
            BEAM_ENSEMBLE_INFERENCE_MICRO=str(chosen["parent_batch"]),
            BEAM_ENSEMBLE_RESERVE_BYTES=str(chosen["reserve_bytes"]))
        if options.report_calibration and chosen['parent_batch']!=chosen['inference_admission']['unconstrained_batch']:
            original=chosen['inference_admission']
            print(f"[MultiGPUBeamSearch] fastest isolated batch {original['unconstrained_batch']} "
                  f"does not admit frontier {beam:,}; selected admitted batch "
                  f"{chosen['parent_batch']}, {1/chosen['estimate']['median']:,.0f} parents/s; "
                  "frontier preserved",flush=True)
        import json
        (root/"selection.json").write_text(json.dumps(chosen["inference_admission"],indent=2))
        return (calibration,retained[0]) if retain_session else calibration
    except BaseException:
        for session in retained:session.close()
        raise
