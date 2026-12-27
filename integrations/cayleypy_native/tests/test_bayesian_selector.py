"""CPU tests of the execution policy. No GPU speed claims from fixture timings."""
from contextlib import contextmanager
from types import SimpleNamespace
import time

import pytest

from multigpubeamsearch.bayesian_selector import FullStepSelector, full_step_limit
from multigpubeamsearch.calibration_stats import Measurement
from multigpubeamsearch.forward_work import WorkHistory


def test_condition_once_on_accepted_slowest_rank_and_charge_all_launches():
    def row(name, work):
        return dict(name=name, estimate=dict(service_work_seconds=work))

    def cohort(name, slow, throttled=False):
        return [Measurement(name, 16, (.1, slow), True, True, throttled)] * 5

    selector = FullStepSelector(16, 3, 200, history=WorkHistory(1, 1, 190))
    assert selector.limit == 197
    assert full_step_limit(3_000_000_000, 1, 200) == 0
    samples = cohort("baseline", 1.)
    selector.observe(row("baseline", 10.), samples, wall=10.)
    original = selector.weights
    selector.observe(row("invalid", 5.), cohort("invalid", .5, True), wall=7.)
    assert selector.weights == original
    pending = selector.optional([row("fast", 5.), row("slow", 20.)],
                                samples, time.monotonic() + 60.)
    assert next(pending)["name"] == "fast"
    # Contrary evidence: the cheapest component plan was slower end-to-end.
    bad = cohort("fast", 2.)
    samples.extend(bad)
    selector.observe(row("fast", 5.), bad, wall=16.)
    posterior = selector.weights
    # A single reversal changes Jeffreys predictive mass without eliminating
    # overlap or a later aligned observation.
    assert original == pytest.approx((1/3, 1/3, 1/3))
    assert posterior == pytest.approx((3/5, 1/5, 1/5))
    assert next(pending)["name"] == "slow"
    assert selector.weights == posterior
    assert selector.trace["observations"][0]["seconds"] == 1.
    # Six layers are charged and the four seconds outside them must fit too.
    assert not list(selector.optional([row("limited", 20.)], samples, time.monotonic() + 5.))
    assert selector.trace["stop_reason"] == "time_budget"


@pytest.mark.parametrize("steps,previously_full,expected,setup", [
    (5, False, [1024], None), (132, False, [1024], None), (132, True, [1024, 2048], None),
    (132, False, [1024], .1), (132, True, [1024, 2048], .1), (132, True, [1024], 600.)])
def test_public_search_prices_probes_and_applies_measured_environment(
        monkeypatch, tmp_path, steps, previously_full, expected, setup):
    deferred = setup is not None
    from cayleypy import CayleyGraph, PermutationGroups
    from multigpubeamsearch import (NativeOptions, adaptive_profiles, autotune, backend,
        beam_search, bootstrap, build, component_autotune, dispatch, inference_admission,
        pipeline_autotune, plan_session, shared_profiles)

    graph = CayleyGraph(PermutationGroups.lrx(5), device="cpu", random_seed=42)
    model = SimpleNamespace(backend="ensemble", artifact_hash="fixture", weights_dir=tmp_path,
        manifest=dict(output_dim=1, dtype="fp16", ensemble_output_dims=[1],
                      ensemble=dict(models=[dict(weights_dir="member")])))
    import torch
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(
        total_memory=1 << 30, multi_processor_count=10, max_threads_per_multi_processor=1536))
    monkeypatch.setattr(dispatch, "_rust_resident_available", lambda: False)
    monkeypatch.setattr(dispatch, "runtime_devices", lambda *a: (0,))
    monkeypatch.setattr(bootstrap, "prepare_sources", lambda opts: opts)
    monkeypatch.setattr(dispatch, "prepare_model", lambda *a: model)
    monkeypatch.setattr(dispatch, "prepare_runtime", lambda contract, *a, **kw: SimpleNamespace(
        profile={}, build_metadata=dict(shape=build.shape_contract(contract), backend="ensemble",
            component_calibration_protocol="exact-capacity-v1", frontier_calibration_protocol="natural-growth-v1")))
    monkeypatch.setattr(backend, "snapshot_runtime_nccl", lambda *a: tmp_path / "libnccl.so")
    monkeypatch.setattr(backend, "snapshot_runtime_runner", lambda *a: tmp_path / "runner")
    for module in (backend, pipeline_autotune):
        monkeypatch.setattr(module, "verify_prepared_model", lambda *a: None)
    def inference(*args, domain):
        assert domain["probe_cap"] >= 4
        out = dict(parent_batch=4, reserve_bytes=10, phase="inference_verified",
                   estimate=dict(median=.001, low=.001))
        if deferred:
            # The first proposal does not fit. Both calls execute batch 4.
            # A pre-admission forecast would miss the first observation.
            out["parent_batch"] = 4 if calls else 8
            # Exercise the real cache key, including all-rank inference evidence.
            out.update(signature=dict(world_size=1, requested_beam_width=16,
                hardware_sha256="hardware", topology_sha256="topology", gpu_uuids=["gpu"],
                models="fixture", runner="runner", probe="probe", graph="graph"),
                reserve_bytes=(512 << 20) + 10,
                records=[dict(batch=4, device=0, parents=16, correctness_passed=True,
                              numeric_error=0, seconds=[.016]*5, torch_reserved_peak_bytes=10)])
        return out
    monkeypatch.setattr(autotune, "tune_inference", inference)
    session = SimpleNamespace(close=lambda: None, set_deadline=lambda t: None,
                              supports_components=deferred, startup_seconds=setup or 0.)
    ownership = []

    @contextmanager
    def fresh_session(*args, **kwargs):
        ownership.append("open")
        try:
            yield SimpleNamespace(supports_components=True)
        finally:
            ownership.append("closed")

    monkeypatch.setattr(plan_session, "NativePlanSession", fresh_session)
    def admit(*args, **kwargs):
        env, calibration = args[-3], args[-1]
        assert calibration["parent_batch"] == (8 if deferred and not calls else 4)
        calibration["parent_batch"] = 4
        env.update(BEAM_B_MICRO="4", BEAM_ENSEMBLE_INFERENCE_MICRO="4")
        return calibration, session
    monkeypatch.setattr(inference_admission, "admit_inference", admit)
    monkeypatch.setattr(adaptive_profiles, "context", lambda *a: {})
    monkeypatch.setattr(shared_profiles, "lookup", lambda *a: None)
    batch_key = "BEAM_STREAM4_BATCH_CANDIDATES"
    launched, component_calls = [], []

    def alternatives(shape, baseline, context, **kw):
        if not deferred or kw.get("fine"):
            return [], {}
        return [("alternative", dict(baseline, BEAM_SHARD_COUNT="1",
                                      BEAM_STREAM4_BATCH_CANDIDATES="2048"))], {}

    monkeypatch.setattr(adaptive_profiles, "proposals", alternatives)

    class Probe(pipeline_autotune.NativePipelineProbe):

        def admit(self, env):
            return [dict(frontier_state_capacity=16, GLOBAL_BEAM_WIDTH_EFFECTIVE=16,
                LOCAL_RANK=0, B_MICRO=4, BEAM_WIDTH_ALIGNMENT=1, SHARD_CAPACITY_CANDIDATES=2048,
                SHARD_COUNT=int(env.get("BEAM_SHARD_COUNT", 4)),
                STREAM3_RING_SLOTS=2, STREAM4_ACTIVE_SORT_SLOTS=1,
                STREAM4_BATCH_CANDIDATES=int(env.get(batch_key, 1024)), STREAM4_BATCH_ALIGNMENT=1024,
                gpu_budget_bytes=10**9, estimated_required_device_bytes=100, WORLD_SIZE=1)]

        def measure_components(self, env, plans, *, move_count):
            assert self.planning_session is not None
            if int(env[batch_key]) == 2048:
                assert 0 < self.deadline-time.monotonic() <= 127*.75
                assert ownership[-1] == "open"
            component_calls.append(int(env[batch_key]))
            return [dict(outer_candidates=4*2*move_count, shard_capacity=2048,
                sort_jobs_concurrent=1, stream3_seconds=[.01]*5, stream4_group_seconds=[.3]*5,
                union_seconds=[.01]*5, transport=[], rank=0, correctness_passed=True,
                full_step_verified=False)]

        def measure(self, env, plans):
            batch = int(env[batch_key])
            assert self.planning_session is None
            assert not ownership or ownership[-1] == "closed"
            if batch == 2048 and deferred:
                assert 0 < self.deadline-time.monotonic() <= 127*.75
            launched.append(batch)
            return [Measurement("", 16, ({1024: 1., 2048: .6}[batch],), True, True)] * 5

    def components(probe, session, plans, baseline, candidates, **kwargs):
        rows = []
        for name, batch, work in (("baseline", 1024, 2.), ("alternative", 2048, 1.)):
            env = dict(baseline, **{batch_key: str(batch)})
            rows.append(dict(name=name, environment=env, plans=probe.admit(env),
                estimate=dict(service_work_seconds=work, downstream_service_work_seconds=work-.1)))
        return dict(tested=rows, requested_beam_effective=16)

    calls = []

    def run(command, *, env, log_path, **kw):
        assert command[2:4] == [str(steps-2), "16"]
        assert env["BEAM_ENSEMBLE_INFERENCE_MICRO"] == "4"
        assert int(env[batch_key]) == (expected[-1] if calls else 1024)
        long = previously_full and not calls
        timing = "".join(f"runtime_depth_start={d} frontier_size={min(3**d,16)}\n"
                         f"runtime_depth_done={d} depth_sec=1.0\n"
                         for d in range(steps-2)) if long else "runtime_depth_start=0 frontier_size=1\n"
        terminal = ("puzzle_solved=0 puzzle_id=0 seconds=130 solution_length=-1 solution=\n"
                    if long else "puzzle_solved=1 puzzle_id=0 seconds=0.1 solution_length=1 solution=m2\n")
        log_path.write_text("GLOBAL_BEAM_WIDTH_EFFECTIVE=16\n" + timing + terminal)
        calls.append(True)
        return .1

    monkeypatch.setattr(pipeline_autotune, "NativePipelineProbe", Probe)
    if not deferred:
        monkeypatch.setattr(component_autotune, "tune_components", components)
    monkeypatch.setattr(backend, "run_process", run)

    def search():
        return beam_search(graph, backend="native", start_state=[1, 0, 2, 3, 4],
            native_options=NativeOptions(cache_dir=tmp_path, calibration_full_frontier=True,
                                         report_calibration=False, touch_bfs_radius=2),
            beam_width=16, max_steps=steps, return_path=True)

    first = search().native_metadata["profile"]["pipeline_calibration"]["adaptive_search"]
    cold = first["selector"]
    assert launched == [1024] and cold["prior_calls"] == 0
    if deferred:
        assert component_calls == [1024]
        assert first["component_purchase"]["stop_reason"] == "unknown_remaining_work"
        component_calls.clear()
    elif steps > 5:
        assert cold["expected_full_steps"] is None and cold["stop_reason"] == "unknown_remaining_work"
        assert cold["decisions"][0]["candidates"][0]["net_seconds_at_limit"] > 0
    launched.clear()
    result = search()
    assert result.path == [2] and result.native_metadata["replay_valid"]
    assert launched == ([] if deferred and len(expected) == 1 else expected)
    receipt = result.native_metadata["profile"]["pipeline_calibration"]
    trace = receipt["adaptive_search"]["selector"]
    assert trace["full_step_limit"] == steps - 2 - 3
    assert trace["prior_calls"] == 1
    assert trace["expected_full_steps"] == (127 * .75 if previously_full else 0)
    assert receipt["full_grid_complete"] == (len(expected) == 2)
    if deferred:
        assert component_calls == expected  # Fresh component timings even when reusing control.
        assert not receipt["cache_hit"]
        assert trace["reference_source"] == ("refreshed_for_comparison" if len(expected) == 2
                                              else "prior_full_cohort")
        purchase = receipt["adaptive_search"]["component_purchase"]
        assert purchase["baseline_component_seconds"] >= setup
        if len(expected) == 2:
            assert ownership == ["open", "closed"]
            assert purchase["decisions"][0]["best"]["net_expected_seconds"] > 0
            assert receipt["selection"] == "coarse-alternative"
        else:
            assert not ownership
            assert purchase["stop_reason"] == ("time_budget" if previously_full else "no_exposed_full_steps")
    elif len(expected) == 1:
        assert trace["stop_reason"] == "no_profitable_probe"
    else:
        assert receipt["selection"] == "alternative"


def test_reference_update_keeps_phase_changes_and_does_not_clip_far_ratios():
    def row(name, service):
        return dict(name=name, estimate=dict(service_work_seconds=service))

    def samples(name, seconds, width=32):
        return [Measurement(name, width, (seconds,), True, True)] * 7

    selector = FullStepSelector(32, 2, 128)
    base = samples("baseline", 1.)
    selector.observe(row("baseline", 1.), base, wall=11.)
    assert selector.trace["observations"][0]["launches"] == 8
    # A fourfold service difference can cost 8 * 4 s plus 3 s overhead.
    # A cap at a factor of two would incorrectly allow this pilot.
    far = row("large", 4.)
    assert not list(selector.optional([far], base, time.monotonic() + 25.))
    assert selector.trace["stop_reason"] == "time_budget"

    for name, work, seconds in (("reversed", 2., .5), ("neutral", 2., 1.),
                                ("aligned", 2., 2.), ("tie", 1., .25)):
        selector.observe(row(name, work), samples(name, seconds), wall=seconds * 8)
    assert selector.counts == [1, 1, 1]
    assert selector.weights == pytest.approx((1/3, 1/3, 1/3))
    assert selector.trace["observations"][-1]["observed_direction"] is None
    with pytest.raises(ValueError, match="workload"):
        selector.observe(row("wrong", .9), samples("wrong", .7, 31), wall=9.)
    assert selector.counts == [1, 1, 1]


def test_exposure_can_reverse_purchase_and_noise_can_hide_a_true_gain():
    def estimate(work):
        return {"estimate": {"service_work_seconds": work}}

    control = dict(estimate(1.), name="baseline")
    proposal = dict(estimate(.5), name="challenger")
    samples = [Measurement("baseline", 16, (1.,), True, True)] * 5
    short = FullStepSelector(16, 3, 200, history=WorkHistory(2, 1, 10))
    short.observe(control, samples, 6.)
    assert not list(short.optional([proposal], samples, time.monotonic() + 100.))
    price = short.trace["decisions"][0]["candidates"][0]
    assert short.expected == 5 and price["net_seconds_at_limit"] > 0 > price["net_expected_seconds"]
    noisy = [Measurement("baseline", 16, (t,), True, True) for t in (.93, .98, 1., 1.02, 1.07)]
    long = FullStepSelector(16, 3, 10000, history=WorkHistory(2, 2, 12000))
    long.observe(control, noisy, 6.)
    assert not list(long.optional([dict(estimate(.96), name="small")], noisy, time.monotonic() + 100.))
    assert long.trace["decisions"][0]["candidates"][0]["separated_mass"] == 0
