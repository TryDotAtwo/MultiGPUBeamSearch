"""Exercise the ordinary Python owner through delivery to downstream tuning."""
import json
from types import SimpleNamespace

import pytest

from multigpubeamsearch import NativeOptions
from multigpubeamsearch.beam_capacity import CapacityRejected
from multigpubeamsearch.errors import NativeBackendError
from multigpubeamsearch.inference_recovery import (
    check_recovery_plans, recovery_batches, resident_parents,
)


def test_recovery_uses_all_rank_mark_and_skips_prior_plateaus():
    capacity = dict(plans=[dict(LOCAL_RANK=i, WORLD_SIZE=2, rank_mark_candidates=100+i,
                                cohort_mark_candidates=101) for i in range(2)])
    a = resident_parents(capacity, 2, 2)
    assert a == 51
    assert list(recovery_batches(32, {32, 26}, resident_parents=a)) == [13, 6, 3, 1]
    capacity["plans"][0]["cohort_mark_candidates"] = 100
    assert resident_parents(capacity, 2, 2) is None
    assert list(recovery_batches(32, {32, 16, 8})) == [4, 2, 1]
    assert list(recovery_batches(1, {1})) == []


def test_recovered_max_requires_exact_rank_plan_and_parallelism():
    plans = [dict(LOCAL_RANK=i, WORLD_SIZE=2, GLOBAL_BEAM_WIDTH_EFFECTIVE=63, B_MICRO=2,
                  STREAM4_ACTIVE_SORT_SLOTS=1, preferred_sort_slots=1, RING_COUNT=1,
                  preferred_ring_count=i+1, STREAM3_RING_SLOTS=1, STREAM1_CONCURRENCY=1,
                  resident_staging_slots=1) for i in range(2)]
    check_recovery_plans(plans, 63, 2, 2, False)
    with pytest.raises(CapacityRejected, match="parallelism"):
        check_recovery_plans(plans, 63, 2, 2, True)
    plans[1]["GLOBAL_BEAM_WIDTH_EFFECTIVE"] = 64
    with pytest.raises(NativeBackendError, match="changed"):
        check_recovery_plans(plans, 63, 2, 2, True)


@pytest.mark.parametrize("failure", [None, "mixed", "timeout"])
def test_fixed_width_owner_recovers_to_one_without_repeating_work(monkeypatch, tmp_path, failure):
    from multigpubeamsearch import (
        autotune, backend, calibration_session, forward_work, inference_domain, models,
        pipeline_autotune, plan_session, rust_control, shared_profiles,
    )

    contract = SimpleNamespace(start=(0, 1, 2), move_count=2, replay=lambda _: False,
                               generators=((1, 0, 2), (0, 2, 1)))
    model = SimpleNamespace(backend="mlp", manifest={"output_dim": 1}, weights_dir=tmp_path)
    helper = tmp_path / "stream1_libtorch_mlp_benchmark"
    helper.write_text("CPU fixture")
    digest = autotune.file_sha256(helper)
    runtime = SimpleNamespace(profile={}, runner=tmp_path / "runner", build_metadata=dict(
        calibration_binary_name=helper.name, calibration_binary_sha256=digest,
        calibration_protocol="json-session-v1", inference_backend="libtorch",
        shape=dict(storage_len=16)))
    options = NativeOptions(cache_dir=tmp_path / "cache", calibration_max_batch=32,
                            report_calibration=False, stream5_shared_slot=False)
    monkeypatch.setattr(backend, "prepare_runtime", lambda *a, **kw: runtime)
    monkeypatch.setattr(backend, "snapshot_runtime_nccl", lambda *a: tmp_path / "libnccl.so")
    monkeypatch.setattr(backend, "snapshot_runtime_runner", lambda *a: runtime.runner)
    monkeypatch.setattr(backend, "child_environment", lambda *a: {})
    monkeypatch.setattr(rust_control, "write_search_inputs", lambda *a: True)
    for module in (models, autotune):
        monkeypatch.setattr(module, "verify_prepared_model", lambda *a: None)
    monkeypatch.setattr(inference_domain, "expansion_domain", lambda d, *a, **kw: d)
    monkeypatch.setattr(shared_profiles, "lookup", lambda *a: None)
    monkeypatch.setattr(autotune, "free_memory_snapshot", lambda *a: None)
    monkeypatch.setattr(autotune, "calibration_signature", lambda *a: dict(
        world_size=2, device_indices=[0, 1], requested_beam_width=63, schema=10, probe=digest))
    monkeypatch.setattr(autotune, "coarse_batches", lambda cap: [cap, 16, 8])
    monkeypatch.setattr(autotune, "refinement_batches", lambda *a: [])
    monkeypatch.setattr(forward_work, "workload",
                        lambda *a, **kw: SimpleNamespace(read=lambda: None))

    class Telemetry:
        def __enter__(self):
            pass

        def __exit__(self):
            pass

        def receipt(self):
            sample = [dict(index=i, throttled=False) for i in range(2)]
            return dict(samples=[sample, sample], throttled=False, errors=[])

    probes, admissions, active = [], [], set()

    class Pool:
        starts = 2

        def __init__(self, helper, inputs, capacity, parents, world, env, directory, deadline):
            self.capacity = capacity
            assert (parents, world) == (32, 2)
            assert "BEAM_ENSEMBLE_INFERENCE_MICRO" not in env
            active.add(self)

        def measure(self, batch, parents, deadline):
            probes.append((self.capacity, batch, parents))
            if batch == 4 and failure == "mixed":
                return [], ["rank 0: CUDA capacity rejected: OOM", "rank 1: invalid ABI"]
            if batch == 4 and failure == "timeout":
                return [], ["rank 0: persistent inference probe timed out"]
            if batch in (8, 4):
                return [], ["rank 0: CUDA capacity rejected: OOM"]
            return [dict(device=i, batch=batch, parents=parents, seconds=[1 / batch] * 5,
                         correctness_passed=True, numeric_error=0,
                         torch_reserved_peak_bytes=((1024 + i * 512) << 20) + batch,
                         outside_allocator_bytes=(1 - i) << 30) for i in range(2)], []

        def close(self):
            active.remove(self)

    class Plan:
        def __init__(self, runner, env, world, directory, *, deadline):
            assert not active
            self.reserve = int(env["BEAM_ENSEMBLE_RESERVE_BYTES"])
            active.add(self)

        def admit(self, beam, env):
            batch = int(env["BEAM_ENSEMBLE_INFERENCE_MICRO"])
            assert int(env["BEAM_B_MICRO"]) == 2 * batch
            assert self.reserve == (2 << 30) + batch
            assert beam == 63
            admissions.append(batch)
            if batch != 1:
                raise CapacityRejected("frontier memory")
            return [dict(WORLD_SIZE=2, LOCAL_RANK=i, B_MICRO=batch,
                         GLOBAL_BEAM_WIDTH_EFFECTIVE=beam) for i in range(2)]

        def close(self):
            active.remove(self)

    class Delivered(Exception):
        pass

    def downstream(contract, model, runtime, options, devices, beam, run_dir, env, runner, evidence,
                   *, planning_session, **kwargs):
        assert active == {planning_session}
        assert beam == 63 and evidence["parent_batch"] == 1
        assert evidence["signature"]["probe_capacity"] == 1
        assert evidence["signature"]["probe_parents"] == 32
        assert int(env["BEAM_ENSEMBLE_RESERVE_BYTES"]) == (2 << 30) + 1
        assert evidence["inference_admission"]["unconstrained_batch"] == 32
        assert not evidence["inference_admission"]["recovery"]["resident_mark_verified"]
        raise Delivered

    monkeypatch.setattr(autotune, "CalibrationTelemetry", Telemetry)
    monkeypatch.setattr(calibration_session, "EnsembleProbePool", Pool)
    monkeypatch.setattr(plan_session, "NativePlanSession", Plan)
    monkeypatch.setattr(pipeline_autotune, "tune_downstream", downstream)
    expected = {None: Delivered, "mixed": NativeBackendError, "timeout": TimeoutError}
    with pytest.raises(expected[failure], match="invalid ABI" if failure == "mixed" else None):
        backend._run_native_once(contract, model, options, 63, 10, tmp_path / "run", (0, 1))
    assert not active
    assert probes[:4] == [(32, 32, 32), (32, 16, 32), (32, 8, 32), (4, 4, 32)]
    assert probes[4:] == ([] if failure else [(2, 2, 32), (1, 1, 32)])
    assert admissions == ([32, 16] if failure else [32, 16, 2, 1])
    cached, = (options.cache_dir / "profiles").glob("*.json")
    assert json.loads(cached.read_text())["parent_batch"] == 32
