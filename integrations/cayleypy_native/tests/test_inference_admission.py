import pytest
from multigpubeamsearch.inference_admission import select_admitted, measured_candidates
from multigpubeamsearch.beam_capacity import CapacityRejected
from multigpubeamsearch.errors import NativeBackendError


def fixture():
    records=[]
    for batch,seconds,reserve in [(8192,.531,8<<30),(2048,.534,2<<30),(256,.58,400<<20)]:
        for rank in range(2):
            records.append(dict(batch=batch,device=rank,parents=8192,
                seconds=[seconds]*7,torch_reserved_peak_bytes=reserve,
                correctness_passed=True,numeric_error=0))
    return dict(signature={"world_size":2},parent_batch=8192,
        estimate={"median":.531/16384},records=records)


def test_memory_fallback_keeps_frontier_and_uses_own_reserve():
    calibration=fixture();calls=[]
    def admit(candidate):
        calls.append((candidate["parent_batch"],candidate["reserve_bytes"],1_048_576))
        if candidate["parent_batch"]==8192:
            raise CapacityRejected("insufficient pipeline VRAM")
        return [{"GLOBAL_BEAM_WIDTH_EFFECTIVE":1_048_576}]*2
    chosen,plans=select_admitted(calibration,admit)
    assert chosen["parent_batch"]==2048
    assert chosen["reserve_bytes"]==(2<<30)
    assert calls==[(8192,(8<<30),1_048_576),
                   (2048,(2<<30),1_048_576)]
    assert calibration["parent_batch"]==8192
    assert plans[0]["GLOBAL_BEAM_WIDTH_EFFECTIVE"]==1_048_576
    assert chosen["inference_admission"]["unconstrained_batch"]==8192


def test_reserve_uses_one_rank_at_a_time_and_keeps_the_total_floor():
    from multigpubeamsearch.inference_admission import cohort_reserve

    assert cohort_reserve([dict(torch_reserved_peak_bytes=0)]) == 512 << 20
    rows = [dict(torch_reserved_peak_bytes=1 << 30, outside_allocator_bytes=1 << 30),
            dict(torch_reserved_peak_bytes=1536 << 20, outside_allocator_bytes=0)]
    assert cohort_reserve(rows) == 2 << 30
    for invalid in (True, -1, 1 << 64):
        with pytest.raises(ValueError):
            cohort_reserve([dict(rows[0], outside_allocator_bytes=invalid)])


def test_skip_incomplete_or_throttled_candidate():
    data=fixture()
    data["records"]=[x for x in data["records"] if not (x["batch"]==2048 and x["device"]==1)]
    data["signature"]["schema"]=5
    data["gpu_telemetry"]={str(b):{"throttled":b==8192} for b in (8192,2048,256)}
    assert [x["parent_batch"] for x in measured_candidates(data)]==[256]


def test_all_rejected_is_error_without_smaller_beam():
    data=fixture()
    def reject(candidate):
        raise CapacityRejected("not enough memory")
    with pytest.raises(NativeBackendError,match="requested frontier"):
        select_admitted(data,reject)


def test_runtime_failure_is_not_hidden_as_capacity_rejection():
    def fail(candidate):
        raise RuntimeError("communicator failed")
    with pytest.raises(RuntimeError,match="communicator"):
        select_admitted(fixture(),fail)


def test_try_shared_layout_before_changing_inference(monkeypatch,tmp_path):
    from types import SimpleNamespace
    from multigpubeamsearch import plan_session, models, inference_admission
    from multigpubeamsearch.options import NativeOptions
    calls=[]
    class Session:
        def __init__(self, runner, env, world, path, deadline):
            self.shared=env.get('BEAM_STREAM5_SHARED_SLOT')
        def admit(self,beam,env):
            calls.append((beam,env['BEAM_B_MICRO'],self.shared))
            if self.shared is None:
                raise CapacityRejected('no room')
            return [{}]*2
        def close(self):pass
    monkeypatch.setattr(plan_session,'NativePlanSession',Session)
    monkeypatch.setattr(models,'verify_prepared_model',lambda *args:None)
    env={}
    result=inference_admission.admit_inference(None,SimpleNamespace(backend='ensemble'),None,
        NativeOptions(),(0,1),1048576,tmp_path,env,None,fixture())
    assert calls==[(1048576,'8192',None),(1048576,'8192','1')]
    assert env['BEAM_STREAM5_SHARED_SLOT']=='1' and result['parent_batch']==8192


def test_projection_follows_admitted_batch_and_rank_order():
    from multigpubeamsearch.inference_admission import bind_folded_input

    data = fixture()
    for row in data["records"]:
        packed = row["batch"] == 2048 and row["device"] == 0
        row["folded_input"] = dict(packed_ms=1 if packed else 2, reference_ms=2, packed=packed)
    data["records"].reverse()
    def admit(candidate):
        if candidate["parent_batch"] == 8192:
            raise CapacityRejected("no space")
        return [{}, {}]
    chosen, _ = select_admitted(data, admit)
    env = {}
    bind_folded_input(env, chosen, 2)
    assert env["BEAM_STREAM1_FOLDED_PROFILE"] == "2048:10"
    row = next(r for r in chosen["records"] if r["batch"] == 2048)
    row["folded_input"]["packed"] = True  # tie cannot select packing
    with pytest.raises(NativeBackendError, match="invalid folded"):
        bind_folded_input(env, chosen, 2)
    bind_folded_input(env, fixture(), 2)
    assert "BEAM_STREAM1_FOLDED_PROFILE" not in env


def test_capacity_and_admission_reject_a_faster_cohort_from_other_parent_work():
    from multigpubeamsearch.maximum_beam import capacity_seed

    data = fixture()
    data["signature"].update(probe_parents=8192, probe_capacity=8192)
    for row in data["records"]:
        if row["batch"] == 2048:
            # Consistent across ranks, yet a different total workload.
            row.update(parents=4096, seconds=[.01]*7)
    assert capacity_seed(data)["parent_batch"] == 8192
    calls = []

    def admit(candidate):
        batch = candidate["parent_batch"]
        calls.append(batch)
        if batch == 8192:
            raise CapacityRejected("large batch cannot fit")
        return [{}]

    selected, _ = select_admitted(data, admit)
    assert selected["parent_batch"] == 256
    assert calls == [8192, 256]


def test_batch_must_fit_the_actual_probe_workspace():
    data = fixture()
    data["signature"].update(probe_parents=8192, probe_capacity=2048)
    assert [row["parent_batch"] for row in measured_candidates(data)] == [2048, 256]


@pytest.mark.parametrize("automatic", [True, False])
def test_only_selected_max_lends_its_tie_partition_to_recovery(tmp_path, monkeypatch, automatic):
    from types import SimpleNamespace
    from multigpubeamsearch import plan_session, models, inference_admission
    from multigpubeamsearch.options import NativeOptions
    attempts = []
    class Session:
        def __init__(self, runner, env, world, path, deadline):
            self.fixed = env.get("BEAM_SHARD_COUNT")
            assert env.get("BEAM_SINGLE_FRONTIER") == ("1" if automatic else None)
        def admit(self, beam, request):
            assert self.fixed == request.get("BEAM_SHARD_COUNT")
            attempts.append(self.fixed)
            if len(attempts)==1:
                raise CapacityRejected("no room")
            return [dict(SHARD_COUNT=int(self.fixed or 2), single_frontier=int(automatic),
                         preferred_ring_count=2,
                         resident_staging_slots=1, preferred_sort_slots=1, RING_COUNT=2,
                         STREAM3_RING_SLOTS=1, STREAM4_ACTIVE_SORT_SLOTS=1, STREAM1_CONCURRENCY=1)]*2
        def close(self): pass
    monkeypatch.setattr(plan_session, "NativePlanSession", Session)
    monkeypatch.setattr(models, "verify_prepared_model", lambda *args: None)
    env = {}
    capacity = dict(effective_beam=1048576 if automatic else 2097152,
                    plans=[dict(SHARD_COUNT=4, single_frontier=1)]*2)
    inference_admission.admit_inference(None,SimpleNamespace(backend='ensemble'),None,
        NativeOptions(),(0,1),1048576,tmp_path,env,None,fixture(),
        preserve_parallel=automatic,capacity=capacity)
    assert attempts == (["4", "4"] if automatic else [None, None])
    assert env["BEAM_SHARD_COUNT"] == ("4" if automatic else "2")
    assert env["BEAM_SINGLE_FRONTIER"] == str(int(automatic))
    assert "BEAM_FINAL_BIRTH_PLACEMENT" not in env


@pytest.mark.parametrize("pin, expected", [(None, "1"), (False, "0"), (True, "1")])
def test_preserve_slot_to_deployment(monkeypatch, tmp_path, pin, expected):
    from types import SimpleNamespace
    from multigpubeamsearch import plan_session, models, inference_admission
    from multigpubeamsearch.options import NativeOptions, owner_environment
    key = "BEAM_STREAM5_SHARED_SLOT"
    options = NativeOptions(stream5_shared_slot=pin)
    env = owner_environment(options, 2)
    assert env.get(key) == (None if pin is None else expected)
    session_slots = []
    class Session:
        def __init__(self, runner, env, world, path, deadline):
            self.env = env
        def admit(self, beam, request):
            assert beam == 1234
            return [dict(STREAM5_SHARED_SLOT=int(self.env.get(key, "1")), SHARD_COUNT=5)] * 2
        def bind_exchange(self, plans):
            session_slots.append(plans[0]["STREAM5_SHARED_SLOT"])
        def close(self):
            pass
    monkeypatch.setattr(plan_session, "NativePlanSession", Session)
    monkeypatch.setattr(models, "verify_prepared_model", lambda *args: None)
    result = inference_admission.admit_inference(None, SimpleNamespace(backend="ensemble"),
        None, options, (0, 1), 1234, tmp_path, env, None, fixture())
    assert result["parent_batch"] == 8192 and env["BEAM_SHARD_COUNT"] == "5"
    assert env[key] == expected and session_slots == [int(expected)]
    assert result["inference_admission"]["automatic_slot"] is (pin is None)
    assert "BEAM_SINGLE_FRONTIER" not in env  # legacy planner without arena field


@pytest.mark.parametrize("pin", [None, False, True])
def test_one_rank_readmission_reopens_only_automatic_arena(monkeypatch, tmp_path, pin):
    from types import SimpleNamespace
    from multigpubeamsearch import plan_session, models, inference_admission
    from multigpubeamsearch.options import NativeOptions, owner_environment

    key = "BEAM_SINGLE_FRONTIER"
    options = NativeOptions(single_frontier=pin)
    env = owner_environment(options, 1)
    expected = None if pin is None else str(int(pin))

    class Session:
        def __init__(self, runner, environment, world, path, deadline):
            assert environment.get(key) == expected and world == 1
        def admit(self, beam, request):
            first = request["BEAM_B_MICRO"] == "8192"
            assert request.get("BEAM_SHARD_COUNT") == (None if first else "5")
            return [dict(SHARD_COUNT=5, single_frontier=int(first if pin is None else pin),
                         preferred_ring_count=2, resident_staging_slots=1, preferred_sort_slots=1,
                         RING_COUNT=2, STREAM3_RING_SLOTS=1, STREAM4_ACTIVE_SORT_SLOTS=1,
                         STREAM1_CONCURRENCY=1)]
        def close(self):
            pass

    monkeypatch.setattr(plan_session, "NativePlanSession", Session)
    monkeypatch.setattr(models, "verify_prepared_model", lambda *args: None)
    data = fixture()
    data["signature"]["world_size"] = 1
    data["records"] = [r for r in data["records"] if r["device"] == 0]
    challenger = dict(data, parent_batch=2048)
    for name, trial in (("initial", None), ("challenger", challenger)):
        run = tmp_path / name
        run.mkdir()
        inference_admission.admit_inference(None, SimpleNamespace(backend="ensemble"), None,
            options, (0,), 16384, run, env, None, data, challenger=trial)
        assert env[key] == (str(int(trial is None)) if pin is None else expected)
        assert data["inference_admission"]["automatic_single_frontier"] is (pin is None)


def test_cached_scorer_and_fallback_cannot_import_another_executor():
    from multigpubeamsearch.autotune import valid_cached_profile

    receipt = dict(fixture(), reserve_bytes=8<<30, phase='inference_verified')
    sig = receipt["signature"]
    sig.update(inference_key_protocol="scorer-keys-v1", inference_executor="libtorch_eager",
               inference_readout="cutlass", inference_backend="cutlass")
    for row in receipt["records"]:
        row.update(key_protocol="scorer-keys-v1", executor="libtorch_eager", readout="cutlass")
    assert valid_cached_profile(receipt, sig, 8192)
    assert len(measured_candidates(receipt)) == 3
    for k, val in (("executor", "native_cuda_graph"), ("readout", "libtorch"),
                   ("key_protocol", "unknown"), ("key_protocol", None)):
        old = receipt["records"][0].pop(k)
        if val is not None:
            receipt["records"][0][k] = val
        assert not valid_cached_profile(receipt, sig, 8192)
        assert [r["parent_batch"] for r in measured_candidates(receipt)] == [2048, 256]
        receipt["records"][0][k] = old
    sig.pop("inference_key_protocol")
    assert not valid_cached_profile(receipt, sig, 8192)
    assert not measured_candidates(receipt)


def test_range_is_complete_for_every_rank_and_dispatch_before_reuse():
    from multigpubeamsearch.autotune import valid_cached_profile
    from multigpubeamsearch.inference_observations import valid_readings

    data = dict(fixture(), phase='inference_verified', reserve_bytes=8<<30)
    sig = data["signature"]
    sig.update(inference_sample_protocol="observed-range-v1", inference_repeats=2)
    for row in data["records"]:
        row.update(sample_protocol="observed-range-v1", repeats=2,
                   seconds=row["seconds"][:2], eager_dispatch_seconds={"1":[.01,.02]})
    assert valid_cached_profile(data, sig, 8192)
    assert measured_candidates(data)[0]["estimate"]["repeats"] == 2
    bad = data["records"][0]
    bad["eager_dispatch_seconds"]["1"].pop()
    assert not valid_cached_profile(data, sig, 8192)
    assert not valid_readings(bad)
    bad["eager_dispatch_seconds"]["1"].append(.02)
    bad["repeats"] = 3
    assert not valid_readings(bad)
    bad["seconds"].append(.7)
    bad["eager_dispatch_seconds"]["1"].append(.03)
    assert valid_readings(bad) and not valid_cached_profile(data, sig, 8192)
    for key in ("repeats", "sample_protocol"):
        bad.pop(key)
    assert not valid_readings(bad)


def test_installed_versioned_range_calls_rust_and_preserves_the_declared_count(monkeypatch):
    from multigpubeamsearch import rust_control
    from multigpubeamsearch.calibration_stats import InferenceRange
    from multigpubeamsearch.autotune import select_inference
    from multigpubeamsearch.errors import NativeUnavailable
    try:
        native = rust_control.extension()
    except (NativeUnavailable, ImportError):
        pytest.skip("requires the installed Rust extension")
    if not hasattr(native, "INFERENCE_SAMPLE_PROTOCOL"):
        pytest.skip("legacy Rust extension")
    timing = dict(inference_sample_protocol="observed-range-v1", inference_repeats=2)
    rows = [InferenceRange(str(b), 30, (.2, t), True, True)
            for b, values in [(3,(.9,1.)), (6,(.3,.4))] for t in values]
    value = rust_control.inference_select_compatible(rows, "3", timing=timing)
    assert value is not None
    assert value[0].profile == "6" and value[0].repeats == 2
    with pytest.raises(ValueError, match="incomplete"):
        select_inference(rows[:-1], baseline="3", timing=timing)
    # An older module may still implement an unversioned selector but
    # cannot interpret the shorter cohort. Use the same Python criterion.
    monkeypatch.setattr(rust_control, "extension", lambda: object())
    assert select_inference(rows, baseline="3", timing=timing) == value
