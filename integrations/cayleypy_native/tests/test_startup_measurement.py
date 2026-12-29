"""Exercise the rank protocol, including an OOM beside a broken peer."""
import pytest

from multigpubeamsearch.beam_capacity import CapacityRejected
from multigpubeamsearch import plan_session as planner


def install_ranks(monkeypatch, *, arena_binding, layout=None):
    class Rank:
        def __init__(self, command, environment, *args, **kw):
            self.env = environment
            self.rank = int(environment["RANK"])
            self.requests = []
            self.reject = False
            self.override = layout or {}

        def send_request(self, request):
            self.requests.append(request)

        def receive(self):
            if not self.requests:
                ready = dict(ready=True, rank=self.rank, startup_protocol="cuda-setup-v1",
                             component_protocol="persistent-exact-capacity-v1")
                if arena_binding:
                    ready["single_frontier_binding"] = 1
                return ready
            req = self.requests[-1]
            if req.get("prepare_component"):
                return dict(prepared=True, rank=self.rank)
            if req.get("run_component"):
                return {"rank": self.rank}
            if self.reject:
                return dict(capacity_rejected=True, admitted=False, reason="allocation")
            charge = int(dict(self.env, **req["environment"]).get("BEAM_GPU_HEADROOM_BYTES", "0"))
            row = dict(GLOBAL_BEAM_WIDTH_EFFECTIVE=req["beam"], BEAM_WIDTH_ALIGNMENT=2,
                       WORLD_SIZE=2, LOCAL_RANK=self.rank, SHARD_COUNT=1,
                       B_MICRO=1, STREAM4_BATCH_ALIGNMENT=1,
                       estimated_required_device_bytes=60, gpu_budget_bytes=100-charge,
                       final_history_entry_bytes=4, gpu_headroom_bytes=charge)
            if req.get("measure_startup"):
                row["startup_overhead_bytes"] = (40, 13)[self.rank]
            if callable(self.override):
                return self.override(req, row)
            row.update(self.override)
            return dict(admitted=True, plan=row)

        def close(self):
            pass

    monkeypatch.setattr(planner, "InferenceSession", Rank)


def launch(monkeypatch, tmp_path, env=None, *, arena_binding=False):
    install_ranks(monkeypatch, arena_binding=arena_binding)
    session = planner.NativePlanSession("runner", env or {}, 2, tmp_path / "plan", deadline=None)
    session.arm_startup_measurement()
    return session


def test_partial_oom_then_real_charge_reaches_component(monkeypatch, tmp_path):
    with launch(monkeypatch, tmp_path) as session:
        a, b = session.sessions
        a.reject = True
        with pytest.raises(CapacityRejected):
            session.admit(100, {})
        assert session.startup is None
        a.reject = False
        rows = session.admit(63, {})
        assert [r["gpu_headroom_bytes"] for r in rows] == [40, 40]
        assert session.startup == dict(beam=63, measured_by_rank=[40, 13], headroom_bytes=40)
        session.admit(64, {})
        session.measure_components(64, {})
        for rank in (a, b):
            assert [r.get("measure_startup") for r in rank.requests[:4]] == [True, True, None, None]
            assert rank.requests[-2]["environment"]["BEAM_GPU_HEADROOM_BYTES"] == "40"
        with pytest.raises(ValueError, match="cannot tune"):
            session.admit(63, {"BEAM_GPU_HEADROOM_BYTES": "0"})


def test_ignore_no_malformed_peer_even_during_oom(monkeypatch, tmp_path):
    with launch(monkeypatch, tmp_path) as session:
        a, b = session.sessions
        a.reject = True
        b.override["startup_overhead_bytes"] = False
        with pytest.raises(ValueError, match="overhead"):
            session.admit(63, {})
        a.reject = False
        b.override = dict(final_history_entry_bytes=8)
        with pytest.raises(ValueError, match="history"):
            session.admit(63, {})


def test_explicit_reserve_is_never_retuned(monkeypatch, tmp_path):
    with launch(monkeypatch, tmp_path, {"BEAM_GPU_HEADROOM_BYTES": "17"}) as session:
        session.admit(63, {})
        assert session.startup is None
        a, b = session.sessions
        assert not any(q.get("measure_startup") for q in b.requests)
        a.reject = True
        b.override["gpu_headroom_bytes"] = 0
        with pytest.raises(ValueError, match="charge"):
            session.admit(63, {})


def test_changed_graphs_are_uploaded_at_same_width_and_only_once(monkeypatch, tmp_path):
    def layout(req, row):
        charge = row['gpu_headroom_bytes']
        row['estimated_required_device_bytes'] = 50
        row['SHARD_COUNT'] = 2 if charge == 40 else 1
        if req.get('measure_startup') and charge:
            row['startup_overhead_bytes'] = (34, 43)[row['LOCAL_RANK']]
        return dict(admitted=True, plan=row)

    with launch(monkeypatch, tmp_path) as session:
        for rank in session.sessions:
            rank.override = layout
        first = session.admit(63, {})
        assert first[0]['SHARD_COUNT'] == 2
        final = session.confirm_startup(63, {}, first)
        assert [p['SHARD_COUNT'] for p in final] == [1, 1]
        assert [p['gpu_headroom_bytes'] for p in final] == [43, 43]
        assert session.startup['measured_by_rank'] == [40, 43]
        assert session.confirm_startup(63, {}, final) == final
        for rank in session.sessions:
            assert [r['environment'].get('BEAM_GPU_HEADROOM_BYTES') for r in rank.requests
                    if r.get('measure_startup')] == [None, '40', '43']


@pytest.mark.parametrize('reject_terminal', [False, True])
def test_final_width_must_fit_real_setup_on_both_ranks(monkeypatch, tmp_path, reject_terminal):
    from multigpubeamsearch.maximum_beam import size_regular

    def layout(req, row):
        if (reject_terminal and req.get('measure_startup') and req['beam'] > 13
                and row['LOCAL_RANK'] == 1):
            return dict(capacity_rejected=True, admitted=False, reason='CUDA setup allocation')
        row.update(preferred_sort_slots=1, preferred_ring_count=1, resident_staging_slots=1,
                   STREAM4_ACTIVE_SORT_SLOTS=1, RING_COUNT=1, STREAM3_RING_SLOTS=1,
                   STREAM1_CONCURRENCY=1)
        return dict(admitted=True, plan=row)

    with launch(monkeypatch, tmp_path) as session:
        for rank in session.sessions:
            rank.override = layout
        result = size_regular(16, admit=session.admit, deadline=float('inf'),
                              confirm=session.confirm_startup)
        expected = 13 if reject_terminal else 16
        assert result['effective_beam'] == session.startup['beam'] == expected
        assert result['global_optimum_proven'] == (not reject_terminal)
        for rank in session.sessions:
            probes = [q['beam'] for q in rank.requests if q.get('measure_startup')]
            assert expected in probes
            if not reject_terminal:
                assert probes == [8, 16]  # arithmetic interior, one terminal upload
        if reject_terminal:
            with pytest.raises(CapacityRejected):
                session.confirm_startup(16, {}, session.admit(16, {}))

    directory = tmp_path / 'fresh'
    directory.mkdir()
    with launch(monkeypatch, directory) as fresh:
        for rank in fresh.sessions:
            rank.override = layout
        fresh.reuse_startup(dict(startup=session.startup, plans=result['plans']), expected)
        fresh.arm_startup_measurement()
        fresh.confirm_startup(expected, {}, fresh.admit(expected, {}))
        assert not any(r.get('measure_startup') for r in fresh.sessions[0].requests)


@pytest.mark.parametrize('closed, fail', [(False, True), (True, False)])
def test_changed_queue_confirms_on_production_environment(monkeypatch, tmp_path, closed, fail):
    with launch(monkeypatch, tmp_path) as session:
        rank_type = type(session.sessions[0])
        receive = rank_type.receive
        observed = []

        def respond(self):
            reply = receive(self)
            if 'plan' not in reply:
                return reply
            req = self.requests[-1]
            plan = reply['plan']
            plan['RING_COUNT'] = int(req['environment'].get('BEAM_RING_COUNT', 2))
            plan['estimated_required_device_bytes'] = 50
            if req.get('measure_startup'):
                observed.append((self.rank, plan['RING_COUNT'], self.env.get('BEAM_STREAM2_SUFFIX_RADIUS')))
                if plan['RING_COUNT'] == 3 and self.rank == 1:
                    if fail:
                        return dict(capacity_rejected=True, admitted=False, reason='CUDA setup allocation')
                    plan['startup_overhead_bytes'] = 47
            return reply

        monkeypatch.setattr(rank_type, 'receive', respond)
        control = session.admit(63, {})
        request = {'BEAM_RING_COUNT': '3'}
        other = session.admit(63, request)
        if closed:
            session.close()
        env = {'BEAM_STREAM2_SUFFIX_RADIUS': '2', 'BEAM_GPU_HEADROOM_BYTES': '40'}
        args = dict(runner='runner', environment=env, directory=tmp_path, deadline=None)
        assert session.confirm_choice(63, {}, control, **args) == control
        assert len(observed) == 2
        if fail:
            with pytest.raises(CapacityRejected):
                session.confirm_choice(63, request, other, **args)
            assert env['BEAM_GPU_HEADROOM_BYTES'] == '40'
            assert session.confirm_choice(63, {}, control, **args) == control
        else:
            final = session.confirm_choice(63, request, other, **args)
            assert [p['gpu_headroom_bytes'] for p in final] == [47, 47]
            assert env['BEAM_GPU_HEADROOM_BYTES'] == '47'
            assert observed[-2:] == [(0, 3, '2'), (1, 3, '2')]
        assert len(observed) == 4


def test_cache_cannot_define_its_own_required_parallelism():
    from multigpubeamsearch.maximum_beam import parallel_plan
    incumbent = dict(preferred_ring_count=2, resident_staging_slots=1, preferred_sort_slots=1)
    pinned = dict(incumbent, preferred_ring_count=1, RING_COUNT=1, STREAM3_RING_SLOTS=1,
                  STREAM4_ACTIVE_SORT_SLOTS=1, STREAM1_CONCURRENCY=1)
    assert parallel_plan([pinned])
    assert not parallel_plan([pinned], control=[incumbent])


def test_charge_explains_rejection_without_uploading_every_interior_width(monkeypatch, tmp_path):
    from multigpubeamsearch.maximum_beam import size_regular

    def layout(req, row):
        k = req["beam"]
        row.update(preferred_sort_slots=1, preferred_ring_count=1, resident_staging_slots=1,
                   STREAM4_ACTIVE_SORT_SLOTS=1, RING_COUNT=1, STREAM3_RING_SLOTS=1,
                   STREAM1_CONCURRENCY=1, estimated_required_device_bytes=k)
        if k > row["gpu_budget_bytes"]:
            return dict(capacity_rejected=True, admitted=False, reason="known charge")
        if req.get("measure_startup") and k == 60:
            row["startup_overhead_bytes"] = 50
        return dict(admitted=True, plan=row)

    with launch(monkeypatch, tmp_path) as session:
        for rank in session.sessions:
            rank.override = layout
        result = size_regular(60, admit=session.admit, deadline=float("inf"),
                              confirm=session.confirm_startup)
        assert result["effective_beam"] == 50
        for rank in session.sessions:
            assert [q["beam"] for q in rank.requests if q.get("measure_startup")] == [30, 60, 50]


def test_oom_switches_only_the_loaded_frontier_before_binding(monkeypatch, tmp_path):
    key = "BEAM_SINGLE_FRONTIER"

    def layout(req, row):
        env = req["environment"]
        recover = req.get("measure_startup") and req["beam"] == 60 and key not in env
        row.update(single_frontier_binding=1, single_frontier=int(bool(recover) or env.get(key, "0")),
                   SHARD_COUNT=5, STREAM5_SHARED_SLOT=0, STREAM1_CONCURRENCY=1,
                   preferred_sort_slots=1, preferred_ring_count=1, resident_staging_slots=1,
                   STREAM4_ACTIVE_SORT_SLOTS=2 if recover else int(env.get("BEAM_STREAM4_ACTIVE_SORT_SLOTS", 1)),
                   STREAM4_BATCH_CANDIDATES=16, RING_COUNT=1, STREAM3_RING_SLOTS=1)
        result = dict(admitted=True, plan=row)
        if recover:
            result["single_frontier_recovery"] = True
        return result

    with launch(monkeypatch, tmp_path, arena_binding=True) as session:
        a, b = session.sessions
        a.override = b.override = layout
        small = session.admit(20, {})
        initial = session.admit(60, {})
        assert initial[0]["single_frontier"] == 0
        chosen = session.confirm_startup(60, {}, initial)
        assert chosen[0]["single_frontier"] == 1 and chosen[0]["SHARD_COUNT"] == 5
        assert session.startup["single_frontier_recovery"]
        assert not planner._matches_execution(small, [dict(p, single_frontier=1) for p in small])
        assert planner._matches_execution(chosen, session.admit(60, {}))
        assert session.admit(20, {})[0]["single_frontier"] == 0
        session.bind_exchange(chosen)
        session.measure_components(60, planner.recovery_schedule(chosen))
        for rank in (a, b):
            assert sum(q.get("measure_startup", False) for q in rank.requests if q.get("beam") == 60) == 1
            actual = rank.requests[-2]["environment"]
            assert (actual[key], actual["BEAM_SHARD_COUNT"], actual["BEAM_STREAM4_ACTIVE_SORT_SLOTS"]) == ("1", "5", "2")
        with pytest.raises(ValueError, match="bound single_frontier"):
            session.admit(60, {key: "0"})
        b.override = dict(single_frontier_binding=1, single_frontier=0)
        with pytest.raises(ValueError, match="single_frontier"):
            session.admit(60, {})


def test_readmission_retains_physical_rescue_only_for_the_same_control(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from multigpubeamsearch import inference_admission, models
    from multigpubeamsearch.options import NativeOptions

    key = "BEAM_SINGLE_FRONTIER"
    charge = "BEAM_GPU_HEADROOM_BYTES"
    uploads = []

    def layout(req, row):
        env = req["environment"]
        batch = int(env["BEAM_B_MICRO"])
        measure = req.get("measure_startup", False)
        # Arithmetic alone always proposes double. Only the actual upload
        # discovers that the first batch needs one arena.
        recover = measure and batch == 2 and key not in env
        arena = int(recover or env.get(key, "0"))
        if measure:
            uploads.append((batch, row["LOCAL_RANK"]))
            if batch == 1:
                row["startup_overhead_bytes"] = 23
        row.update(B_MICRO=batch, SHARD_COUNT=5, STREAM5_SHARED_SLOT=0, STREAM1_CONCURRENCY=1,
                   single_frontier_binding=1, single_frontier=arena,
                   preferred_sort_slots=1, preferred_ring_count=1, resident_staging_slots=1,
                   STREAM4_ACTIVE_SORT_SLOTS=1 + arena, STREAM4_BATCH_CANDIDATES=16,
                   RING_COUNT=1, STREAM3_RING_SLOTS=1, ring_depth_tuning=1)
        return dict(admitted=True, plan=row, single_frontier_recovery=recover)

    install_ranks(monkeypatch, arena_binding=True, layout=layout)
    monkeypatch.setattr(models, "verify_prepared_model", lambda *args: None)
    data = dict(parent_batch=2, signature={"world_size": 2}, estimate={"median": 1.},
                records=[dict(batch=b, device=r, parents=4, seconds=[1.] * 6,
                              torch_reserved_peak_bytes=0, correctness_passed=True, numeric_error=0)
                         for b in (2, 1) for r in (0, 1)])
    challenger = dict(data, parent_batch=1)
    env = {}

    def admit(name, trial=None):
        run = tmp_path / name
        run.mkdir()
        _, owner = inference_admission.admit_inference(
            None, SimpleNamespace(backend="ensemble"), None, NativeOptions(report_calibration=False),
            (0, 1), 60, run, env, "runner", data, challenger=trial, retain_session=True,
            previous_admission=data.get("inference_admission"))
        return owner

    with admit("control"):
        assert env[key] == "1" and env[charge] == "40"
    # A rejected optional comparison closed the planner but left B unchanged.
    with admit("retained") as owner:
        assert owner.startup["single_frontier_recovery"]
        assert uploads == [(2, 0), (2, 1)]
        assert env[key] == "1" and env[charge] == "40"
        assert "BEAM_FINAL_BIRTH_PLACEMENT" not in env
        for rank in owner.sessions:
            request = rank.requests[0]["environment"]
            assert charge not in rank.env and request[charge] == "40"
            assert request[key] == "1" and request["BEAM_STREAM4_ACTIVE_SORT_SLOTS"] == "2"
    with admit("changed", challenger) as owner:
        assert uploads == [(2, 0), (2, 1), (1, 0), (1, 1)]
        assert env[key] == "0" and env[charge] == "23" and env["BEAM_SHARD_COUNT"] == "5"
        assert not owner.startup.get("single_frontier_recovery")


def test_slot_is_negotiated_once_then_locked_for_components(monkeypatch, tmp_path):
    with launch(monkeypatch, tmp_path) as session:
        session._supports_slot_binding = True
        a, b = session.sessions
        # Each automatic K is free to use a different layout until selection.
        a.override = b.override = dict(STREAM5_SHARED_SLOT=0)
        small = session.admit(20, {})
        a.override = b.override = dict(STREAM5_SHARED_SLOT=1)
        large = session.admit(60, {})
        session.bind_exchange(large)
        assert "BEAM_STREAM5_SHARED_SLOT" not in a.requests[-1]["environment"]
        session.measure_components(60, {})
        for rank in (a, b):
            assert rank.requests[-2]["environment"]["BEAM_STREAM5_SHARED_SLOT"] == "1"
        assert not planner._matches_execution(small, [dict(p, STREAM5_SHARED_SLOT=1) for p in small])
        assert planner._layout(large) == planner._layout(
            [dict(row, history_shared_available_bytes=100) for row in large])
        with pytest.raises(ValueError, match="bound Stream5"):
            session.admit(60, dict(BEAM_STREAM5_SHARED_SLOT="0"))
        b.override = dict(STREAM5_SHARED_SLOT=0)
        with pytest.raises(ValueError, match="STREAM5_SHARED_SLOT"):
            session.admit(60, {})


def test_interior_setup_can_explain_an_earlier_oom(monkeypatch, tmp_path):
    from multigpubeamsearch.maximum_beam import size_regular

    def layout(req, row):
        k = req["beam"]
        row.update(preferred_sort_slots=1, preferred_ring_count=1, resident_staging_slots=1,
                   STREAM4_ACTIVE_SORT_SLOTS=1, RING_COUNT=1, STREAM3_RING_SLOTS=1,
                   STREAM1_CONCURRENCY=1, estimated_required_device_bytes=k)
        if k > row["gpu_budget_bytes"] or (k > 50 and req.get("measure_startup")):
            return dict(capacity_rejected=True, admitted=False, reason="capacity")
        if req.get("measure_startup") and k != 45 and row["LOCAL_RANK"] == 1:
            row["startup_overhead_bytes"] = 50
        return dict(admitted=True, plan=row)

    with launch(monkeypatch, tmp_path) as session:
        for rank in session.sessions:
            rank.override = layout
        result = size_regular(90, admit=session.admit, deadline=float("inf"),
                              confirm=session.confirm_startup)
        assert result["effective_beam"] == session.startup["beam"] == 50
        assert result["upper_rejected_beam"] == 51
        assert session.startup["measured_by_rank"] == [40, 50]
        assert [r["recovery_repriced_upper"] for r in result["sizing_checks"]
                if "recovery_repriced_upper" in r] == [60]
        for rank in session.sessions:
            assert [q["beam"] for q in rank.requests if q.get("measure_startup")] == [45, 60, 30, 50]
