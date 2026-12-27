"""Exercise the rank protocol, including an OOM beside a broken peer."""
import pytest

from multigpubeamsearch.beam_capacity import CapacityRejected
from multigpubeamsearch import plan_session as planner


def launch(monkeypatch, tmp_path, env=None):
    class Rank:
        def __init__(self, command, environment, *args, **kw):
            self.env = environment
            self.rank = int(environment["RANK"])
            self.requests = []
            self.reject = False
            self.override = {}

        def send_request(self, request):
            self.requests.append(request)

        def receive(self):
            if not self.requests:
                return dict(ready=True, rank=self.rank, startup_protocol="cuda-setup-v1",
                            component_protocol="persistent-exact-capacity-v1")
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
            row.update(self.override)
            return dict(admitted=True, plan=row)

        def close(self):
            pass

    monkeypatch.setattr(planner, "InferenceSession", Rank)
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
