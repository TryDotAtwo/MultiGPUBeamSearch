"""Public adapter boundary for native runners without component timers."""
from types import SimpleNamespace

import pytest

from multigpubeamsearch import adaptive_profiles as adaptive, pipeline_autotune
from multigpubeamsearch.calibration_stats import Measurement
from multigpubeamsearch.forward_work import WorkHistory


@pytest.mark.parametrize("persistent,history", [
    (True, WorkHistory()), (True, WorkHistory(1, 1, 1)),
    (True, WorkHistory(1, 1, 10000)), (False, WorkHistory(1, 1, 10000)),
])
def test_full_only_closes_planner_prices_remaining_layers_and_keeps_all_schedules(
        monkeypatch, tmp_path, persistent, history):
    micro = 8192
    width = 262144
    admitted, launches, closed = [], [], []
    def plan(env, rank):
        return dict(frontier_state_capacity=width//2, GLOBAL_BEAM_WIDTH_EFFECTIVE=width,
                    WORLD_SIZE=2, LOCAL_RANK=rank, B_MICRO=int(env["BEAM_B_MICRO"]),
                    SHARD_COUNT=int(env.get("BEAM_SHARD_COUNT", 8)),
                    STREAM3_RING_SLOTS=int(env.get("BEAM_STREAM3_RING_SLOTS", 2)),
                    STREAM4_ACTIVE_SORT_SLOTS=int(env.get("BEAM_STREAM4_ACTIVE_SORT_SLOTS", 1)),
                    STREAM4_BATCH_CANDIDATES=int(env.get("BEAM_STREAM4_BATCH_CANDIDATES", 4096)),
                    SHARD_CAPACITY_CANDIDATES=524288, STREAM4_BATCH_ALIGNMENT=1024,
                    BEAM_WIDTH_ALIGNMENT=1, gpu_budget_bytes=12 << 30,
                    estimated_required_device_bytes=1 << 30)
    class Probe:
        def __init__(self,*args,deadline,**kw):
            self.deadline=deadline
        def admit(self, env):
            assert env["BEAM_ENSEMBLE_INFERENCE_MICRO"] == str(micro)
            admitted.append(dict(env))
            return [plan(env,r) for r in (0,1)]
        def measure(self,env,plans):
            assert not persistent or closed == [True]
            launches.append(env)
            seconds = .5 if plans[0]["B_MICRO"] == width//2 else 1.
            return [Measurement("", width, (.2,seconds), True, True)]*5

    def legal_options(shape, control, context, **kw):
        # Both the scheduling domain and its physical pruning are real.
        # Use four of its admitted alternatives as the legacy runner's ABI.
        generated, trace = generate(shape, control, context, **kw)
        rows = dict(generated)
        names = ("shards-9","staging-7","staging-3","outer-131072")
        return [(str(i),rows[name]) for i,name in enumerate(names)], trace
    generate = adaptive.proposals
    monkeypatch.setattr(adaptive, "proposals", legal_options)
    monkeypatch.setattr(adaptive, "context", lambda *args:
        dict(budget_bytes=12 << 30, hardware=[dict(sm_count=40, l2_bytes=3<<20)]))
    monkeypatch.setattr(pipeline_autotune, "NativePipelineProbe", Probe)
    monkeypatch.setattr(pipeline_autotune, "verify_prepared_model", lambda *a:None)
    session = SimpleNamespace(close=lambda:closed.append(True), set_deadline=lambda t:None,
                              supports_components=False, startup_seconds=.1) if persistent else None
    result=pipeline_autotune.tune_downstream(SimpleNamespace(move_count=3), SimpleNamespace(backend="ensemble"),
        SimpleNamespace(build_metadata=dict(shape={"storage_len":32}, frontier_calibration_protocol="natural-growth-v1")),
        SimpleNamespace(calibration_pipeline_seconds=600,calibration_max_batch=micro,calibration_full_frontier=True),
        [0,1],width,tmp_path,{},"runner",dict(parent_batch=micro,phase="inference_verified",
        reserve_bytes=64,estimate=dict(median=.1/width)),planning_session=session,
        forward_depth_limit=12000,prior_work=history)
    trace = result["adaptive_search"]
    assert result["environment"] == admitted[-1]
    if history.full_layers <= 1:
        assert len(launches) == 1 and len(admitted) == 2
        assert result["selection"] == "baseline"
    else:
        assert trace["decisions"][0]["considered"] == 4
        assert result["environment"]["BEAM_B_MICRO"] == str(width//2)
        assert result["selection"] == "3" and result["estimate"]["median"] == .5/width
        assert all(env["BEAM_ENSEMBLE_INFERENCE_MICRO"] == str(micro) for env in launches)
