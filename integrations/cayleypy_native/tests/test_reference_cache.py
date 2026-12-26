"""Repricing after a real control and invalidating stale timing evidence."""
import json
from math import inf

from multigpubeamsearch.bayesian_selector import FullStepSelector
from multigpubeamsearch.calibration_stats import Measurement
from multigpubeamsearch.forward_work import WorkHistory
from multigpubeamsearch.reference_cache import reference_cache


def test_exact_admitted_geometry_start_and_complete_evidence(tmp_path):
    signature = dict(backend="ensemble", requested_beam_width=16,
                     gpu_uuids=["a", "b"], topology_sha256="ab", hardware_sha256="h",
                     graph="g", models="m", runner="bin", probe="operator")
    identity = dict(full_frontier=True, adaptive_context={"budget_bytes": 100}, signature=signature)
    plans = [dict(LOCAL_RANK=k, WORLD_SIZE=2, GLOBAL_BEAM_WIDTH_EFFECTIVE=16,
                  SHARD_COUNT=1, B_MICRO=4, BEAM_WIDTH_ALIGNMENT=1,
                  STREAM4_BATCH_ALIGNMENT=8, gpu_budget_bytes=100,
                  estimated_required_device_bytes=20) for k in range(2)]
    def entry(start="start-a"):
        identity["adaptive_context"]["natural_start"] = start
        return reference_cache(tmp_path, identity, plans, 6)
    control = entry()
    rows = [Measurement("baseline", 16, (.7, .8), True, True)] * 5
    control.save(rows, 6.)
    plans[1]["gpu_budget_bytes"] += 1
    identity["adaptive_context"]["budget_bytes"] += 1
    assert entry().read()[1] == 6.
    assert entry("start-b").read() is None
    plans[1]["STREAM3_RING_SLOTS"] = 2
    assert entry().read() is None
    del plans[1]["STREAM3_RING_SLOTS"]
    signature["gpu_uuids"].reverse()
    assert entry().read() is None
    signature["gpu_uuids"].reverse()
    stored = json.loads(control.path.read_text())
    stored["measurements"][0]["seconds_by_rank"].pop()
    control.path.write_text(json.dumps(stored))
    assert entry().read() is None


def test_first_trial_pays_for_control_then_reconsiders_from_live_evidence():
    control = dict(name="baseline", estimate={"service_work_seconds": 1.})
    other = dict(name="other", estimate={"service_work_seconds": .5})
    samples = [Measurement("baseline", 16, (1.,), True, True)] * 5
    # Expected exposure of 60 layers. Candidate-only credit is positive,
    # but remeasuring a control costs another six seconds.
    selector = FullStepSelector(16, 2, 104, history=WorkHistory(1, 1, 80))
    selector.observe(control, samples, 6.)
    assert list(selector.optional([other], samples, inf))
    selector.defer_reference(6., lambda _: (_ for _ in ()).throw(AssertionError()))
    assert not list(selector.optional([other], samples, inf))
    price = selector.trace["decisions"][-1]["candidates"][0]
    assert price["reference_refresh_seconds"] == 6. and price["net_expected_seconds"] < 0

    # Longer exposure pays for the control. Slow initialization in that
    # transaction now rules out the challenger. There must be no second launch.
    long = FullStepSelector(16, 2, 1004, history=WorkHistory(1, 1, 1000))
    long.observe(control, samples, 6.)
    # A fast live control makes a fixed per-launch cost decisive.
    live = [Measurement("baseline", 16, (.001,), True, True)] * 5
    long.defer_reference(6., lambda _: (control, live, 5.))
    assert not list(long.optional([other], samples, inf))
    assert samples == live and long.trace["reference_source"] == "refreshed_for_comparison"
    assert long.trace["decisions"][0]["probe"] == "other"
    assert long.trace["decisions"][1]["probe"] is None
