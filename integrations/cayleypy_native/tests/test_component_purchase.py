"""One acquisition can be useful, unaffordable or unable to justify a full comparison."""
import time

import pytest

from multigpubeamsearch.bayesian_selector import FullStepSelector
from multigpubeamsearch.beam_geometry import Shape
from multigpubeamsearch.calibration_stats import Measurement
from multigpubeamsearch.component_purchase import ComponentPurchase
from multigpubeamsearch.forward_work import WorkHistory


def exercise(history, *, cost=.1, seconds=120., same=False, full=True):
    shape = Shape(256, 1, 4, 3, 16, alignment=8)
    env = dict(BEAM_B_MICRO="4", BEAM_ENSEMBLE_INFERENCE_MICRO="4",
               BEAM_STREAM3_RING_SLOTS="1", BEAM_SHARD_COUNT="2",
               BEAM_STREAM4_ACTIVE_SORT_SLOTS="1", BEAM_STREAM4_BATCH_CANDIDATES="8")
    plan = dict(WORLD_SIZE=1, LOCAL_RANK=0, GLOBAL_BEAM_WIDTH_EFFECTIVE=256,
                frontier_state_capacity=256, SHARD_COUNT=2, STREAM4_BATCH_CANDIDATES=8)
    base = dict(name="baseline", environment=env, plans=[plan], estimate=dict(
        service_work_seconds=1., stream3_seconds=.05, stream4_seconds=.8, union_seconds=.05,
        transport_seconds=0., inference_seconds=.1))
    selector = FullStepSelector(256, 3, 1000, history=history)
    samples = [Measurement("baseline",256,(1.,),True,True)] * 5
    selector.observe(base, samples, 6.)
    launched = []

    class Probe:
        def admit(self, e):
            launched.append(e["BEAM_STREAM4_BATCH_CANDIDATES"])
            return [dict(plan, STREAM4_BATCH_CANDIDATES=int(launched[-1]))]

        def measure_components(self, env, plans, move_count):
            return [dict(outer_candidates=12,shard_capacity=160,sort_jobs_concurrent=1,
                stream3_seconds=[.05/64]*5,stream4_group_seconds=[.8/(48 if same else 96)]*5,
                union_seconds=[.025]*5,transport=[])]

    purchase = ComponentPurchase(shape, dict(parent_batch=4, estimate=dict(median=.1/256)),
        selector, Probe(), time.monotonic()+seconds, cost, row_factor=1, ring_limit=16)
    # The best measured opportunity may appear after several cheaper alternatives.
    choices = [(f'alias-{i}',dict(env,BEAM_B_MICRO=str(i))) for i in (8,12,16,20)]
    choices.append(("last",dict(env,BEAM_STREAM4_BATCH_CANDIDATES="16")))
    rows = list(purchase.acquire(choices,base,samples,dict(tested=[base]),full=full))
    return launched, rows, purchase.trace, samples


def test_cold_short_and_insufficient_budget_do_not_buy_components():
    for history,kw in [(WorkHistory(),{}), (WorkHistory(1,1,1),{}),
                       (WorkHistory(1,1,900),dict(cost=120.)),
                       (WorkHistory(1,1,900),dict(seconds=5.))]:
        launched, rows, _, _ = exercise(history, **kw)
        assert not launched and not rows


def test_observed_service_can_cancel_the_contingent_full_trial():
    history = WorkHistory(1,1,900)
    launched, rows, trace, _ = exercise(history)
    assert launched[0] == "16" and rows[0]["name"] == "last"
    assert trace["observations"][0]["measured"] == pytest.approx(.6)
    launched, rows, trace, _ = exercise(history,same=True)
    assert launched and not any(row["name"] == "last" for row in rows)
    assert trace["incomplete_full_grid"]


def test_component_only_mode_never_launches_a_full_trial():
    launched, full_rows, _, proxy = exercise(WorkHistory(1,1,900), full=False)
    assert launched and not full_rows and any(x.profile=="last" for x in proxy)
