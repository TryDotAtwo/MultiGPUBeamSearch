from dataclasses import asdict
from types import SimpleNamespace
from math import inf

from multigpubeamsearch import owner_calibration as owner
from multigpubeamsearch.options import NativeOptions
from multigpubeamsearch.calibration_stats import Measurement
from multigpubeamsearch.bayesian_selector import FullStepSelector
from multigpubeamsearch.forward_work import WorkHistory


def test_frozen_geometry_measures_only_full_cohorts_and_readmits(monkeypatch):
    opts=NativeOptions()
    monkeypatch.setattr(owner,'rank_frontier_counts',lambda plans:[p['frontier_state_capacity'] for p in plans])
    def plans(env):
        return [dict(dict.fromkeys(owner._GEOMETRY,1),WORLD_SIZE=2,LOCAL_RANK=i,
                     GLOBAL_BEAM_WIDTH_EFFECTIVE=128,frontier_state_capacity=64,
                     STREAM3_OWNER_TILED=int(env.get("BEAM_STREAM3_OWNER_TILED",0)),
                     STREAM5_SHARED_SLOT=int(env.get("BEAM_STREAM5_SHARED_SLOT",0)))
                for i in range(2)]
    def cohort(name,a,b):
        return [Measurement(name,128,(a,b),True,True) for _ in range(5)]
    measured=[]
    def measure(env,plan):
        measured.append(env)
        return cohort('',.25,.70 if plan[0]['STREAM3_OWNER_TILED'] and plan[0]['STREAM5_SHARED_SLOT'] else 1.1)
    probe=SimpleNamespace(admit=plans,measure=measure)
    data=dict(selection='baseline',environment={},pipeline_verified=True,
              tested=[dict(name='baseline',plans=plans({}), estimate=dict(
                  service_work_seconds=1., stream3_seconds=.5, transport_seconds=.5))],
              measurements=[asdict(m) for m in cohort('baseline',1.,1.)])
    def previous(count):
        selector = FullStepSelector(128, 2, 10007, history=WorkHistory(1, 1, count))
        selector.observe(data['tested'][0], cohort('baseline',1.,1.), 8.)
        return selector
    selector=previous(1)
    assert not owner.adapt_owner(data,probe,opts,{},selector,inf)
    assert not measured
    selector=previous(10000)
    refreshed=[]
    def fresh_control(seconds):
        assert seconds > 0 and not measured
        refreshed.append(True)
        return data["tested"][0], cohort("baseline", .98, .99), 7.
    selector.defer_reference(8., fresh_control)
    selected=owner.adapt_owner(data,probe,opts,{},selector,inf)
    assert refreshed == [True]
    assert data["measurements"][0]["seconds_by_rank"] == (.98, .99)
    assert data["full_comparison_measurements"] == data["measurements"]
    assert selector.pending_reference is None
    assert selected=={'BEAM_STREAM3_OWNER_TILED':'1','BEAM_STREAM5_SHARED_SLOT':'1'}
    assert len(measured)==3
    assert owner.adapt_owner(data,probe,opts,{},selector,inf,cached=True)==selected
    assert len(measured)==3
    assert owner.alternatives(NativeOptions(stream3_owner_tiled=False,stream5_shared_slot=False),{})=={}
    assert owner.alternatives(opts,selected)=={}
    probe.admit=lambda env:plans({})
    assert not owner.adapt_owner(data,probe,opts,{},selector,inf)
    assert len(measured)==3
