import pytest
from multigpubeamsearch.maximum_beam import capacity_seed, refine_maximum
from multigpubeamsearch.beam_capacity import CapacityRejected


def cohort(batch, reserve, seconds):
    return [dict(batch=batch,device=rank,parents=8192,
        seconds=[seconds]*7,torch_reserved_peak_bytes=reserve,
        correctness_passed=True,numeric_error=0) for rank in range(2)]


def test_maximum_frontier_reserves_fastest_verified_batch_first():
    calibration=dict(signature=dict(world_size=2,max_batch=8192),
        parent_batch=8192,estimate=dict(median=0.5/16384),
        records=cohort(8192,8<<30,.5)+cohort(256,400<<20,.6))
    seed=capacity_seed(calibration)
    assert seed['parent_batch']==8192
    assert seed['reserve_bytes']==(8<<30)
    assert calibration['parent_batch']==8192
    assert seed['capacity_bootstrap']['unconstrained_batch']==8192


def test_sizing_keeps_the_calibrated_control_when_the_faster_median_overlaps():
    from multigpubeamsearch.calibration_stats import Measurement, select

    rows = cohort(256, 400 << 20, .5) + cohort(8192, 8 << 30, .45)
    rows[-1]['seconds'][-1] = .55
    samples = [Measurement(str(a['batch']), 16384, (x, y), True, True)
               for a, b in (rows[:2], rows[2:])
               for x, y in zip(a['seconds'], b['seconds'])]
    winner, rejected = select(samples, baseline='256')
    assert winner.profile == '256' and '8192' in rejected
    data = dict(signature=dict(world_size=2, max_batch=8192, probe_parents=8192,
                               requested_beam_width=16384),
                parent_batch=int(winner.profile), records=rows, stat_rejected=rejected)
    seed = capacity_seed(data)
    assert seed['parent_batch'] == 256 and seed['reserve_bytes'] == (512 << 20)
    assert seed['records'] == rows

    def tune(width, index):
        return dict(data, signature=dict(data['signature'], requested_beam_width=width))
    def unexpected(*_):
        pytest.fail('an unchanged control must not trigger a second discovery')

    capacity, final = refine_maximum({'effective_beam': 32769}, seed,
                                     tune=tune, discover=unexpected)
    assert final['signature']['requested_beam_width'] == capacity['effective_beam'] == 32769
    assert final['parent_batch'] == seed['parent_batch']
    assert final['reserve_bytes'] == seed['reserve_bytes']

    # A changed control requires one admission, then a new exact K binding
    # even if both K values have the same helper workload.
    calls = []
    def discover(chosen, index):
        calls.append(chosen['parent_batch'])
        return {'effective_beam': 32768}
    capacity, final = refine_maximum({'effective_beam': 32769},
        dict(parent_batch=8192, reserve_bytes=(8 << 30)),
        tune=tune, discover=discover)
    assert calls == [256]
    assert final['signature']['requested_beam_width'] == capacity['effective_beam'] == 32768
    assert [r['readmitted'] for r in capacity['inference_refinement']] == [True, False]

    data['signature']['schema'] = 3
    data['gpu_telemetry'] = {'8192': {'throttled': False}}
    with pytest.raises(CapacityRejected):
        capacity_seed(data)


def test_incomplete_small_batch_cannot_seed_capacity():
    rows=cohort(32,100<<20,1)[:1]+cohort(256,400<<20,.6)
    seed=capacity_seed(dict(signature=dict(world_size=2),parent_batch=256,
        estimate={},records=rows))
    assert seed['parent_batch']==256


def test_maximum_refreshes_on_rank_kernel_change_only():
    def result(width, second_rank_ms):
        rows = cohort(8192, 0, 1)
        for row, t in zip(rows, (1, second_rank_ms)):
            row["folded_input"] = dict(packed_ms=t, reference_ms=3, packed=t < 3)
        return dict(signature=dict(world_size=2, requested_beam_width=width),
                    records=rows, parent_batch=8192)
    calls = []

    def discover(chosen, index):
        calls.append(index)
        return {"effective_beam": 123}

    seed = capacity_seed(result(100, 2))
    cap, _ = refine_maximum({"effective_beam": 100}, seed,
        tune=lambda width, i: result(width, 4 + i), discover=discover)
    assert calls == [0]
    assert cap["effective_beam"] == 123
    assert [r["readmitted"] for r in cap["inference_refinement"]] == [True, False]


def test_capacity_requires_a_verified_cohort():
    with pytest.raises(CapacityRejected):
        capacity_seed(dict(signature=dict(world_size=2),parent_batch=256,
            estimate={},records=cohort(256,0,.6)[:1]))


def test_faster_exact_width_batch_shrinks_frontier_then_recalibrates():
    calls=[]
    def tune(width, index):
        calls.append(('tune', width))
        return dict(signature={'requested_beam_width':width},
                    parent_batch=8192, reserve_bytes=8<<30)
    def discover(chosen, index):
        calls.append(('discover', chosen['parent_batch']))
        return {'effective_beam':60}
    capacity, chosen=refine_maximum({'effective_beam':100},
        {'parent_batch':32,'reserve_bytes':700<<20},tune=tune,discover=discover)
    assert calls==[('tune',100),('discover',8192),('tune',60)]
    assert capacity['effective_beam']==60 and chosen['parent_batch']==8192
    assert chosen['signature']['requested_beam_width']==60


def test_thermal_invalidated_winner_cannot_expand_frontier():
    discoveries=[]
    def tune(width,index):
        return dict(signature={'requested_beam_width':width},parent_batch=256,
            reserve_bytes=1<<30,rejected={'8192':'GPU telemetry missing, incomplete or throttled'})
    with pytest.raises(RuntimeError,match='cannot confirm inference winner'):
        refine_maximum({'effective_beam':5_000_000},
            {'parent_batch':8192,'reserve_bytes':9<<30},tune=tune,
            discover=lambda *args:discoveries.append(args))
    assert discoveries==[]


def test_bind_only_live_identical_helper_work_and_keep_original_evidence():
    from multigpubeamsearch.autotune import _bind_same_probe
    source=dict(world_size=2,max_batch=8192,requested_beam_width=16384,
                probe_capacity=8192,probe_parents=8192,capacity_bootstrap_only=False,
                states_sha256='a',hardware_sha256='h')
    prior=dict(signature=source,records=cohort(8192,0,.6),parent_batch=8192,
        reserve_bytes=512<<20,phase='inference_verified',coarse_candidates=[8192],
        measured_candidates=[8192],capacity_limited_search=False,rejected={},
        shared_proposal=False,cache_hit=False,calibration_wall_seconds=2.,probe_process_starts=2)
    target=dict(source,requested_beam_width=240001)
    bound=_bind_same_probe(prior,target,[8192],8192)
    assert bound['signature']==target and bound['probe_process_starts']==0
    assert bound['probe_reuse']['source_requested_beam']==16384
    assert prior['signature']==source and prior['probe_process_starts']==2
    for key,val in (('states_sha256','b'),('hardware_sha256','x'),('probe_capacity',4096)):
        assert _bind_same_probe(prior,dict(target,**{key:val}),[8192],8192) is None
    assert _bind_same_probe(prior,target,[8192],8191) is None
    for key in ('cache_hit','shared_proposal','capacity_limited_search'):
        assert _bind_same_probe(dict(prior,**{key:True}),target,[8192],8192) is None


def test_resolved_width_is_an_exact_cache_key_for_the_next_integer_call(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from multigpubeamsearch import autotune, shared_profiles

    signature=dict(world_size=2, hardware_sha256='cohort')
    runtime=SimpleNamespace(runner=tmp_path/'runner',
        build_metadata={'calibration_binary_name':'helper','calibration_binary_sha256':'test'})
    (tmp_path/'helper').touch()
    opts=SimpleNamespace(cache_dir=tmp_path/'cache', calibration_max_batch=8192)
    monkeypatch.setattr(autotune,'file_sha256',lambda _: 'test')
    monkeypatch.setattr(autotune,'verify_prepared_model',lambda *a: None)
    monkeypatch.setattr(autotune,'calibration_signature',
        lambda *args: dict(signature, requested_beam_width=args[-1]))
    monkeypatch.setattr(autotune,'graph_samples',lambda c: [[0,1]])
    monkeypatch.setattr(autotune,'free_memory_snapshot',lambda s: None)
    monkeypatch.setattr(autotune,'coarse_batches',lambda cap:[cap])
    monkeypatch.setattr(shared_profiles,'lookup',lambda *a: None)
    graph=SimpleNamespace(start=(0,1),generators=[[1,0]],move_count=1)
    model=SimpleNamespace(backend='mlp',weights_dir=tmp_path,manifest={'output_dim':1})
    domain=autotune.probe_domain(graph,model,runtime,opts,[0,1])
    source=dict(signature,requested_beam_width=16384,max_batch=8192,probe_capacity=8192,
        inference_domain=domain,
        probe_parents=8192,capacity_bootstrap_only=False,
        states_sha256=autotune.hashlib.sha256(b'[[0,1]]').hexdigest())
    live=dict(signature=source,records=cohort(8192,0,.6),parent_batch=8192,
        reserve_bytes=512<<20,phase='inference_verified',coarse_candidates=[8192],
        measured_candidates=[8192],capacity_limited_search=False,rejected={},
        shared_proposal=False,cache_hit=False,calibration_wall_seconds=2.,probe_process_starts=2)
    args=(graph,model,runtime,opts,[0,1],240001)
    first=autotune.tune_inference(*args,tmp_path,{},live_probe=live)
    # No live source is available on the second call. A miss would start a
    # helper process and incorrectly charge the second user for the sweep.
    hit=autotune.tune_inference(*args,tmp_path/'next',{})
    assert not first['cache_hit'] and hit['cache_hit']
    assert hit['signature']['requested_beam_width']==240001
    assert hit['probe_reuse']['source_requested_beam']==16384
    assert hit['records']==live['records'] and hit['probe_process_starts']==0
    hit['records'][0]['parents']=4096
    hit['records'][1]['parents']=4096
    assert not autotune.valid_cached_profile(hit,hit['signature'],8192)
