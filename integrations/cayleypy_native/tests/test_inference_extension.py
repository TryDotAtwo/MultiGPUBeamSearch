"""An extra probe must pay for its control, preserve keys and fit the same K."""
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace as NS

import pytest

from multigpubeamsearch import autotune, calibration_session
from multigpubeamsearch.beam_capacity import CapacityRejected
from multigpubeamsearch.forward_work import Workload
from multigpubeamsearch.inference_admission import select_admitted
from multigpubeamsearch.inference_extension import comparison_counts, explore, offer
from multigpubeamsearch.options import NativeOptions


def test_probe_inputs_cover_position_labels_and_preserve_root_on_a_periodic_walk():
    # Every old 16-step sample on this graph returned to its starting state.
    graph = NS(start=(2, 0, 1, 1, 2, 2, 2, 2), generators=((1, 2, 3, 4, 5, 6, 7, 0),), move_count=1)
    base = dict(world_size=2, requested_beam_width=16)
    domain = dict(probe_cap=8)
    signature, rows = autotune._probe_inputs(base, graph, domain, 16, 2, False, None)
    assert signature['sample_rows'] == len(rows)
    assert rows[0] == list(graph.start)
    orbit = [list(graph.start[i:] + graph.start[:i]) for i in range(len(graph.start))]
    assert all(row in orbit for row in rows)
    assert [set(c) for c in zip(*rows)] == [set(c) for c in zip(*orbit)]
    # Both participants must measure exactly the same reachable prefix.
    short, prefix = autotune._probe_inputs(base, graph, domain, 16, 2, False, (2, 8))
    assert prefix == rows[:2]
    assert short['states_sha256'] != signature['states_sha256']
    assert autotune.graph_samples(NS(start=(1, 1), generators=((1, 0),)), 8) == [[1, 1]]


def control():
    records = [dict(batch=b, device=r, parents=512, seconds=[t]*7,
                    torch_reserved_peak_bytes=100, numeric_error=0, correctness_passed=True)
               for r in (0, 1) for b, t in ((256, .04), (512, .02))]
    return dict(records=records, parent_batch=512, estimate={'median': .02 / 1024},
                signature=dict(world_size=2, probe_parents=512, probe_capacity=512,
                    inference_domain=dict(source='resident_rows', legal=9000, probe_cap=512)),
                calibration_wall_seconds=1.)


def test_late_search_termination_is_not_credit_for_another_sweep(tmp_path):
    history = Workload(tmp_path/'work.sqlite', 'actual')
    def price(seconds=90.):
        return offer(control(), 1_000_003, 3, 80, history.read(), history.observed_cost(), seconds)
    assert price()['expected_steps'] is None
    assert history.record(0, 67, admission_seconds=1.)
    assert price()['expected_steps'] == 0.
    assert history.record(20, 67, layer_seconds=[3.]*20, admission_seconds=1.)
    assert price()['expected_steps'] == 10.
    assert price()['reason'] == 'offer'
    assert price()['avoided_dispatches'] == 977 - 489
    bounded = offer(control(), 1_000_003, 3, 80, history.read(), history.observed_cost(),
                    90., trial_limit=1.)
    assert bounded['reason'] == 'insufficient_time_for_trial_and_admission'
    assert price(1.)['reason'] == 'insufficient_time_for_trial_and_admission'
    # Same exposure, but startup and scoring take too long to repay.
    data = control()
    data['calibration_wall_seconds'] = 1_000.
    assert offer(data, 1_000_003, 3, 80, history.read(), history.observed_cost(),
                 10_000.)['reason'] == 'cost_exceeds_expected_saving'


@pytest.mark.parametrize('bad_tail,short', [(False, False), (False, True), (True, True), ('incomplete', False)])
def test_probe_actual_cohort_keys_and_fallback(tmp_path, monkeypatch, bad_tail, short):
    width, moves = 1_000_003, 3
    graph = NS(start=(0, 1, 2), generators=((1, 2, 0), (2, 0, 1), (2, 1, 0)), move_count=moves)
    model = NS(backend='mlp', weights_dir=tmp_path)
    helper = tmp_path / 'helper'
    helper.write_bytes(b'helper')
    runtime = NS(runner=tmp_path/'runner', build_metadata=dict(
        calibration_protocol='json-session-v1', calibration_binary_name=helper.name,
        calibration_binary_sha256=hashlib.sha256(helper.read_bytes()).hexdigest()))
    options = NativeOptions(cache_dir=tmp_path/'cache')
    old = control()
    timing = dict(sample_protocol='observed-range-v1', repeats=2) if short else {}
    scope = dict(inference_sample_protocol='observed-range-v1', inference_repeats=2) if short else {}
    if short:
        old['signature'].update(scope)
        for row in old['records']:
            row.update(timing, seconds=row['seconds'][:2])
    # Only one larger eager group is legal. A skipped pair must not
    # conceal a measurement of a different candidate in this regression.
    if bad_tail:
        old['signature']['inference_domain']['legal'] = 1024
    calls = []
    class Pool:
        starts = 2
        def __init__(self, tool, directory, capacity, parents, world, env, *args):
            assert capacity == parents == 1024
            self.counts = json.loads(env['MGB_INFERENCE_COMPARE_COUNTS'])
            assert self.counts == comparison_counts(width, world, (512, 1024))
            self.directory = directory
            actual = json.loads((directory/'calibration.json').read_text())
            assert actual['calibration_states'][0] == list(graph.start)
        def close(self): pass
        def measure(self, batch, parents, deadline):
            calls.append(batch)
            for r in range(2):
                for n in self.counts[str(batch)]:
                    payload = bytearray([r] * (4 * n * moves))
                    if bad_tail and batch == 1024 and r == 1 and n == (width//2) % batch:
                        payload[-1] += 1
                    # The reader visits the larger (mismatching) count
                    # first. A missing final file still invalidates it.
                    if bad_tail == 'incomplete' and batch == 1024 and r == 1 and n == 1:
                        continue
                    (self.directory/f'compare-{r}-{batch}-{n}.bin').write_bytes(payload)
            return [dict(timing, batch=batch, device=r, parents=parents,
                         seconds=[.02*parents/batch]*timing.get('repeats', 7),
                         torch_reserved_peak_bytes=batch, numeric_error=0, correctness_passed=True)
                    for r in range(2)], []
    class Telemetry:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def receipt(self): return {'throttled':False}
    monkeypatch.setattr(autotune, 'verify_prepared_model', lambda *args: None)
    monkeypatch.setattr(autotune, 'calibration_signature', lambda *args: {
        'world_size':2, 'requested_beam_width':width})
    monkeypatch.setattr(autotune, 'free_memory_snapshot', lambda *args: None)
    monkeypatch.setattr(autotune, 'verified_telemetry', lambda *args: True)
    monkeypatch.setattr(autotune, 'CalibrationTelemetry', Telemetry)
    monkeypatch.setattr(calibration_session, 'EnsembleProbePool', Pool)
    def work_for(record):
        return Workload(tmp_path/'work.sqlite', str((graph.start, record['parent_batch'])))
    work_for(old).record(20, 67, layer_seconds=[6.]*20, admission_seconds=.7)
    base = dict(scope, world_size=2, requested_beam_width=width)
    def probe(pair, domain, seconds):
        directory = tmp_path / f'probe-{len(calls)}'
        directory.mkdir()
        return autotune.tune_inference(graph, model, runtime, options, (0, 1), width,
                                       directory, {}, pair=pair, domain=domain, pair_base=base,
                                       trial_deadline=time.monotonic()+seconds)
    lookup = {}
    def cached(pair, domain):
        lookup[pair] = domain
        return autotune.cached_comparison(base, graph, options, width, (0, 1), pair, domain,
                                          include_mismatch=True)
    def search():
        return explore(old, width=width, moves=moves, depth=80, work_for=work_for,
                       probe=probe, deadline=time.monotonic()+120, cached=cached,
                       known_targets=lambda b: autotune.cached_targets(options, b))
    trial, trace = search()
    assert calls == [512, 1024]
    if bad_tail:
        assert trial is None and trace[0]['result'] == 'different_or_missing_keys'
        assert not list(options.cache_dir.glob('profiles/*.json'))
        original = trace[0].get('witness')
        trial, trace = search()
        if bad_tail is True:
            assert trial is None and calls == [512, 1024]
            assert trace[0]['reason'] == 'cached_key_mismatch'
            diff = trace[0]['witness']
            count = (width // 2) % 1024
            assert (diff['rank'], diff['batch'], diff['count']) == (1, 1024, count)
            assert (diff['row'], diff['move']) == (count - 1, moves - 1)
            assert diff == original and diff['actual'] != diff['expected']
            # The file name or a stale verdict alone cannot suppress a probe.
            pair = (512, 1024)
            path, = (options.cache_dir/'inference-key-mismatches').glob('*.json')
            saved = json.loads(path.read_text())
            path.write_text(json.dumps(dict(saved, witness=dict(diff, actual=diff['expected']))))
            assert cached(pair, lookup[pair]) is None
            # A helper-selected target projection might change on retry.
            dynamic = dict(saved['target'], folded='1024:11')
            path.write_text(json.dumps(dict(saved, target=dynamic)))
            assert cached(pair, lookup[pair]) is None
            path.write_text(json.dumps(saved))
            graph.start = (2, 0, 1)
            work_for(old).record(20, 67, layer_seconds=[6.]*20, admission_seconds=.7)
            trial, trace = search()
        else:
            assert original is None
        # Both a new root and an incomplete previous capture need a new probe.
        assert trial is None and trace[0]['reason'] == 'offer'
        assert calls == [512, 1024, 512, 1024]
        return
    assert trial['parent_batch'] == 1024
    assert trace[-1]['reason'] == 'no_completed_exposure_or_cost'
    # The next invocation can reuse only this exact comparison.
    again = probe((512, 1024), trial['signature']['inference_domain'], 120.)
    assert again['cache_hit'] and calls == [512, 1024]
    if short:
        assert again['estimate']['repeats'] == 2
        # An invalid control must invalidate a cached promotion even if
        # all readings for the named winner are still present.
        from copy import deepcopy
        bad = deepcopy(again)
        arm = next(r for r in bad['records'] if r['device']==1 and r['batch']==512)
        arm['seconds'].pop()
        assert not autotune.valid_comparison(bad, (512,1024))
    # Lookup is separate from permission to pay for a fresh measurement.
    # An already-verified response survives an exhausted trial budget.
    def forbid(*args):
        pytest.fail('must not launch or re-query hardware for an exact pair hit')
    monkeypatch.setattr(autotune, "calibration_signature", forbid)
    monkeypatch.setattr(autotune, "free_memory_snapshot", forbid)
    chain = []
    reused, replay = explore(old, width=width, moves=moves, depth=80, work_for=work_for,
                             probe=forbid, deadline=time.monotonic()+120, trial_limit=0.,
                             cached=cached, accepted=chain)
    assert replay[0]['reason'] == 'reuse' and replay[0]['cache_hit']
    assert chain == [reused] and reused['parent_batch'] == 1024
    graph.start = (2, 0, 1)
    assert cached((512, 1024), trial['signature']['inference_domain']) is None
    graph.start = (0, 1, 2)
    # A cached winning label with a changed time series must not supersede
    # the control. Both batches still passed every per-rank accuracy test.
    for row in again['records']:
        row['seconds'] = [.04]*len(row['seconds'])
    assert not autotune.valid_comparison(again, (512, 1024))
    def admit(row):
        if row.get('extended_trial'):
            raise CapacityRejected('insufficient VRAM for the same K')
        return [dict(GLOBAL_BEAM_WIDTH_EFFECTIVE=width)]
    deployed, plans = select_admitted(old, admit, challenger=trial)
    assert deployed['parent_batch'] == 512 and plans[0]['GLOBAL_BEAM_WIDTH_EFFECTIVE'] == width
    deployed, _ = select_admitted(old, lambda c: [], challenger=trial)
    assert deployed['parent_batch'] == 1024 and deployed['reserve_bytes'] == (512 << 20)
    assert deployed['inference_admission']['unconstrained_batch'] == deployed['parent_batch']
    next_scale = dict(trial, parent_batch=2048, signature=dict(trial['signature'],
        probe_parents=2048, probe_capacity=2048, max_batch=2048),
        records=[dict(r, batch=2048, parents=2048) for r in trial['records'] if r['batch'] == 1024])
    def fit_previous(row):
        if row["parent_batch"] > 1024:
            raise CapacityRejected('insufficient VRAM for this schedule')
        return [dict(GLOBAL_BEAM_WIDTH_EFFECTIVE=width)]
    deployed, _ = select_admitted(old, fit_previous, challenger=(trial, next_scale))
    assert deployed['parent_batch'] == 1024
    assert [a['parent_batch'] for a in deployed['inference_admission']['attempts']] == [2048, 1024]


def test_probe_tail_can_differ_from_both_search_quotas():
    assert comparison_counts(96, 2, (6, 16)) == {'6': [1, 4, 6], '16': [1, 16]}


def _pair_run(tmp_path, monkeypatch, *, width, batch):
    """Exercise the file cache and actual comparison loop with a scripted helper."""
    root = tuple(range(9))
    moves = tuple((i, *root[1:i], 0, *root[i+1:]) for i in range(1, len(root)))
    graph = NS(start=root, generators=moves, move_count=len(moves))
    model = NS(backend='mlp', weights_dir=tmp_path)
    helper = tmp_path / 'helper'
    helper.write_bytes(b'helper')
    runtime = NS(runner=tmp_path/'runner', build_metadata=dict(
        calibration_protocol='json-session-v1', calibration_binary_name=helper.name,
        calibration_binary_sha256=hashlib.sha256(helper.read_bytes()).hexdigest()))
    options = NativeOptions(cache_dir=tmp_path/'cache')
    base = dict(world_size=1, requested_beam_width=width)
    scope = dict(source='caller', legal=batch, probe_cap=batch)
    run = NS(packed=True, measured=[], hits=[], fresh=[])
    run.times = {8: .012, 6: .012, 5: .014, 2: .012, 1: .008}

    def row(b):
        return dict(batch=b, parents=batch, device=0, executor='native_cuda_graph',
                    folded_input=dict(packed=run.packed, packed_ms=.5 if run.packed else 2.,
                                      reference_ms=1.), seconds=[run.times[b]]*5,
                    correctness_passed=True, numeric_error=0, torch_reserved_peak_bytes=100)

    class Pool:
        starts = 1
        def __init__(self, tool, path, capacity, parents, world, env, *args):
            self.path = path
            self.counts = json.loads(env['MGB_INFERENCE_COMPARE_COUNTS'])
        def close(self): pass
        def measure(self, b, parents, deadline):
            run.measured.append(b)
            for n in self.counts[str(b)]:
                (self.path/f'compare-0-{b}-{n}.bin').write_bytes(bytes(n*graph.move_count*4))
            return [row(b)], []

    class Telemetry:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def receipt(self): return {'throttled': False}

    monkeypatch.setattr(autotune, 'verify_prepared_model', lambda *a: None)
    monkeypatch.setattr(autotune, 'verified_telemetry', lambda *a: True)
    monkeypatch.setattr(autotune, 'CalibrationTelemetry', Telemetry)
    monkeypatch.setattr(calibration_session, 'EnsembleProbePool', Pool)
    current = dict(parent_batch=batch, records=[row(batch)], calibration_wall_seconds=.01,
                   signature=dict(base, probe_parents=batch, probe_capacity=batch, inference_domain=scope))
    run.work = Workload(tmp_path/'work.sqlite', 'current')

    def probe(pair, domain, seconds):
        path = tmp_path / f'trial-{len(run.fresh)}'
        path.mkdir()
        result = autotune.tune_inference(graph, model, runtime, options, (0,), width, path, {},
            domain=domain, pair=pair, pair_base=base, trial_deadline=time.monotonic()+seconds)
        run.fresh.append(result)
        return result

    def cached(pair, domain):
        hit = autotune.cached_comparison(base, graph, options, width, (0,), pair, domain)
        if hit is not None:
            run.hits.append(pair)
        return hit

    def seed(target, packed):
        # Unbound, independently measured pairs exercise pre-existing files.
        run.packed = packed
        record = probe((batch, target), dict(scope, source='priced_launch_comparison'), 60.)
        assert record['comparison_promoted'] and not record['cache_hit']

    run.seed = seed
    run.graph, run.control, run.options = graph, current, options
    def work_for(record):
        return run.work if record is current else Workload(tmp_path/'work.sqlite', str(record['parent_batch']))
    run.search = lambda depth=3000: explore(current, width=width, moves=graph.move_count, depth=depth,
        work_for=work_for, probe=probe, deadline=time.monotonic()+60,
        cached=cached, known_targets=lambda b: autotune.cached_targets(options, b))
    return run


def test_compatible_observation_inside_plateau_survives_proposal_pruning(tmp_path, monkeypatch):
    from multigpubeamsearch.inference_purchase import alternatives
    run = _pair_run(tmp_path, monkeypatch, width=17, batch=8)
    run.times[7] = .012
    run.seed(7, True)
    assert run.work.record(2, 2998, layer_seconds=[.1]*2, admission_seconds=.001)
    assert 7 not in alternatives(dict(run.fresh[0], parent_batch=8), 17)
    winner, trace = run.search()
    assert winner['parent_batch'] == 7 and trace[0]['reason'] == 'reuse'
    assert run.measured == [8, 7]


def test_warm_pair_ranking_skips_incompatible_reference_before_selection(tmp_path, monkeypatch):
    run = _pair_run(tmp_path, monkeypatch, width=17, batch=8)
    run.seed(6, False)  # projected 18 ms, incompatible control
    run.seed(5, True)   # projected 28 ms against the active 36 ms control
    winner, trace = run.search()
    assert winner is None
    assert trace[0]['workload_forecast']['reason'] == 'no_completed_exposure_or_cost'
    run.hits.clear()
    assert run.work.record(2, 2998, layer_seconds=[.1]*2, admission_seconds=.001)
    winner, trace = run.search()
    assert winner['parent_batch'] == 5 and trace[0]['reason'] == 'reuse'
    assert run.hits == [(8, 5)] and run.measured == [8, 6, 8, 5]


@pytest.mark.parametrize('target, seconds, prefix, admission, selected, reason', [
    # K=17: 36 -> 31.5 ms. On sizes 1 and 8: 24 -> 31.5 ms.
    (6, .021, (1, 8), .001, 8, 'projected_regression'),
    # K=17: 36 -> 40 ms. A single completed root: 12 -> 10 ms.
    (5, .020, (1,), .001, 5, 'profitable_workload_switch'),
    (5, .020, (1,), .003, 8, 'gain_below_admission_cost'),
])
def test_current_exposure_reprices_both_fresh_and_cached_pairs(
        tmp_path, monkeypatch, target, seconds, prefix, admission, selected, reason):
    run = _pair_run(tmp_path, monkeypatch, width=17, batch=8)
    run.times[target] = seconds
    assert run.work.record(0, 0, admission_seconds=admission,
                           partial_layers=[(n, n, .012) for n in prefix])

    # First account for what the live prefilter can afford. One 12 ms
    # root cannot pay for two 10 ms probes even with free admission.
    if len(prefix) == 1:
        winner, trace = run.search(depth=2)
        assert winner is None and not run.measured
        assert trace[0]["reason"] == "cost_exceeds_expected_saving"

    # Condition the deployment test on an already funded comparison.
    # Keep the real structural proposals, keys, cache and price of switching.
    def funded(control, *args, **kwargs):
        return (1, control["signature"]["inference_domain"]["legal"]), {}
    monkeypatch.setattr('multigpubeamsearch.inference_extension.purchase_window', funded)
    def buy_once(control, width, moves, depth, history, previous, remaining, actions, **kwargs):
        if run.fresh or target not in actions:
            return dict(reason='no_further_trial')
        return dict(reason='offer', proposal=target, trial_seconds=remaining,
                    estimated_comparison_seconds=control['calibration_wall_seconds'],
                    admission_seconds=previous['admission_seconds'])
    monkeypatch.setattr('multigpubeamsearch.inference_extension._best_experiment', buy_once)
    for cached in (False, True):
        winner, trace = run.search(depth=2)
        assert trace[0]['cache_hit'] is cached
        decision = trace[0]['workload_forecast']
        assert decision['reason'] == reason
        assert decision['selected_batch'] == selected
        assert decision['by_batch']['8']['median_seconds'] == pytest.approx(.012 * len(prefix))
        assert decision['by_batch'][str(target)]['median_seconds'] == pytest.approx(
            .0315 if target == 6 else .010)
        if selected == 8:
            assert winner is None
        else:
            assert winner['parent_batch'] == selected
            assert winner['estimate']['profile'] == str(selected)
    assert run.measured == [8, target]
    assert run.fresh[0]['parent_batch'] == (6 if target == 6 else 8)
    assert autotune.valid_comparison(run.fresh[0], (8, target))


def test_second_cache_read_and_fresh_reference_change_keep_control(tmp_path, monkeypatch):
    run = _pair_run(tmp_path, monkeypatch, width=3, batch=2)
    run.seed(1, False)
    assert run.work.record(2000, 2998, layer_seconds=[.1]*2000, admission_seconds=.01)
    before = {p: p.read_bytes() for p in tmp_path.glob('cache/profiles/*.json')}
    winner, trace = run.search()
    # The only target has an incompatible cached control. A paid retry
    # must bypass the same stale file inside tune_inference. The fresh
    # control again chose a different mask and cannot promote the faster 1.
    assert winner is None and not run.hits and run.measured == [2, 1, 2, 1]
    assert trace[0]['reason'] == 'offer' and trace[0]['result'] == 'reference_projection_changed'
    assert run.fresh[-1]['parent_batch'] == 2 and run.fresh[-1]['comparison_promoted'] is False
    assert before and before == {p: p.read_bytes() for p in tmp_path.glob('cache/profiles/*.json')}


def test_ranking_cannot_spend_the_remaining_admission_time(monkeypatch):
    from multigpubeamsearch import inference_extension as ext
    from multigpubeamsearch.forward_work import WorkHistory
    # The quote would fit before ranking. Once ranking is done a fresh
    # comparison would close the planner and use the readmission window.
    clock = NS(now=0.)
    monkeypatch.setattr(ext, 'time', NS(monotonic=lambda: clock.now))
    def ranked(*args, **kwargs):
        clock.now += 3.
        return dict(reason='offer', proposal=1024, trial_seconds=5.,
                    estimated_comparison_seconds=4., admission_seconds=2.)
    monkeypatch.setattr(ext, '_best_experiment', ranked)
    work = NS(read=lambda: WorkHistory(1, 1, 10),
              observed_cost=lambda **kwargs: dict(admission_seconds=2., full_step_seconds=4.))
    winner, trace = explore(control(), width=1_000_003, moves=3, depth=80,
                            work_for=lambda _: work, deadline=8.,
                            probe=lambda *_: pytest.fail('live admission was evicted'))
    assert winner is None and trace[0]['selection_seconds'] == 3.
    assert trace[0]['reason'] == 'insufficient_time_for_trial_and_admission'


def test_no_exposure_or_impossible_price_never_enumerates_a_large_domain(monkeypatch):
    from multigpubeamsearch import inference_extension as ext
    from multigpubeamsearch.forward_work import WorkHistory

    data = control()
    data['signature']['inference_domain']['legal'] = (2**31 - 1) // 6
    for row in data['records']:
        row['executor'] = 'native_cuda_graph'

    def forbid(*args, **kwargs):
        pytest.fail("a new comparison cannot change this decision")

    monkeypatch.setattr(ext, 'alternatives', forbid)
    def search(work, **kwargs):
        return explore(data, width=3_000_000_001, moves=3, depth=100, work_for=lambda _: work,
                       deadline=time.monotonic()+60, probe=forbid, **kwargs)

    winner, trace = search(NS(read=WorkHistory), cached=forbid, known_targets=forbid)
    assert winner is None and trace[0]['reason'] == 'no_completed_exposure_or_cost'
    work = NS(read=lambda: WorkHistory(1, 1, 1),
              observed_cost=lambda **kw: dict(admission_seconds=.1, full_step_seconds=.05))
    winner, trace = search(work)
    assert winner is None and trace[0]['reason'] == 'cost_exceeds_expected_saving'
    assert trace[0]['minimum_comparison_seconds'] > trace[0]['exposed_seconds_bound']


def test_launch_cost_interval_keeps_discontinuous_edges_and_exact_budget():
    from multigpubeamsearch.forward_work import WorkHistory
    from multigpubeamsearch.inference_purchase import alternatives, _comparison_cost

    data = control()
    for row in data['records']:
        row['executor'] = 'native_cuda_graph'
    data['signature']['inference_domain']['legal'] = (2**31 - 1) // 6
    data['probe_times'] = {'512': dict(wall_seconds=1., startup_seconds=.75, timed_seconds=.25)}
    history = WorkHistory(1, 1, 70)
    previous = dict(admission_seconds=.125, full_step_seconds=3.)
    # An exact 1.625s comparison allowance. At 255 the control
    # needs three dispatches. At 769 the larger arm exceeds the cap.
    width = 3_000_000_001
    choice = offer(data, width, 3, 100, history, previous, 1.75)
    assert choice['purchase_interval'] == [256, 768]
    assert _comparison_cost(data, 255) > 1.625 >= _comparison_cost(data, 256)
    assert _comparison_cost(data, 769) > 1.625 == _comparison_cost(data, 768)
    assert choice['reason'] == 'offer'
    assert 256 <= choice['proposal'] <= 768
    assert choice['alternatives_considered'] <= 768 - 256
    # An interval boundary may be inside a plateau. Neither of the
    # observed rank classes then acquires a new structural proposal.
    smaller = 10_003
    prefix = [(1_373, 687, 1, .1)]
    edges = alternatives(data, smaller, prefix=prefix)
    clipped = alternatives(data, smaller, prefix=prefix, window=(256, 768))
    assert clipped == tuple(t for t in edges if 256 <= t <= 768)
    print("PURCHASE_DOMAIN", width, choice['purchase_interval'], choice['alternatives_considered'])


@pytest.mark.parametrize('engine', ['python', 'rust'])
def test_renewal_prices_the_next_request_before_releasing_workers(tmp_path, monkeypatch, engine):
    from multigpubeamsearch import NativeSession, backend, models, persistent, rust_control
    from multigpubeamsearch.forward_work import SearchExposure
    from multigpubeamsearch.options import NativeOutcome
    from multigpubeamsearch.resident_transport import ResidentWorkers

    run = _pair_run(tmp_path, monkeypatch, width=17, batch=8)
    run.seed(6, True)
    graph = run.graph
    graph.graph_hash, graph.center = 'a'*64, graph.start
    graph.state_len = graph.num_classes = len(graph.start)
    model = NS(backend='mlp', artifact_hash='b'*64)
    native = rust_control.extension() if engine == 'rust' else None
    monkeypatch.setattr(models, 'verify_prepared_model', lambda *a: None)
    workers = []
    elapsed = [0.]
    monkeypatch.setattr(persistent, 'time', NS(monotonic=lambda: elapsed[0]))
    work = Workload(tmp_path/'visits.sqlite', '', 'active-8').for_start(graph.start)

    class Workers:
        pids = [1]
        sequence = 0
        closed = False

        def __init__(self):
            if native:
                self.owner = native.SearchSession()
                self.close_grace_seconds = self.owner.close_grace_seconds
            else:
                self.close_grace_seconds = ResidentWorkers.close_grace_seconds

        def begin_preparation(self, identity):
            return self.owner.begin_preparation(identity)

        def remember_preparation(self, identity):
            self.owner.remember_preparation(identity)
            return True

        def submit(self, start, directory, timeout):
            self.sequence += 1
            # A real completed terminal on reuse now exposes many full layers.
            counts = [1, 8] + [17] * 2000
            (directory / 'native.log').write_text('GLOBAL_BEAM_WIDTH_EFFECTIVE=17\n' +
                ''.join(f'runtime_depth_start={i} frontier_size={n}\n'
                        f'runtime_depth_done={i} depth_sec=0.1\n' for i,n in enumerate(counts)) +
                f'completed_depths={len(counts)}\n'
                'puzzle_solved=0 puzzle_id=0 seconds=200.2 solution_length=-1 solution=\n')
            return 200.2

        def take_terminal(self, directory):
            return backend.parse_terminal(directory / 'native.log', None)

        def close(self):
            self.closed = True
            elapsed[0] += .25
            if native:
                self.owner.close()

    def execute(contract, model, options, requested, depth, directory, devices, *, runtime):
        assert requested == 17
        selected = run.control
        if workers:
            assert workers[-1].closed
            run.work = work
            selected, _ = run.search()  # normal admission path rechecks the proposal
            assert selected['parent_batch'] == 6
        else:
            session.stage_exposure(SearchExposure(work, depth, 2998, .001),
                                   [{'full_step_seconds': .1}], True, .25)
        elapsed[0] += 1.1  # 1 s of setup, including first admission
        session._workers = Workers()
        workers.append(session._workers)
        return NativeOutcome(None, .1, requested, directory,
            dict(profile=dict(inference_calibration=selected), terminal_records=1,
                 native_seconds=.1, native_forward_depth_limit=depth))

    def call(i):
        path = tmp_path / str(i)
        path.mkdir()
        result = session.run(execute, graph, model, run.options, 17, 3000, path, (0,))
        assert result.effective_beam_width == 17
        return result.metadata['persistent_session']['reused']

    with NativeSession(engine=engine) as session:
        assert not call(1)
        assert call(2)
        first = json.loads((tmp_path/'2'/'resident-decision.json').read_text())
        assert first['decisions'][0]['reason'] == 'restart_cost_exceeds_exposure'
        assert len(workers) == 1 and not workers[0].closed
        assert work.read().full_layers == 2001
        assert not call(3)
        last = json.loads((tmp_path/'3'/'resident-decision.json').read_text())
        assert last['action'] == 'reopen_for_cached_pair'
        assert last['deployed_batch'] == 6 and last['observed_shutdown_seconds'] == .25
        price = last['decisions'][-1]['workload_forecast']['admission_seconds']
        assert price == pytest.approx(1 + workers[0].close_grace_seconds + .25)
        assert last['net_seconds'] > 0 and run.measured == [8, 6]


def test_quote_never_probes_and_only_transfers_cost_between_roots(tmp_path):
    work = Workload(tmp_path/'work.sqlite', '', 'prepared')
    other = work.for_start([0, 1])
    assert other.record(20, 67, layer_seconds=[3.]*20, admission_seconds=None)
    assert other.observed_cost() is None
    def quote(root, cost, refused=()):
        chosen, trace = explore(control(), width=1_000_003, moves=3, depth=80,
            work_for=lambda _: work.for_start(root), probe=lambda *a: pytest.fail('launched'),
            deadline=time.monotonic()+90, restart_seconds=cost, prepared_admission=1.,
            refused=refused)
        assert chosen is None
        return trace[-1]
    assert quote([1, 0], .01)['reason'] == 'no_completed_exposure_or_cost'
    assert quote([0, 1], 60.)['reason'] == 'restart_cost_exceeds_exposure'
    paid = quote([0, 1], .01)
    assert paid['resident_action'] == 'reopen_for_comparison'
    assert paid['admission_seconds'] == pytest.approx(1.01)
    assert quote([0, 1], .01, (paid['proposal'],)).get('proposal') != paid['proposal']
    assert other.observed_cost() is None
