"""Run the ordinary inference purchase decision with a controlled host clock."""
import hashlib
import math
from types import SimpleNamespace as NS

import pytest

from multigpubeamsearch import autotune, calibration_session
from multigpubeamsearch.inference_extension import offer
from multigpubeamsearch.forward_work import WorkHistory
from multigpubeamsearch.options import NativeOptions


@pytest.fixture
def sweep(tmp_path, monkeypatch):
    helper = tmp_path / 'helper'
    helper.write_bytes(b'helper')
    runtime = NS(runner=tmp_path / 'runner', build_metadata=dict(
        calibration_protocol='json-session-v1', calibration_binary_name=helper.name,
        calibration_binary_sha256=hashlib.sha256(helper.read_bytes()).hexdigest()))
    root = tuple(range(9))
    graph = NS(start=root, generators=(root[1:] + root[:1], root[::-1], (1, 0) + root[2:]),
               move_count=3)
    model = NS(backend='mlp', weights_dir=tmp_path)
    clock = NS(now=0., calls=[], oom=False)

    class Telemetry:
        def __enter__(self):
            clock.now += .008

        def __exit__(self, *args):
            clock.now += .008

        def receipt(self):
            return {'throttled': False}

    class Pool:
        def __init__(self, *args):
            self.starts = 0
            self.startup_seconds = 0.

        def close(self):
            pass

        def measure(self, batch, parents, deadline):
            assert parents == 8
            if not self.starts:
                self.starts = 2
                self.startup_seconds += 1.
                clock.now += 1.
            clock.calls.append(batch)
            clock.now += .020
            if clock.oom and batch == 8:
                return [], ['rank 0: CUDA capacity rejected']
            return [dict(batch=batch, device=r, parents=parents, seconds=[.001 * (1+r)] * 7,
                         torch_reserved_peak_bytes=0, numeric_error=0, correctness_passed=True)
                    for r in range(2)], []

    monkeypatch.setattr(autotune, 'time', NS(monotonic=lambda: clock.now))
    monkeypatch.setattr(autotune, 'verify_prepared_model', lambda *a: None)
    monkeypatch.setattr(autotune, 'calibration_signature', lambda *a: {
        'world_size': 2, 'requested_beam_width': a[-1]})
    monkeypatch.setattr(autotune, 'coarse_batches', lambda cap: [8, 4, 2, 1])
    monkeypatch.setattr(autotune, 'refinement_batches', lambda *a: [])
    monkeypatch.setattr(autotune, 'free_memory_snapshot', lambda *a: None)
    monkeypatch.setattr(autotune, 'verified_telemetry', lambda *a: True)
    monkeypatch.setattr(autotune, 'CalibrationTelemetry', Telemetry)
    monkeypatch.setattr(calibration_session, 'EnsembleProbePool', Pool)

    def run(name, depth, pending=None, *, width=16, live=None, **explicit):
        directory = tmp_path / name
        directory.mkdir()
        opts = NativeOptions(cache_dir=tmp_path / 'cache', **explicit)
        return autotune.tune_inference(
            graph, model, runtime, opts, (0, 1), width, directory, {},
            domain={'probe_cap': 8, 'legal': 128, 'source': 'resident_rows'}, forward_depth_limit=depth, unresolved_width_ceiling=pending,
            live_probe=live)

    return run, clock


def test_price_after_a_cold_measurement_and_again_on_a_hit(sweep):
    run, clock = sweep
    cold = run('cold', 100, width=1600)
    assert clock.calls == [8] and cold['measured_candidates'] == [8]
    assert cold['probe_times']['8']['startup_seconds'] == 1.
    assert cold['calibration_wall_seconds'] == pytest.approx(1.036)
    empty = offer(cold, 1600, 3, 100, WorkHistory(), None, 90.)
    assert empty['reason'] == 'no_completed_exposure_or_cost'
    warm = run('warm', 100, width=1600)
    assert warm['cache_hit'] and clock.calls == [8]
    history = WorkHistory(1, 1, 80)
    bill = dict(admission_seconds=.1, full_step_seconds=.2)
    decision = offer(warm, 1600, 3, 100, history, bill, 90.)
    assert decision['reason'] == 'offer'
    # All exact tilings compete. The two-batch proposal is affordable,
    # but a larger matched group saves more after both warmups and setup.
    def bill_for(t):
        return 1 + 2*(t/8)*.036 + .1
    def value(t):
        # Single observed call reached 80 layers. Jeffreys reach is .75
        # and the aligned direction has one third of the cold mass.
        avoided = 100 - math.ceil(800 / t)
        return .75*80*.2*(avoided/100)/3 - bill_for(t)
    best = max((t for t in range(9, 129) if t % 8 == 0 and 800 % t <= 8), key=value)
    assert best > 16 and decision['proposal'] == best
    assert decision['estimated_trial_seconds'] == pytest.approx(bill_for(best))
    assert decision['expected_net_seconds'] == pytest.approx(value(best))
    assert offer(warm, 1600, 3, 100, WorkHistory(1, 1, 1), bill, 90.)[
        'reason'] == 'cost_exceeds_expected_saving'
    assert offer(warm, 1600, 3, 100, history, bill, 1.)[
        'reason'] == 'insufficient_time_for_trial_and_admission'


@pytest.mark.parametrize('depth,pending,options', [
    (7, 300, {}), (None, None, {}), (7, None, {'calibration_max_batch': 8}),
])
def test_pending_or_explicit_width_never_buys_a_blind_sweep(sweep, depth, pending, options):
    run, clock = sweep
    run('sweep', depth, pending, **options)
    assert clock.calls == [8]


def test_live_max_can_transfer_a_measurement_without_an_economic_decision(sweep):
    run, clock = sweep
    first = run('max', 5, pending=18)
    bound = run('fixed', 5, width=17, live=first)
    assert bound['probe_process_starts'] == 0 and bound['signature']['requested_beam_width'] == 17
    assert run('same', 5, width=17)['cache_hit']
    wider = run('wider', 80, width=300, live=first)
    assert wider['probe_reuse']['original_wall_seconds'] == first['calibration_wall_seconds']
    assert clock.calls == [8]


def test_memory_rejection_still_searches_for_smaller_admissions(sweep):
    run, clock = sweep
    clock.oom = True
    result = run('pressure', 7)
    assert clock.calls == [8, 4] and result['capacity_limited_search']
    assert result['parent_batch'] == 4


def test_eager_domain_prices_only_matched_exposures(sweep):
    from multigpubeamsearch.inference_purchase import alternatives
    run, _ = sweep
    data = run('prefix-shapes', 80, width=62)
    prefix = ((47, 24, 1, .1),)
    # Legacy helpers time only one group. 16 leaves 15 parents at K.
    # 24 would fit the longer rank but leaves 23 on the shorter one.
    assert alternatives(data, 62, prefix=prefix) == ()
    assert alternatives(data, 62, prefix=prefix, include_full=False) == (16,)
    timed = dict(data, signature=dict(data['signature'], eager_dispatch_protocol='eager-dispatch-v1'))
    assert {16, 24}.issubset(alternatives(timed, 62, prefix=prefix))
    # Test the plateau jumps against the exact domain of this estimator.
    # A whole layer need not be a multiple of its control batch.
    def launches(n, b):
        return [min(b, n-i) for i in range(0, n, b)]
    def matched(n, t):
        count, tail = divmod(n, t)
        common = launches(tail, t)
        return launches(n, 8) == launches(t, 8)*count + common
    for peak in range(9, 128):
        observed = ((2*(peak-1), peak-1, 1, .01),)
        valid = tuple(t for t in range(9, peak+1) if matched(peak, t))
        assert alternatives(data, 2*peak) == valid
        assert alternatives(data, 2*peak, prefix=observed) == tuple(
            t for t in valid if matched(peak-1, t))


def test_ordinary_offer_changes_with_the_price_of_a_launch(sweep):
    run, _ = sweep
    row = run('priced', 5000, width=34)
    for record in row['records']:
        record['executor'] = 'native_cuda_graph'
    history = WorkHistory(1, 1, 4900)
    # Real quota = 17. The left edge of the two-replay plateau is 9.
    from multigpubeamsearch.inference_purchase import alternatives, price
    cost = dict(admission_seconds=.01, full_step_seconds=.1)
    def next_offer(remaining):
        return offer(row, 34, 3, 5000, history, cost, remaining)
    assert 9 in alternatives(row, 34)
    assert next_offer(20.)['proposal'] == 17
    for t in (9, 6):
        budget = price(row, 34, 3, 5000, history, cost, 20., t)['estimated_trial_seconds']
        tight = next_offer(math.nextafter(budget, math.inf))
        assert tight['proposal'] == t and tight['reason'] == 'offer'


@pytest.mark.parametrize('target,control_time,candidate_time,winner', [
    (16, 18., 17., 8), (6, 9., 14., 6), (9, 18., 10., 9)])
def test_cuda_graph_tail_can_reverse_the_raw_comparison(target, control_time, candidate_time, winner):
    from multigpubeamsearch.inference_purchase import measured_winner
    data = dict(parent_batch=8, comparison_status='keys_equal',
                signature=dict(world_size=2, requested_beam_width=34, probe_parents=max(target, 8)),
                records=[dict(batch=b, device=r, parents=max(target, 8), executor='native_cuda_graph',
                              seconds=[t]*7, correctness_passed=True, numeric_error=0,
                              torch_reserved_peak_bytes=0)
                         for r in (0, 1) for b, t in ((8, control_time), (target, candidate_time))])
    selected, forecast = measured_winner(data, (8, target))
    assert selected == winner
    assert forecast['by_batch']['8']['median_seconds'] == pytest.approx(27.)
    assert forecast['by_batch'][str(target)]['median_seconds'] == pytest.approx(
        ((17+target-1)//target) * (1+target))
    data['records'][-1]['executor'] = 'libtorch_eager'
    assert measured_winner(data, (8, target))[1]['kind'] == 'executor_mismatch'


def test_terminal_partially_filled_layers_pay_only_for_changed_work(sweep, tmp_path):
    from multigpubeamsearch.forward_work import SearchExposure, Workload
    from multigpubeamsearch.runtime_report import observed_depths

    run, _ = sweep
    control = run('partial', 80, width=160_000)
    work = Workload(tmp_path / 'work.sqlite', 'root', 'context').for_start((1, 2))
    # The successful final expansion lacks a completed publication. It
    # contributes no credit even though its frontier equals the requested K.
    output = []
    sizes = [3**d for d in range(11)] + [160_000]
    for r in range(2):
        output.append(f'[rank {r}]')
        for d, size in enumerate(sizes):
            output.append(f'runtime_depth_start={d} frontier_size={(size+1-r)//2}')
            if d + 1 < len(sizes):
                output.append(f'runtime_depth_done={d} depth_sec=10')
    receipt = {}
    rows = observed_depths('\n'.join(output), 2, 160_000, .001,
                           exposure=receipt, solved=True, depth_limit=80)
    assert rows == [] and receipt['complete']
    assert receipt['partial'][-1] == (59049, 29525, 10.)
    tracker = SearchExposure(work, 80, 69, .001, receipt['partial'])
    tracker.commit((1, 2), rows, False, .1)
    assert not work.read().completed
    tracker.commit((1, 2), rows, True, .1)
    assert work.observed_cost() is None
    def next_probe():
        return offer(control, 160_000, 3, 80, work.read(),
                     work.observed_cost(include_partial=True), 60.)
    # An eager comparison at 16 cannot account for the 14-parent
    # layer. A group of 14 cannot tile the next 41-parent layer.
    assert next_probe()['reason'] == 'no_remaining_work_change'
    for record in control['records']:
        record['executor'] = 'native_cuda_graph'
    decision = next_probe()
    assert decision['expected_steps'] == 0
    assert decision['prior_partial_steps'] == 11
    assert decision['reason'] == 'offer'
    assert decision['expected_prefix_saving_seconds'] > decision['estimated_trial_seconds']


def test_graph_rank_quota_can_reverse_winner_cost_prefix_and_old_cache(tmp_path):
    import json
    from multigpubeamsearch.inference_purchase import alternatives, measured_winner, price, workload_forecast
    from multigpubeamsearch.inference_admission import cohort_reserve

    pair = (8, 6)
    # K=33 gives 17+16. Ranks pay 1 and 2 ms per launch with B=8.
    # B=6 replays twice to time P=8, and three times at either quota.
    # The record order and the caller's CUDA ordinals differ from rank order.
    records = [dict(batch=b, device=r, parents=8, executor='native_cuda_graph',
                    seconds=[t[r]] * 7, correctness_passed=True, numeric_error=0,
                    torch_reserved_peak_bytes=0)
               for r in (1, 0) for b, t in ((8, (.001, .002)), (6, (.0018, .0036)))]
    sig = dict(world_size=2, requested_beam_width=33, device_indices=[7, 4],
               probe_parents=8, max_batch=8, paired_batches=list(pair),
               inference_domain=dict(source='resident_rows', probe_cap=8, legal=17))
    data = dict(parent_batch=8, signature=sig, records=records,
                phase='inference_verified', comparison_status='keys_equal',
                reserve_bytes=cohort_reserve(records), calibration_wall_seconds=.001)
    selected, forecast = measured_winner(data, pair)
    assert selected == 8
    assert forecast['by_batch']['8']['rank_replays_by_rank'] == [3, 2]
    assert forecast['by_batch']['8']['low_seconds'] == pytest.approx(.004)
    assert forecast['by_batch']['6']['low_seconds'] == pytest.approx(.0054)
    # The shorter quota has a break at 16. The longer one skips that edge.
    assert 16 in alternatives(data, 33)
    cost = dict(admission_seconds=.0001, full_step_seconds=.01)
    history = WorkHistory(1, 1, 100)
    assert price(data, 33, 3, 120, history, cost, 10., 6)['reason'] == 'cost_exceeds_expected_saving'
    # The same occupancy can occur before the search saturates.
    partial = dict(data, signature=dict(sig, requested_beam_width=64))
    q = workload_forecast(partial, pair, 3, 120, WorkHistory(1, 0, 0),
        dict(admission_seconds=.0001, prefix=((33, 17, 1, .01),)), admission_due=True)
    assert q['selected_batch'] == 8 and q['saving_seconds'] == pytest.approx(-.0014)
    # A verified pair from the previous derivation remains useful. Do
    # not repeat the probes or overwrite the original 6 vs 5.4 ms finding.
    old = dict(data, parent_batch=6, comparison_promoted=True, comparison_forecast={
        'kind': 'native_cuda_graph_largest_rank_replay_forecast'})
    cache = tmp_path / 'previous.json'
    cache.write_text(json.dumps(old))
    hit = autotune._cached(cache, sig, pair)
    assert hit['cache_hit'] and hit['parent_batch'] == 8 and hit['estimate']['profile'] == '8'
    assert hit['comparison_forecast'] == forecast and not hit['comparison_promoted']
    assert json.loads(cache.read_text()) == old
    cache.write_text(json.dumps(dict(old, comparison_status='different_or_missing_keys')))
    assert autotune._cached(cache, sig, pair) is None


def test_sparse_replay_uses_exact_rank_and_repeat_alignment():
    from multigpubeamsearch.inference_replay import ReplayModel
    from multigpubeamsearch.runtime_report import observed_depths
    data = dict(signature=dict(world_size=4, probe_parents=1), records=[
        dict(batch=1, device=r, executor='native_cuda_graph', seconds=t)
        for r, t in enumerate(([3., 1., 1.], [90.]*3, [1., 2., 1.], [100.]*3))])
    model = ReplayModel(data, 1)
    assert model.counts(2, 1) == [1, 0, 1, 0]
    assert model.project(2, 1) == dict(low=1., median=2., high=3.)
    # Same population and peak, wrong device assignment.
    text = '\n'.join(f'[rank {r}]\nruntime_depth_start=0 frontier_size={int(r < 2)}\n'
                      'runtime_depth_done=0 depth_sec=1' for r in range(4))
    observed = {}
    observed_depths(text, 4, 8, .1, exposure=observed)
    assert not observed['complete']


def test_prefix_only_eager_receipt_cannot_invent_a_full_width_timing():
    from multigpubeamsearch.inference_eager import PROTOCOL, exposures, missing_counts
    from multigpubeamsearch.inference_extension import comparison_counts
    from multigpubeamsearch.inference_purchase import measured_winner, workload_forecast

    pair = (8, 24)
    prefix = ((1, 1, 1, .002), (47, 24, 1, .02))
    quotas = exposures(62, 2, prefix, include_full=False, smaller=8)
    assert quotas == [23, 24]
    extra = missing_counts(quotas, pair)
    assert extra == {'8': [7], '24': [23]}
    counts = comparison_counts(62, 2, pair, quotas=quotas)
    assert counts['24'] == [1, 7, 23, 24]
    # Rank 1 has 23 parents. The nominal group of 24 is never run there.
    rows = [dict(batch=b, device=r, parents=24, executor='libtorch_eager',
                 seconds=[t] * 5, correctness_passed=True, numeric_error=0,
                 torch_reserved_peak_bytes=1, eager_dispatch_seconds={str(n): [dt] * 5})
            for r in (1, 0) for b, t, n, dt in ((8, .009, 7, .003), (24, .006, 23, .005))]
    sig = dict(world_size=2, requested_beam_width=62, probe_parents=24, max_batch=24,
               eager_dispatch_protocol=PROTOCOL, paired_batches=list(pair),
               eager_dispatch_counts=extra, paired_counts=counts)
    pair_data = dict(signature=sig, comparison_status='keys_equal', parent_batch=8, records=rows)
    selected, quote = measured_winner(pair_data, pair)
    assert selected == 8 and quote['kind'] == 'eager_cohort_without_full_quota'
    assert autotune.valid_comparison(pair_data, pair)
    previous = dict(prefix=prefix, admission_seconds=.001)
    def deploy():
        return workload_forecast(pair_data, pair, 3, 60, WorkHistory(1, 0, 0),
                                 previous, admission_due=True)
    assert deploy()['selected_batch'] == 24
    assert deploy()['saving_seconds'] == pytest.approx(.003)
    rows[1]['eager_dispatch_seconds']['23'] = [.012] * 5
    assert deploy()['reason'] == 'projected_regression'
    rows[1]['eager_dispatch_seconds']['23'].pop()
    assert not autotune.valid_comparison(pair_data, pair)


def test_shared_legacy_residual_can_move_the_bottleneck():
    from multigpubeamsearch.inference_purchase import workload_forecast

    # Two groups of 16 plus a common remainder. A sufficiently slow tail
    # on rank 1 makes its extra 1 ms per group determine elapsed time.
    rows = [dict(batch=b, device=r, parents=16, seconds=[t[r]] * 5,
                 correctness_passed=True, numeric_error=0, torch_reserved_peak_bytes=1)
            for r in (1, 0) for b, t in ((8, (.010, .004)), (16, (.006, .005)))]
    pair = dict(parent_batch=16, records=rows, comparison_status='keys_equal',
                signature=dict(requested_beam_width=66, world_size=2, probe_parents=16))
    decision = workload_forecast(pair, (8, 16), 3, 60, WorkHistory(1, 1, 20),
        dict(admission_seconds=.0001, full_step_seconds=.05), admission_due=False)
    assert decision['selected_batch'] == 8 and decision['direction'] == 0
    assert decision['saving_seconds'] == pytest.approx(-.002 * 15)
