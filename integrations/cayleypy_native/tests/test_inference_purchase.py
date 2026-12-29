"""Run the ordinary inference purchase decision with a controlled host clock."""
import hashlib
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
    assert decision['proposal'] == 16
    # One process start plus two complete cohorts of twice the work.
    assert decision['estimated_trial_seconds'] == pytest.approx(1 + 4*.036 + .1)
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


def test_ordinary_offer_changes_with_the_price_of_a_launch(sweep):
    run, _ = sweep
    row = run('priced', 5000, width=34)
    for record in row['records']:
        record['executor'] = 'native_cuda_graph'
    history = WorkHistory(1, 1, 4900)
    # Seventeen local parents. A larger batch removes a dispatch, a
    # smaller fixed graph removes tail padding. The larger test costs more.
    def next_offer(remaining):
        return offer(row, 34, 3, 5000, history,
                     dict(admission_seconds=.01, full_step_seconds=.1), remaining)
    assert next_offer(20.)['proposal'] == 16
    tight = next_offer(1.13)
    assert tight['proposal'] == 6 and tight['reason'] == 'offer'
