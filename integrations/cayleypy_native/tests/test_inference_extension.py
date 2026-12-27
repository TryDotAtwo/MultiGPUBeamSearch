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


@pytest.mark.parametrize('bad_tail', [False, True])
def test_probe_actual_cohort_keys_and_fallback(tmp_path, monkeypatch, bad_tail):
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
                    (self.directory/f'compare-{r}-{batch}-{n}.bin').write_bytes(payload)
            return [dict(batch=batch, device=r, parents=parents, seconds=[.02*parents/batch]*7,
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
        return Workload(tmp_path/'work.sqlite', str(record['parent_batch']))
    work_for(old).record(20, 67, layer_seconds=[6.]*20, admission_seconds=.7)
    def probe(pair, domain, seconds):
        return autotune.tune_inference(graph, model, runtime, options, (0, 1), width,
                                       tmp_path, {}, pair=pair, domain=domain)
    trial, trace = explore(old, width=width, moves=moves, depth=80, work_for=work_for,
                           probe=probe, deadline=time.monotonic()+120)
    assert calls == [512, 1024]
    if bad_tail:
        assert trial is None and trace[0]['result'] == 'different_or_missing_keys'
        assert not list(options.cache_dir.glob('profiles/*.json'))
        return
    assert trial['parent_batch'] == 1024
    assert trace[-1]['reason'] == 'no_completed_exposure_or_cost'
    # The next invocation can reuse only this exact comparison.
    again = probe((512, 1024), trial['signature']['inference_domain'], 120.)
    assert again['cache_hit'] and calls == [512, 1024]
    # Lookup is separate from permission to pay for a fresh measurement.
    # An already-verified response survives an exhausted trial budget.
    base = dict(world_size=2, requested_beam_width=width)
    def forbid(*args):
        pytest.fail('must not launch or re-query hardware for an exact pair hit')
    monkeypatch.setattr(autotune, "calibration_signature", forbid)
    monkeypatch.setattr(autotune, "free_memory_snapshot", forbid)
    def cached(pair, domain):
        return autotune.cached_comparison(base, graph, options, width, (0, 1), pair, domain)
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
    assert deployed['parent_batch'] == 1024 and deployed['reserve_bytes'] == (512 << 20) + 1024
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

