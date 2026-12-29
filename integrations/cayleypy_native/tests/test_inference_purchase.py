"""Run the ordinary inference purchase decision with a controlled host clock."""
import hashlib
from types import SimpleNamespace as NS

import pytest

from multigpubeamsearch import autotune, calibration_session
from multigpubeamsearch.inference_purchase import _repeat_ceiling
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

        def close(self):
            pass

        def measure(self, batch, parents, deadline):
            assert parents == 8
            if not self.starts:
                self.starts = 2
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
            domain={'probe_cap': 8}, forward_depth_limit=depth, unresolved_width_ceiling=pending,
            live_probe=live)

    return run, clock


def test_short_search_pays_no_startup_twice_and_scopes_partial_cache(sweep):
    run, clock = sweep
    result = run('short', 7)
    assert clock.calls == [8, 4]
    refusal = result['probe_refusal']
    assert refusal['declined_batch'] == 2
    assert refusal['minimum_host_seconds'] == pytest.approx(.016)
    assert refusal['mean_wall_seconds'] == pytest.approx(.036)
    assert refusal['optimistic_saving_seconds'] == pytest.approx(.014)
    assert run('same', 7)['cache_hit'] and clock.calls == [8, 4]
    # Even when service could be worth less than the *whole* previous
    # transaction, an unseen shape could accelerate the helper itself.
    assert 'probe_refusal' not in run('long', 10)
    assert clock.calls[2:] == [8, 4, 2, 1]


@pytest.mark.parametrize('depth,pending,options', [
    (7, 300, {}), (None, None, {}), (7, None, {'calibration_max_batch': 8}),
])
def test_pending_max_is_not_the_seed_and_explicit_sweeps_are_preserved(sweep, depth, pending, options):
    run, clock = sweep
    assert 'probe_refusal' not in run('sweep', depth, pending, **options)
    assert clock.calls == [8, 4, 2, 1]


def test_live_max_can_only_transfer_a_refusal_within_its_exposure(sweep):
    run, clock = sweep
    first = run('max', 5, pending=18)
    assert clock.calls == [8, 4]
    bound = run('fixed', 5, width=17, live=first)
    assert bound['probe_process_starts'] == 0 and bound['signature']['requested_beam_width'] == 17
    assert run('same', 5, width=17)['cache_hit']
    assert 'probe_refusal' not in run('wider', 5, width=300, live=first)
    assert clock.calls == [8, 4, 8, 4, 2, 1]


def test_memory_rejection_still_searches_for_smaller_admissions(sweep):
    run, clock = sweep
    clock.oom = True
    result = run('pressure', 7)
    assert clock.calls == [8, 4, 2, 1] and result['capacity_limited_search']
    assert result['parent_batch'] in (4, 2, 1) and 'probe_refusal' not in result


def test_partial_group_and_constant_fanout():
    # Parents 1, 3, 9, 10. One complete batch of four per measured rank.
    assert _repeat_ceiling(4, 3, 10, 2, 7, 4) == 1 + 1 + 2 + 2
    assert _repeat_ceiling(10**9, 1, 10**9, 2, 7, 4) == 10**9
