"""Exercise the selected parent domain at the calibration-job boundary."""
import hashlib
from types import SimpleNamespace as NS

import pytest
import torch

from multigpubeamsearch import autotune, calibration_session, models, rust_control
from multigpubeamsearch.inference_domain import MAX_PROBE_BATCH, probe_domain
from multigpubeamsearch.options import NativeOptions


def inputs(tmp_path, moves=3, outputs=1):
    helper = tmp_path / 'helper'
    helper.write_bytes(b'helper')
    meta = dict(shape={'storage_len': 16}, inference_backend='cutlass',
                calibration_protocol='json-session-v1', calibration_binary_name=helper.name,
                calibration_binary_sha256=hashlib.sha256(helper.read_bytes()).hexdigest())
    start = tuple(range(5))
    graph = NS(start=start, center=start, move_count=moves,
               generators=tuple(start[i:] + start[:i] for i in range(1, moves+1)))
    model = NS(backend='mlp', weights_dir=tmp_path, artifact_files=[],
               manifest=dict(output_dim=outputs, hidden2=32))
    return graph, model, NS(runner=tmp_path / 'runner', build_metadata=meta)


def device(sms, lanes, memory=16 << 30):
    return NS(multi_processor_count=sms, max_threads_per_multi_processor=lanes,
              total_memory=memory)


def test_parent_fanout_and_real_integer_bounds(tmp_path):
    graph, model, runner = inputs(tmp_path)
    cohort = [device(8, 1024), device(47, 1536)]
    def select(limit=None):
        return probe_domain(graph, model, runner, NativeOptions(calibration_max_batch=limit),
                            (0, 1), hardware=cohort)
    assert select()['probe_cap'] == 47 * 1536 // 3
    model.manifest['output_dim'] = graph.move_count
    assert select()['probe_cap'] == 47 * 1536
    assert select(131073)['probe_cap'] == 131073
    assert select(47)['probe_cap'] == 47
    model.manifest.update(hidden2=1 << 16, output_dim=1)
    assert select(MAX_PROBE_BATCH)['probe_cap'] == ((1 << 32) - 256) // (3 * (1 << 16))
    model.manifest['normalization'] = 'layernorm'
    assert 'hidden_epilogue' not in select()['bounds']
    cohort[0] = device(8, 1024, memory=10_000 * (16 + 2 * 32 * graph.move_count))
    assert select()['probe_cap'] == select(131073)['probe_cap'] == 10_000
    with pytest.raises(ValueError):
        NativeOptions(calibration_max_batch=MAX_PROBE_BATCH + 1)


def test_same_domain_drives_python_workers_and_rust_job(tmp_path, monkeypatch):
    graph, model, runner = inputs(tmp_path, outputs=3)
    options = NativeOptions(cache_dir=tmp_path / 'cache')
    ranks = [device(12, 1536), device(50, 1536)]
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda d: ranks[d])
    monkeypatch.setattr(autotune, 'verify_prepared_model', lambda *args: None)
    monkeypatch.setattr(models, 'verify_prepared_model', lambda *args: None)
    monkeypatch.setattr(autotune, 'calibration_signature', lambda *args: {
        'world_size':2, 'requested_beam_width':args[-1]})
    monkeypatch.setattr(autotune, 'free_memory_snapshot', lambda *args: None)
    monkeypatch.setattr(autotune, 'verified_telemetry', lambda *args: True)
    calls = []
    class Telemetry:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def receipt(self): return {'throttled':False}
    class Pool:
        starts = 2
        def __init__(self, helper, inputs, capacity, parents, *args):
            assert capacity == parents == 50 * 1536
        def close(self): pass
        def measure(self, batch, parents, deadline):
            calls.append(batch)
            return [dict(device=r, batch=batch, parents=parents, seconds=[(parents/batch) * 1e-6]*7,
                         correctness_passed=True, numeric_error=0, torch_reserved_peak_bytes=0)
                    for r in range(2)], []
    monkeypatch.setattr(autotune, 'CalibrationTelemetry', Telemetry)
    monkeypatch.setattr(calibration_session, 'EnsembleProbePool', Pool)
    args = graph, model, runner, options, (0, 1)
    width = 2 * 50 * 1536
    first = autotune.tune_inference(*args, width, tmp_path, {})
    assert first['parent_batch'] == 50 * 1536 and first['parent_batch'] in calls
    request = rust_control._inference_request(*args, width, tmp_path, {})
    assert request['options']['calibration_max_batch'] == first['parent_batch']
    assert request['signature']['inference_domain'] == first['signature']['inference_domain']
    before = len(calls)
    resolved = tmp_path / 'resolved'
    resolved.mkdir()
    rebound = autotune.tune_inference(*args, width * 3, resolved, {}, live_probe=first)
    assert rebound['probe_process_starts'] == 0 and len(calls) == before
    assert rebound['signature']['requested_beam_width'] == width * 3


def test_publication_ceiling_is_not_the_last_expanded_frontier(tmp_path):
    from multigpubeamsearch.inference_domain import expansion_domain
    from multigpubeamsearch.permutation_frontier import layer_domain
    graph, model, runner = inputs(tmp_path, moves=2)
    start = tuple(range(13))
    graph.start = start
    graph.generators = (start[1:] + start[:1], start[-1:] + start[:-1])
    cohort = [device(8, 1024), device(16, 1024)]
    domain = probe_domain(graph, model, runner, NativeOptions(), (0, 1), hardware=cohort)
    # At d=4 the five distinct products would occupy ranks of size 3 and 2.
    # Only d=3 supplies parents, with four products and a maximum quota of 2.
    published = layer_domain(graph, ceiling=1000, depth=4)
    assert published['upper_bound'] == 5
    explicit = expansion_domain(domain, graph, 2, 4)
    automatic = expansion_domain(domain, graph, 2, 4, published=published)
    assert automatic == explicit and automatic['probe_cap'] == 2
    assert expansion_domain(domain, graph, 2, 1)['probe_cap'] == 1
