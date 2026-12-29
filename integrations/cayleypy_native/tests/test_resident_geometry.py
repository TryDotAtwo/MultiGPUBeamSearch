"""One public search session, several valid roots of the very same graph."""
from types import SimpleNamespace as NS

import pytest

from multigpubeamsearch import NativeOptions, NativeSession, backend, dispatch, models, rust_control
from multigpubeamsearch.inference_domain import expansion_domain
from multigpubeamsearch.options import NativeOutcome
from multigpubeamsearch.permutation_frontier import layer_domain


@pytest.mark.parametrize('engine', ['python', 'rust'])
def test_root_scope_on_a_prepared_search(tmp_path, monkeypatch, engine):
    # The graph contract checks the multiset, not reachability from center.
    # Moving by one or zero covers the exact cyclic orbit at depth three.
    graph = NS(definition=NS(is_permutation_group=lambda: True, state_size=4,
               central_state=[1, 1, 0, 0], generator_names=['stay', 'shift'],
               generators_permutations=[[0, 1, 2, 3], [1, 2, 3, 0]]))
    model = NS(backend='mlp', artifact_hash='b'*64, manifest={'output_dim': 1})
    options = NativeOptions(cache_dir=tmp_path)
    monkeypatch.setattr('multigpubeamsearch.bootstrap.prepare_sources', lambda x: x)
    monkeypatch.setattr(models, 'verify_prepared_model', lambda *a: None)
    monkeypatch.setattr(dispatch, 'prepare_model', lambda *a: model)
    monkeypatch.setattr(dispatch, 'prepare_runtime', lambda *a, **kw: NS(build_metadata={}))
    monkeypatch.setattr(dispatch, 'runtime_devices', lambda *a: (0,))
    native = rust_control.extension() if engine == 'rust' else None
    prepared = []
    typed_hits = []

    class Workers:
        pids = [1]
        sequence = 0
        closed = False

        def __init__(self, width):
            self.width = width
            if native:
                self.owner = native.SearchSession()

        def begin_preparation(self, identity):
            matched = self.owner.begin_preparation(identity)
            typed_hits.append(matched)
            return matched

        def remember_preparation(self, identity):
            self.owner.remember_preparation(identity)
            return True

        def submit(self, start, directory, timeout):
            self.sequence += 1
            (directory / 'native.log').write_text(f'GLOBAL_BEAM_WIDTH_EFFECTIVE={self.width}\n'
                'puzzle_solved=0 puzzle_id=0 seconds=0.01 solution_length=-1 solution=\n')
            return .01

        def take_terminal(self, directory):
            return backend.parse_terminal(directory / 'native.log', None)

        def close(self):
            self.closed = True
            if native:
                self.owner.close()

    def execute(contract, model, options, requested, depth, directory, devices, *, runtime):
        if prepared:
            assert prepared[-1].closed, 'old allocation still present during admission'
        published = layer_domain(contract, ceiling=2**32-1, depth=depth)
        automatic = requested == 'max'
        width = published['upper_bound'] if automatic else requested
        hardware = dict(legal=16, probe_cap=16, bounds=dict(caller=16))
        domain = expansion_domain(hardware, contract, 1, depth,
                                  published=published if automatic else None)
        signature = dict(inference_domain=domain)
        if paired:
            signature['paired_batches'] = [1, 2]
        profile = dict(inference_calibration=dict(signature=signature))
        if automatic:
            profile['maximum_beam'] = dict(layer_domain=published, physical_ceiling=16, upper_bound=width)
        worker = Workers(width)
        session._workers = worker
        prepared.append(worker)
        elapsed = worker.submit(contract.start, directory, 1)
        return NativeOutcome(None, elapsed, width, directory,
            dict(profile=profile, terminal_records=1, native_forward_depth_limit=depth))

    monkeypatch.setattr(backend, '_run_native_once', execute)

    def call(start, width='max'):
        result = dispatch.beam_search(graph, native_options=options, start_state=list(map(int, start)),
                                      beam_width=width, max_steps=3)
        meta = result.native_metadata
        return meta['effective_beam_width'], meta['persistent_session']['reused']

    paired = False
    with NativeSession(engine=engine) as session:
        assert call('0101') == (2, False)
        assert call('1010') == (2, True)   # label bijection
        assert call('0011') == (4, False)
        assert call('0110') == (4, True)   # changed partition, same useful work
        assert call('0101') == (2, False)
    if native:
        # Typed resource identities agree even in the two replan cases.
        assert typed_hits == [True] * 4
    with NativeSession(engine=engine) as session:
        assert call('0101', 8) == (8, False)
        assert call('0011', 8) == (8, False)  # expansion cap changes from 2 to 3
        assert call('0110', 8) == (8, True)
    paired = True
    with NativeSession(engine=engine) as session:
        assert call('0101', 2) == (2, False)
        assert call('0101', 2) == (2, True)
        assert call('1010', 2) == (2, False)  # sampled keys included the old root
