"""One-sided graph certificates must never shorten the allowed suffix."""
from types import SimpleNamespace as NS

from multigpubeamsearch import dispatch
from multigpubeamsearch.goal_depths import goal_depths
from multigpubeamsearch.options import NativeOptions, NativeOutcome


def test_before_device_discovery_and_through_a_touch_suffix(tmp_path, monkeypatch):
    graph = NS(definition=NS(is_permutation_group=lambda: True, state_size=4,
        central_state=[0, 1, 2, 3], generator_names=['g', 'h'],
        generators_permutations=[[2, 3, 0, 1], [3, 2, 0, 1]]))
    calls = []
    options = NativeOptions(cache_dir=tmp_path/'absent', touch_bfs_radius=1)
    monkeypatch.setattr(dispatch, 'runtime_devices', lambda *a: calls.append('devices') or (0,))
    monkeypatch.setattr('multigpubeamsearch.bootstrap.prepare_sources', lambda x: x)
    monkeypatch.setattr(dispatch, 'prepare_model', lambda *a:
                        NS(manifest={'output_dim': 1}, artifact_hash='b'*64))
    monkeypatch.setattr(dispatch, 'prepare_runtime', lambda *a, **kw: NS(build_metadata={}))
    def execute(contract, model, options, beam_width, depth, directory, devices, *, runtime):
        calls.append((beam_width, dispatch.native_depth_budget(depth, options.touch_bfs_radius)))
        return NativeOutcome((0, 1), .1, beam_width, directory)
    monkeypatch.setattr(dispatch, 'run_native', execute)
    def search(start, depth, width):
        return dispatch.beam_search(graph, native_options=options, backend='auto', return_path=True,
                                    start_state=start, beam_width=width, max_steps=depth)
    no = search([0, 2, 1, 3], 2**32 - 1, 'max')
    assert not no.path_found and no.solutions == ()
    assert no.native_metadata['goal_depths']['reason'] == 'different_block_colors'
    assert no.native_metadata['execution'] == 'excluded_by_goal_invariant'
    assert no.native_metadata['run_dir'] is None and no.native_metadata['devices'] == []
    short = search([1, 0, 2, 3], 1, 17)
    assert short.native_metadata['goal_depths']['reason'] == 'outside_depth_budget'
    assert not calls and not options.cache_dir.exists()
    solution = search([1, 0, 2, 3], 2, 17)
    assert calls == ['devices', (17, (1, 1))]
    assert solution.path == [0, 1] and solution.native_metadata['replay_valid']
    assert solution.native_metadata['goal_depths']['first'] == 2


def test_joint_signs_and_indistinguishable_labels():
    moves = ((1, 0, 3, 2), (0, 1, 2, 3))
    graph = NS(generators=moves, start=(1, 0, 2, 3), center=(0, 1, 2, 3))
    assert goal_depths(graph, 200)['reason'] == 'incompatible_orbit_signs'
    graph.start, graph.center = (1, 0, 2, 2), (0, 1, 2, 2)
    assert not goal_depths(graph, 1)['excluded']


def test_non_coprime_orbit_clocks_and_repeated_period():
    move = (1, 2, 3, 0, 5, 6, 7, 8, 9, 4)
    root = tuple(range(10))
    def check(start, a, b, limit):
        center = start[a:4] + start[:a] + start[4+b:] + start[4:4+b]
        return goal_depths(NS(start=start, center=center, generators=(move,)), limit)
    assert check(root, 3, 4, 100)['reason'] == 'incompatible_block_shifts'
    x = check(root, 3, 5, 10)
    assert x['excluded'] and (x['first'], x['period']) == (11, 12)
    assert check(root, 3, 5, 23)['count'] == 2
    periodic = check((0, 1, 0, 1, *root[4:]), 3, 5, 5)
    assert not periodic['excluded'] and (periodic['first'], periodic['period']) == (5, 6)
