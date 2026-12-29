from dataclasses import replace
from types import SimpleNamespace
import pytest
from cayleypy import CayleyGraph, PermutationGroups
from multigpubeamsearch import dispatch
from multigpubeamsearch.options import NativeOptions, NativeOutcome
from multigpubeamsearch.contracts import GraphContract
from multigpubeamsearch.backend import parse_terminal


def test_normalized_search_controls_are_delegated_to_rust(monkeypatch):
    from multigpubeamsearch import rust_control

    seen = []
    monkeypatch.setattr(
        rust_control,
        "validate_search_controls",
        lambda params: seen.append(dict(params)) or True,
        raising=False,
    )

    params = dispatch._parameters({"start_state": [0, 1], "beam_width": 16, "max_steps": 4})

    assert params["beam_width"] == 16
    assert len(seen) == 1
    assert seen[0]["beam_width"] == 16
    assert seen[0]["max_steps"] == 4


def test_rust_search_control_api_keeps_public_errors():
    from multigpubeamsearch import rust_control
    from multigpubeamsearch.errors import NativeUnavailable

    valid = dispatch._parameters({"start_state": [0, 1], "beam_width": 16, "max_steps": 4})
    assert rust_control.validate_search_controls(valid)

    invalid = dict(valid, beam_width=0)
    with pytest.raises(ValueError, match="beam_width must be an integer > 0"):
        rust_control.validate_search_controls(invalid)

    unsupported = dict(valid, beam_mode="advanced")
    with pytest.raises(NativeUnavailable, match="beam_mode='simple'"):
        rust_control.validate_search_controls(unsupported)


def test_old_rust_extension_falls_back_to_python_search_control_validation(monkeypatch):
    from multigpubeamsearch import rust_control

    monkeypatch.setattr(rust_control, "extension", lambda: SimpleNamespace(ABI_VERSION=1))
    params = dispatch._parameters({"start_state": [0, 1], "beam_width": 16, "max_steps": 4})
    assert params["beam_width"] == 16

    with pytest.raises(ValueError, match="beam_width must be an integer > 0"):
        dispatch._parameters({"start_state": [0, 1], "beam_width": 0, "max_steps": 4})

def test_controls_reach_native_options(tmp_path, monkeypatch):
    graph=CayleyGraph(PermutationGroups.lrx(5),device='cpu')
    monkeypatch.setattr(dispatch,'runtime_devices',lambda *a:(0,1))
    monkeypatch.setattr('multigpubeamsearch.bootstrap.prepare_sources',lambda options:options)
    monkeypatch.setattr(dispatch,'prepare_model',lambda *a:SimpleNamespace(manifest={'output_dim':1},artifact_hash='x'))
    monkeypatch.setattr(dispatch,'prepare_runtime',lambda *a,**k:SimpleNamespace(build_metadata={}))
    def run(contract, model, options, *args, **kwargs):
        assert (options.solution_mode,options.collect_extra_depths,options.max_collected_solutions,options.touch_bfs_radius)==('collect',2,7,1)
        return NativeOutcome((2,),1.,16,tmp_path,{'collected_solutions':[{'path':[2]}]})
    monkeypatch.setattr(dispatch,'run_native',run)
    result=dispatch.beam_search(graph,start_state=[1,0,2,3,4],return_path=True,beam_width=16,max_steps=4,
        solution_mode='collect',collect_extra_depths=2,max_collected_solutions=7,bfs_radius=1,
        native_options=NativeOptions(cache_dir=tmp_path))
    assert result.solutions==((2,),) and result.path==[2]


@pytest.mark.parametrize('value',[-1,True,1.2])
def test_invalid_controls_fail_before_work(value):
    with pytest.raises(ValueError): NativeOptions(collect_extra_depths=value)


def test_native_controls_never_silently_fallback():
    with pytest.raises(ValueError,match='cannot silently fall back'):
        dispatch.beam_search(None,backend='auto',solution_mode='collect')


def test_collect_parser_checks_every_path_and_count(tmp_path):
    graph=CayleyGraph(PermutationGroups.lrx(5),device='cpu')
    contract=GraphContract.from_graph(graph,[1,0,2,3,4])
    log=tmp_path/'native.log'
    text=('GLOBAL_BEAM_WIDTH_EFFECTIVE=16\n'
          'solve_bucket_solution=1 puzzle_id=0 depth_index=0 found_depth=1 solution_length=1 owner_rank=0 solution=m2\n'
          'solve_bucket_summary=1 puzzle_id=0 records=1 best_length=1\n'
          'puzzle_solved=1 puzzle_id=0 seconds=1 solution_length=1 solution=m2\n')
    log.write_text(text)
    assert parse_terminal(log,contract,max_steps=3)[2]['collected_solutions'][0]['path']==[2]
    log.write_text(text.replace('records=1','records=2'))
    with pytest.raises(Exception,match='count'):parse_terminal(log,contract,max_steps=3)
    log.write_text(text.replace('owner_rank=0 solution=m2','owner_rank=0 solution=m0'))
    with pytest.raises(Exception,match='replay'):parse_terminal(log,contract,max_steps=3)


def test_reflection_returns_original_frame_and_preserves_collection():
    from multigpubeamsearch.reflection import reflected_search
    from multigpubeamsearch.results import NativeBeamSearchResult
    graph=CayleyGraph(PermutationGroups.lrx(5),device='cpu')
    calls=[]
    def search(kwargs):
        calls.append(kwargs)
        contract=GraphContract.from_graph(graph,kwargs['start_state'])
        assert contract.replay((2,))
        return NativeBeamSearchResult(True,1,[2],{},graph.definition,solutions=((2,),),native_metadata={})
    result=reflected_search(search,graph,dict(start_state=[1,0,2,3,4],return_path=True,reflect_mode='after_original'),'native')
    assert result.solutions==((2,),) and len(calls)==2
    assert result.native_metadata['collected_solutions'][0]['final_orientation']=='reflected'


def test_reflection_filters_only_valid_but_nontransferable_colored_paths():
    from cayleypy import CayleyGraphDef
    from multigpubeamsearch.reflection import reflected_search
    from multigpubeamsearch.results import NativeBeamSearchResult

    # g, g^-1 and h = (0 2). The reflected root is 001. The swap h
    # solves it but fixes the original 010, so its inverse cannot transfer.
    graph = CayleyGraph(CayleyGraphDef.create(
        [[1, 2, 0], [2, 0, 1], [2, 1, 0]], central_state=[1, 0, 0]), device="cpu")
    start = [0, 1, 0]
    args = dict(start_state=start, return_path=True, reflect_mode="after_original")

    def run(paths, **options):
        def search(params):
            root = params["start_state"]
            assert root in (start, [0, 0, 1])
            solutions = ((0,),) if root == start else paths
            return NativeBeamSearchResult(True, 1, list(solutions[0]), {}, graph.definition,
                solutions=solutions, native_metadata=dict(status="found", root=root,
                    collected_solutions=[dict(path=list(path)) for path in solutions]))
        return reflected_search(search, graph, dict(args, **options), "native")

    kept = run(((2,),))
    assert kept.path == [0] and kept.solutions == ((0,),) and kept.native_metadata["root"] == start
    assert kept.native_metadata["reflection_nontransferable"] == 1
    # g² also solves the reflected root. Its inverse word transfers.
    mixed = run(((2,), (0, 0)))
    assert mixed.solutions == ((0,), (1, 1))
    assert [r["final_orientation"] for r in mixed.native_metadata["collected_solutions"]] == [
        "original", "reflected"]
    only = run(((2,),), reflect_mode="only", reflection_source=[0])
    assert not only.path_found and only.solutions == () and only.native_metadata["status"] != "found"
    with pytest.raises(ValueError, match="replay in the searched frame"):
        run(((2,), (0,)))


def test_invalid_reflection_source_fails_before_search():
    from multigpubeamsearch.reflection import reflected_search
    graph=CayleyGraph(PermutationGroups.lrx(5),device='cpu')
    with pytest.raises(ValueError,match='does not solve'):
        reflected_search(lambda _:pytest.fail('must not search'),graph,
            dict(start_state=[1,0,2,3,4],return_path=True,reflect_mode='only',reflection_source=[0]),'native')

