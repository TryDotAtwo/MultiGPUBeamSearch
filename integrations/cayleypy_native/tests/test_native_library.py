"""Contract tests for the on-demand shared library; no CUDA is loaded here."""
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from multigpubeamsearch import build
from multigpubeamsearch.errors import NativeBackendError
from multigpubeamsearch.options import NativeOptions


def fixture(tmp_path, monkeypatch):
    from multigpubeamsearch import native_library
    source = tmp_path / 'source'
    (source / 'src').mkdir(parents=True)
    (source / 'CMakeLists.txt').write_text('cmake')
    (source / 'src/model.cpp').write_text('source')
    cutlass = tmp_path / 'cutlass'
    (cutlass / 'include').mkdir(parents=True)
    (cutlass / 'include/header.h').write_text('cutlass')
    directory = tmp_path / 'build'
    directory.mkdir()
    (directory / 'CMakeCache.txt').write_text('configured')
    runner = directory / 'production_runner'
    runner.write_bytes(b'runner')
    runner.chmod(0o755)
    worker = tmp_path / 'beam-runner'
    worker.write_bytes(b'worker')
    worker.chmod(0o755)
    graph = SimpleNamespace(state_len=96, move_count=24)
    model = SimpleNamespace(backend='mlp')
    options = NativeOptions(source_dir=source, cutlass_dir=cutlass, cache_dir=tmp_path / 'cache',
                            inference_backend='cutlass', autotune=False)
    nccl = dict(include_dir='nccl-include', library='nccl-library', header_sha256='a', library_sha256='b')
    programs = dict(cmake='cmake', nvcc='nvcc', cxx='c++')
    toolchain = dict(cmake='cmake version', nvcc='nvcc version', cxx='c++ version')
    metadata = dict(schema_version=1, shape=build.shape_contract(graph), backend='mlp',
                    cuda_architectures=[86], inference_backend='cutlass', binary_sha256=build.file_sha256(runner),
                    source_digest=build.source_digest(source), cutlass_digest=build.source_digest(cutlass, cutlass=True),
                    toolchain=toolchain, nccl=nccl, build_key='b'*64)
    (directory / 'native-build.json').write_text(json.dumps(metadata))
    monkeypatch.setattr(native_library, 'prerequisites', lambda options: programs)
    monkeypatch.setattr(native_library, 'toolchain_identity', lambda programs: toolchain)
    monkeypatch.setattr(native_library, 'discover_nccl', lambda: nccl)
    monkeypatch.setattr(native_library, 'worker_executable', lambda: worker)
    monkeypatch.setattr(native_library, 'child_environment', lambda *args: {})
    calls = []
    def run_build(command, **kwargs):
        calls.append(command)
        if '--build' in command:
            target = command[command.index('--target') + 1]
            (directory / f'lib{target}.so').write_bytes(b'library')
    monkeypatch.setattr(native_library, 'run_process', run_build)
    layout = dict(abi_version=1, state_len=96, storage_len=112, state_alignment=16, move_count=24,
                  candidate_bytes=32, candidate_alignment=32, hash_bytes=16, hash_alignment=16)
    def run_probe(command, **kwargs):
        assert command == [str(worker), '--native-abi-info']
        target = ('beam_native_libtorch' if metadata['inference_backend'] == 'libtorch'
                  or model.backend != 'mlp' else 'beam_native')
        assert kwargs['env']['BEAM_NATIVE_LIBRARY'] == str(directory / f'lib{target}.so')
        return SimpleNamespace(returncode=0, stdout=json.dumps(layout), stderr='')
    monkeypatch.setattr(native_library.subprocess, 'run', run_probe)
    return native_library, graph, model, options, runner, metadata, calls, layout


def test_build_once_reuse_and_detect_library_tampering(tmp_path, monkeypatch):
    native, graph, model, options, runner, metadata, calls, _ = fixture(tmp_path, monkeypatch)
    command = build.configure_command(options.source_dir, runner.parent, options.cutlass_dir,
        graph, model.backend, (86,), native.prerequisites(options), nccl=metadata['nccl'])
    metadata['configuration_sha256'] = build.configuration_identity(command, {'TORCH_CUDA_ARCH_LIST': '8.6'})
    (runner.parent / "native-build.json").write_text(json.dumps(metadata))
    library, receipt = native.ensure_native_library(graph, model, options, (86,), tmp_path, runner, metadata)
    assert library.name == 'libbeam_native.so' and len(calls) == 2
    assert calls[0][:2] == ['cmake', '-S'] and calls[1][:2] == ['cmake', '--build']
    assert receipt['library_sha256'] == build.file_sha256(library)
    assert native.ensure_native_library(graph, model, options, (86,), tmp_path, runner, metadata) == (library, receipt)
    assert len(calls) == 2
    with monkeypatch.context() as settings:
        settings.setattr(native, 'child_environment', lambda *_: {'CXXFLAGS': '-DOTHER=1'})
        with pytest.raises(NativeBackendError, match='settings changed'):
            native.ensure_native_library(graph, model, options, (86,), tmp_path, runner, metadata)
    library.write_bytes(b'changed')
    with pytest.raises(NativeBackendError, match='SHA256'):
        native.ensure_native_library(graph, model, options, (86,), tmp_path, runner, metadata)
    assert len(calls) == 2


def test_controller_replacement_reuses_library_and_rechecks_abi(tmp_path, monkeypatch):
    native, graph, model, options, runner, metadata, calls, layout = fixture(tmp_path, monkeypatch)
    source = options.source_dir
    (source/'CMakeLists.txt').write_text(f'# BEAM_RUNNER_INPUTS={build.CMAKE_SCOPE}\n')
    policy = source/'rust/selector.rs'
    policy.parent.mkdir()
    policy.write_text('first controller')
    metadata.update(source_scope=build.CMAKE_SCOPE, source_digest=build.source_digest(source, cmake_only=True))
    (runner.parent/'native-build.json').write_text(json.dumps(metadata))

    def connect(previous=None):
        return native.ensure_native_library(graph, model, options, (86,), tmp_path, runner, metadata,
                                            _previous_inspection=previous)
    library, first = connect()
    sidecar = (runner.parent/'native-library-build.json').read_bytes()
    assert len(calls) == 2
    policy.write_text('revised controller')
    # A new suite must trigger inspection even if an old worker is still installed.
    layout['candidate_alignment'] = 16
    with pytest.raises(NativeBackendError, match='layout mismatch'):
        connect(first)
    layout['candidate_alignment'] = 32
    _, updated = connect(first)
    assert updated['specification']['suite_source_digest'] != first['specification']['suite_source_digest']
    worker = native.worker_executable()
    worker.write_bytes(b'new worker')
    layout['candidate_alignment'] = 16
    with pytest.raises(NativeBackendError, match='layout mismatch'):
        connect(updated)
    layout['candidate_alignment'] = 32
    reused, new = connect(updated)
    assert reused == library and new['library_sha256'] == first['library_sha256']
    assert new['specification']['worker_sha256'] == build.file_sha256(worker)
    assert len(calls) == 2 and (runner.parent/'native-library-build.json').read_bytes() == sidecar
    (policy.parent/'bridge.h').write_text('changed ABI')
    with pytest.raises(NativeBackendError, match='source'):
        connect(new)


def test_wrong_abi_layout_or_changed_source_is_rejected(tmp_path, monkeypatch):
    native, graph, model, options, runner, metadata, calls, layout = fixture(tmp_path, monkeypatch)
    layout['candidate_alignment'] = 16
    with pytest.raises(NativeBackendError, match='layout mismatch'):
        native.ensure_native_library(graph, model, options, (86,), tmp_path, runner, metadata)
    assert not (runner.parent / 'native-library-build.json').exists()
    layout['candidate_alignment'] = 32
    (options.source_dir / 'src/model.cpp').write_text('changed')
    with pytest.raises(NativeBackendError, match='source'):
        native.ensure_native_library(graph, model, options, (86,), tmp_path, runner, metadata)


def test_changed_pytorch_dependency_is_rejected(tmp_path, monkeypatch):
    import torch
    native, graph, model, options, runner, metadata, calls, _ = fixture(tmp_path, monkeypatch)
    metadata['torch'] = dict(version=torch.__version__, cuda=torch.version.cuda,
                             cxx11_abi=bool(torch._C._GLIBCXX_USE_CXX11_ABI),
                             cmake_prefix=str(torch.utils.cmake_prefix_path))
    (runner.parent / 'native-build.json').write_text(json.dumps(metadata))
    monkeypatch.setattr(torch, '__version__', 'changed-version')
    with pytest.raises(NativeBackendError, match='PyTorch changed'):
        native.ensure_native_library(graph, model, options, (86,), tmp_path, runner, metadata)
    assert not calls


@pytest.mark.parametrize('resolved', ('cutlass', 'libtorch'))
def test_auto_backend_uses_the_verified_runner_resolution(tmp_path, monkeypatch, resolved):
    import torch
    native, graph, model, options, runner, metadata, calls, _ = fixture(tmp_path, monkeypatch)
    metadata['inference_backend'] = resolved
    if resolved == 'libtorch':
        metadata['torch'] = dict(version=torch.__version__, cuda=torch.version.cuda,
                                 cxx11_abi=bool(torch._C._GLIBCXX_USE_CXX11_ABI),
                                 cmake_prefix=str(torch.utils.cmake_prefix_path))
    (runner.parent / 'native-build.json').write_text(json.dumps(metadata))
    options = replace(options, inference_backend='auto')
    library, receipt = native.ensure_native_library(graph, model, options, (86,), tmp_path, runner, metadata)
    assert library.name == ('libbeam_native_libtorch.so' if resolved == 'libtorch' else 'libbeam_native.so')
    assert receipt['specification']['inference_backend'] == resolved
    assert native.ensure_native_library(graph, model, options, (86,), tmp_path, runner, metadata) == (library, receipt)
    assert len(calls) == 2


def test_explicit_backend_mismatch_is_rejected(tmp_path, monkeypatch):
    native, graph, model, options, runner, metadata, calls, _ = fixture(tmp_path, monkeypatch)
    with pytest.raises(NativeBackendError, match='metadata'):
        native.ensure_native_library(graph, model, replace(options, inference_backend='libtorch'),
                                     (86,), tmp_path, runner, metadata)
    assert not calls


def test_index_sort_library_matches_verified_runner(tmp_path, monkeypatch):
    native, graph, model, options, runner, metadata, calls, _ = fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(native, 'sys', SimpleNamespace(platform='linux'))
    options = replace(options, experimental_index_sort=True)
    metadata['experimental_index_sort'] = True
    (runner.parent / 'native-build.json').write_text(json.dumps(metadata))
    _, receipt = native.ensure_native_library(graph, model, options, (86,), tmp_path, runner, metadata)
    assert '-DBEAM_EXPERIMENTAL_INDEX_SORT=ON' in calls[0]
    assert receipt['specification']['experimental_index_sort'] is True


def test_index_sort_runner_mismatch_is_rejected_before_library_build(tmp_path, monkeypatch):
    native, graph, model, options, runner, metadata, calls, _ = fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(native, 'sys', SimpleNamespace(platform='linux'))
    with pytest.raises(NativeBackendError, match='index.sort'):
        native.ensure_native_library(graph, model, replace(options, experimental_index_sort=True),
                                     (86,), tmp_path, runner, metadata)
    assert not calls


@pytest.mark.parametrize('backend', ('auto', 'unexpected', None))
def test_unresolved_runner_backend_is_rejected(tmp_path, monkeypatch, backend):
    native, graph, model, options, runner, metadata, calls, _ = fixture(tmp_path, monkeypatch)
    metadata['inference_backend'] = backend
    (runner.parent / 'native-build.json').write_text(json.dumps(metadata))
    with pytest.raises(NativeBackendError, match='metadata'):
        native.ensure_native_library(graph, model, replace(options, inference_backend='auto'),
                                     (86,), tmp_path, runner, metadata)
    assert not calls


@pytest.mark.parametrize(('executor', 'model_backend', 'calibration'), (
    ('libtorch', 'mlp', None),
    ('cutlass', 'ensemble', None),
    ('cutlass', 'piece_transformer', None),
    ('cutlass', 'mlp', 'stream1_native_mlp_benchmark'),
))
def test_torch_dependent_runner_requires_pytorch_identity(tmp_path, monkeypatch, executor, model_backend, calibration):
    native, graph, model, options, runner, metadata, calls, _ = fixture(tmp_path, monkeypatch)
    model.backend = model_backend
    metadata.update(backend=model_backend, inference_backend=executor, calibration_binary_name=calibration)
    (runner.parent / 'native-build.json').write_text(json.dumps(metadata))
    with pytest.raises(NativeBackendError, match='PyTorch build identity'):
        native.ensure_native_library(graph, model, replace(options, inference_backend='auto'),
                                     (86,), tmp_path, runner, metadata)
    assert not calls

@pytest.mark.parametrize('reported', [2, None, 1, 2.0])
def test_history_preparation_uses_the_launched_pair_once(tmp_path, monkeypatch, reported):
    from multigpubeamsearch import NativeSession, models, rust_control
    from multigpubeamsearch.backend import PreparedRuntime
    from multigpubeamsearch.options import NativeOutcome
    from multigpubeamsearch.rust_resident import compact_history_supported

    native, graph, model, options, runner, metadata, calls, layout = fixture(tmp_path, monkeypatch)
    if reported is not None:
        layout['history_callback_abi'] = reported
    expected = type(reported) is int and reported == 2
    runtime = PreparedRuntime(runner, metadata, (86,))
    graph.graph_hash = 'a' * 64
    graph.center = tuple(range(graph.state_len))
    graph.start = graph.center[1:] + graph.center[:1]
    graph.generators = tuple(graph.center[i:] + graph.center[:i] for i in range(1, graph.move_count + 1))
    model.artifact_hash = 'b' * 64
    monkeypatch.setattr(models, 'verify_prepared_model', lambda *args: None)
    monkeypatch.setattr(rust_control, 'worker_executable', native.worker_executable)
    probes, launches = [], []
    inspect = native.subprocess.run

    def probe(command, **kwargs):
        assert kwargs['env']['BEAM_QUERY_COMPACT_HISTORY'] == '1'
        probes.append(kwargs['env']['BEAM_NATIVE_LIBRARY'])
        return inspect(command, **kwargs)
    monkeypatch.setattr(native.subprocess, 'run', probe)

    class Owner:
        pids = [100, 101]

        def run(self, identity, launch, *args):
            identity, launch = json.loads(identity), json.loads(launch)
            env = launch['environment']
            assert 'BEAM_QUERY_COMPACT_HISTORY' not in env
            assert env['BEAM_NATIVE_LIBRARY'] == probes[0]
            assert launch['command'][0] == str(native.worker_executable())
            assert env['BEAM_COMPACT_HISTORY'] == str(int(expected))
            assert identity['options']['BEAM_COMPACT_HISTORY'] == env['BEAM_COMPACT_HISTORY']
            launches.append(identity['beam_width'])
            return json.dumps(dict(path=None, effective_beam_width=identity['beam_width'],
                elapsed_seconds=0, metadata=dict(native_seconds=0, terminal_records=2,
                    persistent_session=dict(reused=False, request_count=1))))

        def close(self):
            pass

    monkeypatch.setattr(rust_control, 'extension', lambda: SimpleNamespace(
        SearchSession=Owner, SEARCH_TERMINAL_RESULT_VERSION=1))
    assert compact_history_supported(runtime, options) is False
    assert not calls
    with NativeSession(engine='rust') as session:
        def execute(contract, model, options, beam, depth, run_dir, devices, *, runtime):
            supported = compact_history_supported(runtime, options, contract=contract, model=model,
                                                  run_dir=run_dir)
            assert supported is expected
            assert len(probes) == 1 and len(calls) == 2
            if beam == 128:
                Path(probes[0]).write_bytes(b'changed after planning')
            session.launch([str(runner), '0', str(depth), str(beam)], contract=contract,
                           run_dir=run_dir, env={'BEAM_COMPACT_HISTORY': str(int(supported))},
                           world=len(devices), timeout=5, runtime=runtime)
            return NativeOutcome(None, 0, beam, run_dir, dict(terminal_records=2, profile={}))

        def run(beam):
            session.run(execute, graph, model, options, beam, 4, tmp_path / str(beam),
                        (0, 1), runtime=runtime)

        run(32)
        run(64)  # New preparation, same two verified images.
        with pytest.raises(NativeBackendError, match='changed after resident history planning'):
            run(128)
    assert launches == [32, 64] and len(probes) == 1 and len(calls) == 2
    # Optional diagnostics must not alter the v1 layout on disk.
    receipt = json.loads((runner.parent / 'native-library-build.json').read_text())
    assert 'history_callback_abi' not in receipt['layout']
