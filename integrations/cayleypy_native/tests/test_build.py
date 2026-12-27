"""CPU-only build contract tests; no CUDA compilation or GPU claims."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from cayleypy_native.build import (build_key, configure_command, file_sha256, shape_contract,
                                  source_digest, validate_runner)
from cayleypy_native.errors import NativeBackendError, NativeUnavailable


def contract(state_len=88, move_count=24):
    return SimpleNamespace(state_len=state_len, move_count=move_count)


def test_dirty_source_content_and_shapes_change_build_keys(tmp_path):
    (tmp_path / "CMakeLists.txt").write_text("project(example)")
    source = tmp_path / "src"
    source.mkdir()
    code = source / "model.cpp"
    code.write_text("version one")
    base = {"source": source_digest(tmp_path), "shape": shape_contract(contract()), "backend": "mlp", "sm": [75]}
    first = build_key(base)
    code.write_text("version two")
    assert build_key(dict(base, source=source_digest(tmp_path))) != first
    assert build_key(dict(base, shape=shape_contract(contract(72, 18)))) != first
    assert build_key(dict(base, backend="piece_transformer")) != first
    assert build_key(dict(base, sm=[80])) != first
    assert build_key(dict(reversed(list(base.items())))) == first


@pytest.mark.parametrize('relative', ['native/beam_native.h', 'native/beam_native.cpp',
    'rust/beam-runtime/src/lib.rs', 'rust/beam-runtime/Cargo.toml', 'Cargo.toml', 'Cargo.lock'])
def test_abi_and_rust_changes_invalidate_native_cache(tmp_path, relative):
    (tmp_path/'CMakeLists.txt').write_text('project(example)')
    path=tmp_path/relative
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text('first source')
    first=source_digest(tmp_path)
    path.write_text('changed source')
    assert source_digest(tmp_path)!=first


@pytest.mark.parametrize("logical,physical", [(8, 16), (72, 80), (88, 96), (96, 112), (120, 128), (128, 144)])
def test_shape_reserves_metadata_padding(logical, physical):
    assert shape_contract(contract(logical))["storage_len"] == physical


def test_cmake_dimensions_are_explicit_not_cached_inference(tmp_path):
    command = configure_command(tmp_path, tmp_path / "build", tmp_path / "cutlass", contract(72, 18),
                                "mlp", (75, 86), {"cmake": "cmake", "cxx": "c++", "nvcc": "nvcc"})
    assert "-DBEAM_STATE_LOGICAL_BYTES=72" in command
    assert "-DBEAM_MOVE_COUNT=18" in command
    assert "-DBEAM_STATE_ALIGNMENT=16" in command
    assert "-DBEAM_CUDA_ARCHITECTURES=75;86" in command
    assert "-DBEAM_EXPERIMENTAL_RADIX128=OFF" in command
    assert "-DBEAM_EXPERIMENTAL_INDEX_SORT=OFF" in command
    assert "-DBEAM_EXPERIMENTAL_STREAM4_SCAN=OFF" in command
    assert "-DBEAM_EXPERIMENTAL_OWNER_RADIX=OFF" in command
    assert "-DBEAM_EXPERIMENTAL_SCORE_BITS=OFF" in command
    assert command[:2] == ["cmake", "-S"]


def test_cutlass_ensemble_enables_libtorch_backbones(tmp_path):
    command = configure_command(tmp_path, tmp_path / 'build', tmp_path / 'cutlass',
        contract(8, 3), 'ensemble', (86,),
        {'cmake': 'cmake', 'cxx': 'c++', 'nvcc': 'nvcc'}, inference_backend='cutlass')
    assert '-DBEAM_ENABLE_LIBTORCH_STREAM1=ON' in command
    assert any(value.startswith('-DCMAKE_PREFIX_PATH=') for value in command)


def test_pip_nccl_versioned_library_is_selected_and_passed_to_cmake(monkeypatch, tmp_path):
    import cayleypy_native.build as build
    package = tmp_path / "site-packages" / "nvidia" / "nccl"
    include, libdir = package / "include", package / "lib"
    include.mkdir(parents=True)
    libdir.mkdir()
    (include / "nccl.h").write_text("test-only header")
    library = libdir / "libnccl.so.2"
    library.write_bytes(b"test-only library; never executable")
    monkeypatch.setattr(build.sys, "path", [str(tmp_path / "site-packages")])
    monkeypatch.setattr(build.sysconfig, "get_paths", lambda: {})
    monkeypatch.delenv("NCCL_ROOT", raising=False)
    monkeypatch.delenv("NCCL_HOME", raising=False)
    nccl = build.discover_nccl()
    assert nccl["library"] == str(library.resolve())
    assert nccl["header_sha256"] == file_sha256(include / "nccl.h")
    command = configure_command(tmp_path, tmp_path / "build", tmp_path / "cutlass", contract(),
                                "mlp", (75,), {"cmake": "cmake", "cxx": "c++", "nvcc": "nvcc"}, nccl=nccl)
    assert f"-DNCCL_INCLUDE_DIR={include.resolve()}" in command
    assert f"-DNCCL_LIBRARY={library.resolve()}" in command
    assert f"-DCMAKE_BUILD_RPATH={libdir.resolve()}" in command
    before = build_key({"nccl": nccl})
    library.write_bytes(b"test-only changed library")
    assert build_key({"nccl": build.discover_nccl()}) != before
    (include / "nccl.h").write_text("changed test-only header")
    assert build.discover_nccl()["header_sha256"] != nccl["header_sha256"]


def test_nccl_requires_both_header_and_library_without_spawning(monkeypatch, tmp_path):
    import cayleypy_native.build as build
    include, libdir = tmp_path / "include", tmp_path / "lib"
    include.mkdir()
    libdir.mkdir()
    monkeypatch.setattr(build, "_nccl_locations", lambda: [(include, libdir)])
    monkeypatch.setattr(build.subprocess, "run", lambda *args, **kwargs: pytest.fail("NCCL discovery must not spawn"))
    (libdir / "libnccl.so.2").write_bytes(b"test-only library")
    with pytest.raises(NativeUnavailable, match="NCCL headers"):
        build.discover_nccl()
    (libdir / "libnccl.so.2").unlink()
    (include / "nccl.h").write_text("test-only header")
    with pytest.raises(NativeUnavailable, match="NCCL headers"):
        build.discover_nccl()


def test_existing_binary_requires_matching_digest_shape_and_backend(tmp_path):
    runner = tmp_path / "runner"
    runner.write_bytes(b"test-only fake native executable")
    runner.chmod(0o755)
    metadata = {"schema_version": 1, "shape": shape_contract(contract()), "backend": "mlp",
                "cuda_architectures": [75], "binary_sha256": file_sha256(runner)}
    sidecar = tmp_path / "native-build.json"
    with pytest.raises(NativeUnavailable, match="metadata"):
        validate_runner(runner, contract(), "mlp", (75,))
    sidecar.write_text(json.dumps(metadata))
    assert validate_runner(runner, contract(), "mlp", (75,)) == metadata
    with pytest.raises(NativeUnavailable, match="shape/backend"):
        validate_runner(runner, contract(96), "mlp", (75,))
    with pytest.raises(NativeUnavailable, match="shape/backend"):
        validate_runner(runner, contract(), "piece_transformer", (75,))
    with pytest.raises(NativeUnavailable, match="architectures"):
        validate_runner(runner, contract(), "mlp", (80,))
    runner.write_bytes(b"modified after sidecar")
    with pytest.raises(NativeBackendError, match="SHA256"):
        validate_runner(runner, contract(), "mlp", (75,))


@pytest.mark.parametrize('name',[None,'../outside','/tmp/another-program','unverified-helper'])
def test_calibration_metadata_cannot_select_another_executable(tmp_path,name):
    runner=tmp_path/'runner';runner.write_bytes(b'fake runner');runner.chmod(0o755)
    metadata={'schema_version':1,'shape':shape_contract(contract()),'backend':'mlp',
        'cuda_architectures':[75],'binary_sha256':file_sha256(runner),
        'calibration_binary_name':name,'calibration_binary_sha256':'0'*64}
    (tmp_path/'native-build.json').write_text(json.dumps(metadata))
    with pytest.raises(NativeBackendError,match='name is invalid'):
        validate_runner(runner,contract(),'mlp',(75,))


@pytest.mark.parametrize('name',['stream1_native_mlp_benchmark','stream1_libtorch_mlp_benchmark'])
def test_single_model_calibration_executable_is_bound_to_its_digest(tmp_path,name):
    runner=tmp_path/'runner';runner.write_bytes(b'fake runner');runner.chmod(0o755)
    helper=tmp_path/name;helper.write_bytes(b'fake measured helper')
    metadata={'schema_version':1,'shape':shape_contract(contract()),'backend':'mlp',
        'cuda_architectures':[75],'binary_sha256':file_sha256(runner),
        'calibration_binary_name':name,'calibration_binary_sha256':file_sha256(helper)}
    (tmp_path/'native-build.json').write_text(json.dumps(metadata))
    assert validate_runner(runner,contract(),'mlp',(75,))==metadata
    helper.write_bytes(b'changed helper')
    with pytest.raises(NativeBackendError,match='changed or is missing'):
        validate_runner(runner,contract(),'mlp',(75,))


def test_build_prerequisites_do_not_download_missing_source(tmp_path):
    from cayleypy_native.build import prerequisites
    from cayleypy_native.options import NativeOptions
    with pytest.raises(NativeUnavailable, match="source_dir"):
        prerequisites(NativeOptions(source_dir=tmp_path, cache_dir=tmp_path / "cache"))
    assert list(tmp_path.iterdir()) == []



def test_managed_build_uses_native_inputs_and_effective_flags(tmp_path, monkeypatch):
    """Call the actual cache owner and execute a tiny host CMake consumer."""
    import shutil
    import subprocess
    import sys
    from multigpubeamsearch import build
    from multigpubeamsearch.options import NativeOptions

    cmake, cxx = shutil.which("cmake"), shutil.which("c++")
    if sys.platform != "linux" or not cmake or not cxx:
        pytest.skip("Linux CMake toolchain required")
    root = tmp_path / "source"
    (root / "tools").mkdir(parents=True)
    (root / "third_party").mkdir()
    header = root / "third_party" / "version.hpp"
    header.write_text("#define VERSION 1\n")
    (root / "tools" / "runner.cpp").write_text('#include "production_runner.cu"\n')
    (root / "tools" / "production_runner.cu").write_text(
        '#include "../third_party/version.hpp"\n#include <cstdio>\n'
        'int main() { std::printf("%d", VERSION + OFFSET); }\n')
    (root / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.18)\nproject(probe LANGUAGES CXX)\n"
        "add_executable(production_runner tools/runner.cpp)\n")
    (tmp_path / "nccl.h").write_text("unused header")
    lib = tmp_path / "libnccl.so"
    lib.write_text("unused library")
    monkeypatch.setattr(build, "discover_nccl", lambda: build._nccl_identity(tmp_path, lib))
    monkeypatch.setattr(build, "prerequisites", lambda _: dict(cmake=cmake, cxx=cxx, nvcc=cxx))
    options = NativeOptions(source_dir=root, cutlass_dir=tmp_path, cache_dir=tmp_path / "cache",
                            inference_backend="cutlass", autotune=False)
    def prepare():
        from tempfile import TemporaryDirectory
        with TemporaryDirectory(dir=tmp_path) as tmp:
            runner, _ = build.ensure_runner(contract(), SimpleNamespace(backend="mlp"),
                                            options, (80,), Path(tmp))
        return runner, subprocess.check_output([runner])

    monkeypatch.setenv("CXXFLAGS", "-DOFFSET=0")
    original, value = prepare()
    assert value == b"1"
    (root / "tools" / "report.py").write_text("print('new report')")
    assert prepare() == (original, b"1")
    header.write_text("#define VERSION 2\n")
    changed, value = prepare()
    assert changed != original and value == b"2"
    monkeypatch.setenv("CXXFLAGS", "-DOFFSET=1")
    flagged, value = prepare()
    assert flagged != changed and value == b"3"
