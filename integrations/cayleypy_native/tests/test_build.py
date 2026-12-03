"""CPU-only build contract tests; no CUDA compilation or GPU claims."""
import json
import hashlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import sys
import types

import pytest

from cayleypy_native.build import (build_key, configure_command, file_sha256, shape_contract,
                                  source_digest, validate_runner)
from cayleypy_native.errors import NativeBackendError, NativeUnavailable


def contract(state_len=88, move_count=24):
    return SimpleNamespace(state_len=state_len, move_count=move_count)


def native_source_contract():
    path = Path(__file__).resolve().parents[1] / "multigpubeamsearch/native_source_manifest.json"
    return json.loads(path.read_text(encoding="utf-8")), path


def prepare_native_source_tree(root):
    manifest, _manifest_path = native_source_contract()
    for directory in manifest["native_fingerprint_roots"]:
        (root / directory).mkdir(parents=True, exist_ok=True)
    for relative in manifest["required_files"]:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_text("synthetic native input", encoding="utf-8")


def load_build_backend(monkeypatch):
    fake_maturin = types.ModuleType("maturin")
    for name in ("get_requires_for_build_wheel", "get_requires_for_build_sdist",
                 "get_requires_for_build_editable", "prepare_metadata_for_build_wheel",
                 "build_wheel", "build_sdist", "prepare_metadata_for_build_editable",
                 "build_editable"):
        setattr(fake_maturin, name, lambda *args, **kwargs: [])
    monkeypatch.setitem(sys.modules, "maturin", fake_maturin)
    path = Path(__file__).resolve().parents[1] / "build_backend.py"
    spec = importlib.util.spec_from_file_location("mgbs_test_build_backend", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_dirty_source_content_and_shapes_change_build_keys(tmp_path):
    prepare_native_source_tree(tmp_path)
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
    prepare_native_source_tree(tmp_path)
    (tmp_path/'CMakeLists.txt').write_text('project(example)')
    path=tmp_path/relative
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text('first source')
    first=source_digest(tmp_path)
    path.write_text('changed source')
    assert source_digest(tmp_path)!=first


@pytest.mark.parametrize("relative", [
    "third_party/nlohmann/json.hpp",
    "third_party/picosha2/picosha2.h",
])
def test_vendored_headers_invalidate_native_source_fingerprint(tmp_path, relative):
    prepare_native_source_tree(tmp_path)
    (tmp_path / "CMakeLists.txt").write_text("project(example)")
    header = tmp_path / relative
    header.parent.mkdir(parents=True, exist_ok=True)
    header.write_text("vendor header version one")

    configuration = {"shape": shape_contract(contract()), "backend": "mlp", "sm": [86]}
    first_digest = source_digest(tmp_path)
    first_key = build_key({**configuration, "source_digest": first_digest})
    header.write_text("vendor header version two")

    second_digest = source_digest(tmp_path)
    assert second_digest != first_digest
    assert build_key({**configuration, "source_digest": second_digest}) != first_key


def test_native_source_bundle_rejects_header_omitted_from_bundle_manifest(tmp_path, monkeypatch):
    backend = load_build_backend(monkeypatch)
    repository = Path(__file__).resolve().parents[3]
    contract_path = repository / "integrations/cayleypy_native/multigpubeamsearch/native_source_manifest.json"
    contract_bytes = contract_path.read_bytes()
    contract = json.loads(contract_bytes)
    bundle = tmp_path / "bundle"
    for relative in contract["required_files"]:
        path = bundle / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"source")
    bundle_contract = bundle / "tools/native_source_manifest.json"
    bundle_contract.parent.mkdir(parents=True, exist_ok=True)
    bundle_contract.write_bytes(contract_bytes)
    manifest = {
        relative: hashlib.sha256((bundle / relative).read_bytes()).hexdigest()
        for relative in contract["required_files"]
    }
    manifest["tools/native_source_manifest.json"] = hashlib.sha256(contract_bytes).hexdigest()
    (bundle / "source_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    backend._verify_bundle(bundle)

    header = "third_party/nlohmann/json.hpp"
    manifest.pop(header)
    (bundle / header).unlink()
    (bundle / "source_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="third_party/nlohmann/json.hpp"):
        backend._verify_bundle(bundle)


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

@pytest.mark.parametrize("managed", ["legacy", "rust"])
def test_native_resident_library_rebuilds_legacy_acceptance_trace(tmp_path, monkeypatch, managed):
    from concurrent.futures import ThreadPoolExecutor
    import os
    from multigpubeamsearch import native_library, rust_control
    from multigpubeamsearch.options import NativeOptions

    if managed == "rust":
        try:
            extension = rust_control.extension()
        except NativeUnavailable:
            extension = None
        if not callable(getattr(extension, "ensure_managed_library", None)):
            if os.environ.get("REQUIRE_RUST_BUILD_SUPERVISOR") == "1":
                pytest.fail("the installed extension lacks the Rust managed library build")
            pytest.skip("requires the installed Rust managed library build")
    else:
        monkeypatch.setattr(native_library, "extension", lambda: SimpleNamespace())

    directory = tmp_path / "cmake"
    directory.mkdir()
    (directory / "CMakeCache.txt").touch()
    runner = directory / "production_runner"
    runner.write_bytes(b"runner")
    worker = tmp_path / "worker"
    worker.write_text(f"#!{sys.executable}\n" + """
import json
import os
from pathlib import Path
import sys

assert sys.argv[1:] == ["--native-abi-info"]
assert Path(os.environ["BEAM_NATIVE_LIBRARY"]).is_file()
print("synthetic ABI diagnostic", file=sys.stderr)
if os.getenv("MGBS_TEST_FAIL_ABI"):
    sys.exit(2)
print(json.dumps(dict(
    abi_version=1, state_len=88, storage_len=96, state_alignment=16, move_count=24,
    candidate_bytes=32, candidate_alignment=16 if os.getenv("MGBS_TEST_BAD_ABI") else 32,
    hash_bytes=16, hash_alignment=16,
)))
""")
    worker.chmod(0o700)
    library = directory / "libbeam_native.so"
    graph = contract()
    model = SimpleNamespace(backend="mlp")
    options = NativeOptions(source_dir=tmp_path, cutlass_dir=tmp_path, cache_dir=tmp_path)
    metadata = dict(
        build_key="a" * 64, binary_sha256=file_sha256(runner), inference_backend="cutlass",
        shape=shape_contract(graph), cuda_architectures=[86], source_digest="source",
        cutlass_digest="cutlass", toolchain={"identity": "test"},
        nccl={"include_dir": "nccl-header", "library": "nccl-library"},
    )
    cmake = tmp_path / "cmake-fixture"
    cmake.write_text(f"#!{sys.executable}\n" + """
import json
from pathlib import Path
import sys

argv = sys.argv[1:]
with Path("commands.jsonl").open("a") as stream:
    stream.write(json.dumps(argv) + "\\n")
if argv[0] == "--build":
    target = argv[argv.index("--target") + 1]
    assert target == "beam_native"
    Path(argv[1], f"lib{target}.so").write_bytes(Path("commands.jsonl").read_bytes())
else:
    assert argv[0] == "-S"
""")
    cmake.chmod(0o700)
    programs = dict(cmake=str(cmake), cxx="c++", nvcc="nvcc")
    monkeypatch.setattr(native_library, "validate_runner", lambda *args: metadata)
    monkeypatch.setattr(native_library, "prerequisites", lambda *args: programs)
    monkeypatch.setattr(native_library, "worker_executable", lambda: worker)
    monkeypatch.setattr(native_library, "_check_inputs", lambda *args: None)
    if managed == "rust":
        def unexpected(*args, **kwargs):
            pytest.fail("the Rust build must own CMake, cache and ABI inspection")
        monkeypatch.setattr(native_library, "_ensure_native_library_legacy", unexpected)
        monkeypatch.setattr(native_library, "run_process", unexpected)
        monkeypatch.setattr(native_library, "_inspect", unexpected)

    def commands():
        return [json.loads(line) for line in (tmp_path / "logs/commands.jsonl").read_text().splitlines()]

    def ensure():
        return native_library.ensure_native_library(
            graph, model, options, (86,), tmp_path / "logs", runner, metadata,
        )

    cached_path, earlier = ensure()
    assert cached_path == library
    assert "-DBEAM_DEBUG_DEPTH_FLOW_TRACE=OFF" in commands()[0]
    assert "acceptance_rank_trace" not in earlier["specification"]
    assert ensure()[1] == earlier
    assert len(commands()) == 2

    monkeypatch.setenv("MGBS_ACCEPTANCE_RANK_TRACE", "1")
    monkeypatch.setenv("MGBS_ACCEPTANCE_RUN_ID", "installed-build")
    monkeypatch.setenv("MGBS_ACCEPTANCE_CASE_ID", "strict-resident")
    monkeypatch.setenv("MGBS_ACCEPTANCE_SOURCE_SHA", "b" * 40)
    monkeypatch.setenv("MGBS_ACCEPTANCE_WHEEL_SHA256", "c" * 64)
    with pytest.raises(NativeBackendError, match="rank.trace"):
        ensure()
    metadata["acceptance_rank_trace"] = True
    _, traced = ensure()
    assert "-DBEAM_DEBUG_DEPTH_FLOW_TRACE=ON" in commands()[2]
    assert traced["specification"]["acceptance_rank_trace"] is True
    assert traced["library_sha256"] != earlier["library_sha256"]
    assert ensure()[1] == traced and len(commands()) == 4

    monkeypatch.setenv("MGBS_TEST_BAD_ABI", "1")
    with pytest.raises(NativeBackendError, match="layout mismatch"):
        ensure()
    monkeypatch.delenv("MGBS_TEST_BAD_ABI")
    assert ensure()[1] == traced and len(commands()) == 4

    monkeypatch.setenv("MGBS_TEST_FAIL_ABI", "1")
    with pytest.raises(NativeBackendError, match="synthetic ABI diagnostic"):
        ensure()
    monkeypatch.delenv("MGBS_TEST_FAIL_ABI")

    if managed == "rust":
        logs = tmp_path / "logs"
        previous = set(logs.glob("native-library-abi-*"))
        with ThreadPoolExecutor(max_workers=2) as pool:
            concurrent = [pool.submit(ensure) for _ in range(2)]
            assert [future.result(timeout=40) for future in concurrent] == [(library, traced)] * 2
        captured = set(logs.glob("native-library-abi-*")) - previous
        assert len(captured) == 2
        for directory in captured:
            assert json.loads((directory / "stdout.json").read_text()) == traced["layout"]
    assert len(commands()) == 4

    library.write_bytes(b"tampered library")
    with pytest.raises(NativeBackendError, match="SHA256"):
        ensure()
    assert len(commands()) == 4



def test_installed_rust_supervises_native_build(tmp_path, monkeypatch):
    from dataclasses import replace
    import os
    import time

    import torch
    from multigpubeamsearch import backend, build, rust_control
    from multigpubeamsearch.options import NativeOptions

    try:
        native = rust_control.extension()
    except NativeUnavailable:
        native = None
    if not callable(getattr(native, "ensure_managed_runner", None)):
        if os.environ.get("REQUIRE_RUST_BUILD_SUPERVISOR") == "1":
            pytest.fail("the installed extension lacks the Rust managed runner build")
        pytest.skip("requires the installed Rust managed runner build")
    monkeypatch.setattr(build, "_ensure_managed_runner_legacy", lambda *a, **k: pytest.fail(
        "the installed Rust runtime must own the managed build"
    ))
    monkeypatch.setattr(backend, "run_process", lambda *a, **k: pytest.fail(
        "managed CMake must be executed inside the Rust build"
    ))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 6))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "NVIDIA GeForce RTX 3060")
    source = tmp_path / "source"
    prepare_native_source_tree(source)
    (source / "CMakeLists.txt").write_text("production_runner", encoding="utf-8")
    cutlass = tmp_path / "cutlass"
    cutlass.mkdir()
    build_run = tmp_path / "real build cwd"
    build_run.mkdir()
    cmake = tmp_path / "fixture-cmake"
    cmake.write_text(f"#!{sys.executable}\n" + """
import os
from pathlib import Path
import subprocess
import sys
import time

assert sys.stdin.read() == ""
argv = sys.argv[1:]
with Path("cmake-calls.txt").open("a") as calls:
    print(argv[0], file=calls)
if argv[0] == "-S":
    print(Path.cwd(), flush=True)
    print("configure diagnostics", file=sys.stderr, flush=True)
    if os.getenv("MGBS_TEST_BUILD_TIMEOUT") == "1":
        child = "import time; from pathlib import Path; time.sleep(1.4); Path('orphan').touch()"
        subprocess.Popen([sys.executable, "-c", child])
        print("child started", flush=True)
        time.sleep(30)
else:
    assert argv[:1] == ["--build"]
    runner = Path(argv[1]) / argv[argv.index("--target") + 1]
    runner.write_bytes(b"compiled fixture")
    runner.chmod(0o700)
""", encoding="utf-8")
    cmake.chmod(0o700)
    monkeypatch.setattr(build, "prerequisites", lambda options: {
        "cmake": str(cmake), "cxx": "fixture-cxx", "nvcc": "fixture-nvcc",
    })
    monkeypatch.setattr(build, "toolchain_identity", lambda programs: {"fixture": "1"})
    nccl = {"include_dir": "include", "library": "libnccl.so.2",
            "header_sha256": "a" * 64, "library_sha256": "b" * 64}
    monkeypatch.setattr(build, "discover_nccl", lambda: nccl)
    monkeypatch.setattr(build, "_nccl_identity", lambda *args, **kwargs: nccl)
    options = NativeOptions(
        cache_dir=tmp_path / "cache", source_dir=source, cutlass_dir=cutlass,
        inference_backend="cutlass", autotune=False, build_timeout_seconds=10,
    )

    def ensure(timeout=None):
        build_options = options if timeout is None else replace(options, build_timeout_seconds=timeout)
        model = SimpleNamespace(backend="mlp", manifest={"output_dim": 1, "dtype": "fp16"})
        runtime = backend.prepare_runtime(contract(), model, build_options, build_run, (0,))
        return runtime.runner, runtime.build_metadata

    monkeypatch.setenv("MGBS_TEST_BUILD_TIMEOUT", "1")
    with pytest.raises(NativeBackendError, match="native process timed out"):
        ensure(timeout=1.0)
    configure_log = build_run / "cmake-configure.log"
    assert "child started" in configure_log.read_text(encoding="utf-8")
    assert not (build_run / "cmake-build.log").exists()
    assert not list((options.cache_dir / "builds").glob("*/native-build.json"))
    assert not list((options.cache_dir / "builds").glob("*.lock"))

    monkeypatch.delenv("MGBS_TEST_BUILD_TIMEOUT")
    runner, metadata = ensure()
    assert metadata["binary_sha256"] == file_sha256(runner)
    specification = {key: value for key, value in metadata.items() if key not in ("build_key", "binary_sha256")}
    assert build_key(specification) == metadata["build_key"] == runner.parent.name
    assert ensure() == (runner, metadata)
    calls = build_run / "cmake-calls.txt"
    assert calls.read_text(encoding="utf-8").splitlines() == ["-S", "-S", "--build"]
    runner.write_bytes(b"tampered runner")
    with pytest.raises(NativeBackendError, match="native runner SHA256 differs"):
        ensure()
    assert calls.read_text(encoding="utf-8").splitlines() == ["-S", "-S", "--build"]
    assert configure_log.read_text(encoding="utf-8").splitlines() == [
        str(build_run), "configure diagnostics",
    ]
    argv = json.loads((build_run / "cmake-build.log.command.json").read_text(encoding="utf-8"))
    assert argv[:3] == [str(cmake), "--build", str(runner.parent)]
    assert argv[argv.index("--target") + 1] == "production_runner"
    time.sleep(1.5)
    assert not (build_run / "orphan").exists()
