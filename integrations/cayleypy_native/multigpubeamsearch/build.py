"""Shape-specific builds and verified native-build.json binary sidecars.

An existing runner is opt-in: its sibling ``native-build.json`` must use schema
version 1 and match shape, backend, CUDA architectures and SHA256 of the binary.
Build metadata records working-tree source bytes, CUTLASS bytes and toolchain;
neither Git HEAD nor a successful old CMake cache is sufficient provenance.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from pathlib import PurePosixPath
import shutil
import subprocess
import sys
import sysconfig
from typing import Any

from .errors import NativeBackendError, NativeUnavailable



def acceptance_rank_trace_identity(environment=None):
    """Return the strict, opt-in identity for a physical acceptance build/run."""
    environment = os.environ if environment is None else environment
    enabled = environment.get("MGBS_ACCEPTANCE_RANK_TRACE", "0")
    if enabled == "0":
        if any(name in environment for name in (
            "MGBS_ACCEPTANCE_RUN_ID", "MGBS_ACCEPTANCE_CASE_ID",
            "MGBS_ACCEPTANCE_SOURCE_SHA", "MGBS_ACCEPTANCE_WHEEL_SHA256",
        )):
            raise NativeBackendError("acceptance rank-trace identity was supplied while tracing is disabled")
        return None
    if enabled != "1":
        raise NativeBackendError("MGBS_ACCEPTANCE_RANK_TRACE must be exactly 0 or 1")
    identity = {
        "run_id": environment.get("MGBS_ACCEPTANCE_RUN_ID", ""),
        "case_id": environment.get("MGBS_ACCEPTANCE_CASE_ID", ""),
        "source_sha": environment.get("MGBS_ACCEPTANCE_SOURCE_SHA", ""),
        "wheel_sha256": environment.get("MGBS_ACCEPTANCE_WHEEL_SHA256", ""),
    }
    for name in ("run_id", "case_id"):
        if re.fullmatch(r"[A-Za-z0-9_.-]+", identity[name]) is None:
            raise NativeBackendError(f"MGBS_ACCEPTANCE_{name.upper()} must be a portable nonempty label")
    for name, digits in (("source_sha", 40), ("wheel_sha256", 64)):
        value = identity[name]
        if re.fullmatch(rf"[0-9a-f]{{{digits}}}", value) is None:
            raise NativeBackendError(f"MGBS_ACCEPTANCE_{name.upper()} must be a lowercase SHA256/Git digest")
    return identity


def _validate_acceptance_rank_trace(metadata: dict, requested: bool) -> None:
    observed = metadata.get("acceptance_rank_trace", False)
    if type(observed) is not bool or observed != requested:
        raise NativeBackendError("runner acceptance rank-trace build mode does not match the request")

def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_digest(source: Path, *, cutlass: bool = False) -> str:
    """Hash source content, including dirty files; ignore build/output trees."""
    source = source.resolve()
    roots = [source / "include"] if cutlass else []
    if cutlass:
        roots.append(source / "tools" / "util" / "include")
    files = [source / "CMakeLists.txt"] if not cutlass else []
    if not cutlass:
        files.extend(source / name for name in ("Cargo.toml", "Cargo.lock") if (source / name).is_file())
        contract_path = Path(__file__).with_name("native_source_manifest.json")
        try:
            contract = json.loads(contract_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise NativeUnavailable(f"native source manifest is missing or invalid: {contract_path}") from exc
        if not isinstance(contract, dict) or contract.get("schema_version") != 1:
            raise NativeUnavailable("native source manifest has an unsupported schema")
        roots_value = contract.get("native_fingerprint_roots")
        required_value = contract.get("required_files")
        if (not isinstance(roots_value, list) or not roots_value
                or not all(isinstance(value, str) for value in roots_value)
                or not isinstance(required_value, list)
                or not all(isinstance(value, str) for value in required_value)):
            raise NativeUnavailable("native source manifest has invalid fingerprint roots or required files")
        for value in [*roots_value, *required_value]:
            relative = PurePosixPath(value)
            if relative.is_absolute() or ".." in relative.parts or "\\" in value:
                raise NativeUnavailable(f"native source manifest has an unsafe path: {value}")
        missing_required = [value for value in required_value if not (source / value).is_file()]
        if missing_required:
            raise NativeUnavailable("native source tree is missing required files: "
                                     + ", ".join(missing_required))
        roots.extend(source / value for value in roots_value)
        files.extend(source / value for value in required_value)
    extensions = {".h", ".hpp", ".cuh", ".c", ".cpp", ".cu", ".cmake", ".py", ".in", ".rs", ".toml"}
    for root in roots:
        if root.is_dir():
            files.extend(p for p in root.rglob("*") if p.is_file() and p.suffix in extensions
                         and not any(part in ("target", "__pycache__", ".pytest_cache") for part in p.relative_to(root).parts))
    digest = hashlib.sha256()
    if not cutlass:
        digest.update(b"native_source_manifest.json\0")
        digest.update(bytes.fromhex(file_sha256(contract_path)))
    for path in sorted(set(files)):
        if not path.is_file():
            raise NativeUnavailable(f"native source file is missing: {path}")
        digest.update(path.relative_to(source).as_posix().encode())
        digest.update(b"\0")
        digest.update(bytes.fromhex(file_sha256(path)))
    return digest.hexdigest()


def shape_contract(contract) -> dict[str, int]:
    alignment = 16
    storage = ((contract.state_len + 4 + alignment - 1) // alignment) * alignment
    return {"state_len": contract.state_len, "storage_len": storage,
            "move_count": contract.move_count, "alignment": alignment}


def _encode_build_specification(specification: dict[str, Any]) -> str:
    return json.dumps(specification, sort_keys=True, separators=(",", ":"))


def build_key(specification: dict[str, Any]) -> str:
    return hashlib.sha256(_encode_build_specification(specification).encode()).hexdigest()


def prerequisites(options) -> dict[str, str]:
    if options.runner_path is not None:
        runner = options.runner_path
        if not runner.is_file() or not os.access(runner, os.X_OK):
            raise NativeUnavailable(f"native runner is not executable: {runner}")
        if not (runner.parent / "native-build.json").is_file():
            raise NativeUnavailable("existing native runner requires sibling native-build.json")
        return {}
    source, cutlass = options.source_dir, options.cutlass_dir
    if source is None or not (source / "CMakeLists.txt").is_file() or not (source / "tools/production_runner.cu").is_file():
        raise NativeUnavailable("building native requires an explicit valid source_dir")
    if cutlass is None or not (cutlass / "include/cutlass/cutlass.h").is_file():
        raise NativeUnavailable("building native requires an explicit valid cutlass_dir")
    result = {}
    for name, executable in (("cmake", "cmake"), ("nvcc", os.environ.get("CUDACXX", "nvcc")),
                             ("cxx", os.environ.get("CXX", "c++"))):
        resolved = shutil.which(executable)
        if resolved is None and name == "nvcc" and executable == "nvcc":
            candidate = Path("/usr/local/cuda/bin/nvcc")
            if candidate.is_file() and os.access(candidate, os.X_OK):
                resolved = str(candidate)
        if resolved is None:
            raise NativeUnavailable(f"native build prerequisite is missing: {name}")
        result[name] = str(Path(resolved).resolve())
    return result


def toolchain_identity(programs: dict[str, str]) -> dict[str, str]:
    result = {}
    for name, executable in programs.items():
        try:
            completed = subprocess.run([executable, "--version"], capture_output=True, text=True,
                                       timeout=15, check=False, shell=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise NativeUnavailable(f"cannot inspect native toolchain {name}: {exc}") from exc
        if completed.returncode:
            raise NativeUnavailable(f"cannot inspect native toolchain {name}: rc={completed.returncode}")
        result[name] = executable + "\n" + completed.stdout + completed.stderr
    return result


def _nccl_locations() -> list[tuple[Path, Path]]:
    """Installed package and conventional Linux header/library directories."""
    locations = []
    for name in ("NCCL_ROOT", "NCCL_HOME"):
        if os.environ.get(name):
            root = Path(os.environ[name]).expanduser()
            locations.extend((root / "include", root / subdir) for subdir in ("lib", "lib64"))
    # PyTorch's nvidia-nccl-cu12 wheel is beside torch in site-packages. It may
    # provide libnccl.so.2 without an unversioned linker symlink.
    python_roots = [Path(path) for path in sys.path if path]
    python_roots.extend(Path(path) for key, path in sysconfig.get_paths().items() if key in ("purelib", "platlib"))
    for parent in dict.fromkeys(python_roots):
        root = parent / "nvidia" / "nccl"
        locations.append((root / "include", root / "lib"))
    for prefix in (Path("/usr/local"), Path("/usr"), Path("/usr/local/cuda")):
        locations.extend((prefix / "include", prefix / subdir) for subdir in
                         ("lib", "lib64", "lib/x86_64-linux-gnu", "lib/aarch64-linux-gnu"))
    return list(dict.fromkeys(locations))


def _nccl_identity(include: Path, library: Path, *, digest_cache=None) -> dict[str, str]:
    try:
        include_alias, library_alias = include, library
        include, library = include.resolve(), library.resolve()
        header = (include / "nccl.h").resolve() if digest_cache is not None else include / "nccl.h"
        identity = {"include_dir": str(include), "library": str(library),
                    "header_sha256": file_sha256(header),
                    "library_sha256": file_sha256(library) if digest_cache is None else digest_cache.sha256(library)}
        if digest_cache is not None and (include_alias.resolve() != include or
                library_alias.resolve() != library or (include / "nccl.h").resolve() != header):
            raise OSError("NCCL path changed while reading")
        return identity
    except OSError as exc:
        raise NativeUnavailable(f"cannot read installed NCCL dependency: {exc}") from exc


def discover_nccl(*, digest_cache=None) -> dict[str, str]:
    """Select an existing header/library pair; never install or invoke a library."""
    for include, libdir in _nccl_locations():
        if not (include / "nccl.h").is_file():
            continue
        choices = [libdir / "libnccl.so", libdir / "libnccl.so.2"]
        choices.extend(sorted(libdir.glob("libnccl.so.*")))
        for library in dict.fromkeys(choices):
            if library.is_file():
                if digest_cache is None:
                    return _nccl_identity(include, library)
                return _nccl_identity(include, library, digest_cache=digest_cache)
    raise NativeUnavailable("native build requires installed NCCL headers and libnccl.so (system or nvidia-nccl Python package)")


def validate_runner(runner: Path, contract, backend: str, architectures: tuple[int, ...]) -> dict[str, Any]:
    try:
        metadata = json.loads((runner.parent / "native-build.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise NativeUnavailable(f"native runner build metadata is missing or invalid: {exc}") from exc
    expected = {"schema_version": 1, "shape": shape_contract(contract), "backend": backend}
    if not isinstance(metadata, dict) or any(metadata.get(k) != v for k, v in expected.items()):
        raise NativeUnavailable("native runner metadata does not match requested shape/backend")
    arch = metadata.get("cuda_architectures")
    if not isinstance(arch, list) or any(type(v) is not int for v in arch) or not set(architectures).issubset(arch):
        raise NativeUnavailable("native runner does not contain the requested CUDA architectures")
    if not runner.is_file() or not os.access(runner, os.X_OK):
        raise NativeUnavailable(f"native runner is not executable: {runner}")
    if metadata.get("binary_sha256") != file_sha256(runner):
        raise NativeBackendError("native runner SHA256 differs from native-build.json")
    if "calibration_binary_sha256" in metadata:
        name=metadata.get('calibration_binary_name', 'stream1_ensemble_benchmark')
        if name not in ('stream1_ensemble_benchmark','stream1_native_mlp_benchmark','stream1_libtorch_mlp_benchmark'):
            raise NativeBackendError("native calibration executable name is invalid")
        helper=runner.parent / name
        if not helper.is_file() or metadata["calibration_binary_sha256"] != file_sha256(helper):
            raise NativeBackendError("native calibration executable changed or is missing")
    return metadata


def _validate_index_sort(metadata: dict, requested: bool) -> None:
    """Legacy receipts omit this field and represent the default OFF build."""
    observed = metadata.get("experimental_index_sort", False)
    if type(observed) is not bool or observed != requested:
        raise NativeBackendError("runner index sort mode does not match the requested build")


def configure_command(source: Path, build_dir: Path, cutlass: Path, contract,
                      backend: str, architectures: tuple[int, ...], programs: dict[str, str],
                      *, nccl: dict[str, str] | None = None, inference_backend="cutlass", calibration=False,
                      experimental_index_sort=False, acceptance_rank_trace=False) -> list[str]:
    shape = shape_contract(contract)
    command = [programs["cmake"], "-S", str(source), "-B", str(build_dir),
               "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_CXX_COMPILER={programs['cxx']}",
               f"-DCMAKE_CUDA_COMPILER={programs['nvcc']}", f"-DCUTLASS_DIR={cutlass}",
               f"-DBEAM_STATE_LOGICAL_BYTES={shape['state_len']}",
               f"-DBEAM_STATE_ALIGNMENT={shape['alignment']}",
               f"-DBEAM_MOVE_COUNT={shape['move_count']}",
               "-DBEAM_CUDA_ARCHITECTURES=" + ";".join(map(str, architectures)),
               "-DBEAM_EXPERIMENTAL_RADIX128=OFF",
               "-DBEAM_EXPERIMENTAL_INDEX_SORT=" + ("ON" if experimental_index_sort else "OFF"),
               "-DBEAM_EXPERIMENTAL_STREAM4_SCAN=OFF",
               "-DBEAM_EXPERIMENTAL_OWNER_RADIX=OFF",
               "-DBEAM_EXPERIMENTAL_SCORE_BITS=OFF",
               "-DBEAM_ENABLE_DEBUG=ON", "-DBEAM_ENABLE_DEBUG_LOGS=ON",
               "-DBEAM_ENABLE_DEPTH_LOGS=OFF",
               "-DBEAM_DEBUG_DEPTH_FLOW_TRACE=" + ("ON" if acceptance_rank_trace else "OFF"),
               "-DBEAM_DEBUG_STREAM_TIMING=OFF",
               "-DBEAM_DEBUG_INFERENCE_TRACE=OFF", "-DBEAM_DEBUG_PATH_TRACE=OFF"]
    if nccl is not None:
        command += [f"-DNCCL_INCLUDE_DIR={nccl['include_dir']}", f"-DNCCL_LIBRARY={nccl['library']}",
                    f"-DCMAKE_BUILD_RPATH={Path(nccl['library']).parent}"]
    if calibration or inference_backend == "libtorch" or backend in ("piece_transformer", "ensemble"):
        import torch
        command += ["-DBEAM_ENABLE_LIBTORCH_STREAM1=ON", f"-DCMAKE_PREFIX_PATH={torch.utils.cmake_prefix_path}"]
    elif backend != "mlp":
        raise NativeUnavailable(f"unsupported native build backend: {backend}")
    return command


def ensure_runner(contract, model, options, architectures: tuple[int, ...], run_dir: Path, *, nccl_digest_cache=None) -> tuple[Path, dict[str, Any]]:
    acceptance_trace = acceptance_rank_trace_identity() is not None
    if options.runner_path is not None:
        metadata = validate_runner(options.runner_path, contract, model.backend, architectures)
        _validate_index_sort(metadata, options.experimental_index_sort)
        _validate_acceptance_rank_trace(metadata, acceptance_trace)
        observed = metadata.get("inference_backend", "cutlass")
        if observed != options.inference_backend:
            raise NativeUnavailable("existing runner inference backend does not match GPU selection")
        if nccl_digest_cache is not None:
            recorded = metadata.get("nccl")
            fields = ("include_dir", "library", "header_sha256", "library_sha256")
            if not isinstance(recorded, dict) or any(not isinstance(recorded.get(name), str) for name in fields):
                raise NativeBackendError("NCCL provenance is missing from prepared runner metadata")
            try:
                current = _nccl_identity(Path(recorded["include_dir"]), Path(recorded["library"]),
                                         digest_cache=nccl_digest_cache)
            except NativeUnavailable as exc:
                raise NativeBackendError("NCCL is unavailable or changed since runner preparation") from exc
            if any(recorded[name] != current[name] for name in fields):
                raise NativeBackendError("NCCL changed since runner preparation")
        return options.runner_path, metadata
    programs = prerequisites(options)
    source, cutlass = options.source_dir, options.cutlass_dir
    cmake_text = (source / "CMakeLists.txt").read_text(encoding="utf-8")
    target = "production_runner_libtorch_stream1" if options.inference_backend == "libtorch" or model.backend != "mlp" else "production_runner"
    calibration_target = ('stream1_ensemble_benchmark' if model.backend == 'ensemble' else
        ('stream1_native_mlp_benchmark' if options.inference_backend == 'cutlass' else
         'stream1_libtorch_mlp_benchmark') if model.backend == 'mlp' and options.autotune else None)
    if target not in cmake_text or (model.backend == "piece_transformer" and "BEAM_ENABLE_LIBTORCH_STREAM1" not in cmake_text):
        raise NativeUnavailable(f"configured native source does not expose compatible target {target}")
    nccl = discover_nccl() if nccl_digest_cache is None else discover_nccl(digest_cache=nccl_digest_cache)
    specification = {"schema_version": 1, "shape": shape_contract(contract), "backend": model.backend,
                     "cuda_architectures": list(architectures), "source_digest": source_digest(source),
                     "cutlass_digest": source_digest(cutlass, cutlass=True),
                     "toolchain": toolchain_identity(programs), "target": target, "nccl": nccl,
                     "build_mode": "release-debug-logs-v1", "inference_backend": options.inference_backend,
                     'calibration_binary_name': calibration_target}
    if acceptance_trace:
        # Acceptance instrumentation gets a separate binary cache identity.
        specification['acceptance_rank_trace'] = True
    if options.experimental_index_sort:
        # Omission for the default preserves the identity of legacy OFF builds.
        specification['experimental_index_sort'] = True
    if calibration_target == 'stream1_ensemble_benchmark':
        helper_source = (source / 'tools' / 'stream1_ensemble_benchmark.cpp').read_text(encoding='utf-8')
        specification['calibration_protocol'] = 'json-session-v1' if '--session' in helper_source else 'oneshot'
    specification['plan_calibration_protocol'] = ('json-session-v1' if
        'BEAM_CALIBRATION_PLAN_SESSION' in (source / 'tools' / 'production_runner.cu').read_text(encoding='utf-8') else 'oneshot')
    specification['frontier_calibration_protocol'] = ('natural-growth-v1' if
        'BEAM_BENCHMARK_GROW_STEPS' in (source / 'tools' / 'production_runner.cu').read_text(encoding='utf-8') else 'fixture-v1')
    specification['component_calibration_protocol'] = ('exact-capacity-v1' if
        'BEAM_CALIBRATION_COMPONENT_ONLY' in (source / 'tools' / 'production_runner.cu').read_text(encoding='utf-8') else None)
    if calibration_target or options.inference_backend == "libtorch" or model.backend in ("piece_transformer", "ensemble"):
        import torch
        specification["torch"] = {"version": torch.__version__, "cuda": torch.version.cuda,
                                  "cxx11_abi": bool(torch._C._GLIBCXX_USE_CXX11_ABI),
                                  "cmake_prefix": str(torch.utils.cmake_prefix_path)}
    def configuration(build_dir):
        from .backend import child_environment

        env = child_environment((), run_dir)
        env["CXX"], env["CUDACXX"] = programs["cxx"], programs["nvcc"]
        # FindTorch otherwise injects every architecture compiled into its
        # wheel, overriding our device-specific CMake CUDA architecture list.
        env["TORCH_CUDA_ARCH_LIST"] = ";".join(f"{sm // 10}.{sm % 10}" for sm in architectures)
        command = configure_command(
            source, build_dir, cutlass, contract, model.backend, architectures, programs, nccl=nccl,
            inference_backend=options.inference_backend, calibration=bool(calibration_target),
            experimental_index_sort=options.experimental_index_sort, acceptance_rank_trace=acceptance_trace,
        )
        return command, env

    def recheck_inputs():
        if specification["source_digest"] != source_digest(source) or specification["cutlass_digest"] != source_digest(cutlass, cutlass=True):
            raise NativeBackendError("source changed during native build; refusing ambiguous binary")
        try:
            current_nccl = _nccl_identity(Path(nccl["include_dir"]), Path(nccl["library"]))
        except NativeUnavailable as exc:
            raise NativeBackendError("NCCL became unavailable during native build") from exc
        if nccl != current_nccl:
            raise NativeBackendError("NCCL changed during native build; refusing ambiguous binary")

    def validate(runner):
        metadata = validate_runner(runner, contract, model.backend, architectures)
        _validate_index_sort(metadata, options.experimental_index_sort)
        _validate_acceptance_rank_trace(metadata, acceptance_trace)
        return metadata

    from .rust_control import extension

    try:
        native = extension() if os.name == "posix" else None
    except (NativeUnavailable, ImportError):
        native = None
    ensure = getattr(native, "ensure_managed_runner", None)
    if callable(ensure):
        request = json.dumps({
            "specification": _encode_build_specification(specification),
            "cache_dir": str(options.cache_dir),
            "run_dir": str(run_dir),
            "build_jobs": options.build_jobs,
            "timeout_seconds": options.build_timeout_seconds,
        })
        try:
            runner, metadata = ensure(
                request, configuration, recheck_inputs, lambda runner: json.dumps(validate(runner))
            )
        except (NativeUnavailable, NativeBackendError):
            raise
        except (RuntimeError, ValueError) as exc:
            raise NativeBackendError(str(exc)) from exc
        return runner, json.loads(metadata)

    return _ensure_managed_runner_legacy(
        options, run_dir, specification, configuration, recheck_inputs, validate
    )


def _ensure_managed_runner_legacy(options, run_dir, specification, configuration, recheck_inputs, validate):
    from .backend import run_process

    target = specification["target"]
    calibration_target = specification["calibration_binary_name"]
    key = build_key(specification)
    build_dir = options.cache_dir / "builds" / key
    runner = build_dir / target
    if (build_dir / "native-build.json").is_file():
        metadata = validate(runner)
        if metadata.get("build_key") != key or any(metadata.get(k) != v for k, v in specification.items()):
            raise NativeBackendError("cached native runner build key or provenance does not match the request")
        return runner, metadata
    build_dir.parent.mkdir(parents=True, exist_ok=True)
    lock = build_dir.parent / (key + ".lock")
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise NativeBackendError(f"native build is already active or has a retained lock: {lock}") from exc
    try:
        build_dir.mkdir(parents=True, exist_ok=True)
        command, env = configuration(build_dir)
        run_process(command, cwd=run_dir, env=env, timeout=options.build_timeout_seconds,
                    log_path=run_dir / "cmake-configure.log")
        targets = [target] + ([calibration_target] if calibration_target else [])
        run_process([command[0], "--build", str(build_dir), "--target", *targets,
                     "--parallel", str(options.build_jobs)], cwd=run_dir, env=env,
                    timeout=options.build_timeout_seconds, log_path=run_dir / "cmake-build.log")
        recheck_inputs()
        if not runner.is_file():
            raise NativeBackendError("native build completed without producing the requested executable")
        metadata = dict(specification, build_key=key, binary_sha256=file_sha256(runner))
        if calibration_target:
            metadata["calibration_binary_sha256"] = file_sha256(build_dir / calibration_target)
        temporary = build_dir / "native-build.json.tmp"
        temporary.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        temporary.replace(build_dir / "native-build.json")
        return runner, validate(runner)
    finally:
        lock.rmdir()
