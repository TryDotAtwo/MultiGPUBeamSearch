"""CPU-only checks for the runner/helper build graph and CUTLASS identity."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from multigpubeamsearch.build import _runner_build_command, source_digest


_PAIRS = (
    ("production_runner", "stream1_native_mlp_benchmark"),
    ("production_runner_libtorch_stream1", "stream1_libtorch_mlp_benchmark"),
    ("production_runner_libtorch_stream1", "stream1_ensemble_benchmark"),
)


@pytest.mark.skipif(sys.platform != "linux" or not shutil.which("cmake") or not shutil.which("make")
                    or not shutil.which("c++"), reason="Linux CMake/Make/C++ toolchain required")
@pytest.mark.parametrize("runner,helper", _PAIRS)
def test_unix_makefiles_builds_only_requested_pair_concurrently(tmp_path, runner, helper):
    repo = Path(__file__).resolve().parents[3]
    cmake_text = (repo / "CMakeLists.txt").read_text()
    targets = sorted({name for pair in _PAIRS for name in pair})
    (tmp_path / "cmake").mkdir()
    shutil.copy(repo / "cmake/BeamRunnerPairs.cmake", tmp_path / "cmake")
    (tmp_path / "core.cpp").write_text("int value() { return 0; }\n")
    (tmp_path / "main.cpp").write_text("int value(); int main() { return value(); }\n")
    # Both compiler launchers must be alive together for a FIFO open to finish.
    # The alarm only prevents a serialized build from hanging the test.
    os.mkfifo(tmp_path / "gate")
    (tmp_path / "gate.py").write_text(
        "import os, signal, sys\n"
        "signal.alarm(30)\n"
        "os.close(os.open(sys.argv[1], os.O_WRONLY if sys.argv[2] == 'write' else os.O_RDONLY))\n"
        "signal.alarm(0)\n"
        "os.execvp(sys.argv[3], sys.argv[3:])\n")
    gate = f"{sys.executable};{tmp_path}/gate.py;{tmp_path}/gate"
    (tmp_path / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.22)\nproject(pair LANGUAGES CXX)\n"
        "add_library(beam_cuda STATIC core.cpp)\n"
        f"foreach(name IN ITEMS {' '.join(targets)})\n"
        "  add_executable(${name} main.cpp)\n"
        "  target_link_libraries(${name} PRIVATE beam_cuda)\n"
        "endforeach()\n"
        f'set_property(TARGET {runner} PROPERTY CXX_COMPILER_LAUNCHER "{gate};write")\n'
        f'set_property(TARGET {helper} PROPERTY CXX_COMPILER_LAUNCHER "{gate};read")\n'
        "include(cmake/BeamRunnerPairs.cmake)\n")
    out = tmp_path / "build"
    subprocess.run(["cmake", "-S", tmp_path, "-B", out, "-G", "Unix Makefiles"], check=True)
    command = _runner_build_command("cmake", out, cmake_text, runner, helper, jobs=2)
    subprocess.run(command, check=True)
    assert {name for name in targets if (out / name).is_file()} == {runner, helper}


def test_single_target_and_older_source_preserve_requested_jobs(tmp_path):
    runner, helper = _PAIRS[0]
    prefix = ["cmake", "--build", str(tmp_path), "--target", runner]
    assert _runner_build_command("cmake", tmp_path, "", runner, helper, 1) == [
        *prefix, helper, "--parallel", "1"]
    assert _runner_build_command("cmake", tmp_path, "include(cmake/BeamRunnerPairs.cmake)",
                                 runner, None, 1) == [*prefix, "--parallel", "1"]


def test_active_fmha_headers_participate_in_cutlass_identity(tmp_path):
    directory = tmp_path / "examples/41_fused_multi_head_attention"
    (directory / "gemm").mkdir(parents=True)
    nested = directory / "gemm/custom_mma.h"
    nested.write_text("first")
    disabled = source_digest(tmp_path, cutlass=True)
    (directory / "kernel_forward.h").write_text('#include "gemm/custom_mma.h"\n')
    enabled = source_digest(tmp_path, cutlass=True)
    assert disabled != enabled
    nested.write_text("second")
    assert source_digest(tmp_path, cutlass=True) != enabled
