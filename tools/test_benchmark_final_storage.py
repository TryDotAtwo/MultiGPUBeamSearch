"""Exercise the test launcher against a shared CMake cache, without CUDA."""
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from benchmark_final_storage import check_arena
from benchmark_owner import native_test_build


def test_arena_uses_activated_key(tmp_path: Path):
    # No runner or CUDA code is needed to check the build and execution paths.
    builds = tmp_path / "shared" / "builds"
    cache = tmp_path / "observation" / "cache-release"
    runner = cache / "prepared" / "id" / "bin" / "production_runner"
    runner.parent.mkdir(parents=True)
    builds.mkdir(parents=True)
    (cache / "builds").symlink_to(builds, target_is_directory=True)
    other = builds / ("0" * 64)
    other.mkdir()
    (other / "CMakeCache.txt").touch()
    key = "a" * 64
    (runner.parent / "native-build.json").write_text(json.dumps(dict(build_key=key)))
    prepared = SimpleNamespace(options=SimpleNamespace(cache_dir=cache, runner_path=runner))
    with pytest.raises(FileNotFoundError, match=key):
        native_test_build(prepared)

    src = tmp_path / "active-source"
    src.mkdir()
    (src / "CMakeLists.txt").write_text("""cmake_minimum_required(VERSION 3.16)
project(activation LANGUAGES C)
foreach(name static_memory_cuda_tests union_memory_cuda_tests)
  add_executable(${name} witness.c)
endforeach()
""")
    (src / "witness.c").write_text(r"""#include <stdio.h>
int main(int argc, char **argv) {
    FILE *out = fopen("started", "a");
    if (!out) return 1;
    fprintf(out, "%s\n", argv[0]);
    return fclose(out);
}
""")
    build = cache / "builds" / key
    subprocess.run(["cmake", "-S", str(src), "-B", str(build)], check=True)
    path = tmp_path / "report.json"
    exp = SimpleNamespace(root=tmp_path, args=SimpleNamespace(build_jobs=1))
    check_arena(exp, prepared, {"search_status": "replayed"}, path)
    report = json.loads(path.read_text())
    assert report["search_status"] == "replayed"
    assert report["arena_stage"] == "passed"
    expected = ["static_memory_cuda_tests", "union_memory_cuda_tests"]
    assert report["arena_checks"] == expected
    assert (tmp_path / "started").read_text().splitlines() == [str(build / name) for name in expected]
