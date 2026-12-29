"""One isolated observation on an already provisioned Linux worker.

The controller holds the host exclusively. Only immutable native builds
and compiler objects are shared. Every call gets a new activation, history
and tuning cache. Benchmark code runs without repository or rental tokens.
"""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import re
import shutil
import subprocess


def workspace(base: Path, source: Path, attempt: str) -> Path:
    if not re.fullmatch(r"[0-9]+(-[0-9]+)?", attempt):
        raise ValueError("invalid observation ID")
    base, source = base.resolve(strict=True), source.resolve(strict=True)
    if not (source / "tools" / "benchmark_history_transfer.py").is_file():
        raise ValueError("missing benchmark")
    run = base / "observations" / attempt
    run.parent.mkdir(exist_ok=True)
    run.mkdir(mode=0o700)
    for key, target in (("cutlass", base / "cutlass"), ("inputs", base / "inputs")):
        if not target.is_dir():
            raise ValueError("missing worker input " + key)
        (run / key).symlink_to(target, target_is_directory=True)
    builds = base / "cache-release" / "builds"
    builds.mkdir(parents=True, exist_ok=True)
    (run / "cache-release").mkdir()
    (run / "cache-release" / "builds").symlink_to(builds, target_is_directory=True)
    return run


def execute(base: Path, source: Path, attempt: str, revision: str, arguments: list[str]) -> int:
    if not re.fullmatch("[a-f0-9]{40}", revision):
        raise ValueError("supply the staged immutable commit")
    base = base.resolve(strict=True)
    with (base / "session.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run = workspace(base, source, attempt)
        env = dict(os.environ, SOURCE_SHA=revision, PYTHONDONTWRITEBYTECODE="1",
                   PYTHONPATH=os.pathsep.join([str(run / "source/integrations/cayleypy_native"),
                                               str(run / "source")]))
        for key in ("VAST_API_KEY", "GH_TOKEN", "GITHUB_TOKEN", "HF_TOKEN"):
            env.pop(key, None)
        # The compiler cache is private to this one toolchain and rental.
        # Changing source, shape or ABI still invokes the native build-key
        # check. A direct --runner override would skip that check.
        if "--runner" in arguments or any(x.startswith("--runner=") for x in arguments):
            raise ValueError("reuse requires the native build key")
        if compiler_cache := shutil.which("ccache"):
            env.update(CMAKE_CXX_COMPILER_LAUNCHER=compiler_cache,
                       CMAKE_CUDA_COMPILER_LAUNCHER=compiler_cache,
                       CCACHE_DIR=str(base / "compiler-cache"), CCACHE_COMPILERCHECK="content")
        target = "benchmark_deployment.py" if "--session-case" in arguments else "benchmark_history_transfer.py"
        command = [str(base / "venv/bin/python"), "-u",
                   str(run / "source/tools" / target), str(run), *arguments]
        # The absolute -S directory participates in the build key. Use a
        # stable real path for the active invocation, then file this small
        # checkout with its own logs. Never overwrite an interrupted run.
        current = base / "active-source"
        if current.exists():
            raise RuntimeError("cannot replace a previous interrupted activation")
        shutil.copytree(source, current, symlinks=True)
        (run / "source").symlink_to(current, target_is_directory=True)
        try:
            with (run / "execution.log").open("xb") as log:
                return subprocess.run(command, cwd=run, env=env, stdin=subprocess.DEVNULL,
                                      stdout=log, stderr=subprocess.STDOUT, check=False).returncode
        finally:
            (run / "source").unlink()
            current.rename(run / "source")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("base", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("attempt")
    parser.add_argument("revision")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    raise SystemExit(execute(args.base, args.source, args.attempt, args.revision, args.arguments))
