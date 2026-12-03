"""Installed entry point for the Rust search and scheduler commands."""
import os
import sys

from .errors import NativeUnavailable
from .rust_control import worker_executable


def main():
    args = sys.argv[1:]
    usage = (
        "Usage: multigpubeamsearch search --job PREPARED.json\n"
        "       multigpubeamsearch cluster-prepare --spec PATHS.json --output JOB.json"
    )
    if not args or args in (["--help"], ["-h"]):
        print(usage)
        return
    if args[0] not in ("search", "cluster-prepare"):
        raise SystemExit(usage)
    try:
        worker = str(worker_executable())
        os.execv(worker, [worker, *args])
    except (NativeUnavailable, OSError) as error:
        raise SystemExit(str(error)) from error
