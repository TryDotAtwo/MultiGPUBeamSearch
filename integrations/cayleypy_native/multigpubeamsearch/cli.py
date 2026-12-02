"""Installed entry point for the Rust search command."""
import os
import sys

from .errors import NativeUnavailable
from .rust_control import worker_executable


def main():
    args = sys.argv[1:]
    if not args or args in (["--help"], ["-h"]):
        args = ["search", "--help"]
    if args[0] != "search":
        raise SystemExit("Usage: multigpubeamsearch search --job PREPARED.json")
    try:
        worker = str(worker_executable())
        os.execv(worker, [worker, *args])
    except (NativeUnavailable, OSError) as error:
        raise SystemExit(str(error)) from error
