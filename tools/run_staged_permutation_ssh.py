#!/usr/bin/env python3
"""Deliver a verified permutation bundle to an already assigned Linux guest."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import shlex
import stat
import subprocess
import tarfile

from vast_budget_deadline import phase_timeout_seconds
from verify_permutation_report import validate_permutation_report


RETRIEVAL_SECONDS = 60
TERMINATION_SECONDS = 15
MAX_ARCHIVE_BYTES = 1024**3
MAX_RESULT_BYTES = 32 * 1024**2
RESULT_FILE = "installed-permutation/permutation-1-and-2-gpu.json"
EXIT_FILE = "installed-permutation/launcher.exit"
LOG_FILE = "installed-permutation/launcher.log"


def report_fields(archive_path):
    """Read only fixed members from the guest. The raw archive stays in Actions."""
    records = {}
    wanted = {RESULT_FILE: 2 * 1024**2, EXIT_FILE: 16, LOG_FILE: 0}
    expanded = 0
    with tarfile.open(archive_path, "r|gz") as archive:
        for index, member in enumerate(archive):
            expanded += member.size
            if index >= 2048 or expanded > MAX_RESULT_BYTES:
                raise ValueError("remote diagnostics exceed the expanded size limit")
            name = member.name.removeprefix("./")
            if name not in wanted:
                continue
            if not member.isfile() or name in records or (wanted[name] and member.size > wanted[name]):
                raise ValueError("invalid or duplicate launcher result")
            records[name] = archive.extractfile(member).read() if wanted[name] else True
    return records


def transfer_bundle(ssh, archive_path, output, run_id, source_sha, wheel_sha,
                    deadline, stop_reserve, *, fixture=False, remote_parent="/tmp"):
    """Use the same bounded guest commands for physical and hosted fixture runs."""
    if (re.fullmatch(r"[a-zA-Z0-9_.-]{1,80}", run_id) is None
            or re.fullmatch(r"[a-f0-9]{40}", source_sha) is None
            or re.fullmatch(r"[a-f0-9]{64}", wheel_sha) is None):
        raise ValueError("invalid source, wheel or run identity")
    remote = PurePosixPath(remote_parent) / f"mgbs-permutation-{run_id}-{secrets.token_hex(4)}"
    source, results = remote / "source", remote / "results"
    remote_archive = remote / "bundle.tar.gz"
    output.mkdir(mode=0o700)
    env = {"PATH": os.environ["PATH"], "HOME": os.environ["HOME"], "LC_ALL": "C"}

    def timeout(phase, maximum, *, future=0, grace=0):
        return phase_timeout_seconds(
            deadline, stop_reserve_seconds=stop_reserve, future_reserve_seconds=future,
            termination_grace_seconds=grace, max_seconds=maximum, min_seconds=1, phase=phase)

    def invoke(command, seconds, *, stdin=subprocess.DEVNULL, stdout=None):
        return subprocess.run(
            [*ssh, command], stdin=stdin, stdout=log if stdout is None else stdout,
            stderr=log, timeout=seconds, env=env).returncode

    packed_results = output / "remote-results.tar.gz"
    with (output / "ssh.log").open("xb") as log, archive_path.open("rb") as incoming:
        details = os.fstat(incoming.fileno())
        if not stat.S_ISREG(details.st_mode) or not 0 < details.st_size <= MAX_ARCHIVE_BYTES:
            raise ValueError("staged permutation archive must be a regular file no larger than 1 GiB")
        checksum = hashlib.file_digest(incoming, "sha256").hexdigest()
        incoming.seek(0)
        upload = "set -eu; umask 077; " + "; ".join((
            shlex.join(["mkdir", "-m", "700", "--", str(remote)]),
            shlex.join(["mkdir", "--", str(source), str(results)]),
            f"cat > {shlex.quote(str(remote_archive))}",
            shlex.join(["printf", "%s  %s\\n", checksum, str(remote_archive)]) + " | sha256sum -c -",
            shlex.join(["tar", "-xzf", str(remote_archive), "-C", str(source)]),
            shlex.join(["rm", "--", str(remote_archive)]),
        ))
        if invoke(upload, timeout("bundle upload", 360, future=RETRIEVAL_SECONDS,
                                  grace=TERMINATION_SECONDS + 1), stdin=incoming):
            raise RuntimeError("staged permutation upload failed; see ssh.log")

        launch_error = None
        try:
            seconds = timeout("bundle launch", 45 * 60, future=RETRIEVAL_SECONDS,
                              grace=TERMINATION_SECONDS)
            launch = ["timeout", "--signal=TERM", "--kill-after=10s", f"{seconds}s",
                      "bash", str(source / "run_permutation_bundle.sh"), str(remote / "work"),
                      str(results), run_id, source_sha]
            if fixture:
                launch.append("--bundle-fixture")
            remote_status = invoke(shlex.join(launch), seconds + TERMINATION_SECONDS)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            launch_error = error
        try:
            tar = shlex.join(["tar", "-C", str(results), "-czf", "-", "."])
            collect = shlex.join(["bash", "-o", "pipefail", "-c",
                                  f"{tar} | head -c {MAX_RESULT_BYTES + 1}"])
            with packed_results.open("xb") as receiver:
                status = invoke(collect, timeout("bundle retrieval", RETRIEVAL_SECONDS), stdout=receiver)
            if status or not 0 < packed_results.stat().st_size <= MAX_RESULT_BYTES:
                raise RuntimeError("incomplete or oversized remote diagnostics; see ssh.log")
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            packed_results.unlink(missing_ok=True)
            if launch_error is not None:
                launch_error.add_note(f"Could not retrieve remote diagnostics: {error}")
                raise launch_error
            raise
        if launch_error is not None:
            raise launch_error

    records = report_fields(packed_results)
    if EXIT_FILE not in records or LOG_FILE not in records:
        raise ValueError("remote archive lacks launcher status or log")
    if records[EXIT_FILE] != f"{remote_status}\n".encode("ascii"):
        raise ValueError("SSH exit status differs from the guest launcher status")
    if remote_status:
        raise RuntimeError(f"remote permutation launcher exited {remote_status}; see remote-results.tar.gz")
    if fixture:
        if RESULT_FILE in records:
            raise ValueError("hosted transport rehearsal unexpectedly produced a physical result")
        return None
    if RESULT_FILE not in records:
        raise ValueError("physical permutation report is missing")
    return validate_permutation_report(
        json.loads(records[RESULT_FILE]), source_sha, wheel_sha, run_id,
        require_external_torchrun=True, require_prepared_cli=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--wheel-sha256", required=True)
    parser.add_argument("--deadline-epoch", required=True)
    parser.add_argument("--stop-reserve-seconds", required=True, type=int)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--ssh-key", required=True, type=Path)
    parser.add_argument("--known-hosts", required=True, type=Path)
    args = parser.parse_args()
    if (not 1 <= args.port <= 65535
            or re.fullmatch(r"[A-Za-z0-9:.][A-Za-z0-9:.-]*", args.host) is None
            or args.stop_reserve_seconds <= 0):
        parser.error("invalid SSH endpoint or stop reserve")
    ssh = ["ssh", "-F", "/dev/null", "-T", "-i", str(args.ssh_key), "-p", str(args.port),
           "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes", "-o", "ForwardAgent=no",
           "-o", "StrictHostKeyChecking=yes", "-o", f"UserKnownHostsFile={args.known_hosts}",
           "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=10",
           "-o", "ServerAliveCountMax=2", f"root@{args.host}"]
    try:
        report = transfer_bundle(ssh, args.archive, args.output, args.run_id,
                                 args.source_sha, args.wheel_sha256, args.deadline_epoch,
                                 args.stop_reserve_seconds)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, tarfile.TarError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(report, separators=(",", ":"), sort_keys=True))


if __name__ == "__main__":
    main()
