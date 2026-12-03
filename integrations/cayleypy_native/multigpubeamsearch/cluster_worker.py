"""One externally scheduled rank. Use torchrun -m or srun python -m."""
import argparse
import os
import signal
import sys

from .cluster import run_cluster_rank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-dir", required=True, help="same shared filesystem path on every node")
    parser.add_argument("--run-id", help="fresh ID for this job; defaults to torchrun or Slurm job/step ID")
    parser.add_argument("--timeout", type=float, default=3600, help="worker wall time in seconds")
    parser.add_argument("--engine", choices=("python", "rust"), help="rank process supervisor")
    parser.add_argument("--job", help="prepared Rust permutation job JSON")
    parser.add_argument("--local-rank", "--local_rank", type=int, help=argparse.SUPPRESS)
    parser.add_argument("command", nargs=argparse.REMAINDER, help="-- production_runner PUZZLE DEPTH GLOBAL_BEAM")
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if args.job is not None:
        if args.command or args.engine == "python":
            parser.error("--job requires the Rust supervisor and replaces the native command")
        from .rust_control import worker_executable

        try:
            worker = worker_executable()
            launch = [worker, "cluster-rank", "--shared-dir", args.shared_dir,
                      "--timeout=" + str(args.timeout), "--job", args.job]
            if args.run_id is not None:
                launch.extend(["--run-id", args.run_id])
            os.execv(worker, launch)
        except (OSError, ValueError, RuntimeError) as error:
            print(error, file=sys.stderr, flush=True)
            return 1
    if not command:
        parser.error("supply a native command after --")

    # Torch elastic may signal the worker before its child has finished.
    # Unwind run_cluster_rank to publish the failure and reap that child.
    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    try:
        directory = run_cluster_rank(command, shared_dir=args.shared_dir, run_id=args.run_id,
                                     timeout=args.timeout, engine=args.engine or "python")
    except (OSError, ValueError, RuntimeError) as error:
        print(error, file=sys.stderr, flush=True)
        return 1
    print(directory, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
