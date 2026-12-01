"""Run one dual RTX 3060 acceptance lease from a GitHub-hosted runner."""

import argparse
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import signal
import subprocess
import tarfile
import tempfile
import time
from urllib.error import HTTPError, URLError

from vast_permutation_offer import api, DISK_GB, DOWNLOAD_GB, UPLOAD_GB, offers


DEFAULT_IMAGE = "vastai/base-image:cuda-12.8.1-auto"
MAX_LEASE_SECONDS = 50 * 60
BOOT_SECONDS = 12 * 60
HARVEST_SECONDS = 60
DESTROY_SECONDS = 120
MAX_RESULTS_BYTES = 32 * 1024 * 1024
API_TIMEOUT_SECONDS = 20


def positive_id(value):
    value = str(value)
    if re.fullmatch(r"[1-9][0-9]*", value) is None:
        raise ValueError("expected a positive decimal ID")
    return int(value)


def campaign_label(run_id, attempt):
    return f"mgbs-placement-{positive_id(run_id)}-{positive_id(attempt)}"


def write_report(directory, filename, payload):
    directory.mkdir(parents=True, exist_ok=True)
    result = directory / filename
    temporary = result.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(result)


def inventory(deadline=None):
    if deadline is not None:
        require_api_window(deadline)
    rows = api("GET", "/instances/").get("instances")
    if not isinstance(rows, list):
        raise RuntimeError("Vast did not return an owned instances list")
    return rows


def labelled(rows, label):
    matches = [row for row in rows if row.get("label") == label]
    if len(matches) > 1:
        raise RuntimeError("more than one owned instance has the campaign label")
    return matches[0] if matches else None


def show(instance_id, deadline):
    require_api_window(deadline)
    try:
        result = api("GET", f"/instances/{instance_id}/")
    except HTTPError as error:
        if error.code == 404:
            return None
        raise
    if result.get("success") is False and result.get("error") == "not_found":
        return None
    instance = result.get("instances")
    if "instances" in result and instance is None and result.get("success") is not False and "error" not in result:
        # The Vast CLI also recognizes an explicit null record for a removed instance.
        return None
    if not isinstance(instance, dict) or positive_id(instance.get("id")) != instance_id:
        raise RuntimeError("Vast did not return the requested instance")
    return instance


def discover(label, deadline):
    """Recover a create response lost after Vast accepted the contract."""
    last_error = None
    while deadline - time.time() >= API_TIMEOUT_SECONDS:
        try:
            row = labelled(inventory(deadline), label)
            if row is not None:
                return positive_id(row.get("id"))
            last_error = None
        except (URLError, TimeoutError) as error:
            last_error = error
        time.sleep(min(max(0, deadline - time.time() - API_TIMEOUT_SECONDS), 5))
    if last_error is not None:
        raise RuntimeError("could not read Vast inventory during create reconciliation") from last_error
    return None


def read_campaign_instance(label, instance_id, deadline):
    row = show(instance_id, deadline)
    if row is None:
        rows = inventory(deadline)
        match = labelled(rows, label)
        if match is not None and positive_id(match.get("id")) != instance_id:
            raise RuntimeError("owned campaign label moved to another instance")
        row = next((item for item in rows if str(item.get("id")) == str(instance_id)), None)
    if row is not None and row.get("label") != label:
        raise RuntimeError("Vast instance is outside this campaign")
    return row


def verify_absence(label, instance_id, deadline):
    for read in range(2):
        if read:
            time.sleep(5)
        if read_campaign_instance(label, instance_id, deadline) is not None:
            raise RuntimeError(f"Vast instance {instance_id} is still present")
    return {"label": label, "instance_id": instance_id, "state": "absent"}


def destroy(label, instance_id, deadline):
    if instance_id is None:
        instance_id = discover(label, min(deadline - 50, time.time() + 35))
    if instance_id is None:
        return {"label": label, "state": "no_matching_instance"}
    last_error = None
    delete_attempted = False
    absent_reads = 0
    while True:
        try:
            row = read_campaign_instance(label, instance_id, deadline)
            absent_reads = absent_reads + 1 if row is None else 0
            if delete_attempted and absent_reads >= 2:
                return {"label": label, "instance_id": instance_id, "state": "destroyed"}
            if row is not None or not delete_attempted:
                # A returned new_contract is bound to our one create request.
                # Even if readback is briefly empty, attempt its deletion.
                require_api_window(deadline)
                try:
                    response = api("DELETE", f"/instances/{instance_id}/")
                    if response.get("success") is not True and response.get("error") != "not_found":
                        raise RuntimeError("Vast rejected the destroy request")
                except HTTPError as error:
                    if error.code != 404:
                        raise
                delete_attempted = True
        except (HTTPError, URLError, TimeoutError) as error:
            last_error = error
        if deadline - time.time() < 25:
            raise RuntimeError(f"could not confirm destruction of Vast instance {instance_id}") from last_error
        time.sleep(5)


def remaining(deadline, cap):
    duration = min(cap, int(deadline - time.time()))
    if duration <= 0:
        raise TimeoutError("campaign phase deadline expired")
    return duration


def require_api_window(deadline):
    if deadline - time.time() < API_TIMEOUT_SECONDS:
        raise TimeoutError("insufficient time for a Vast API request")


def gpu_name(value):
    return value.lower().replace("_", " ").removeprefix("nvidia geforce ")


def ssh_endpoints(row):
    ports = row.get("ports")
    mapped = ports.get("22/tcp") if isinstance(ports, dict) else None
    direct_port = mapped[0].get("HostPort") if mapped and isinstance(mapped[0], dict) else None
    pairs = ((row.get("public_ipaddr"), direct_port), (row.get("ssh_host"), row.get("ssh_port")))
    result = []
    for hostname, port in pairs:
        if not isinstance(hostname, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.:-]*", hostname) is None:
            continue
        if not str(port).isdecimal() or not 1 <= int(port) <= 65535:
            continue
        endpoint = hostname, str(port)
        if endpoint not in result:
            result.append(endpoint)
    return result


def child_env():
    # Keep provider credentials and GitHub tokens out of SSH and all children.
    return {"PATH": os.environ["PATH"], "HOME": os.environ["HOME"], "LC_ALL": "C"}


def ssh(host, port, key):
    return ["ssh", "-F", "/dev/null", "-T", "-i", str(key), "-p", port,
            "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes", "-o", "ForwardAgent=no",
            "-o", "StrictHostKeyChecking=accept-new", "-o", f"UserKnownHostsFile={key.parent / 'hosts'}",
            "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=10",
            "-o", "ServerAliveCountMax=2", f"root@{host}"]


def connect(instance_id, label, max_rate, key, deadline, receipt_dir):
    attached = False
    while deadline - time.time() >= API_TIMEOUT_SECONDS:
        try:
            row = show(instance_id, deadline)
        except (URLError, TimeoutError):
            row = None
        if row is not None:
            if row.get("label") != label:
                raise RuntimeError("Vast instance identity does not match the campaign")
            if row.get("actual_status") == "running":
                rate = Decimal(str(row["dph_total"]))
                if (row.get("num_gpus") != 2 or gpu_name(row.get("gpu_name") or "") != "rtx 3060"
                        or not rate.is_finite() or not 0 < rate <= max_rate):
                    raise RuntimeError("ready instance differs from the admitted GPU or hourly rate")
                if not attached:
                    require_api_window(deadline)
                    response = api("POST", f"/instances/{instance_id}/ssh",
                                   {"ssh_key": key.with_suffix(".pub").read_text().strip()})
                    if response.get("success") is not True:
                        raise RuntimeError("could not attach the ephemeral SSH key")
                    attached = True
                for host, port in ssh_endpoints(row):
                    args = ssh(host, port, key)
                    try:
                        probe = subprocess.run(
                            args + ["nvidia-smi --query-gpu=name,uuid --format=csv,noheader"],
                            stdin=subprocess.DEVNULL, capture_output=True, text=True,
                            timeout=remaining(deadline, 15), env=child_env())
                    except subprocess.TimeoutExpired:
                        continue
                    if probe.returncode != 0:
                        continue
                    devices = [line.strip().partition(",") for line in probe.stdout.splitlines()]
                    uuids = {uuid.strip() for _, _, uuid in devices}
                    if (len(devices) != 2 or len(uuids) != 2 or
                            any(gpu_name(name.strip()) != "rtx 3060" for name, _, _ in devices) or
                            any(re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", uuid) is None for uuid in uuids)):
                        raise RuntimeError("SSH guest did not report two distinct desktop RTX 3060 GPUs")
                    (receipt_dir / "nvidia-smi.log").write_text(probe.stdout, encoding="utf-8")
                    return args, rate
        time.sleep(5)
    raise TimeoutError("the new Vast instance did not become accessible before its startup deadline")


def remote_run(args, label, archive, archive_digest, sha, directory, work_deadline):
    root = PurePosixPath("/tmp") / label
    source = root / "source"
    results = root / "results"
    bundle = root / "source.tar.gz"
    env = child_env()
    run_error = None
    with (directory / "ssh.log").open("wb") as log:
        try:
            command = (
                f"set -eu; mkdir -m 700 {root}; mkdir {source} {results}; "
                f"cat > {bundle}; printf '%s  %s\\n' {archive_digest} {bundle} | sha256sum -c -; "
                f"tar -xzf {bundle} -C {source}"
            )
            with archive.open("rb") as incoming:
                subprocess.run(args + [command], stdin=incoming, stdout=log, stderr=log,
                               timeout=remaining(work_deadline - HARVEST_SECONDS, 240), check=True, env=env)
            budget = remaining(work_deadline - HARVEST_SECONDS, MAX_LEASE_SECONDS)
            command = (
                f"cd {source} && "
                + shlex.join(["timeout", "--signal=TERM", "--kill-after=10s", f"{max(1, budget - 12)}s",
                              "env", f"VAST_RESULT_DIR={results}", f"VAST_SOURCE_SHA={sha}",
                              "bash", "tools/vast_permutation_remote.sh"])
                + f" > {results}/campaign-remote.log 2>&1"
            )
            subprocess.run(args + [command], stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                           timeout=budget, check=True, env=env)
        except BaseException as error:
            run_error = error
            raise
        finally:
            # Bound bytes at the sending end. Preserve the original run error.
            try:
                command = (
                    f"bash -o pipefail -c 'tar -C {results} -czf - . "
                    f"| head -c {MAX_RESULTS_BYTES + 1}'"
                )
                path = directory / "remote-results.tar.gz"
                with path.open("wb") as output:
                    subprocess.run(args + [command], stdin=subprocess.DEVNULL, stdout=output, stderr=log,
                                   timeout=remaining(work_deadline, HARVEST_SECONDS), check=True, env=env)
                if not 0 < path.stat().st_size <= MAX_RESULTS_BYTES:
                    raise RuntimeError("remote result archive was empty or exceeded its byte limit")
            except Exception as error:
                path = directory / "remote-results.tar.gz"
                path.unlink(missing_ok=True)
                if run_error is None:
                    raise RuntimeError("could not retrieve remote test results") from error
                run_error.add_note("Could not retrieve remote test results. See ssh.log.")


def read_remote_result(directory, passed):
    path = directory / "remote-results.tar.gz"
    if not passed and not path.is_file():
        return
    with tarfile.open(path, "r:gz") as archive:
        if not passed:
            # These are fixture-owned logs. Read bounded tails without
            # extracting any guest-supplied paths on the Actions runner.
            for name in ("campaign-remote.log", "legacy/rank-0.log", "legacy/rank-1.log",
                         "birth_aware/rank-0.log", "birth_aware/rank-1.log"):
                try:
                    member = archive.getmember("./" + name)
                except KeyError:
                    continue
                if not member.isfile() or member.size > 2 * 1024 * 1024:
                    continue
                data = archive.extractfile(member).read()
                print(name + ":\n" + "\n".join(
                    data.decode("utf-8", errors="replace").splitlines()[-12:]))
            return
        member = archive.getmember("./result.json")
        if not member.isfile() or member.size > 32768:
            raise RuntimeError("unexpected remote fixture report")
        report = json.load(archive.extractfile(member))
    if report.get("status") != "passed" or report.get("frontier_scores_equal") is not True:
        raise RuntimeError("the paired CUDA fixture did not pass")
    summary = {key: value for key, value in report.items() if key != "runs"}
    summary["runs"] = {
        name: {**row, "layers": [{key: value for key, value in layer.items() if key != "selected"}
                                 for layer in row["layers"]]}
        for name, row in report["runs"].items()
    }
    write_report(directory, "physical-summary.json", summary)
    print("Physical CUDA/NCCL result", json.dumps(summary), flush=True)


def run(options, label):
    offer_id = positive_id(options.offer)
    max_rate = options.max_rate
    if not max_rate.is_finite() or not 0 < max_rate <= Decimal(10):
        raise ValueError("--max-rate must be a finite hourly rate in (0, 10]")
    quote = next((row for row in offers() if positive_id(row["id"]) == offer_id), None)
    if quote is None or Decimal(str(quote["dph_total"])) > max_rate:
        raise RuntimeError("selected offer no longer satisfies the exact fresh quote")
    if float(quote.get("disk_space") or 0) < DISK_GB or float(quote.get("duration") or 0) < MAX_LEASE_SECONDS:
        raise RuntimeError("selected host no longer has the reserved disk or lease window")
    if float(quote.get("cuda_max_good") or 0) < 12.8:
        raise RuntimeError("selected host does not advertise a driver for the CUDA 12.8 runner")
    worst_cost = (max_rate + DOWNLOAD_GB * Decimal(str(quote["inet_down_cost"]))
                  + UPLOAD_GB * Decimal(str(quote["inet_up_cost"])))
    if worst_cost > Decimal(10) or quote["budget_estimate_dollars"] > 10:
        raise RuntimeError("quoted compute, storage and transfer exceed the campaign budget")
    if not 0 < options.source.stat().st_size <= 10**9:
        raise ValueError("source archive must be nonempty and at most 1 GB")
    with options.source.open("rb") as archive:
        archive_digest = hashlib.file_digest(archive, "sha256").hexdigest()
    sha = os.environ.get("GITHUB_SHA", "")
    if re.fullmatch(r"[a-f0-9]{40}", sha) is None:
        raise ValueError("GITHUB_SHA must identify the release source")
    if labelled(inventory(), label) is not None:
        raise RuntimeError("a lease already exists for this run and attempt")

    attempt_start = int(time.time())
    deadline = min(attempt_start + MAX_LEASE_SECONDS, options.deadline_epoch or float("inf"))
    if deadline - attempt_start < HARVEST_SECONDS + DESTROY_SECONDS + 120:
        raise TimeoutError("campaign deadline leaves no safe execution window")
    directory = options.result_dir
    receipt = {"label": label, "source_sha": sha, "archive_sha256": archive_digest,
               "offer": quote, "maximum_budget_usd": 10, "worst_case_quote_usd": str(worst_cost),
               "started_epoch": attempt_start, "deadline_epoch": deadline}
    write_report(directory, "campaign.json", receipt)
    instance_id = None
    create_attempted = False
    run_error = None
    try:
        with tempfile.TemporaryDirectory(prefix="mgbs-ssh-") as temporary:
            key = Path(temporary) / "key"
            subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-f", str(key), "-N", ""],
                           check=True, env=child_env(), timeout=15)
            create_attempted = True
            try:
                response = api("PUT", f"/asks/{offer_id}/",
                               {"image": options.image, "label": label, "disk": DISK_GB,
                                "runtype": "ssh_direct", "target_state": "running", "cancel_unavail": True})
                if response.get("success") is not True:
                    raise RuntimeError("Vast did not accept the create request")
                instance_id = positive_id(response.get("new_contract"))
            except (URLError, TimeoutError, ValueError):
                instance_id = discover(label, min(time.time() + 30, deadline - DESTROY_SECONDS))
                if instance_id is None:
                    raise RuntimeError("create response could not be reconciled by campaign label")
            receipt["instance_id"] = instance_id
            write_report(directory, "campaign.json", receipt)
            print(f"Campaign {label} created Vast instance {instance_id}", flush=True)
            args, rate = connect(instance_id, label, max_rate, key,
                                 min(attempt_start + BOOT_SECONDS, deadline - DESTROY_SECONDS), directory)
            receipt["observed_hourly_rate_usd"] = str(rate)
            write_report(directory, "campaign.json", receipt)
            try:
                remote_run(args, label, options.source, archive_digest, sha, directory, deadline - DESTROY_SECONDS)
            except Exception as error:
                try:
                    read_remote_result(directory, passed=False)
                except (OSError, tarfile.TarError) as diagnostics:
                    error.add_note(f"Cannot read remote diagnostics: {diagnostics}")
                raise
            read_remote_result(directory, passed=True)
            receipt["test_state"] = "passed"
    except BaseException as error:
        run_error = error
        raise
    finally:
        receipt.setdefault("test_state", "failed")
        try:
            if create_attempted:
                cleanup(options, label, instance_id, deadline)
        except Exception:
            if run_error is None:
                raise
            run_error.add_note("Could not confirm lease destruction. See cleanup.json.")
        finally:
            finished = int(time.time())
            receipt["completed_epoch"] = finished
            receipt["elapsed_seconds"] = finished - attempt_start
            receipt["actual_cost_status"] = "pending_provider_invoice" if instance_id else "no_known_instance"
            write_report(directory, "campaign.json", receipt)


def cleanup(options, label, instance_id=None, deadline=None, *, verify_only=False):
    deadline = deadline or time.time() + DESTROY_SECONDS
    try:
        operation = verify_absence if verify_only else destroy
        result = operation(label, instance_id, deadline)
    except Exception:
        write_report(options.result_dir, "cleanup.json",
                     {"label": label, "instance_id": instance_id, "state": "unconfirmed"})
        raise
    result["checked_at_epoch"] = int(time.time())
    write_report(options.result_dir, "cleanup.json", result)
    print(json.dumps(result), flush=True)


def cancelled(_signum, _frame):
    raise InterruptedError("campaign cancelled")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    launch = modes.add_parser("run")
    launch.add_argument("--offer", required=True)
    launch.add_argument("--max-rate", required=True, type=Decimal)
    launch.add_argument("--source", required=True, type=Path)
    launch.add_argument("--image", default=DEFAULT_IMAGE)
    launch.add_argument("--deadline-epoch", type=int)
    clean = modes.add_parser("cleanup")
    clean.add_argument("--at-epoch", type=int)
    clean.add_argument("--verify-absent-instance", type=positive_id,
                       help="read-only verification of the exact instance and campaign label")
    for mode in (launch, clean):
        mode.add_argument("--result-dir", required=True, type=Path)
        mode.add_argument("--run-id", default=os.environ.get("GITHUB_RUN_ID"))
        mode.add_argument("--attempt", default=os.environ.get("GITHUB_RUN_ATTEMPT"))
    options = parser.parse_args()
    label = campaign_label(options.run_id, options.attempt)
    signal.signal(signal.SIGTERM, cancelled)
    try:
        if options.mode == "run":
            run(options, label)
        else:
            if options.at_epoch is not None:
                delay = options.at_epoch - time.time()
                if delay > 3600:
                    raise ValueError("--at-epoch must be within the next hour")
                if delay > 0:
                    time.sleep(delay)
            instance_id = options.verify_absent_instance
            cleanup(options, label, instance_id, verify_only=instance_id is not None)
    except HTTPError as error:
        raise SystemExit(f"Vast API HTTP {error.code}") from None


if __name__ == "__main__":
    main()
