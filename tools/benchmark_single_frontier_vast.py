"""GitHub-hosted controller for one explicitly budgeted eight-GPU Vast lease.

Based on the campaign lifecycle in benchmark_history_vast.py at
f106b3a1f2ce3d68905dd89ae3f60dd1f78db564. Never operates on a lease
outside this repository/run's exact label. No monetary default is supplied.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen

import validate_final_placement_vast as vast

REPOSITORY = "TryDotAtwo/MultiGPUBeamSearch"
RUN = os.environ["GITHUB_RUN_ID"]
LABEL = "mgb-single-frontier-" + RUN
OUT = Path(os.environ["RUNNER_TEMP"]) / "single-frontier"
RECEIPT = OUT / "lease.json"
DISK_GB = 45
vast.KEY = Path(os.environ["RUNNER_TEMP"]) / "single-frontier-key"
CARDS = {"Tesla T4", "T4", "RTX 2080 Ti", "RTX 2080Ti", "RTX 3060", "RTX 3060 Ti", "RTX 3080", "RTX 3080 Ti", "RTX 3090",
         "RTX 4060 Ti", "RTX 4070", "RTX 4070S", "RTX 4070 Ti", "RTX 4080", "RTX 4080S",
         "RTX 4090", "RTX A4000", "RTX A4500", "RTX A5000", "RTX A6000", "A10", "A40",
         "L4", "L40", "L40S", "A100 PCIe", "A100 SXM4", "H100 PCIe", "H100 SXM"}


def save(record):
    temporary = RECEIPT.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(RECEIPT)


def owned():
    return vast.our_instances(vast.instances(), LABEL)


def limits():
    values = [float(os.environ[key]) for key in ("BUDGET_USD", "MAX_HOURLY_USD", "LEASE_MINUTES")]
    budget, rate, minutes = values
    if not all(math.isfinite(value) and value > 0 for value in values):
        raise ValueError("Budget, hourly ceiling and lease duration must be explicit positive numbers")
    if budget > 10 or not 10 <= minutes <= 240:
        raise ValueError("This campaign supports up to the authorized USD 10 and 10–240 minutes")
    return budget, rate, int(minutes * 60)


def market():
    budget, ceiling, seconds = limits()
    query = {"num_gpus": {"eq": 8}, "rentable": {"eq": True}, "rented": {"eq": False},
             "verified": {"eq": True}, "type": "on-demand", "allocated_storage": DISK_GB,
             "duration": {"gte": seconds + 180}, "limit": 500, "order": [["dph_total", "asc"]]}
    candidates = []
    for row in vast.api("POST", "/bundles/", query).get("offers", []):
        name = row.get("gpu_name", "").replace("_", " ")
        if name not in CARDS or row.get("num_gpus") != 8:
            continue
        if row.get("verification", row.get("verified")) not in ("verified", True):
            continue
        required = {"cuda_max_good": 12.8, "disk_space": DISK_GB, "inet_down": 120,
                    "reliability2": 0.94, "gpu_ram": 10600, "cpu_ram": 45000}
        if any(vast.number(row.get(key), 0) < minimum for key, minimum in required.items()):
            continue
        rate = vast.number(row.get("dph_total"))
        download = vast.number(row.get("inet_down_cost"))
        upload = vast.number(row.get("inet_up_cost"))
        storage = vast.number(row.get("storage_cost"))
        # Explicit quote allowance: 12 GB provision download, 1 GB evidence upload.
        # Storage is conservatively added even when allocated_storage is in dph_total.
        reserve = 12 * download + upload + DISK_GB * storage * seconds / (30 * 86400)
        estimated = rate * (seconds + 120) / 3600 + reserve
        if rate <= ceiling and estimated <= budget:
            candidates.append({"offer_id": int(row["id"]), "gpu": name, "hourly_usd": rate,
                               "quoted_bound_usd": estimated, "noncompute_allowance_usd": reserve})
    return sorted(candidates, key=lambda row: (row["hourly_usd"], row["offer_id"]))


FETCH_CUDA = r"""
set -euo pipefail
mkdir -p -m 700 "$1"
cd "$1"
IFS= read -r signed_url
curl -fsS --connect-timeout 20 --max-time 1150 --continue-at - "$signed_url" -o cuda.zip
"""


class ArtifactRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, newurl):
        return None


def cuda_bundle_url():
    artifact_id = int(os.environ["FRONTIER_CUDA_ARTIFACT_ID"])
    endpoint = f"https://api.github.com/repos/{REPOSITORY}/actions/artifacts/{artifact_id}/zip"
    request = Request(endpoint, headers={"Authorization": "Bearer " + os.environ["GH_TOKEN"]})
    try:
        with build_opener(ArtifactRedirect).open(request, timeout=30):
            pass
    except HTTPError as error:
        location = error.headers.get("Location", "")
        if error.code == 302 and location.startswith("https://"):
            return location
        raise
    raise RuntimeError("GitHub did not return a signed CUDA artifact download URL")


REMOTE = r"""
set -euo pipefail
cd "$1"
export SOURCE_SHA="$2"
mkdir -p test_results/single-frontier-host
python3 -m zipfile -e cuda.zip .
tar -xf frontier-cuda-debs.tar
rm cuda.zip frontier-cuda-debs.tar
nvidia-smi --query-gpu=index,name,uuid,memory.total,driver_version --format=csv,noheader > test_results/single-frontier-host/gpus.csv
test "$(wc -l < test_results/single-frontier-host/gpus.csv)" = 8
nvidia-smi topo -m > test_results/single-frontier-host/topology.txt
export DEBIAN_FRONTEND=noninteractive
mkdir apt-sources
for entry in /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do
  [[ -f "$entry" ]] || continue
  if ! grep -Fq developer.download.nvidia.com "$entry"; then cp "$entry" apt-sources/; fi
done
if [[ -f /etc/apt/sources.list ]]; then
  sed '/developer[.]download[.]nvidia[.]com/d' /etc/apt/sources.list > apt-sources.list
else
  touch apt-sources.list
fi
apt_sources=(-o "Dir::Etc::sourcelist=$PWD/apt-sources.list" -o "Dir::Etc::sourceparts=$PWD/apt-sources")
apt-get "${apt_sources[@]}" -qq update -o Acquire::Retries=3
apt-get "${apt_sources[@]}" -qy -o Acquire::Retries=3 install --no-install-recommends build-essential cmake ninja-build nlohmann-json3-dev \
  python3-venv "$PWD"/cuda-debs/*.deb
mkdir source cutlass
curl -fsSL --retry 2 --max-time 300 "https://codeload.github.com/TryDotAtwo/MultiGPUBeamSearch/tar.gz/$SOURCE_SHA" \
  | tar xz --strip-components=1 -C source
curl -fsSL --retry 2 --max-time 300 "https://codeload.github.com/NVIDIA/cutlass/tar.gz/7107b05535f8977f5ecb9d01ee203205b1fd9bc4" \
  | tar xz --strip-components=1 -C cutlass
curl -fsSL --retry 2 --max-time 300 -o inputs.zip \
  https://github.com/TryDotAtwo/MultiGPUBeamSearch/releases/download/cube555-inputs-20261001/cube555-inputs.zip
printf '%s  inputs.zip\n' 49d61a127540cd197db9bf75aacad5712a7ab54d3fbcb39bf2da9ae9bb477286 | sha256sum -c --status
python3 -m zipfile -e inputs.zip inputs
python3 -m venv --system-site-packages venv
export PATH="$PWD/venv/bin:/usr/local/cuda-12.8/bin:$PATH"
export CUDA_HOME=/usr/local/cuda-12.8 CUDACXX=/usr/local/cuda-12.8/bin/nvcc
export PYTHONPATH="$PWD/source/integrations/cayleypy_native:$PWD/source"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CMAKE_BUILD_PARALLEL_LEVEL=4
export NCCL_SOCKET_IFNAME=lo NCCL_DEBUG=WARN
python -m pip install --disable-pip-version-check --no-index --find-links "$PWD/wheelhouse" \
  torch==2.7.1+cu128 cayleypy==0.2.0 nvidia-ml-py==12.575.51
rm -rf wheelhouse cuda-debs
python -u source/tools/benchmark_single_frontier.py "$PWD" --beam-width "$3" --depth "$4" --large-beams "$5" --search-timeout "$6"
"""


def connect(contract, deadline, reserve):
    key = vast.KEY.with_suffix(".pub").read_text(encoding="ascii").strip()
    attached = False
    while time.monotonic() < deadline:
        row = next((row for row in owned() if int(row["id"]) == contract), {})
        if row.get("actual_status") == "running":
            budget, ceiling, seconds = limits()
            rate = vast.number(row.get("dph_total"))
            if rate > ceiling or rate * (seconds + 120) / 3600 + reserve > budget:
                raise RuntimeError("Live lease price exceeded the hourly or total campaign bound")
            if not attached:
                vast.api("POST", f"/instances/{contract}/ssh", {"ssh_key": key})
                attached = True
            ssh = vast.ssh_command(row)
            if ssh:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    if subprocess.run(ssh + ["true"], stdout=subprocess.DEVNULL,
                                      stderr=subprocess.DEVNULL, timeout=10).returncode == 0:
                        return ssh, rate
        time.sleep(10)
    raise RuntimeError("Campaign guest did not become SSH-ready")


def cleanup(record):
    for _ in range(12):
        try:
            rows = owned()
            if not rows:
                record.update(cleanup="verified_absent", cleanup_unix=time.time())
                save(record)
                return
            for row in rows:
                try:
                    vast.api("DELETE", f"/instances/{int(row['id'])}")
                except HTTPError as error:
                    if error.code != 404:
                        raise
        except OSError:
            pass
        time.sleep(5)
    record["cleanup"] = "unverified"
    save(record)
    raise RuntimeError("Could not verify deletion of this run's lease")


def collect(ssh, directory):
    summary = shlex.join(["cat", directory + "/test_results/single-frontier/report.json"])
    result = subprocess.run(ssh + [summary], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15)
    if result.returncode == 0:
        (OUT / "report.json").write_bytes(result.stdout)

    # The report already includes the ordered-byte comparison and per-rank digests.
    # Transfer all test logs without the large, reproducible per-layer state dumps.
    command = shlex.join(["tar", "--exclude=*/frontier/*.bin", "-czf", "-", "-C", directory, "test_results"])
    target = OUT / "remote-evidence.tar.gz"
    partial = target.with_suffix(".partial")
    try:
        with partial.open("wb") as output:
            subprocess.run(ssh + [command], stdout=output, stderr=subprocess.PIPE, timeout=90, check=True)
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def run():
    budget, _, seconds = limits()
    cuda_bundle_url()  # Check that staging succeeded before renting.
    if os.environ.get("GITHUB_RUN_ATTEMPT") != "1" or owned():
        raise RuntimeError("Use a fresh workflow run after the previous owned lease is released")
    source = os.environ["SOURCE_SHA"]
    if not re.fullmatch(r"[0-9a-f]{40}", source):
        raise ValueError("A full immutable source commit is required")
    width, depth = int(os.environ["BEAM_WIDTH"]), int(os.environ["DEPTH"])
    large_beams = os.environ["LARGE_BEAMS"]
    search_timeout = int(os.environ["SEARCH_TIMEOUT_SECONDS"])
    if not 60 <= search_timeout <= 7200:
        raise ValueError("Invalid individual native search timeout")
    if not re.fullmatch(r"\d+(,\d+)*", large_beams):
        raise ValueError("Large-width candidates must be comma-separated positive integers")
    large_widths = [int(value) for value in large_beams.split(",")]
    if (large_widths != sorted(set(large_widths), reverse=True) or
            any(value < max(4_194_304, width + 8) or value % 8 for value in large_widths)):
        raise ValueError("Large-width candidates must be unique, descending, divisible by eight and at least 4M")
    if width < 65536 or width % 8 or not 8 <= depth <= 100:
        raise ValueError("Invalid large-frontier measurement geometry")
    offers = market()
    (OUT / "eligible-offers.json").write_text(json.dumps(offers, indent=2) + "\n")
    if not offers:
        raise RuntimeError("No eligible verified eight-GPU offer fits the requested budget")
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(vast.KEY)], check=True)
    record = {"source_sha": source, "run_id": RUN, "label": LABEL, "budget_usd": budget,
              "status": "not_started", "cleanup": "not_needed"}
    directory = "/root/" + LABEL
    ssh = None
    started = None
    save(record)
    try:
        for offer in offers:
            record.update(offer, cleanup="pending", create_unix=time.time())
            save(record)
            started = time.monotonic()
            try:
                reply = vast.api("PUT", f"/asks/{offer['offer_id']}", {
                    "image": "vastai/base-image:stock-ubuntu24.04-py312", "disk": DISK_GB,
                    "label": LABEL, "runtype": "ssh_direct", "target_state": "running", "cancel_unavail": True})
            except HTTPError as error:
                if error.code in (404, 410) and not owned():
                    continue
                raise
            if not reply.get("success") or "new_contract" not in reply:
                raise RuntimeError("Vast did not confirm the requested lease; reconcile before retrying")
            record.update(instance_id=int(reply["new_contract"]), status="provisioning")
            save(record)
            break
        else:
            raise RuntimeError("All quoted eligible offers became unavailable")
        ssh, rate = connect(record["instance_id"], started + min(720, seconds - 180), record["noncompute_allowance_usd"])
        record.update(actual_hourly_usd=rate, status="running")
        save(record)
        fetch = shlex.join(["bash", "-c", FETCH_CUDA, "--", directory])
        with (OUT / "remote.log").open("w", encoding="utf-8") as output:
            transfer_deadline = min(started + seconds - 180, time.monotonic() + 2400)
            for attempt in range(3):
                remaining = transfer_deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError("The staged dependency download exhausted its lease interval")
                try:
                    subprocess.run(ssh + [fetch], input=cuda_bundle_url() + "\n", text=True,
                                   stdout=output, stderr=subprocess.STDOUT, timeout=min(1200, remaining), check=True)
                    break
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                    if attempt == 2:
                        raise
        command = shlex.join(["bash", "-s", "--", directory, source, str(width), str(depth), large_beams, str(search_timeout)])
        remaining = started + seconds - time.monotonic() - 150
        if remaining <= 0:
            raise RuntimeError("Provisioning exhausted the bounded lease interval")
        with (OUT / "remote.log").open("a", encoding="utf-8") as output:
            result = subprocess.run(ssh + [command], input=REMOTE, text=True, stdout=output,
                                    stderr=subprocess.STDOUT, timeout=remaining)
        record["remote_exit_code"] = result.returncode
        if result.returncode:
            raise RuntimeError("Remote single-frontier acceptance failed; see GitHub artifact logs")
        record["status"] = "passed"
    except BaseException as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        if ssh is not None:
            try:
                collect(ssh, directory)
                record["evidence_uploaded_to_runner"] = True
            except Exception as error:
                record.update(status="failed", evidence_error=str(error))
        if started is not None:
            cleanup(record)
            record["elapsed_seconds_to_cleanup"] = round(time.monotonic() - started, 2)
            record["estimated_compute_usd"] = round(
                record["elapsed_seconds_to_cleanup"] * record.get("actual_hourly_usd", record["hourly_usd"]) / 3600, 5)
        save(record)
        print("SINGLE_FRONTIER_LEASE", json.dumps(record), flush=True)
    if record["status"] != "passed" or not record.get("evidence_uploaded_to_runner"):
        raise RuntimeError("Benchmark finished without complete preserved evidence")


def watch():
    budget, ceiling, seconds = limits()
    endpoint = f"https://api.github.com/repos/{REPOSITORY}/actions/runs/{RUN}/jobs"
    deadline = time.monotonic() + seconds + 900
    first_seen = {}
    first_rate = {}
    while time.monotonic() < deadline:
        try:
            rows = owned()
            request = Request(endpoint, headers={"Authorization": "Bearer " + os.environ["GH_TOKEN"]})
            with urlopen(request, timeout=15) as response:
                jobs = json.load(response)["jobs"]
            stopped = any(job["name"] == "acceptance" and job["status"] == "completed" for job in jobs)
            if stopped and not rows:
                return
            expired = False
            for row in rows:
                seen = first_seen.setdefault(int(row["id"]), time.time())
                began = vast.number(row.get("start_date"), seen) or seen
                rate = vast.number(row.get("dph_total"))
                original_rate = first_rate.setdefault(int(row["id"]), rate)
                reserve = (12 * vast.number(row.get("inet_down_cost"), 0) +
                           vast.number(row.get("inet_up_cost"), 0) +
                           DISK_GB * vast.number(row.get("storage_cost"), 0) * seconds / (30 * 86400))
                cost_seconds = max(0, (budget - reserve) * 3600 / rate - 120) if 0 < rate < math.inf else 0
                # The create/connect quote binds transfer/storage costs. Stop on
                # a later rate increase even if the instance omits those fields.
                expired = expired or rate > min(ceiling, original_rate) or began + min(seconds, cost_seconds) < time.time()
            if stopped or expired:
                break
        except (OSError, KeyError, ValueError):
            pass
        time.sleep(45)
    cleanup({"status": "watchdog", "run_id": RUN, "label": LABEL})


def interrupted(_signum, _frame):
    raise InterruptedError("Single-frontier workflow interrupted")


if __name__ == "__main__":
    if sys.platform != "linux" or os.environ.get("GITHUB_ACTIONS") != "true" or os.environ.get("GITHUB_REPOSITORY") != REPOSITORY:
        raise SystemExit("This controller runs only in this project's GitHub-hosted Linux workflow")
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ["--watch"]:
        watch()
    elif sys.argv[1:] == ["--cleanup"]:
        cleanup(json.loads(RECEIPT.read_text()) if RECEIPT.exists() else {"label": LABEL})
    elif sys.argv[1:] == ["--quote"]:
        print(json.dumps(market(), indent=2))
    elif not sys.argv[1:]:
        signal.signal(signal.SIGTERM, interrupted)
        run()
    else:
        raise SystemExit("Use no arguments, --quote, --watch, or --cleanup")
