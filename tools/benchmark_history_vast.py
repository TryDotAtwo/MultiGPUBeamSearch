"""Run both history formats on one bounded, campaign-owned Vast lease."""
import contextlib
import json
import os
from pathlib import Path
import re
import shlex
import signal
from statistics import median
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import validate_final_placement_vast as vast
from benchmark_stream5_wire_vast import artifact_url

WORLD = 8
RATE = 2.15
DISK = 45
MAX_SECONDS = 80 * 60
RUN = int(os.environ["GITHUB_RUN_ID"])
LABEL = f"beam-history8-{RUN}"
OUT = Path(os.environ["RUNNER_TEMP"]) / "history-ab"
RECEIPT = OUT / "vast-receipt.json"
CARDS = {"RTX 3060", "RTX 3060 Ti", "RTX 3070", "RTX 3080", "RTX 3080 Ti", "RTX 3090",
         "RTX 4060 Ti", "RTX 4070", "RTX 4070S", "RTX 4070 Ti", "RTX 4080", "RTX 4080S"}
vast.RATE_LIMIT = RATE

STAGE = r"""
set -euo pipefail
mkdir -m 700 "$1"
cd "$1"
curl -fsS --connect-timeout 15 --max-time 420 --retry 1 -o stage.zip "$3"
printf '%s  stage.zip\n' "$2" | sha256sum -c --status
python3 -m zipfile -e stage.zip .
chmod 700 test
sha256sum test
"""

FIXTURE = r"""
set -euo pipefail
cd "$1"
export LD_LIBRARY_PATH="$PWD" NCCL_SOCKET_IFNAME=lo NCCL_DEBUG=WARN
nvidia-smi --query-gpu=index,name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max --format=csv,noheader
test "$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)" = 8
nvidia-smi topo -m
ldd ./test
for workload in '4096 balanced' '32768 empty_peer' '131072 balanced' '262144 balanced'; do
  read -r n layout <<< "$workload"
  pids=()
  for rank in {0..7}; do
    WORLD_SIZE=8 RANK="$rank" LOCAL_RANK="$rank" timeout 360 ./test \
      "$PWD/rv-$n-$layout" history_step "$n" "$layout" > "$n-$layout-$rank.log" 2>&1 &
    pids[$rank]=$!
  done
  result=0
  for rank in {0..7}; do
    wait "${pids[$rank]}" || result=1
    cat "$n-$layout-$rank.log"
  done
  echo "HISTORY_CASE layout=$layout parents_per_rank=$n status=$result"
  if [[ $n == 4096 && $result != 0 ]]; then break; fi
done
"""

MODEL = r"""
set -euo pipefail
mkdir -p "$1"
cd "$1"
export DEBIAN_FRONTEND=noninteractive
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
test "$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)" = 8
nvidia-smi topo -m
# The stock Vast image already registers the NVIDIA repository and its key.
apt-get -qq update -o Acquire::Retries=3
nccl_version="$(apt-cache madison libnccl-dev | awk '/[+]cuda12[.]8 / {print $3; exit}')"
test -n "$nccl_version"
apt-get -qy -o Acquire::Retries=3 install --no-install-recommends build-essential cmake ninja-build nlohmann-json3-dev \
  cuda-nvcc-12-8 cuda-cudart-dev-12-8 cuda-nvrtc-dev-12-8 cuda-cccl-12-8 cuda-nvtx-12-8 libcurand-dev-12-8 \
  "libnccl2=$nccl_version" "libnccl-dev=$nccl_version" python3-venv
mkdir source cutlass
curl -fsSL --retry 2 --max-time 300 "https://codeload.github.com/TryDotAtwo/MultiGPUBeamSearch/tar.gz/$2" \
  | tar xz --strip-components=1 -C source
curl -fsSL --retry 2 --max-time 300 "https://codeload.github.com/NVIDIA/cutlass/tar.gz/7107b05535f8977f5ecb9d01ee203205b1fd9bc4" \
  | tar xz --strip-components=1 -C cutlass
curl -fsSL --retry 2 --max-time 300 -o inputs.zip \
  https://github.com/TryDotAtwo/MultiGPUBeamSearch/releases/download/cube555-inputs-20261001/cube555-inputs.zip
printf '%s  inputs.zip\n' 49d61a127540cd197db9bf75aacad5712a7ab54d3fbcb39bf2da9ae9bb477286 \
  | sha256sum -c --status
python3 -m zipfile -e inputs.zip inputs
python3 -m venv --system-site-packages venv
export PATH="$PWD/venv/bin:/usr/local/cuda-12.8/bin:$PATH"
export CUDA_HOME=/usr/local/cuda-12.8 CUDACXX=/usr/local/cuda-12.8/bin/nvcc
export PYTHONPATH="$PWD/source/integrations/cayleypy_native:$PWD/source"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CMAKE_BUILD_PARALLEL_LEVEL=4
export NCCL_SOCKET_IFNAME=lo NCCL_DEBUG=WARN
for attempt in 1 2 3; do
  if python -m pip --timeout 150 --retries 6 install --disable-pip-version-check torch==2.7.1 \
      --index-url https://download.pytorch.org/whl/cu128; then
    break
  fi
  test "$attempt" != 3
  sleep 15
done
python -m pip --timeout 120 --retries 6 install --disable-pip-version-check cayleypy==0.2.0
if ! python -u source/tools/benchmark_history_cube555.py "$PWD"; then
  find cache/runs -type f \( -name 'cmake-build.log' -o -name 'cmake-configure.log' -o -name 'stderr.log' \) \
    -exec grep -iEH 'error:|undefined reference|cannot find|exception|NCCL warn|fault|failed|killed' {} + \
    | tail -n 24 || true
  exit 1
fi
"""


def save(path, record):
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def owned():
    return vast.our_instances(vast.instances(), LABEL)


def connect(contract, deadline):
    pubkey = vast.KEY.with_suffix(".pub").read_text(encoding="ascii").strip()
    attached = False
    delay = 10
    while time.monotonic() < deadline:
        try:
            row = next((row for row in owned() if int(row["id"]) == contract), {})
            if row.get("actual_status") == "running":
                rate = vast.number(row.get("dph_total"))
                if rate > RATE:
                    raise RuntimeError("Live Vast rate exceeds the campaign limit")
                if not attached:
                    vast.api("POST", f"/instances/{contract}/ssh", {"ssh_key": pubkey})
                    attached = True
                ssh = vast.ssh_command(row)
                if ssh:
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        if subprocess.run(ssh + ["true"], stdout=subprocess.DEVNULL,
                                          stderr=subprocess.DEVNULL, timeout=10).returncode == 0:
                            return ssh, rate
            delay = 10
        except HTTPError as error:
            if error.code not in (408, 429, 500, 502, 503, 504):
                raise
            wait = vast.number(error.headers.get("Retry-After"), delay * 2)
            delay = max(15, min(65, wait))
            print(f"Vast HTTP {error.code} while provisioning; retrying in {delay:g}s", flush=True)
        except (TimeoutError, ConnectionError):
            delay = min(60, delay * 2)
        time.sleep(delay)
    raise RuntimeError("The Vast guest did not become SSH-ready")


def cleanup(record):
    for _ in range(10):
        try:
            rows = owned()
            if not rows:
                record.update(cleanup="verified_absent", cleanup_unix=time.time())
                save(RECEIPT, record)
                print(f"Vast lease verified absent: {record.get('instance_id')}", flush=True)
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
    save(RECEIPT, record)
    raise RuntimeError("Vast lease had no confirmed deletion")


def market():
    query = {"num_gpus": {"eq": WORLD}, "rentable": {"eq": True}, "rented": {"eq": False},
             "type": "on-demand", "allocated_storage": DISK, "limit": 200, "duration": {"gte": 7200}}
    candidates = []
    for offer in vast.api("POST", "/bundles/", query).get("offers", []):
        gpu = offer.get("gpu_name", "").replace("_", " ")
        if gpu not in CARDS or offer.get("num_gpus") != WORLD:
            continue
        if offer.get("verification", offer.get("verified")) not in ("verified", True):
            continue
        limits = {"cuda_max_good": 12.8, "disk_space": DISK, "inet_down": 120,
                  "reliability2": 0.94, "gpu_ram": 11900, "cpu_ram": 45000}
        if any(vast.number(offer.get(key), 0) < minimum for key, minimum in limits.items()):
            continue
        rate = vast.number(offer.get("dph_total"))
        network = max(vast.number(offer.get("inet_down_cost")), vast.number(offer.get("inet_up_cost")))
        if rate <= RATE and network <= 0.03 and vast.number(offer.get("storage_cost")) <= 1.0:
            mainland = str(offer.get("geolocation", "")).endswith(", CN")
            candidates.append((rate + (0.65 if mainland else 0), rate, int(offer["id"]), gpu))
    print(f"Eligible verified 8-GPU offers: {len(candidates)}", flush=True)
    return sorted(candidates)


def summarize(output):
    cases, rows = [], {}
    for line in output.splitlines():
        if line.startswith("HISTORY_STEP "):
            row = dict(field.split("=", 1) for field in line.split()[1:])
            key = (row["layout"], int(row["parents"]), row["mode"], int(row["pair"]), int(row["rank"]))
            if key in rows:
                raise RuntimeError(f"Duplicate history measurement: {key}")
            rows[key] = row
        if line.startswith("HISTORY_CASE "):
            data = dict(field.split("=", 1) for field in line.split()[1:])
            layout, local = data["layout"], int(data["parents_per_rank"])
            total = local if layout == "empty_peer" else WORLD * local
            print(line, flush=True)
            case = {"layout": layout, "initial_parents": total, "retained": WORLD * local,
                    "replay_pass": data["status"] == "0"}
            if case["replay_pass"]:
                for mode, width in (("raw32", 32), ("backref4", 4)):
                    pairs = [[rows[layout, total, mode, sample, rank] for rank in range(WORLD)]
                             for sample in range(1, 6)]
                    sizes = [sum(int(rank["history_bytes"]) for rank in pair) for pair in pairs]
                    if any(size != WORLD * local * width for size in sizes):
                        raise RuntimeError("Invalid D2H width or rank coverage")
                    result = {"d2h_bytes": sizes[0],
                              "cross_rank_backpointers": [sum(int(rank["final_moved"]) for rank in pair)
                                                         for pair in pairs]}
                    for metric in ("ms", "finalize_ms", "d2h_ms"):
                        samples = [max(float(rank[metric]) for rank in pair) for pair in pairs]
                        result[metric] = round(median(samples), 5)
                        result[metric + "_samples"] = samples
                    case[mode] = result
                case["step_speedup"] = round(case["raw32"]["ms"] / case["backref4"]["ms"], 5)
            cases.append(case)
            print("HISTORY_AB_SUMMARY", json.dumps(case), flush=True)
    return cases


def remote(ssh, directory, script, name, args, seconds):
    command = shlex.join(["bash", "-s", "--", directory, *args])
    path = OUT / name
    with path.open("w", encoding="utf-8") as log:
        return subprocess.run(ssh + [command], input=script, text=True, stdout=log,
                              stderr=subprocess.STDOUT, timeout=max(1, seconds)).returncode


def run():
    if os.environ["GITHUB_RUN_ATTEMPT"] != "1" or owned():
        raise RuntimeError("Campaign requires a fresh attempt and a new lease")
    record = {"status": "not_started", "cleanup": "not_needed", "run_id": RUN,
              "source_sha": os.environ["GITHUB_SHA"],
              "fixture_source_sha": os.environ.get("FIXTURE_SOURCE_SHA", os.environ["GITHUB_SHA"]), "budget_usd": 10}
    save(RECEIPT, record)
    real_only = os.environ.get("VAST_HISTORY_REAL_ONLY") == "1"
    digest = os.environ.get("FIXTURE_ARTIFACT_DIGEST", "").removeprefix("sha256:")
    if not real_only and not re.fullmatch("[0-9a-f]{64}", digest):
        raise RuntimeError("Invalid fixture digest")
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(vast.KEY)], check=True)
    directory = f"/root/beam-history8-{RUN}"
    started = None
    try:
        for _, rate, offer, gpu in market():
            started = time.monotonic()
            record.update(offer_id=offer, gpu=gpu, offer_usd_per_hour=rate, create_unix=time.time(), cleanup="pending")
            save(RECEIPT, record)
            try:
                reply = vast.api("PUT", f"/asks/{offer}", {
                    "image": "vastai/base-image:stock-ubuntu24.04-py312", "disk": DISK,
                    "label": LABEL, "runtype": "ssh_direct", "target_state": "running", "cancel_unavail": True,
                })
            except HTTPError as error:
                if error.code in (404, 410):
                    continue
                raise
            if not reply.get("success") or "new_contract" not in reply:
                if not owned():
                    continue
                raise RuntimeError("Vast did not return a contract id for the new lease")
            contract = int(reply["new_contract"])
            record.update(instance_id=contract, status="provisioning")
            save(RECEIPT, record)
            print(f"Rented one Vast lease {contract}: 8×{gpu}, USD {rate:.5f}/h", flush=True)
            break
        else:
            raise RuntimeError("No eligible available eight-GPU lease")
        ssh, live_rate = connect(contract, started + 12 * 60)
        record.update(actual_usd_per_hour=live_rate, status="fixture")
        save(RECEIPT, record)
        if not real_only:
            stage = "set -- " + shlex.join([directory, digest, artifact_url()]) + "\n" + STAGE
            if remote(ssh, directory, stage, "stage.log", [], 540):
                raise RuntimeError("Could not stage the digest-pinned binary")
            print("Eight-GPU CUDA/NCCL A/B started", flush=True)
            fixture_status = remote(ssh, directory, FIXTURE, "fixture.log", [], 27 * 60)
            cases = summarize((OUT / "fixture.log").read_text(encoding="utf-8", errors="replace"))
            save(OUT / "fixture-ab.json", {"fixture_exit": fixture_status, "cases": cases})
            record["fixture_pass"] = (fixture_status == 0 and len(cases) == 4
                                      and all(case["replay_pass"] for case in cases))
        else:
            record['fixture_run_id'] = 47104230944
        record["status"] = "real_scorer"
        save(RECEIPT, record)
        remaining = round(started + MAX_SECONDS - time.monotonic() - 30)
        if remaining >= 600:
            print("Starting the trained Cube555 scorer on the same host", flush=True)
            record["real_exit"] = remote(ssh, directory, MODEL, "cube555.log", [record["source_sha"]], remaining)
            model_lines = (OUT / "cube555.log").read_text(encoding="utf-8", errors="replace").splitlines()
            if record["real_exit"]:
                print("\n".join(model_lines[-30:]), flush=True)
            for line in model_lines:
                if line.startswith(("CUBE555_SEARCH ", "CUBE555_TRIAL ")):
                    print(line, flush=True)
                if line.startswith("CUBE555_AB_SUMMARY "):
                    save(OUT / "cube555-ab.json", json.loads(line.split(" ", 1)[1]))
                    print(line, flush=True)
        record["status"] = "passed" if (real_only or record["fixture_pass"]) and record.get("real_exit") == 0 else "partial"
        if record["status"] != "passed":
            raise RuntimeError("One or more benchmark cases have incomplete evidence")
    except BaseException:
        if record["status"] != "partial":
            record["status"] = "failed"
        raise
    finally:
        if started is not None:
            cleanup(record)
            if "instance_id" in record:
                elapsed = max(0, record["cleanup_unix"] - record["create_unix"])
                record["elapsed_seconds"] = round(elapsed, 1)
                record["estimated_usd"] = round(elapsed * record.get("actual_usd_per_hour",
                                                                     record["offer_usd_per_hour"]) / 3600, 4)
        save(RECEIPT, record)
        print("VAST_HISTORY_RECEIPT", json.dumps(record), flush=True)


def watch():
    seen = False
    deadline = time.monotonic() + 93 * 60
    repo = os.environ["GITHUB_REPOSITORY"]
    endpoint = f"https://api.github.com/repos/{repo}/actions/runs/{RUN}/jobs"
    time.sleep(80)
    while time.monotonic() < deadline:
        try:
            rows = owned()
            seen = seen or bool(rows)
            req = Request(endpoint, headers={"Authorization": "Bearer " + os.environ["GH_TOKEN"]})
            with urlopen(req, timeout=12) as response:
                jobs = json.load(response)["jobs"]
            stopped = any(job["name"] == "eight-gpu-ab" and job["status"] == "completed" for job in jobs)
            if not rows and (seen or stopped):
                print("Independent watchdog verified absence", flush=True)
                return
            if stopped or any(vast.number(row.get("start_date"), time.time()) + MAX_SECONDS + 60 < time.time()
                              for row in rows):
                break
        except (OSError, KeyError, ValueError):
            pass
        time.sleep(60)
    cleanup({"status": "watchdog", "cleanup": "pending", "run_id": RUN})


def interrupted(_signum, _frame):
    raise InterruptedError("Campaign interrupted")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ["--watch"]:
        watch()
    elif sys.argv[1:] == ["--cleanup"]:
        record = json.loads(RECEIPT.read_text(encoding="utf-8")) if RECEIPT.exists() else {}
        if record.get("cleanup") != "verified_absent" or owned():
            cleanup(record)
    else:
        signal.signal(signal.SIGTERM, interrupted)
        run()
