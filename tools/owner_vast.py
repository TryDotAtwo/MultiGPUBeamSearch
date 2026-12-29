"""GitHub-hosted controller for one explicitly budgeted dual RTX 3060 Vast lease.

Based on the campaign lifecycle in benchmark_history_vast.py at
f106b3a1f2ce3d68905dd89ae3f60dd1f78db564. Never operates on a lease
outside this repository/run's exact label. No monetary default is supplied.
"""
from __future__ import annotations

import contextlib
import owner_session_transport as transport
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

BASE = "https://console.vast.ai/api/v0"
TEMP = Path(os.environ["RUNNER_TEMP"])

REPOSITORY = "TryDotAtwo/MultiGPUBeamSearch"
RUN = os.environ["GITHUB_RUN_ID"]
LABEL = "mgb-owner-" + RUN
OUT = Path(os.environ["RUNNER_TEMP"]) / "owner"
RECEIPT = OUT / "lease.json"
DISK_GB = 45
API_SECONDS = 18
POLL_SECONDS = 55  # original price guard cadence
EXIT_SECONDS = 150  # collect(15 + 90s) and the original teardown window
KEY = Path(os.environ["RUNNER_TEMP"]) / "owner-key"


def api(method, path, body=None):
    req = Request(BASE + path, method=method,
                  data=json.dumps(body).encode() if body is not None else None,
                  headers={"Authorization": "Bearer " + os.environ["VAST_API_KEY"],
                           "Accept": "application/json", "Content-Type": "application/json"})
    with urlopen(req, timeout=API_SECONDS) as response:
        return json.load(response)


def instances():
    for delay in (20, 40, None):
        try:
            return api("GET", "/instances/")["instances"]
        except HTTPError as e:
            if delay is None or e.code not in (429, 502, 503, 504):
                raise
            time.sleep(delay)


def our_instances(rows, label):
    return [row for row in rows if row.get("label") == label]


def number(value, default=math.inf):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) and result >= 0 else default


def ssh_command(row, *, relay=False):
    ports = (row.get("ports") or {}).get("22/tcp") or []
    if row.get("public_ipaddr") and ports and not relay:
        host, port = row["public_ipaddr"], ports[0]["HostPort"]
    else:
        host, port = row.get("ssh_host") or row.get("ssh_addr"), row.get("ssh_port")
    if not isinstance(host, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]+", host):
        return None
    if not str(port).isdigit() or not 0 < int(port) < 65536:
        return None
    lifetime = max(1, int(os.environ["ABSOLUTE_EXIT_UNIX"]) - math.ceil(time.time()))
    return ["ssh", "-i", str(KEY), "-p", str(port), "-o", "BatchMode=yes",
            "-o", "ControlMaster=auto", "-o", f"ControlPersist={lifetime}",
            "-o", f"ControlPath={TEMP / 'beam-%C'}",
            "-o", "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=accept-new",
            "-o", f"UserKnownHostsFile={TEMP / 'vast-placement-known-hosts'}",
            "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=10",
            "-o", "ServerAliveCountMax=2", "root@" + host]


def save(record):
    temporary = RECEIPT.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(RECEIPT)


def owned():
    return our_instances(instances(), LABEL)


def limits():
    values = [float(os.environ[key]) for key in ("BUDGET_USD", "MAX_HOURLY_USD", "LEASE_MINUTES")]
    budget, rate, minutes = values
    if not all(math.isfinite(value) and value > 0 for value in values):
        raise ValueError("Budget, hourly ceiling and lease duration must be explicit positive numbers")
    prior = number(os.environ["PROJECT_COMMITTED_USD"])
    total = number(os.environ["PROJECT_BUDGET_USD"], 0)
    if not math.isfinite(prior) or budget + prior > total or minutes * 60 <= EXIT_SECONDS:
        raise ValueError("No project or teardown budget for this reservation")
    return budget, rate, int(minutes * 60)


def market():
    budget, ceiling, seconds = limits()
    query = {"gpu_name": {"in": ["RTX 3060", "RTX_3060"]}, "num_gpus": {"eq": 2}, "rentable": {"eq": True}, "rented": {"eq": False},
             "verified": {"eq": True}, "type": "on-demand", "allocated_storage": DISK_GB,
             "duration": {"gte": seconds + 180}, "limit": 500, "order": [["dph_total", "asc"]]}
    candidates = []
    for row in api("POST", "/bundles/", query).get("offers", []):
        name = row.get("gpu_name", "").replace("_", " ")
        if name != "RTX 3060" or row.get("num_gpus") != 2:
            continue
        if row.get("verification", row.get("verified")) not in ("verified", True):
            continue
        # Host eligibility follows the pinned toolkit, allocated storage,
        # the measured device budget from this campaign and the maximum
        # transfer volume that fits in the existing staging timeout.
        required = {"cuda_max_good": 12.8, "disk_space": DISK_GB,
                    "inet_down": 12 * 8000 / 660, "gpu_ram": 11470241792 / (1 << 20)}
        if any(number(row.get(key), 0) < minimum for key, minimum in required.items()):
            continue
        rate = number(row.get("dph_total"))
        download = number(row.get("inet_down_cost"))
        upload = number(row.get("inet_up_cost"))
        storage = number(row.get("storage_cost"))
        # Explicit quote allowance: 12 GB provision download, 1 GB evidence upload.
        # Storage is conservatively added even when allocated_storage is in dph_total.
        reserve = 12 * download + upload + DISK_GB * storage * seconds / (30 * 86400)
        estimated = rate * (seconds + 120) / 3600 + reserve
        if rate <= ceiling and estimated <= budget:
            if number(row.get("direct_port_count"), 1) < 1:
                continue
            candidates.append({"offer_id": int(row["id"]), "machine": row["machine_id"], "gpu": name, "hourly_usd": rate,
                               "quoted_bound_usd": estimated, "noncompute_allowance_usd": reserve,
                               "transfer_down_per_gb": download, "transfer_up_per_gb": upload})
    return sorted(candidates, key=lambda row: (row["quoted_bound_usd"], row["offer_id"]))


# Both archives pass directly from the GitHub-hosted runner to this run's
# lease. Slow public object mirrors can otherwise keep a GPU idle until the
# lease timer fires. Verify the large input on GitHub before opening a lease.
CUDA_HASH = "2e3b987bb2609a36cdb0c1e4b45815e8d2c4eb41570ec318e2d100b68191834e"
CUDA_ZIP = TEMP / "cuda.zip"
SOURCE_ZIP = TEMP / "src.zip"


def fetch_artifact(url, file, digest):
    import hashlib
    # Keep the temporary, signed artifact URL out of command lines and logs.
    for attempt in range(2):
        try:
            with urlopen(url, timeout=90) as response, file.open("wb") as stream:
                sha = hashlib.sha256()
                while block := response.read(1 << 20):
                    stream.write(block)
                    sha.update(block)
            if sha.hexdigest() == digest:
                return
        except OSError:
            pass
    raise RuntimeError(f"Missing or incomplete {file.name} on the hosted runner")


# Use the same connection pool as the original transfer. Every worker now
# starts with the same URL lifetime, there is no second wave of late opens.
# Return durable prefix lengths, including when curl hit its time allowance.
FETCH_CUDA = r"""
import concurrent.futures as futures, json, pathlib, subprocess, sys
directory, size, lanes, seconds = sys.argv[1:]
url = sys.stdin.readline().strip()
root = pathlib.Path(directory)
def get(span):
    i, start, end = span
    target = root / ("part-%d" % i)
    with target.open("xb") as output:
        done = subprocess.run(["curl", "-fs", "--connect-timeout", "25",
            "--max-time", seconds, "--range", f"{start}-{end-1}",
            "--max-filesize", str(end-start), "--config", "-"],
            input=("url = " + json.dumps(url) + "\n").encode(), stdout=output)
    return (target.stat().st_size, done.returncode)
size, lanes = int(size), int(lanes)
with futures.ThreadPoolExecutor(max_workers=lanes) as pool:
    print(json.dumps(list(pool.map(get, ((i, size*i//lanes, size*(i+1)//lanes)
                                          for i in range(lanes))))))
"""


CHECK_INPUT = r"""
import json, runpy, sys, subprocess
mod = runpy.run_path(sys.argv[1]+"/source/integrations/cayleypy_native/multigpubeamsearch/calibration_telemetry.py")
with mod["CalibrationTelemetry"]() as telemetry:
    pass
receipt = telemetry.receipt()
import re, csv, io
q="index,uuid,temperature.gpu,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.hw_power_brake_slowdown"
test=subprocess.run(["nvidia-smi","--query-gpu="+q,"--format=csv,noheader,nounits"],capture_output=True,text=True)
def classify_temperature(v):
    if re.fullmatch(r"[+-]?\d+", v): return "integral"
    if re.fullmatch(r"[+-]?\d+[.]\d+", v): return "decimal"
    if re.fullmatch(r"[+-]?\d+(?:[.]\d+)?\s*(?:°?C|celsius)", v, re.I): return "unit"
    return "missing" if v in ("","N/A","[N/A]") else "other"
print("TEMPERATURE_FORMAT", [classify_temperature(row[2].strip()) for row in csv.reader(io.StringIO(test.stdout)) if len(row)==6])
print("TELEMETRY_PROBE",json.dumps(dict(
    samples=len(receipt["samples"]), counts=[len(s) for s in receipt["samples"]],
    errors=receipt["errors"], throttled=receipt["throttled"])),flush=True)
if not receipt["samples"]:
    q="index,temperature.gpu,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.hw_power_brake_slowdown"
    test=subprocess.run(["nvidia-smi","--query-gpu="+q,"--format=csv,noheader,nounits"],capture_output=True,text=True)
    print("DRIVER_QUERY",test.returncode,
        [[v.strip() if v.strip() in ("Active","Not Active") else "unavailable" for v in s.split(",")[2:]]
         for s in test.stdout.splitlines()])
    q="index,uuid,temperature.gpu,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.hw_power_brake_slowdown"
    import csv,io
    def classify(v):
        v=v.strip()
        if v in ("Not Active","Active","[N/A]","N/A","[Not Supported]"): return v
        if v.isdecimal(): return "int"
        if v.startswith("GPU-"): return "uuid"
        return "other" if v else "missing"
    test=subprocess.run(["nvidia-smi","--query-gpu="+q,"--format=csv,noheader,nounits"],capture_output=True,text=True)
    print("DRIVER_FIELDS", test.returncode, [[classify(v) for v in row] for row in csv.reader(io.StringIO(test.stdout))])
    try:
        mod["parse_telemetry"](test.stdout)
    except ValueError as error:
        print("DRIVER_PARSE",next((v for v in ("unexpected GPU telemetry fields","GPU throttling telemetry unavailable","missing or duplicate GPU telemetry") if str(error)==v),"numeric_conversion"))
    # No timing would be valid without a single observable GPU.
    raise SystemExit(1)
"""


def stage_inputs(ssh, directory, deadline, cuda_bytes):
    from concurrent.futures import ThreadPoolExecutor
    from tempfile import TemporaryFile

    def remaining():
        seconds = deadline-time.monotonic()
        if seconds <= 0:
            raise TimeoutError("Staging deadline")
        return seconds
    # On a dropped transport a remote shell can still be finishing. Use
    # private attempt directories, so the next upload cannot mix bytes.
    # Only retry the preflight source copy, never the search itself.
    init = ('set -eu; umask 077; mkdir -p -m 700 "$1"; cd "$1"; '
            'test -d source && exit 0; part=$(mktemp -d .stage.XXXXXXXX); '
            'cd "$part"; cat > src.zip; printf "%s  src.zip\\n" "$2" | sha256sum -c; '
            'python3 -m zipfile -e src.zip .; mkdir unpack; '
            'tar -xzf source.tar.gz -C unpack; '
            'mv -T unpack ../source || test -d ../source')
    start_copy = time.monotonic()
    while True:
        with SOURCE_ZIP.open("rb") as source:
            transfer = subprocess.run(ssh + [shlex.join(["bash", "-c", init, "--", directory,
                os.environ["OWNER_SOURCE_HASH"]])], stdin=source, timeout=remaining())
        if transfer.returncode == 0:
            break
        if transfer.returncode != 255 or remaining() <= time.monotonic() - start_copy:
            raise RuntimeError(f"Source staging failed with status {transfer.returncode}")
        print("OWNER_RECONNECT before workload", flush=True)
        # Resolve the actual route again on this same contract before retrying.
        owner = owned()
        if len(owner) != 1:
            raise RuntimeError("no longer the sole worker of this job")
        path, _ = connect(int(owner[0]["id"]), deadline, 0, attached=True)
        ssh[:] = path
        ready = subprocess.run(ssh+[shlex.join(["test","-d",directory+"/source"])],timeout=remaining())
        if ready.returncode == 0:
            break
    source_seconds = time.monotonic() - start_copy
    check = shlex.join(["python3", "-c", CHECK_INPUT, directory])
    ready = subprocess.run(ssh+[check], timeout=remaining())
    if ready.returncode:
        raise RuntimeError("Host cannot supply calibration telemetry")
    size, lanes = cuda_bytes, 24
    # The original job allowed 660s CDN + 1200s single-stream relay. Last
    # failed CDN lanes delivered 48-106 MB in 240s. Keep the total allowance
    # and move the former 1200s window to the more productive parallel leg.
    signed = cuda_bundle_url()
    first = min(1200, remaining())
    remote = shlex.join(["python3", "-c", FETCH_CUDA, directory, str(size), str(lanes), str(first)])
    got = subprocess.run(ssh + [remote], input=signed+"\n", text=True, capture_output=True,
                         timeout=remaining(), check=True)
    sizes = json.loads(got.stdout)
    if len(sizes) != lanes:
        raise RuntimeError("Missing transfer lanes")
    pending = []
    for i, (prefix, status) in enumerate(sizes):
        lo, hi = size*i//lanes, size*(i+1)//lanes
        if type(prefix) is not int or not 0 <= prefix <= hi-lo:
            raise RuntimeError("Invalid transfer prefix")
        if lo+prefix < hi:
            pending.append((i, lo+prefix, hi))
    print("OWNER_CDN_BYTES", sum(n for n, _ in sizes), "MISSING_PARTS", len(pending), flush=True)

    def resume(part):
        i, lo, hi = part
        # Bounded per-lane scratch on the authorized GitHub-hosted controller.
        with CUDA_ZIP.open("rb") as source, TemporaryFile() as tail:
            source.seek(lo)
            while source.tell() < hi:
                block = source.read(min(1 << 20, hi-source.tell()))
                if not block:
                    raise RuntimeError("Local release truncated")
                tail.write(block)
            tail.seek(0)
            cmd = shlex.join(["bash", "-c", 'cd "$1" && cat >> "$2"', "--", directory, f"part-{i}"])
            subprocess.run(ssh+[cmd], stdin=tail, timeout=remaining(), check=True)
    # Limit concurrent relay jobs to the controller CPU allocation.
    if pending:
        # GitHub-hosted relay is a fallback. Most guests can assemble
        # the verified release directly without another full download.
        fetch_artifact(cuda_bundle_url(), CUDA_ZIP, CUDA_HASH)
        with ThreadPoolExecutor(max_workers=min(len(pending), os.cpu_count() or 1)) as pool:
            list(pool.map(resume, pending))
    assemble = 'set -e; cd "$1"; for ((i=0;i<$2;i++)); do cat "part-$i"; done > cuda.zip; printf "%s  cuda.zip\\n" "$3" | sha256sum -c; rm -- part-*'
    subprocess.run(ssh + [shlex.join(["bash", "-c", assemble, "--", directory, str(lanes), CUDA_HASH])],
                   timeout=remaining(), check=True)
    print("OWNER_STAGED", flush=True)
    return source_seconds


def delivery_lease(artifact_key):
    # A failed delivery is a reason to try another network path for this
    # immutable release. Do not publish any provider identity in the source.
    from io import BytesIO
    from zipfile import ZipFile
    with urlopen(cuda_bundle_url(artifact_key), timeout=30) as response:
        with ZipFile(BytesIO(response.read())) as previous:
            lease = json.loads(previous.read("lease.json"))
    return lease


def failed_delivery_machine(artifact_key):
    lease = delivery_lease(artifact_key)
    if lease.get("cleanup") != "verified_absent" or lease.get("status") != "failed":
        raise RuntimeError("Unexpected state of the previous delivery")
    return lease["machine"]


class ArtifactRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, newurl):
        return None


def cuda_bundle_url(key="FRONTIER_CUDA_ARTIFACT_ID"):
    # The fresh source upload can precede its API listing by a few seconds.
    for delay in (2, 4, 8, 16, None):
        try:
            return _artifact_url(key)
        except HTTPError as error:
            if delay is None or error.code not in (404, 429, 502, 503, 504):
                raise
            time.sleep(delay)


def _artifact_url(key):
    artifact_id = int(os.environ[key])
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


PARTITION = r"""
set -euo pipefail
cd "$1"
mkdir -p test_results/owner
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader | tee test_results/owner/gpus.csv
test "$(grep -c 'RTX 3060,' test_results/owner/gpus.csv)" = 2
python3 -m zipfile -e cuda.zip .
chmod +x owner_ab
./owner_ab 0 0 7 >test_results/owner/gpu0.log 2>&1 & a=$!
./owner_ab 1 1 7 >test_results/owner/gpu1.log 2>&1 & b=$!
rc=0
wait "$a" || rc=1
wait "$b" || rc=1
cat test_results/owner/gpu*.log
test "$rc" = 0
python3 - <<'PY'
import json, pathlib
d = pathlib.Path("test_results/owner")
rows = [json.loads(line[9:]) for log in d.glob("gpu*.log") for line in log.read_text().splitlines() if line.startswith("OWNER_AB ")]
assert len(rows) == 38 and all(row["cpu_oracle_match"] for row in rows)
(d / 'report.json').write_text(json.dumps(dict(status='passed', rows=rows)))
PY
"""


REMOTE = r"""
set -euo pipefail
cd "$1"
export SOURCE_SHA="$2"
trap 'rc=$?; if (( rc )); then mkdir -p test_results/diagnostic; find cache-* test_results/owner -name "*.log" -type f -print0 2>/dev/null | xargs -0 -r tail -n 40 > test_results/diagnostic/tail.log; tail -n 75 test_results/diagnostic/tail.log; fi' EXIT
mkdir -p test_results/owner-host
python3 -m zipfile -e cuda.zip .
tar -xf frontier-cuda-debs.tar
rm cuda.zip frontier-cuda-debs.tar
nvidia-smi --query-gpu=index,name,uuid,memory.total,driver_version --format=csv,noheader > test_results/owner-host/gpus.csv
test "$(grep -c 'RTX 3060,' test_results/owner-host/gpus.csv)" = 2
nvidia-smi topo -m > test_results/owner-host/topology.txt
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
apt-get "${apt_sources[@]}" -qy -o Acquire::Retries=3 install --no-install-recommends build-essential cmake ninja-build git ccache nlohmann-json3-dev \
  python3-venv "$PWD"/cuda-debs/*.deb
mkdir cutlass
tar -xzf cutlass.tgz --strip-components=1 -C cutlass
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
python -m pip install --no-index --no-deps source/beam-wheel/*.whl
python -I -c "from multigpubeamsearch import _beam_runtime as r; assert r.CLUSTER_RANK_VERSION==1"
rm -rf wheelhouse cuda-debs
touch .session-ready
"""


def connect(contract, deadline, reserve, attached=False):
    key = KEY.with_suffix(".pub").read_text(encoding="ascii").strip()
    last = None
    routes = set()
    while time.monotonic() < deadline:
        row = next((row for row in owned() if int(row["id"]) == contract), {})
        status = row.get("actual_status", "absent")
        if status != last:
            print("OWNER_GUEST", status if status in ("loading","running","stopped","exited","absent","creating") else "transition", flush=True)
            last = status
        if status == "running":
            budget, ceiling, seconds = limits()
            rate = number(row.get("dph_total"))
            if rate > ceiling or rate * (seconds + 120) / 3600 + reserve > budget:
                raise RuntimeError("Live lease price exceeded the hourly or total campaign bound")
            if not attached:
                attached_result = api("POST", f"/instances/{contract}/ssh", {"ssh_key": key})
                if attached_result.get("success") is False:
                    raise RuntimeError("Instance-specific key registration not accepted")
                attached = True
            direct = ssh_command(row)
            print('OWNER_PATH', 'direct' if direct != ssh_command(row, relay=True) else 'relay', flush=True)
            for relay in (False, True):
                ssh = ssh_command(row, relay=True) if relay else direct
                if not ssh or (relay and ssh == direct):
                    continue
                with contextlib.suppress(subprocess.TimeoutExpired):
                    answer = subprocess.run(ssh + ["true"], stdout=subprocess.DEVNULL,
                                      stderr=subprocess.PIPE, timeout=10)
                    if answer.returncode == 0:
                        print("OWNER_ACCESS", "relay" if relay else "primary", flush=True)
                        return ssh, rate
                    line = answer.stderr.decode("utf-8", "replace").lower()
                    why = next((p for p in ("permission denied","refused","timed out","closed","reset",
                        "network is unreachable","resolve hostname","host key") if p in line), "other")
                    if (relay,why) not in routes:
                        print("OWNER_ROUTE", "relay" if relay else "primary", why, flush=True)
                        routes.add((relay,why))
        time.sleep(22)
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
                    api("DELETE", f"/instances/{int(row['id'])}")
                except HTTPError as error:
                    if error.code != 404:
                        raise
        except OSError:
            pass
        time.sleep(5)
    record["cleanup"] = "unverified"
    save(record)
    raise RuntimeError("Could not verify deletion of this run's lease")


def collect(ssh, directory, output=OUT):
    summary = shlex.join(["cat", directory + "/test_results/owner/report.json"])
    result = subprocess.run(ssh + [summary], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15)
    if result.returncode == 0:
        (output / "report.json").write_bytes(result.stdout)

    # The report already includes the ordered-byte comparison and per-rank digests.
    # Transfer all test logs without the large, reproducible per-layer state dumps.
    command = shlex.join(["tar", "--exclude=*/frontier/*.bin", "-czf", "-", "-C", directory, "test_results"])
    target = output / "remote-evidence.tar.gz"
    partial = target.with_suffix(".partial")
    try:
        with partial.open("wb") as output:
            subprocess.run(ssh + [command], stdout=output, stderr=subprocess.PIPE, timeout=90, check=True)
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def attributed(record):
    """Only the owned contract. Lagging billing never defeats release."""
    from urllib.parse import urlencode
    if not record.get("instance_id") or record.get("cleanup") != "verified_absent":
        return
    record["actual_cost_status"] = "pending"
    day = int(record["create_unix"]) // 86400 * 86400
    query = dict(select_filters=json.dumps({"day":{"gte":day,"lte":int(time.time())},
                                           "type":{"in":["instance"]}}), limit=500)
    source = "instance-" + str(record["instance_id"])
    totals = []
    try:
        while True:
            data = api("GET", "/charges?" + urlencode(query))
            totals.extend(float(r["amount"]) for r in data["results"] if r.get("source") == source)
            if not data.get("next_token"):
                break
            query["after_token"] = data["next_token"]
    except (OSError, KeyError, TypeError, ValueError):
        return
    if totals:
        record.update(actual_cost_status="observed", observed_billed_usd=math.fsum(totals))


def release_size():
    artifact = int(os.environ["FRONTIER_CUDA_ARTIFACT_ID"])
    req = Request(f"https://api.github.com/repos/{REPOSITORY}/actions/artifacts/{artifact}",
                  headers={"Authorization":"Bearer " + os.environ["GH_TOKEN"]})
    with urlopen(req, timeout=API_SECONDS) as response:
        row = json.load(response)
    if row.get("expired") or row.get("id") != artifact or row["size_in_bytes"] <= 0:
        raise ValueError("missing CUDA release")
    if row.get("digest") and row["digest"] != "sha256:" + CUDA_HASH:
        raise ValueError("wrong CUDA release")
    return int(row["size_in_bytes"])


def run():
    budget, _, seconds = limits()
    cuda_bytes = release_size()
    fetch_artifact(cuda_bundle_url("OWNER_SOURCE_ID"), SOURCE_ZIP, os.environ["OWNER_SOURCE_HASH"])
    print("OWNER_SOURCE_READY", flush=True)
    if os.environ.get("GITHUB_RUN_ATTEMPT") != "1" or owned():
        raise RuntimeError("Use a fresh workflow run after the previous owned lease is released")
    source = os.environ["SOURCE_SHA"]
    if source != os.environ["GITHUB_SHA"] or not re.fullmatch(r"[0-9a-f]{40}", source):
        raise ValueError("A full immutable source commit is required")
    graph, depth = os.environ["WIDTH_GRAPH"], int(os.environ["DEPTH"])
    kind = os.environ["BENCH"]
    if kind not in ("cube", "hamming"):
        raise ValueError("Unknown benchmark")
    search_timeout = int(os.environ["SEARCH_TIMEOUT_SECONDS"])
    if not 60 <= search_timeout <= 7200:
        raise ValueError("Invalid individual native search timeout")
    if graph not in ("lrx", "cube") or depth <= 0:
        raise ValueError("Invalid large-frontier measurement geometry")
    failed = {str(failed_delivery_machine(key)) for key in os.environ if key.startswith("PREVIOUS_")}
    occupied = {str(entry["machine_id"]) for entry in instances() if entry.get("machine_id") is not None}
    offers = [offer for offer in market() if str(offer["machine"]) not in failed | occupied]
    delivered = set()
    for artifact in ("READY_LARGE_ID", "READY_EAGER_ID", "READY_ENVELOPE_ID", "READY_HISTORY_ID", "READY_SERIES_ID", "READY_FRONTIER_ID", "READY_SOLUTIONS_ID", "READY_ORDINAL_ID"):
        # A previous host may have failed a benchmark after it successfully
        # delivered a verified working runtime. Only prefer completed transfers.
        lease = delivery_lease(artifact)
        if lease.get("cleanup") == "verified_absent" and (
                lease.get("status") == "passed" or lease.get("evidence_uploaded_to_runner")):
            delivered.add(str(lease["machine"]))
    offers.sort(key=lambda q: str(q["machine"]) not in delivered)
    print("OWNER_KNOWN_DELIVERY", sum(str(q["machine"]) in delivered for q in offers), flush=True)
    print("MARKET_COUNTS", len(offers), len({q["machine"] for q in offers}), "occupied", len(occupied), flush=True)
    (OUT / "eligible-offers.json").write_text(json.dumps(offers, indent=2) + "\n")
    if not offers:
        raise RuntimeError("No eligible verified 2 x RTX 3060 offer fits the requested budget")
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(KEY)], check=True)
    record = {"source_sha": source, "run_id": RUN, "label": LABEL, "budget_usd": budget,
              "status": "not_started", "cleanup": "not_needed"}
    restore_quote = json.loads(os.environ.get("SESSION_RESTORE_EVIDENCE", "null"))
    # Resolve prior data before opening a billed lease.
    evidence = transport.evidence_from_owner(sys.modules[__name__], dict(
        environment=CUDA_HASH, gpu=offers[0]["gpu"], regime=os.environ["SESSION_REGIME"],
        create_unix=time.time()))
    directory = "/root/" + LABEL
    ssh = None
    started = None
    save(record)
    try:
        for offer in offers:
            # Reopening the request cannot extend the original campaign.
            seconds = min(seconds, int(os.environ["ABSOLUTE_EXIT_UNIX"]) - math.ceil(time.time()))
            if seconds <= EXIT_SECONDS + search_timeout:
                raise RuntimeError("original trial and cleanup no longer fit")
            record.update(offer, cleanup="pending", create_unix=time.time())
            save(record)
            started = time.monotonic()
            try:
                reply = api("PUT", f"/asks/{offer['offer_id']}", {
                    "image": "vastai/base-image:stock-ubuntu24.04-py312", "disk": DISK_GB,
                    "label": LABEL, "runtype": "ssh_direct", "target_state": "running", "cancel_unavail": True})
            except HTTPError as error:
                detail = error.read().decode("utf-8", "replace").lower()
                marks = [s for s in ("offer", "reserved", "rented", "balance", "insufficient", "credit",
                    "permission", "disk", "space", "allocated", "unavailable", "no_such", "no such", "machine",
                    "gpu", "already", "limit", "capacity", "cannot rent", "not available", "payment",
                    "not enough", "locked", "image", "bid", "valid", "port", "available", "contract")
                    if s in detail]
                print("MARKET_REJECTION", error.code, marks, flush=True)
                unavailable = (error.code == 400 and
                    any(s in marks for s in ("rented","unavailable","not available","no_such","no such","reserved"))
                    and not any(s in marks for s in ("credit","balance","permission","payment","image")))
                if (error.code in (404, 410) or unavailable) and not owned():
                    continue
                raise
            if not reply.get("success") or "new_contract" not in reply:
                raise RuntimeError("Vast did not confirm the requested lease; reconcile before retrying")
            record.update(instance_id=int(reply["new_contract"]), status="provisioning")
            save(record)
            print("OWNER_HOURLY_USD", record["hourly_usd"], flush=True)
            break
        else:
            raise RuntimeError("All quoted eligible offers became unavailable")
        ssh, rate = connect(record["instance_id"], started + min(720, seconds - 180), record["noncompute_allowance_usd"])
        record.update(actual_hourly_usd=rate, status="running")
        save(record)
        end = record["create_unix"] + seconds
        copy = stage_inputs(ssh, directory, min(time.monotonic()+660+1200, started+seconds-160), cuda_bytes)
        with (OUT / "remote.log").open("a", encoding="utf-8") as log:
            subprocess.run(ssh + [shlex.join(["bash", "-s", "--", directory, source])],
                           input=REMOTE, text=True, stdout=log, stderr=subprocess.STDOUT,
                           timeout=end-time.time()-EXIT_SECONDS, check=True)
        setup_seconds = time.monotonic()-started
        record.update(environment=CUDA_HASH, regime=os.environ["SESSION_REGIME"],
            dependency_transfer_usd=cuda_bytes / 1e9 * record["transfer_down_per_gb"],
            source_transfer_usd=SOURCE_ZIP.stat().st_size / 1e9 * record["transfer_down_per_gb"],
            session_deadline_unix=end, session_seconds=seconds, workspace_setup_seconds=setup_seconds,
            continuation=os.environ["SESSION_CONTINUE"]=="1")
        record.update(transport.observe(sys.modules[__name__], ssh, directory, directory + "/source",
            OUT, RUN, source, json.loads(os.environ["SESSION_ARGUMENTS"]), end))
        record.update(idle_since=time.time(), next_work_seconds=record["wall_seconds"])
        key, build = transport.observed_build(OUT / "report.json")
        record.update(prior_exposures=evidence, build_key=key, build_seconds=build)
        history = []
        # A stopped tariff may differ from active disk. Never infer it
        # from dph_total. Accept only a scoped quote and priced outcomes.
        if restore_quote and restore_quote["environment"] == CUDA_HASH and (
                str(restore_quote["machine"]) == str(record["machine"])):
            disk = number(restore_quote["stopped_hourly"])
            if 0 <= disk <= rate:
                record.update(stopped_hourly=disk, restore=restore_quote["restore"])
        record["plan"] = transport.plan_for(record, history, copy, setup_seconds)
        record.update(exposures=history, session_ready=True)
        save(record)
    except BaseException as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
        save(record)
        raise
    finally:
        if started is not None and not record.get("session_ready"):
            close_session(record)


def close_session(record):
    if record.get("cleanup") != "verified_absent":
        cleanup(record)
    if record.get("create_unix") is not None:
        record["elapsed_seconds_to_cleanup"] = round(record["cleanup_unix"]-record["create_unix"], 2)
        attributed(record)
    save(record)
    print("SESSION_COST", record.get("cleanup"), record.get("actual_cost_status"),
          record.get("observed_billed_usd"), flush=True)


def hold():
    if not RECEIPT.exists():
        return
    record = json.loads(RECEIPT.read_text())
    try:
        if record.get("session_ready") and record.get("cleanup") == "pending":
            transport.run_series(sys.modules[__name__], record)
    finally:
        close_session(record)
    if record.get("status") != "passed" or any(x["status"] != "passed" for x in record.get("linked", [])):
        raise RuntimeError("one or more observations failed; see the retained evidence")


def watch():
    budget, ceiling, seconds = limits()
    endpoint = f"https://api.github.com/repos/{REPOSITORY}/actions/runs/{RUN}/jobs"
    deadline = time.monotonic() + seconds + 900
    first_seen = {}
    first_rate = {}
    original_start = {}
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
                began = original_start.setdefault(int(row["id"]), min(seen, number(row.get("start_date"), seen) or seen))
                rate = number(row.get("dph_total"))
                original_rate = first_rate.setdefault(int(row["id"]), rate)
                reserve = (12 * number(row.get("inet_down_cost"), 0) +
                           number(row.get("inet_up_cost"), 0) +
                           DISK_GB * number(row.get("storage_cost"), 0) * seconds / (30 * 86400))
                cost_seconds = max(0, (budget - reserve) * 3600 / rate - 120) if 0 < rate < math.inf else 0
                # The create/connect quote binds transfer/storage costs. Stop on
                # a later rate increase even if the instance omits those fields.
                expired = expired or rate > min(ceiling, original_rate) or began + min(seconds, cost_seconds) < time.time()
            if stopped or expired or time.time() + POLL_SECONDS + API_SECONDS >= int(os.environ["ABSOLUTE_EXIT_UNIX"]):
                break
        except (OSError, KeyError, ValueError):
            pass
        time.sleep(POLL_SECONDS)
    cleanup({"status": "watchdog", "run_id": RUN, "label": LABEL})


def interrupted(_signum, _frame):
    raise InterruptedError("Owner workflow interrupted")


if __name__ == "__main__":
    if sys.platform != "linux" or os.environ.get("GITHUB_ACTIONS") != "true" or os.environ.get("GITHUB_REPOSITORY") != REPOSITORY:
        raise SystemExit("This controller runs only in this project's GitHub-hosted Linux workflow")
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ["--watch"]:
        watch()
    elif sys.argv[1:] == ["--cleanup"]:
        close_session(json.loads(RECEIPT.read_text()) if RECEIPT.exists() else {"label": LABEL})
    elif sys.argv[1:] == ["--hold"]:
        signal.signal(signal.SIGTERM, interrupted)
        hold()
    elif sys.argv[1:] == ["--quote"]:
        print(json.dumps(market(), indent=2))
    elif not sys.argv[1:]:
        signal.signal(signal.SIGTERM, interrupted)
        run()
    else:
        raise SystemExit("Use no arguments, --quote, --watch, or --cleanup")
