"""Rent one two-GPU Vast instance, run the pinned fixture, and remove it."""

import contextlib
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

BASE = "https://console.vast.ai/api/v0"
LABEL = "beam-final-placement-" + os.environ["GITHUB_RUN_ID"]
TEMP = Path(os.environ["RUNNER_TEMP"])
RESULT = TEMP / "placement-result"
RECEIPT = RESULT / "vast-receipt.json"
KEY = TEMP / "vast-placement-key"
RATE_LIMIT = 0.60
DISK_GB = 24
MAX_SECONDS = 20 * 60
CARD = "RTX 3060"


def api(method, path, body=None):
    req = Request(BASE + path, method=method,
                  data=json.dumps(body).encode() if body is not None else None,
                  headers={"Authorization": "Bearer " + os.environ["VAST_API_KEY"],
                           "Accept": "application/json", "Content-Type": "application/json"})
    with urlopen(req, timeout=18) as response:
        return json.load(response)


def instances():
    return api("GET", "/instances/")["instances"]


def our_instances(rows, label=LABEL):
    return [row for row in rows if row.get("label") == label]


def number(value, default=math.inf):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) and result >= 0 else default


def market(min_duration_seconds=0):
    query = {
        "gpu_name": {"in": [CARD, "RTX_3060"]}, "num_gpus": {"eq": 2},
        "rentable": {"eq": True}, "rented": {"eq": False},
        "type": "on-demand", "allocated_storage": DISK_GB, "limit": 100,
    }
    if min_duration_seconds:
        query["duration"] = {"gte": min_duration_seconds}
    rows = api("POST", "/bundles/", query).get("offers", [])
    eligible = []
    for row in rows:
        if row.get("gpu_name", "").replace("_", " ") != CARD or row.get("num_gpus") != 2:
            continue
        if row.get("verification", row.get("verified")) not in ("verified", True):
            continue
        if number(row.get("cuda_max_good"), 0) < 12.8 or number(row.get("disk_space"), 0) < DISK_GB:
            continue
        rate = number(row.get("dph_total"))
        storage = number(row.get("storage_cost"))
        network = max(number(row.get("inet_down_cost")), number(row.get("inet_up_cost")))
        if rate <= RATE_LIMIT and storage <= 2 and network <= 1:
            eligible.append((rate, int(row["id"])))
    print(f"Compatible verified two-GPU offers: {len(eligible)}", flush=True)
    return sorted(eligible)


def save(record):
    RECEIPT.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def clean(record):
    contract = record.get("instance_id")
    for _ in range(12):
        try:
            rows = instances()
            owned = {int(row["id"]) for row in our_instances(rows)}
            if contract is not None and any(int(row["id"]) == contract for row in rows):
                owned.add(contract)
            if not owned:
                record["cleanup"] = "verified_absent"
                record["cleanup_utc"] = datetime.now(timezone.utc).isoformat()
                save(record)
                print(f"Vast contract verified absent: {contract}", flush=True)
                return
            for instance in owned:
                try:
                    api("DELETE", f"/instances/{instance}")
                except HTTPError as error:
                    if error.code != 404:
                        raise
        except (OSError, ValueError, KeyError):
            pass
        time.sleep(4)
    record["cleanup"] = "unverified"
    save(record)
    raise RuntimeError("Vast cleanup could not be confirmed")


def ssh_command(row):
    ports = (row.get("ports") or {}).get("22/tcp") or []
    if row.get("public_ipaddr") and ports:
        host, port = row["public_ipaddr"], ports[0]["HostPort"]
    else:
        host, port = row.get("ssh_host") or row.get("ssh_addr"), row.get("ssh_port")
    if not isinstance(host, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]+", host):
        return None
    if not str(port).isdigit() or not 0 < int(port) < 65536:
        return None
    return ["ssh", "-i", str(KEY), "-p", str(port), "-o", "BatchMode=yes",
            "-o", "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=accept-new",
            "-o", f"UserKnownHostsFile={TEMP / 'vast-placement-known-hosts'}",
            "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=10",
            "-o", "ServerAliveCountMax=2", "root@" + host]


def connect(contract, deadline, label=LABEL):
    pubkey = KEY.with_suffix(".pub").read_text(encoding="ascii").strip()
    attached = False
    while time.monotonic() < deadline:
        row = next((row for row in our_instances(instances(), label) if int(row["id"]) == contract), {})
        if row.get("actual_status") == "running":
            rate = number(row.get("dph_total"))
            if rate > RATE_LIMIT:
                raise RuntimeError("Live contract has no permitted hourly rate")
            if not attached:
                api("POST", f"/instances/{contract}/ssh", {"ssh_key": pubkey})
                attached = True
            ssh = ssh_command(row)
            if ssh:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    if subprocess.run(ssh + ["true"], stdout=subprocess.DEVNULL,
                                      stderr=subprocess.DEVNULL, timeout=10).returncode == 0:
                        return ssh, rate
        time.sleep(6)
    raise RuntimeError("The Vast instance did not become SSH-ready")


REMOTE = r"""
set -euo pipefail
cd /root/beam-final-placement
test "$(cat source-sha)" = "$1"
export LD_LIBRARY_PATH="$PWD:${LD_LIBRARY_PATH:-}"
export NCCL_SOCKET_IFNAME=lo NCCL_DEBUG=WARN
nvidia-smi --query-gpu=index,name,uuid,driver_version --format=csv,noheader
test "$(nvidia-smi --query-gpu=name --format=csv,noheader | grep -c 'NVIDIA GeForce RTX 3060$')" = 2
run_pair() {
  local scenario="$1" placement="$2" simulate="$3" temp
  local -a pids=()
  temp="$(mktemp -d)"
  for rank in 0 1; do
    (
      unset BEAM_TEST_BIRTH_PLACEMENT BEAM_TEST_SIMULATE_NODES
      if [[ "$placement" == birth ]]; then export BEAM_TEST_BIRTH_PLACEMENT=1; fi
      if [[ "$simulate" == yes ]]; then export BEAM_TEST_SIMULATE_NODES=1; fi
      WORLD_SIZE=2 RANK="$rank" LOCAL_RANK="$rank" timeout 100 ./test "$temp/rendezvous" "$scenario"
    ) >"$temp/$rank.log" 2>&1 &
    pids[$rank]=$!
  done
  local result=0
  for rank in 0 1; do
    wait "${pids[$rank]}" || result=1
    cat "$temp/$rank.log"
    grep -q "rank=$rank .*dispatcher_union=PASS" "$temp/$rank.log" || result=1
  done
  rm -rf -- "$temp"
  return "$result"
}
run_pair flipped_owners ordinal no
run_pair flipped_owners birth no
run_pair pipeline ordinal no
run_pair pipeline birth no
run_pair pipeline_empty_rank ordinal no
run_pair pipeline_empty_rank birth yes
echo TWO_RANK_FINAL_PLACEMENT_OK
"""


def run(archive, source_sha):
    if os.environ["GITHUB_RUN_ATTEMPT"] != "1" or our_instances(instances()):
        raise RuntimeError("A fresh run with no existing contract is required")
    if not re.fullmatch("[0-9a-f]{40}", source_sha) or not 0 < archive.stat().st_size < 500 * 1024**2:
        raise RuntimeError("Invalid pinned fixture artifact")
    record = {"source_sha": source_sha, "label": LABEL, "status": "not_started", "cleanup": "not_needed"}
    save(record)
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(KEY)], check=True)
    started = None
    try:
        for rate, offer in market():
            record.update(offer_id=offer, offer_usd_per_hour=rate, cleanup="pending")
            save(record)
            print(f"Selected two RTX 3060 offer {offer}, USD {rate:.5f}/h", flush=True)
            started = time.monotonic()
            record["create_attempt_utc"] = datetime.now(timezone.utc).isoformat()
            save(record)
            try:
                reply = api("PUT", f"/asks/{offer}", {
                    "image": "vastai/base-image:stock-ubuntu24.04-py312", "disk": DISK_GB, "label": LABEL,
                    "runtype": "ssh_direct", "target_state": "running", "cancel_unavail": True,
                })
            except HTTPError as error:
                if error.code in (404, 410):
                    continue
                raise
            if not reply.get("success") or "new_contract" not in reply:
                raise RuntimeError("Vast did not confirm the rental")
            record["instance_id"] = contract = int(reply["new_contract"])
            save(record)
            break
        else:
            raise RuntimeError("No compatible two-3060 contract was available")
        print(f"Vast instance {contract}", flush=True)
        ssh, rate = connect(contract, started + 10 * 60)
        record["actual_usd_per_hour"] = rate
        record["status"] = "running"
        save(record)
        with archive.open("rb") as bundle:
            subprocess.run(ssh + ["mkdir -p /root/beam-final-placement && tar -xzf - -C /root/beam-final-placement"],
                           stdin=bundle, capture_output=True, timeout=120, check=True)
        log_path = RESULT / "cuda-nccl.log"
        with log_path.open("w", encoding="utf-8") as log:
            verdict = subprocess.run(ssh + ["bash", "-s", "--", source_sha],
                                     input=REMOTE, text=True, stdout=log, stderr=subprocess.STDOUT,
                                     timeout=max(1, started + MAX_SECONDS - time.monotonic()))
        output = log_path.read_text(encoding="utf-8")
        print(output)
        if verdict.returncode or "TWO_RANK_FINAL_PLACEMENT_OK" not in output:
            raise RuntimeError("Native two-rank fixture failed")
        record["status"] = "pass"
    except BaseException:
        record["status"] = "failed"
        raise
    finally:
        if started is not None:
            clean(record)
        if "instance_id" in record:
            elapsed = time.monotonic() - started
            rate = record.get("actual_usd_per_hour", record["offer_usd_per_hour"])
            record["elapsed_seconds_to_cleanup"] = round(elapsed, 2)
            record["estimated_compute_usd"] = round(elapsed * rate / 3600, 6)
            record["billing_status"] = "pending"
        save(record)


def interrupted(_signal, _frame):
    raise KeyboardInterrupt("Vast workflow interrupted")


if __name__ == "__main__":
    RESULT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ["--cleanup"]:
        if RECEIPT.exists():
            receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
            if receipt["cleanup"] in ("pending", "unverified"):
                clean(receipt)
    else:
        signal.signal(signal.SIGTERM, interrupted)
        run(Path(sys.argv[1]), sys.argv[2])
