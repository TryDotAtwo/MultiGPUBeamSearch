"""Run the two-GPU finalization benchmark and retain its Vast instance."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import time
from urllib.error import HTTPError

import validate_final_placement_vast as vast

LEASE_SECONDS = 10 * 60 * 60
REMOTE = r"""
set -euo pipefail
cd /root/beam-final-placement
test "$(cat source-sha)" = "$1"
export LD_LIBRARY_PATH="$PWD:${LD_LIBRARY_PATH:-}"
export NCCL_SOCKET_IFNAME=lo NCCL_DEBUG=WARN
unset BEAM_TEST_BIRTH_PLACEMENT BEAM_TEST_SIMULATE_NODES
nvidia-smi --query-gpu=index,name,driver_version --format=csv,noheader
test "$(nvidia-smi --query-gpu=name --format=csv,noheader | grep -c 'NVIDIA GeForce RTX 3060$')" = 2
temp="$(mktemp -d)"
trap 'rm -rf -- "$temp"' EXIT
for n in 65536 524288 2097152; do
  for pattern in 0 1 2; do
    for rank in 0 1; do
      WORLD_SIZE=2 RANK="$rank" LOCAL_RANK="$rank" timeout 140 ./test \
        "$temp/id-$n-$pattern" final_bench "$n" "$pattern" \
        > "$temp/$rank.log" 2>&1 &
      pids[$rank]=$!
    done
    result=0
    for rank in 0 1; do
      wait "${pids[$rank]}" || result=1
      cat "$temp/$rank.log"
    done
    test "$result" = 0
  done
done
"""


def iso(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat()


def update_outputs(contract, expiry):
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
        out.write(f"contract={contract}\nexpiry={expiry}\n")


def acquire():
    rows = vast.our_instances(vast.instances())
    if rows:
        raise RuntimeError("A benchmark contract for this Actions run already exists")
    if os.environ["GITHUB_RUN_ATTEMPT"] != "1":
        raise RuntimeError("A retry must use the existing benchmark contract")
    for rate, offer in vast.market(LEASE_SECONDS + 3600):
        try:
            reply = vast.api("PUT", f"/asks/{offer}", {
                "image": "vastai/base-image:stock-ubuntu24.04-py312", "disk": vast.DISK_GB,
                "label": vast.LABEL, "runtype": "ssh_direct", "target_state": "running",
                "cancel_unavail": True,
            })
        except HTTPError as error:
            if error.code in (404, 410):
                continue
            raise
        except OSError:
            # Recover an accepted contract if the create response timed out.
            for _ in range(6):
                time.sleep(4)
                recovered = vast.our_instances(vast.instances())
                if len(recovered) == 1:
                    return int(recovered[0]["id"]), offer, rate
            raise
        if not reply.get("success") or "new_contract" not in reply:
            raise RuntimeError("Vast did not confirm the rental")
        return int(reply["new_contract"]), offer, rate
    raise RuntimeError("No compatible offer has at least eleven hours remaining")


def summarize(raw):
    samples = {}
    for line in raw.splitlines():
        if not line.startswith("FINAL_BENCH "):
            continue
        fields = dict(field.split("=", 1) for field in line.split()[1:])
        key = (int(fields["total"]), int(fields["pattern"]), fields["mode"], int(fields["pair"]))
        rank_data = samples.setdefault(key, {})
        rank = int(fields["rank"])
        if rank in rank_data:
            raise RuntimeError("duplicate rank benchmark result")
        rank_data[rank] = (float(fields["ms"]), int(fields["moved"]))
    result = []
    for total in (131072, 1048576, 4194304):
        for pattern in range(3):
            row = {"winners": total, "pattern": ("local", "half_remote", "full_remote")[pattern]}
            for mode in ("ordinal", "birth"):
                pairs = [samples[total, pattern, mode, pair] for pair in range(1, 6)]
                if any(set(pair) != {0, 1} for pair in pairs):
                    raise RuntimeError("both ranks must complete every benchmark pair")
                row[mode] = round(median(max(ms for ms, moved in pair.values()) for pair in pairs), 4)
                moved = [sum(moved for ms, moved in pair.values()) for pair in pairs]
                if min(moved) != max(moved):
                    raise RuntimeError("unexpected movement variance")
                row[mode + "_moved"] = moved[0]
            row["speedup"] = round(row["ordinal"] / row["birth"], 4)
            print("FINAL_BENCH_SUMMARY", json.dumps(row), flush=True)
            result.append(row)
    return result


def run(archive, sha, existing=None):
    if not re.fullmatch("[0-9a-f]{40}", sha) or not 0 < archive.stat().st_size < 500 * 1024**2:
        raise ValueError("invalid benchmark artifact")
    vast.RESULT.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(vast.KEY)], check=True)
    if existing is None:
        contract, offer, rate = acquire()
        expiry = int(time.time()) + LEASE_SECONDS
        update_outputs(contract, expiry)
        lease_label = vast.LABEL
    else:
        contract, run_id = map(int, existing)
        lease_label = f"beam-final-placement-{run_id}"
        rows = [row for row in vast.instances()
                if int(row["id"]) == contract and row.get("label") == lease_label]
        if len(rows) != 1 or rows[0].get("num_gpus") != 2:
            raise RuntimeError("Could not verify the existing two-GPU benchmark contract")
        offer, rate = None, vast.number(rows[0].get("dph_total"))
        expiry = int(rows[0]["start_date"]) + LEASE_SECONDS
        if time.time() >= expiry or rate > vast.RATE_LIMIT:
            raise RuntimeError("The existing lease is outside its allowed window or rate")
    receipt = {"contract": contract, "offer": offer, "usd_per_hour": rate,
               "stop_after_utc": iso(expiry), "source_sha": sha, "result": "starting"}
    vast.save(receipt)
    print("LEASE_ACTIVE", json.dumps(receipt), flush=True)
    try:
        ssh, actual_rate = vast.connect(contract, time.monotonic() + 10 * 60, lease_label)
        receipt["usd_per_hour"] = actual_rate
        vast.save(receipt)
        with archive.open("rb") as data:
            subprocess.run(ssh + ["mkdir -p /root/beam-final-placement && tar -xzf - -C /root/beam-final-placement"],
                           stdin=data, capture_output=True, timeout=300, check=True)
        raw_path = vast.RESULT / "benchmark.log"
        with raw_path.open("w", encoding="utf-8") as out:
            status = subprocess.run(
                ssh + [f"set -o pipefail; bash -s -- {sha} 2>&1 | tee /root/beam-final-placement/benchmark.log"],
                input=REMOTE, text=True, stdout=out, stderr=subprocess.STDOUT, timeout=28 * 60,
            )
        raw = raw_path.read_text(encoding="utf-8")
        if status.returncode:
            print(raw[-8000:])
            raise RuntimeError("two-rank benchmark failed")
        report = summarize(raw)
        (vast.RESULT / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        receipt["result"] = "pass"
    except BaseException:
        receipt["result"] = "failed"
        raise
    finally:
        vast.save(receipt)


def stop(contract):
    rows = [row for row in vast.instances() if int(row["id"]) == contract]
    if len(rows) != 1:
        raise RuntimeError("Could not find the pinned contract")
    reply = vast.api("PUT", f"/instances/{contract}", {"state": "stopped"})
    if not reply.get("success"):
        raise RuntimeError("Vast did not accept the stop request")
    for _ in range(24):
        rows = [row for row in vast.instances() if int(row["id"]) == contract]
        if rows and rows[0].get("intended_status") == "stopped":
            state = rows[0].get("actual_status")
            if state in ("stopped", "exited"):
                print(f"LEASE_STOPPED {contract} state={state} retained=true", flush=True)
                return
        time.sleep(5)
    raise RuntimeError("Could not verify the retained contract in stopped state")


if __name__ == "__main__":
    if sys.argv[1] == "--stop":
        stop(int(sys.argv[2]))
    else:
        run(Path(sys.argv[1]), sys.argv[2], sys.argv[3:5] or None)
