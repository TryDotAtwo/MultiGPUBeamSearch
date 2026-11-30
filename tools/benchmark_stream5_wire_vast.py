"""Run the Stream5 wire A/B on the existing two-GPU lease."""

from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import shlex
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

import validate_final_placement_vast as vast

CONTRACT = 63317771
LABEL = "beam-final-placement-46414324149"
EXPIRES = datetime(2026, 11, 30, 22, 1, 5, tzinfo=timezone.utc)
TRANSFER = r"""
set -euo pipefail
dir="$1"
umask 077
mkdir "$dir"
curl --fail --silent --show-error --connect-timeout 15 --max-time 300 --retry 3 \
  --output "$dir/fixture.zip" "$3"
printf '%s  %s\n' "$2" "$dir/fixture.zip" | sha256sum -c --status
python3 -c 'import shutil, sys, zipfile; source=zipfile.ZipFile(sys.argv[1]); shutil.copyfileobj(source.open("test"), sys.stdout.buffer)' \
  "$dir/fixture.zip" > "$dir/test"
chmod 700 "$dir/test"
"""
CASES = {("balanced", 65536), ("balanced", 524288), ("balanced_serial", 524288), ("empty_peer", 32768)}
REMOTE = r"""
set -euo pipefail
dir="$1"
test "$(sha256sum "$dir/test" | cut -d' ' -f1)" = "$2"
export LD_LIBRARY_PATH="/root/beam-final-placement:${LD_LIBRARY_PATH:-}"
export NCCL_SOCKET_IFNAME=lo NCCL_DEBUG=WARN
nvidia-smi --query-gpu=index,name,driver_version --format=csv,noheader
test "$(nvidia-smi --query-gpu=name --format=csv,noheader | grep -c 'NVIDIA GeForce RTX 3060$')" = 2
ldd "$dir/test"
for workload in '32768 ties' '32768 balanced' '32768 empty_peer' '262144 balanced_serial' '262144 balanced'; do
  read -r n layout <<< "$workload"
  for rank in 0 1; do
    WORLD_SIZE=2 RANK="$rank" LOCAL_RANK="$rank" timeout 280 "$dir/test" \
      "$dir/rendezvous-$n-$layout" wire_step "$n" "$layout" > "$dir/$n-$layout-rank-$rank.log" 2>&1 &
    pids[$rank]=$!
  done
  result=0
  for rank in 0 1; do
    wait "${pids[$rank]}" || result=1
    cat "$dir/$n-$layout-rank-$rank.log"
  done
  echo "WIRE_CASE layout=$layout parents_per_rank=$n status=$result"
done
echo STREAM5_WIRE_AB_FINISHED
"""


def summarize(output, cases):
    inputs = {}
    for line in output.splitlines():
        if line.startswith("WIRE_STEP "):
            row = dict(token.split("=", 1) for token in line.split()[1:])
            case = (row["layout"], int(row["parents"]))
            if case not in cases:
                continue
            key = (case, row["mode"], int(row["pair"]), int(row["rank"]))
            if key in inputs:
                raise RuntimeError("Duplicate benchmark sample")
            inputs[key] = (float(row["ms"]), int(row["bytes"]), int(row["final_bytes"]), int(row["final_moved"]))
    if len(inputs) != len(cases) * 2 * 5 * 2:
        raise RuntimeError("Missing benchmark samples")
    results = []
    for case in sorted(cases):
        row = {"layout": case[0], "global_parents": case[1]}
        for mode in ("raw32", "wire24"):
            pairs = [[inputs[case, mode, pair, rank] for rank in range(2)] for pair in range(1, 6)]
            totals = [tuple(sum(rank[field] for rank in pair) for field in (1, 2, 3)) for pair in pairs]
            widths = {"raw32": 32, "wire24": 24}
            if any(payload <= 0 or payload % widths[mode] for payload, _, _ in totals):
                raise RuntimeError("Stream5 wire traffic is not an integral number of records")
            payloads = [sample[0] for sample in totals]
            final_traffic = {(sample[1], sample[2]) for sample in totals}
            if len(final_traffic) != 1:
                raise RuntimeError("Final payload changed across repetitions")
            final_payload, moved = final_traffic.pop()
            payload = median(payloads)
            row[mode] = {"median_step_ms": round(median(max(rank[0] for rank in pair) for pair in pairs), 4),
                         "stream5_payload_bytes": payload, "stream5_payload_range": [min(payloads), max(payloads)],
                         "final_payload_bytes": final_payload, "total_p2p_payload_bytes": payload + final_payload,
                         "final_states_moved": moved}
        old, new = row["raw32"], row["wire24"]
        if old["final_payload_bytes"] != new["final_payload_bytes"] or old["final_states_moved"] != new["final_states_moved"]:
            raise RuntimeError("Final placement differs from its contract")
        row["speedup"] = round(old["median_step_ms"] / new["median_step_ms"], 4)
        results.append(row)
        print("WIRE_STEP_SUMMARY", json.dumps(row), flush=True)
    return results


def artifact_url():
    class NoRedirect(HTTPRedirectHandler):
        def redirect_request(self, request, response, code, message, headers, url):
            return None

    repo = os.environ["GITHUB_REPOSITORY"]
    artifact = int(os.environ["FIXTURE_ARTIFACT_ID"])
    request = Request(f"https://api.github.com/repos/{repo}/actions/artifacts/{artifact}/zip",
                      headers={"Authorization": "Bearer " + os.environ["GH_TOKEN"]})
    try:
        build_opener(NoRedirect).open(request, timeout=15).close()
    except HTTPError as error:
        if error.code not in (302, 303, 307):
            raise RuntimeError(f"Fixture artifact URL request failed with HTTP {error.code}") from None
        url = error.headers["Location"]
        parsed = urlparse(url)
        if parsed.scheme == "https" and parsed.hostname and parsed.hostname.endswith(".blob.core.windows.net"):
            return url
    raise RuntimeError("GitHub did not return the expected signed fixture URL")


def run(exe):
    deadline = EXPIRES.timestamp()
    if time.time() + 20 * 60 >= deadline:
        raise RuntimeError("Retained rental has too little time for a complete A/B")
    matches = [row for row in vast.our_instances(vast.instances(), LABEL) if int(row["id"]) == CONTRACT]
    if len(matches) != 1 or matches[0].get("actual_status") != "running" or matches[0].get("num_gpus") != 2:
        raise RuntimeError("Retained Vast contract is unavailable")
    vast.RESULT.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(vast.KEY)], check=True)
    ssh, rate = vast.connect(CONTRACT, time.monotonic() + 120, LABEL)
    tag = int(os.environ["GITHUB_RUN_ID"])
    attempt = int(os.environ["GITHUB_RUN_ATTEMPT"])
    directory = f"/root/beam-final-placement/wire-{tag}-{attempt}"
    digest = sha256(exe.read_bytes()).hexdigest()
    zip_digest = os.environ["FIXTURE_ARTIFACT_DIGEST"].removeprefix("sha256:")
    url = artifact_url()
    transfer = f"set -- {shlex.quote(directory)} {shlex.quote(zip_digest)} {shlex.quote(url)}\n{TRANSFER}"
    subprocess.run(ssh + ["bash", "-s"], input=transfer, text=True, timeout=450, check=True)
    log = vast.RESULT / "full-step.log"
    with log.open("w", encoding="utf-8") as stream:
        run = subprocess.run(ssh + [f"bash -s -- {directory} {digest}"],
                             input=REMOTE, text=True, stdout=stream, stderr=subprocess.STDOUT,
                             timeout=16 * 60)
    output = log.read_text(encoding="utf-8")
    if run.returncode or "STREAM5_WIRE_AB_FINISHED" not in output:
        print(output[-6000:], flush=True)
        raise RuntimeError("Full step A/B did not reach its end on the retained instance")
    passed, failed = set(), set()
    tie_ok = False
    for line in output.splitlines():
        if line.startswith(("WIRE_TIE ", "WIRE_CASE ", "ERROR:")):
            print(line, flush=True)
        if line.startswith("WIRE_CASE "):
            item = dict(token.split("=", 1) for token in line.split()[1:])
            layout = item["layout"]
            if layout == "ties":
                tie_ok = item["status"] == "0"
            else:
                parents = int(item["parents_per_rank"]) * (1 if layout == "empty_peer" else 2)
                (passed if item["status"] == "0" else failed).add((layout, parents))
    if passed | failed != CASES:
        raise RuntimeError("Workload exit status missing")
    receipt = {"source_sha": os.environ["GITHUB_SHA"], "fixture_sha256": digest, "contract": CONTRACT,
               "quoted_usd_per_hour": rate, "stop_after_utc": EXPIRES.isoformat(),
               "results": summarize(output, passed), "failed_cases": sorted(failed), "tie_replay_pass": tie_ok}
    (vast.RESULT / "stream5-wire-ab.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    if failed or not tie_ok:
        raise RuntimeError("An isolated correctness case failed. See the per-case receipt.")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
