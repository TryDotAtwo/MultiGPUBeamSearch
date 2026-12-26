"""GitHub-hosted controller for one explicitly budgeted dual RTX 3060 Vast lease.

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

BASE = "https://console.vast.ai/api/v0"
TEMP = Path(os.environ["RUNNER_TEMP"])

REPOSITORY = "TryDotAtwo/MultiGPUBeamSearch"
RUN = os.environ["GITHUB_RUN_ID"]
LABEL = "mgb-owner-" + RUN
OUT = Path(os.environ["RUNNER_TEMP"]) / "owner"
RECEIPT = OUT / "lease.json"
DISK_GB = 45
KEY = Path(os.environ["RUNNER_TEMP"]) / "owner-key"


def api(method, path, body=None):
    req = Request(BASE + path, method=method,
                  data=json.dumps(body).encode() if body is not None else None,
                  headers={"Authorization": "Bearer " + os.environ["VAST_API_KEY"],
                           "Accept": "application/json", "Content-Type": "application/json"})
    with urlopen(req, timeout=18) as response:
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



# Resume an already running, time-limited campaign. No new instance creation.
rid=int(os.environ["EXPECTED"])
if rid not in (51951527936,51951530067):
    raise ValueError("not in campaign")
label = "mgb-owner-" + str(rid)
rows = our_instances(instances(),label)
if len(rows)!=1:
    print("OBS absent"); sys.exit(0)
row=rows[0]
contract=row["id"]
print("OBS",contract,row.get("actual_status"),row.get("gpu_util"),row.get("disk_usage"))
if row.get("actual_status")!="running":sys.exit(0)
subprocess.run(["ssh-keygen","-q","-t","ed25519","-N","","-f",str(KEY)],check=True)
api("POST",f"/instances/{contract}/ssh",{"ssh_key":KEY.with_suffix(".pub").read_text(encoding="ascii").strip()})
ssh = ssh_command(row)
for _ in range(10):
    if subprocess.run(ssh+["true"],stderr=subprocess.DEVNULL,timeout=12).returncode==0:
        break
    time.sleep(5)
else:
    raise RuntimeError("Guest not ready")
dest = "/root/" + label
def remote(body, **kwargs):
    return subprocess.run(ssh + ["if [ -d "+shlex.quote(dest)+" ]; then cd "+shlex.quote(dest)+" && "+body+"; else echo OBS waiting-for-controller; fi"],check=True,**kwargs)

remote(shlex.join(['bash','-c',"set -e\nprintf \"OBS \"\nfor f in cuda.zip frontier-cuda-debs.tar venv/bin/python inputs.zip models cache-trace cache-release owner-failed; do if [[ -e \"$f\" ]]; then printf \"%s \" \"$f\"; fi; done\necho\nif [[ -s trial.log ]]; then\n  grep -E '^OWNER_(START|PLAN|GROW|FULL|SUMMARY)' trial.log | tail -8 | cut -c1-210\n  if [[ -f owner-failed ]]; then\n    tail -16 trial.log\n    find test_results/owner cache-* -name '*.log' -type f -print0 2>/dev/null | xargs -0 -r grep -ihE \"error:|failed|error=|fatal|error #[0-9]|Exception|Traceback|RuntimeError|rejected|out of memory|missing\" | tail -15 | cut -c1-320\n  fi\nfi\nif [[ -d cache-release ]]; then find cache-* -name cmake-build.log -exec tail -1 {} \\; | head | cut -c1-170; fi\n\nif [[ -d test_results/owner ]]; then\n  for x in test_results/owner/shared-*/workers/native/attempt_0/0/stdout.log; do\n    [[ -s \"$x\" ]] || continue\n    echo \"OBS $x\"\n    grep -E '^runtime_depth_done=|^calibration_depth=|^production_runner_error=' \"$x\" | tail -4 | cut -c1-180\n  done\nfi\n\nif [[ -d test_results/owner ]]; then\n  find test_results/owner -type f -name '*.log' -printf \"OBS %P %s\\n\" | tail -8\n  tail -5 trial.log | cut -c1-240\n  nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader | sed 's/^/OBS /'\nfi"]),timeout=120)
