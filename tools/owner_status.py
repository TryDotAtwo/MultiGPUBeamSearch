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
if rid not in (51959426836,51960647718,51961312513,):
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

remote(shlex.join(['bash','-c',"set -e\nif [[ -d relay ]]; then cd relay; echo OBS relay; fi\nif [[ ! -f trial.log ]]; then echo OBS staging; stat -c \"OBS %n %s %w %y\" cuda.zip src.zip 2>/dev/null || true\ndu -sBM cuda.zip source src.zip test_results inputs venv wheelhouse 2>/dev/null | tail -9 | sed 's/^/OBS /' || true\nps -C curl,apt-get,python3,python,nvcc,cc1plus -o comm,etimes,stat | sort | uniq -c | tail -10 | sed 's/^/OBS /' || true\nexit 0; fi\ngrep '^OWNER_' trial.log | tail -8 | cut -c1-230\nfor f in test_results/owner/reuse-*/workers/native/attempt_0/*/stderr.log; do\n if [[ -s \"$f\" ]]; then sed 's/^/OBS /' \"$f\" | tail -8; fi\ndone\nfor f in test_results/owner/reuse-*/workers/native/attempt_0/0/stdout.log; do\n if [[ -s \"$f\" ]]; then tail -14 \"$f\" | sed 's/^/OBS /'; fi\ndone\ndf -B1 . | tail -1 | sed 's/^/OBS /'\ncat /sys/fs/cgroup/memory.max 2>/dev/null | sed 's/^/OBS memory /'\nif [[ -f owner-failed ]]; then echo OBS waiting-retry; fi\nfor f in test_results/owner/reuse-*/workers/native/attempt_0/0/stdout.log; do\nif [[ -s \"$f\" ]]; then \n  grep -E '^RING_COUNT=|^GLOBAL_BEAM_WIDTH_EFFECTIVE=' \"$f\" | sed 's/^/OBS /'; fi; done\nnvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader | sed 's/^/OBS /'\ntail -4 trial.log | cut -c1-240\nif [[ -e owner-failed ]]; then tail -20 trial.log | cut -c1-240 | sed 's/^/OBS /'; fi\nfind cache-* -name cmake-build.log -exec tail -1 {} \\; | cut -c1-200 | sed 's/^/OBS /'\nfind test_results/owner -name stderr.log -size +0c -exec tail -5 {} \\; 2>/dev/null | cut -c1-200 | sed 's/^/OBS /' || true\nfind test_results/owner -name stdout.log -size +0c -exec tail -2 {} \\; 2>/dev/null | cut -c1-200 | tail -10 | sed 's/^/OBS /' || true\nif [[ -s test_results/owner/report.json ]]; then\npython3 - <<'PY'\nimport json\ndata=json.load(open(\"test_results/owner/report.json\"))\np=data.get(\"performance\")\nif p:\n print(\"OBS PAIR\",p[\"full_layer_speedup\"],[(s,p[s][\"median_full_layer_seconds\"],p[s][\"observed_peak_vram_bytes_by_device\"]) for s in (\"baseline\",\"proposed\")])\nfor x in data.get(\"modes\",[]):\n if \"measured\" in x: print(\"OBS FULL\",x[\"working_width\"],x[\"measured\"][\"full_layer_seconds\"])\nPY\nfi\nfind cache-* -type f -name stdout.log -size +0c -printf \"%T@ %p\\n\" 2>/dev/null | sort -n -r | head -3 | cut -f 2- -d ' ' | while read p; do grep -E '^(calibration_depth=|depth=|GLOBAL_BEAM_WIDTH_EFFECTIVE=|STREAM3_OWNER_TILED=)' \"$p\" | tail -1 | cut -c1-190 | sed 's/^/OBS progression /'; done\n\nif [[ -f owner-failed ]]; then find cache-* -name cmake-build.log -exec grep -i -m 4 'error:' {} \\;| cut -c1-190|sed 's/^/OBS /'; fi\nps -C curl,apt-get,python3,python,nvcc,cc1plus -o comm,etimes,stat |sort|uniq -c|tail -4|sed 's/^/OBS /' || true\n\nif [[ -d cache-release ]]; then\n  find cache-release -type f -name '*.log' -size +0c -printf '%T@ %f %s\\n'|sort -rn |head -6 |sed 's/^/OBS logs /'\n  find cache-release -type f -name stdout.log -size +0c -printf '%T@ %p\\n' |sort -rn |head -2|cut -d' ' -f2- |while read f; do grep -E '^runtime_depth_done|^depth=|^calibration_depth=|^completed_depths=|^component_|^last_final' \"$f\" | tail -2 | cut -c 1-160 | sed 's/^/OBS RANK /'; done\nfi"]),timeout=120)
