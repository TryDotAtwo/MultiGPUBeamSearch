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
rid, contract = map(int, os.environ["EXPECTED"].split(":"))
if (rid,contract) not in [(51941519357,68107014),(51941835378,68107448)]:
    raise ValueError("not in campaign")
label = "mgb-owner-" + str(rid)
row = next((r for r in our_instances(instances(), label)
            if r["id"] == contract and r["actual_status"]=="running"),None)
if row is None:
    sys.exit(0)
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
    return subprocess.run(ssh + ["cd "+shlex.quote(dest)+" && "+body],check=True,**kwargs)
inspect = r"""
import os,sys,time
from pathlib import Path
file=Path('cuda.zip')
def current():
    if not file.exists(): return None
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if proc.joinpath('comm').read_text().strip()!='curl':continue
            if not proc.joinpath('cwd').samefile('.'):continue
            if any(fd.samefile(file) for fd in proc.joinpath("fd").iterdir() if fd.exists()):return int(proc.name)
        except OSError:pass
    return None
pid=current()
print("COPY",file.stat().st_size if file.exists() else "complete",pid,flush=True)
if not pid or file.stat().st_size>3800000000:sys.exit(0)
"""
state=remote(shlex.join(['python3','-c',inspect+'print("STAGING")']),capture_output=True,timeout=20)
print(state.stdout.decode().strip(),flush=True)
if b"STAGING" not in state.stdout:sys.exit(0)
tmp=TEMP/"offline.zip"
import hashlib
expected="f12f6f456d52e0e97a244f61ddf1008826f6f28390842c44746fbc0308fef91c"
with urlopen(cuda_bundle_url(),timeout=120) as response, tmp.open("wb") as out:
    import shutil
    shutil.copyfileobj(response,out,1024*1024)
with tmp.open("rb") as stream:
    if hashlib.file_digest(stream, "sha256").hexdigest()!=expected:raise ValueError("wrong input")
print("Hosted copy ready",flush=True)
try:
    with tmp.open("rb") as stream:
        remote("umask 077; cat > cuda.relay",stdin=stream,timeout=610)
    swap = """
import hashlib,signal
tmp=Path("cuda.relay")
with tmp.open("rb") as stream:
    if hashlib.file_digest(stream,'sha256').hexdigest()!='CONSTANT':raise ValueError("relay digest")
if current()!=pid or file.stat().st_size>3800000000:sys.exit(0)
# Publish a verified prefix. The existing workflow handles the last 64 KiB
# with its normal curl retry and then owns the rest of the lease as before.
os.truncate(tmp,tmp.stat().st_size-65536)
tmp.replace(file)
os.kill(pid,signal.SIGTERM)
print('RELAY verified prefix ready for automatic resume',flush=True)
""".replace('CONSTANT',expected)
    remote(shlex.join(["python3","-c",inspect+swap]),timeout=90)
finally:
    remote("python3 -c 'from pathlib import Path; Path(\"cuda.relay\").unlink(missing_ok=True)'",timeout=15)
