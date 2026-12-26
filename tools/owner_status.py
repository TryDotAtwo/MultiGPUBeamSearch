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
if not pid or file.stat().st_size>4300000000:sys.exit(0)
"""
body=inspect+"import hashlib, signal, concurrent.futures, subprocess, tempfile\nurl=sys.stdin.readline().rstrip()\nsize=4779571470\nbase=file.stat().st_size\ntmp=Path('cuda.fast')\nwith file.open('rb') as f, tmp.open('wb') as out:\n    left=base\n    while left:\n        part=f.read(min(1048576,left))\n        if not part: raise ValueError('prefix truncated')\n        out.write(part)\n        left-=len(part)\n    out.truncate(size)\ndef take(i):\n    lo=base+((size-base)*i)//12\n    hi=base+((size-base)*(i+1))//12\n    with tempfile.TemporaryFile() as buf:\n        cc=subprocess.run(['curl','-sf','--connect-timeout','15','--max-time','300','--range',f'{lo}-{hi-1}','--max-filesize',str(hi-lo),url],stdout=buf,timeout=310)\n        if cc.returncode or buf.tell()!=hi-lo:raise ValueError(('range',i,cc.returncode,buf.tell(),hi-lo))\n        buf.seek(0)\n        with tmp.open('r+b') as out:\n            out.seek(lo)\n            while part:=buf.read(1048576):out.write(part)\n        print('PART',i,hi-lo,flush=True)\ntry:\n    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:\n        list(pool.map(take,range(12)))\n    with tmp.open('rb') as f:\n        if hashlib.file_digest(f,'sha256').hexdigest()!='f12f6f456d52e0e97a244f61ddf1008826f6f28390842c44746fbc0308fef91c':raise ValueError('checksum mismatch')\n    pid=current()\n    if not pid or file.stat().st_size>4400000000:\n        print('ORIGINAL ALREADY FINISHING',pid);sys.exit(0)\n    os.truncate(tmp,size-65536)\n    tmp.replace(file)\n    os.kill(pid,signal.SIGTERM)\n    print(\"RESTORED verified prefix\",flush=True)\nfinally:\n    tmp.unlink(missing_ok=True)\n"
remote(shlex.join(["python3","-c",body]),input=cuda_bundle_url()+"\n",text=True,timeout=430)
