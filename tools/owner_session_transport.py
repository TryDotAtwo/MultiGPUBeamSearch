"""GitHub-hosted control of sequential observations on one live worker."""
from __future__ import annotations
import json
import math
import os
import re
import shlex
import subprocess
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from urllib.parse import quote

from owner_session import Lease, serve, state_change
from owner_retention import Cost

# Source already delivered by the initial git archive. Each later checkout
# uses the same path set, including the current benchmark and native helper.
PATHS = ("CMakeLists.txt", "cmake", "third_party", "src", "cuda", "tests",
         "tools", "integrations", "native", "rust", "Cargo.toml", "Cargo.lock")


def delta(previous, next_revision):
    for rev in (previous, next_revision):
        if not re.fullmatch("[a-f0-9]{40}", rev):
            raise ValueError("Need immutable source revisions")
    return subprocess.check_output(["git", "diff", "--binary", "--full-index", "--no-renames",
                                   previous, next_revision, "--", *PATHS])


# Keep the previous checkout for comparison and recovery. Never modify the
# cached executable or carry over an output tree.
APPLY = r"""
set -eu
old=$1
target=$2
test ! -e "$target"
cp -a "$old" "$target"
cd "$target"
if [ "$3" != 0 ]; then git apply --binary --whitespace=nowarn -; fi
"""


def deploy(ssh, previous, checkout, source, dest, timeout, allow):
    patch = delta(previous, source)
    allow(len(patch))
    if not patch:
        return checkout, 0
    command = shlex.join(["bash", "-c", APPLY, "--", checkout, dest, str(len(patch))])
    subprocess.run(ssh + [command], input=patch, timeout=timeout, check=True)
    return dest, len(patch)


def update_request(repo, branch, owner, *, timeout):
    url = f"https://api.github.com/repos/{repo}/contents/.github/beam-session.json?ref={quote(branch, safe='')}"
    req = Request(url, headers={"Authorization": "Bearer " + os.environ["GH_TOKEN"],
                                "Accept": "application/vnd.github.raw+json"})
    try:
        with urlopen(req, timeout=timeout) as response:
            data = json.load(response)
    except HTTPError as e:
        if e.code == 404:
            return None
        raise
    return data if str(data.get("owner")) == str(owner) else None

def next_packet(data, last):
    """A ready list survives several commits during a long build or search.

    The run owner is checked by update_request. A one-off command can
    replace the remaining requests, including to finish a series early.
    """
    if not data:
        return None
    if "requests" not in data:
        return data if int(data.get("sequence", 0)) > last else None
    items = data["requests"]
    if not isinstance(items, list) or set(data) != {"owner", "requests"}:
        raise ValueError("ambiguous queue or owner")
    previous = 0
    result = None
    for i, row in enumerate(items):
        if not isinstance(row, dict) or any(k in row for k in ("owner", "requests", "finish", "ready_not_before")):
            raise ValueError("only ready jobs can be queued")
        seq = row.get("sequence")
        if type(seq) is not int or seq <= previous:
            raise ValueError("expected increasing request numbers")
        if i + 1 < len(items) and row.get("continue") is not True:
            raise ValueError("queued work after a terminal job")
        if result is None and seq > last:
            result = row
        previous = seq
    return result


def observed_build(report):
    """The runner's immutable key is also checked again by the workspace."""
    if not report.is_file():
        return None, 0
    data = json.loads(report.read_text())
    key = data.get("build_key")
    if not isinstance(key, str) or not re.fullmatch("[a-f0-9]{64}", key):
        return None, 0
    stages = data.get("cmake_seconds") or {}
    values = list(stages.values())
    if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in values):
        return None, 0
    return key, sum(values)


def plan_for(record, history, source_seconds, setup_seconds):
    """Only prospective costs. Equivalent warm-ups cancel in both arms."""
    rate = record["actual_hourly_usd"]
    scope = dict(environment=record["environment"], regime=record["regime"])
    # The setup clock already spans both uploads. Charge each byte
    # tariff once and validate the two quotes independently.
    attach = Cost.activation(queue=0, transfer=source_seconds, setup=0, build=0, warmup=0,
                             hourly=rate, transfer_usd=record["source_transfer_usd"])
    setup = Cost.activation(queue=0, transfer=0, setup=setup_seconds, build=0, warmup=0,
                            hourly=rate, transfer_usd=record["dependency_transfer_usd"])
    measured = Cost(setup.seconds, setup.usd + record["source_transfer_usd"])
    build = record.get("build_seconds", 0)
    history.append(dict(**scope, build_key=record.get("build_key"),
                        cold=dict(setup_seconds=measured.seconds, setup_usd=measured.usd,
                                  build_seconds=build, build_usd=build * rate / 3600)))
    return dict(**scope, attach=dict(seconds=attach.seconds, usd=attach.usd),
                work_seconds=record["next_work_seconds"], finished=not record["continuation"],
                stopped_hourly=record.get("stopped_hourly"), restore=record.get("restore"))


def _through_next_request(row, requested):
    """Complete a released worker's last exposure once, in the imported copy."""
    exposures = list(row["exposures"])
    if not exposures:
        return exposures
    last = exposures[-1]
    observed = last.get("observed_until")
    if observed is None or last.get("next_seconds") is not None:
        # Explicit finish can follow setup or a linked job without a hold.
        return exposures
    # serve records the release timestamp in its decision, even after
    # linked observations. idle_since on the receipt is the FIRST idle.
    decisions = row.get("decisions") or ()
    if decisions and decisions[-1]["action"] == "release" and "until" in decisions[-1]:
        start = decisions[-1]["until"] - observed
    elif not row.get("linked") and "idle_since" in row:
        start = row["idle_since"]
    else:
        # Without an origin, retain only the actual censored observation.
        return exposures
    if start + observed <= row["cleanup_unix"] <= requested:
        delay = requested - start
        exposures[-1] = dict(last, observed_until=delay, next_seconds=delay)
    return exposures


def previous_gaps(rows, current):
    timeline = sorted([r for r in rows if r.get("environment") == current["environment"] and
        r.get("regime") == current["regime"] and r.get("cleanup") == "verified_absent"
        and r.get("cleanup_unix", float("inf")) <= current["create_unix"]],
        key=lambda r: r["cleanup_unix"])
    result = []
    timeline = list({a.get("run_id", a["cleanup_unix"]): a for a in timeline}.values())
    for a, b in zip(timeline, timeline[1:]+[current]):
        if "exposures" in a:
            result.extend(_through_next_request(a, b["create_unix"]))
            continue
        gap = b["create_unix"] - a["cleanup_unix"]
        if gap >= 0:
            result.append(dict(environment=a["environment"], regime=a["regime"],
                               next_seconds=gap, observed_until=gap))
    return result


# A durable worker is owned by the provisioning run until explicit close or
# until its ORIGINAL deadline. Followups cannot buy, relabel or extend it.
ACTIVATION = r"""
set -euo pipefail
cd "$1"
export PATH="$PWD/venv/bin:/usr/local/cuda-12.8/bin:$PATH"
export CUDA_HOME=/usr/local/cuda-12.8 CUDACXX=/usr/local/cuda-12.8/bin/nvcc
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CMAKE_BUILD_PARALLEL_LEVEL=4
export NCCL_SOCKET_IFNAME=lo NCCL_DEBUG=WARN
src="$2"; attempt="$3"; sha="$4"
shift 4
result="$PWD/observations/$attempt"
rc=0
python "$src/tools/owner_workspace.py" "$PWD" "$src" "$attempt" "$sha" "$@" || rc=$?
test -e "$result/execution.log" || exit 1
tail -n 80 "$result/execution.log"
if [[ $rc != 0 ]]; then
  mkdir -p "$result/test_results/diagnostic"
  find "$result/cache-release" "$result/test_results/owner" -type f -name '*.log' -print0 2>/dev/null |
    xargs -0 -r tail -n 32 >"$result/test_results/diagnostic/tail.log" || true
fi
exit $rc
"""



def observe(ctrl, ssh, root, checkout, out, name, source, args, end):
    if not re.fullmatch("[0-9]+(-[0-9]+)?", name) or not re.fullmatch("[a-f0-9]{40}", source):
        raise ValueError("invalid trial identity")
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        raise ValueError("invalid trial arguments")
    if any(a.startswith("--search-timeout") or a.startswith("--runner") for a in args):
        raise ValueError("the sponsor owns the deadline and the worker owns build reuse")
    remaining = end - time.time() - ctrl.EXIT_SECONDS
    if remaining <= 0:
        raise TimeoutError("No remaining evidence window")
    cmd = shlex.join(["bash", "-s", "--", root, checkout, name, source, *args,
                      "--search-timeout", os.environ["SEARCH_TIMEOUT_SECONDS"]])
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with (out / "remote.log").open("a", encoding="utf-8") as log:
        result = subprocess.run(ssh + [cmd], input=ACTIVATION, text=True,
                                stdout=log, stderr=subprocess.STDOUT, timeout=remaining)
    ctrl.collect(ssh, root + "/observations/" + name, output=out)
    return dict(attempt=name, source_sha=source, remote_exit_code=result.returncode,
                wall_seconds=time.monotonic()-started, evidence_uploaded_to_runner=True,
                status="failed" if result.returncode else "passed")


def evidence_from_owner(ctrl, record):
    rows = []
    for key in json.loads(os.environ.get("COMPATIBLE_RECEIPTS", "[]")):
        old = ctrl.delivery_lease(key)
        # Legacy single-job receipts lack a bundle key. Check the actual
        # input in the corresponding immutable project controller instead.
        if "environment" not in old:
            rev = old.get("source_sha", "")
            if not re.fullmatch("[0-9a-f]{40}", rev):
                continue
            path = f"https://raw.githubusercontent.com/{ctrl.REPOSITORY}/{rev}/tools/owner_vast.py"
            with urlopen(path, timeout=ctrl.API_SECONDS) as conn:
                src = conn.read().decode("utf-8")
            if (f'CUDA_HASH = "{ctrl.CUDA_HASH}"' not in src or
                    old.get("gpu") != record.get("gpu") or not old.get("evidence_uploaded_to_runner")):
                continue
            old.update(environment=record["environment"], regime=record["regime"])
        rows.append(old)
    return previous_gaps(rows, record)


def run_series(ctrl, record):
    """The original runner remains alive and owns cleanup through all CI jobs."""
    if not record.get("session_ready") or str(record["run_id"]) != ctrl.RUN:
        raise ValueError("no workspace from this run")
    if record["source_sha"] != os.environ["GITHUB_SHA"] or record["label"] != ctrl.LABEL:
        raise ValueError("stale lease or checkout")
    root = "/root/" + ctrl.LABEL
    working = root + "/source"
    revision = record["source_sha"]
    idle = record["idle_since"]
    history = record.pop("prior_exposures", []) + record["exposures"]
    offset = len(history) - len(record["exposures"])
    lease = Lease(record["create_unix"], record["session_deadline_unix"] - ctrl.EXIT_SECONDS,
                  record["budget_usd"], record["noncompute_allowance_usd"],
                  max(record["actual_hourly_usd"], record.get("stopped_hourly") or 0))
    plan = record["plan"]
    last = 0

    def current():
        rows = ctrl.owned()
        if len(rows) != 1 or rows[0]["id"] != record["instance_id"]:
            raise RuntimeError("the original worker was lost")
        return rows[0]

    def output(row):
        record.setdefault("decisions", []).append(row)
        ctrl.save(record)
        print("OWNER_DISPOSITION", json.dumps(row), flush=True)

    def change(state):
        row = current()
        state_change(ctrl.api, row["id"], state)

    def poll():
        nonlocal last
        row = current()
        packet = update_request(ctrl.REPOSITORY, os.environ["GITHUB_REF_NAME"], ctrl.RUN,
                                timeout=ctrl.API_SECONDS)
        spacing = ctrl.POLL_SECONDS
        if ctrl.number(row.get("dph_total")) > lease.rate:
            return None, dict(plan, finished=True), spacing
        packet = next_packet(packet, last)
        if not packet:
            return None, None, spacing
        last = int(packet["sequence"])
        if packet.get("finish") is True:
            return None, dict(plan, finished=True), spacing
        if "ready_not_before" in packet:
            key = packet.get("build_key")
            queued = dict(plan, ready_not_before=float(packet["ready_not_before"]),
                          resident_build=key if key and key == record.get("build_key") else None)
            return None, queued, spacing
        return packet, None, spacing

    def execute(request, seconds):
        nonlocal revision, working, plan
        # The linked source must be the current project preview or delivery
        # head. Neither GitHub credentials nor the Git database go to Vast.
        source = request["source_sha"]
        if not re.fullmatch("[a-f0-9]{40}", source):
            raise ValueError("invalid source SHA")
        if source != revision:
            repo = f"https://github.com/{ctrl.REPOSITORY}.git"
            refs = subprocess.check_output(["git", "ls-remote", repo,
                        "refs/heads/codex/owner-chunk-preview", "refs/heads/codex/stable-owner-bounded-exchange"],
                        text=True, timeout=ctrl.API_SECONDS).splitlines()
            if not any(line.split()[0] == source for line in refs):
                raise ValueError("unexpected source revision")
            subprocess.run(["git", "fetch", "--no-tags", "--depth=1", repo, source],
                           timeout=ctrl.API_SECONDS, check=True)
        name = f"{ctrl.RUN}-{last}"
        now = time.time()
        end = min(lease.end, now + lease.remaining(now))
        connection_window = end - now - request["work_seconds"]
        if connection_window <= 0:
            raise TimeoutError("no queue time left")
        if record.get("restore"):
            queue_limits = [entry["seconds"] for readings in record["restore"].values()
                            for entry in readings]
            if queue_limits:
                connection_window = min(connection_window, max(queue_limits))
        ssh, _ = ctrl.connect(record["instance_id"], time.monotonic() + connection_window,
                              lease.reserved, attached=True)
        def allow(n):
            # The quote covers the first evidence archive. Account for
            # another complete evidence allowance before each extra call.
            extra = n * record["transfer_down_per_gb"] / 1e9 + record["transfer_up_per_gb"]
            if lease.remaining(time.time()) - 3600 * extra / lease.rate < request["work_seconds"]:
                raise RuntimeError("delta exceeds remaining allocation")
            lease.reserved += extra
            record["reserved_with_links_usd"] = lease.reserved
        t = time.monotonic()
        working, n = deploy(ssh, revision, working, source, root + "/checkout-" + name,
                            lease.remaining(time.time()), allow)
        elapsed = time.monotonic() - t
        revision = source
        now = time.time()
        report = observe(ctrl, ssh, root, working, ctrl.OUT / name, name, source, request["args"],
                         now + lease.remaining(now) + ctrl.EXIT_SECONDS)
        key, build = observed_build(ctrl.OUT / name / "report.json")
        if key and build > 0:
            record.update(build_key=key, build_seconds=build)
            sample = dict(build_seconds=build, build_usd=build * record["actual_hourly_usd"] / 3600)
            history.append(dict(environment=record["environment"], regime=record["regime"],
                                build_key=key, build=sample))
        report.update(delta_bytes=n, delta_seconds=elapsed)
        record.setdefault("linked", []).append(report)
        ctrl.save(record)
        plan = dict(plan, finished=not request.get("continue", False), resident_build=None,
                    work_seconds=report["wall_seconds"],
                    attach=vars(Cost.activation(queue=0, transfer=elapsed,
                        setup=0, build=0, warmup=0, hourly=lease.rate,
                        transfer_usd=n * record["transfer_down_per_gb"] / 1e9)))
        return plan

    def release():
        # Each receipt owns its new measurements only. Reimporting the
        # parent history through every descendant would multiply its weight.
        record["exposures"] = history[offset:]
        ctrl.cleanup(record)

    serve(lease, history, plan, idle_since=idle, poll=poll, execute=execute, change=change,
          release=release, emit=output)
