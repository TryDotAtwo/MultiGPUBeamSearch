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

from owner_session import AdmissionClosed, Lease, serve, state_change
from owner_retention import Cost

# Source already delivered by the initial git archive. Each later checkout
# uses the same path set, including the current benchmark and native helper.
PATHS = ("CMakeLists.txt", "cmake", "third_party", "src", "cuda", "tests",
         "tools", "integrations", "native", "rust", "Cargo.toml", "Cargo.lock")


def delta(previous, next_revision, *, timeout=None):
    for rev in (previous, next_revision):
        if not re.fullmatch("[a-f0-9]{40}", rev):
            raise ValueError("Need immutable source revisions")
    return subprocess.check_output(["git", "diff", "--binary", "--full-index", "--no-renames",
                                   previous, next_revision, "--", *PATHS], timeout=timeout)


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


def deploy(ssh, checkout, dest, patch, timeout):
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
                transfer_seconds=source_seconds, transfer_usd=record["source_transfer_usd"],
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


def _owner_lease(record, exit_seconds):
    """Keep both the controller's quote contingency and its teardown window."""
    base = record["noncompute_allowance_usd"]
    rate = max(record["actual_hourly_usd"], record.get("stopped_hourly") or 0)
    end = record["session_deadline_unix"]
    start = record["create_unix"]
    # The controller's quote binds (term + contingency) at the offer
    # rate. Preserve that extra time at the live rate without copying
    # its policy constant. Older clocks may have no separate quote.
    if record.get("hourly_usd") and "quoted_bound_usd" in record:
        quoted = (record["quoted_bound_usd"] - base) * 3600 / record["hourly_usd"]
        contingency = max(0, quoted - record.get("session_seconds", end - start))
    else:
        contingency = 0
    return Lease(start, end - exit_seconds, record["budget_usd"], base, rate,
                 exit_seconds=exit_seconds + contingency, evidence_usd=record["transfer_up_per_gb"])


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
    lease = _owner_lease(record, ctrl.EXIT_SECONDS)
    plan = record["plan"]
    last = 0
    restarting = False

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
        nonlocal restarting
        row = current()
        state_change(ctrl.api, row["id"], state)
        restarting = state == "running"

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
        nonlocal revision, working, plan, restarting
        # The linked source must be the current project preview or delivery
        # head. Neither GitHub credentials nor the Git database go to Vast.
        source = request["source_sha"]
        if not re.fullmatch("[a-f0-9]{40}", source):
            raise ValueError("invalid source SHA")
        work = request["work_seconds"]

        def window(fee=0, transfer=0):
            left = lease.setup_window(time.time(), work, transfer_usd=fee) - transfer
            if left <= 0:
                raise AdmissionClosed("no preparation window before the reserved work and exit")
            return left

        patch = b""
        if source != revision:
            repo = f"https://github.com/{ctrl.REPOSITORY}.git"
            refs = subprocess.check_output(["git", "ls-remote", repo,
                        "refs/heads/codex/owner-chunk-preview", "refs/heads/codex/stable-owner-bounded-exchange"],
                        text=True, timeout=min(ctrl.API_SECONDS, window())).splitlines()
            if not any(line.split()[0] == source for line in refs):
                raise ValueError("unexpected source revision")
            subprocess.run(["git", "fetch", "--no-tags", "--depth=1", repo, source],
                           timeout=min(ctrl.API_SECONDS, window()), check=True)
            patch = delta(revision, source, timeout=window())
        name = f"{ctrl.RUN}-{last}"
        # Price actual bytes before connecting. An unchanged checkout
        # does not require a copy, even after a large previous transfer.
        fee = len(patch) * record["transfer_down_per_gb"] / 1e9
        transfer = plan.get("transfer_seconds", plan["attach"]["seconds"]) if patch else 0
        connection_window = window(fee, transfer)
        started = time.monotonic()
        # connect rechecks the *original full term* quote. Additional
        # charges shorten the live budget clock above, not that quote.
        ssh, rate = ctrl.connect(record["instance_id"], started + connection_window,
                                 record["noncompute_allowance_usd"], attached=True)
        if rate > lease.rate:
            raise AdmissionClosed("live rate exceeds the original lease")
        connected = time.monotonic() - started
        # A restart queue is not a measurement of ordinary attachment.
        connection = plan.get("connection_seconds", 0) if restarting else connected
        restarting = False
        timeout = window(fee) if patch else 0
        lease.reserved += lease.evidence_usd + fee
        record["reserved_with_links_usd"] = lease.reserved
        t = time.monotonic()
        working, n = deploy(ssh, working, root + "/checkout-" + name, patch, timeout)
        elapsed = time.monotonic() - t if patch else 0
        revision = source
        now = time.time()
        remaining = lease.remaining(now)
        if remaining < work:
            raise AdmissionClosed("staging exhausted the work window")
        report = observe(ctrl, ssh, root, working, ctrl.OUT / name, name, source, request["args"],
                         now + remaining + ctrl.EXIT_SECONDS)
        key, build = observed_build(ctrl.OUT / name / "report.json")
        if key and build > 0:
            record.update(build_key=key, build_seconds=build)
            sample = dict(build_seconds=build, build_usd=build * record["actual_hourly_usd"] / 3600)
            history.append(dict(environment=record["environment"], regime=record["regime"],
                                build_key=key, build=sample))
        report.update(delta_bytes=n, delta_seconds=elapsed, connection_seconds=connected)
        record.setdefault("linked", []).append(report)
        ctrl.save(record)
        plan = dict(plan, finished=not request.get("continue", False), resident_build=None,
                    work_seconds=report["wall_seconds"], connection_seconds=connection,
                    transfer_seconds=elapsed, transfer_usd=fee,
                    attach=vars(Cost.activation(queue=0, transfer=elapsed,
                        setup=connection, build=0, warmup=0, hourly=lease.rate,
                        transfer_usd=fee)))
        return plan

    def release():
        # Each receipt owns its new measurements only. Reimporting the
        # parent history through every descendant would multiply its weight.
        record["exposures"] = history[offset:]
        ctrl.cleanup(record)

    serve(lease, history, plan, idle_since=idle, poll=poll, execute=execute, change=change,
          release=release, emit=output)
