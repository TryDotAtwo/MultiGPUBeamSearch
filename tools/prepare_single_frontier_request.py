"""Resolve explicit dispatch inputs or the single dated acceptance marker."""
import json
import math
import os
from pathlib import Path
import re
import subprocess
from urllib.request import Request, urlopen

REPOSITORY = "TryDotAtwo/MultiGPUBeamSearch"
BRANCH = "codex/single-frontier-vast-20261204-r4"
MARKER = ".github/vast/single-frontier-20261204-r4.json"


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def validate(values, source):
    budget = float(values["budget_usd"])
    rate = float(values["max_hourly_usd"])
    minutes = int(values["lease_minutes"])
    width = int(values.get("beam_width", 1048576))
    depth = int(values.get("depth", 14))
    timeout = int(values.get("search_timeout_seconds", 2700))
    large = str(values.get("large_beams", "8388608,4194304"))
    if not re.fullmatch(r"[0-9a-f]{40}", source):
        raise ValueError("source_sha must be a complete immutable commit")
    if not math.isfinite(budget) or not 0 < budget <= 10 or not math.isfinite(rate) or rate <= 0:
        raise ValueError("An explicit remaining budget up to USD 10 and hourly ceiling are required")
    if not 10 <= minutes <= 240 or not 8 <= depth <= 100 or not 60 <= timeout <= 7200:
        raise ValueError("Invalid lease, depth or individual-search time bound")
    if width < 65536 or width % 8 or not re.fullmatch(r"\d+(,\d+)*", large):
        raise ValueError("Invalid requested frontier geometry")
    candidates = [int(value) for value in large.split(",")]
    if candidates != sorted(set(candidates), reverse=True) or any(value < max(4194304, width + 8) or value % 8 for value in candidates):
        raise ValueError("Large widths must be descending, distinct, divisible by eight and at least 4M")
    return {"source_sha": source, "budget_usd": budget, "max_hourly_usd": rate,
            "lease_minutes": minutes, "beam_width": width, "depth": depth,
            "large_beams": large, "search_timeout_seconds": timeout}


def resolve():
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    if os.environ["GITHUB_REPOSITORY"] != REPOSITORY:
        return {"operation": "none"}
    if os.environ["GITHUB_EVENT_NAME"] == "workflow_dispatch":
        values = event["inputs"]
        operation = values["operation"]
        if operation not in ("quote", "acceptance"):
            raise ValueError("Unknown single-frontier operation")
        if operation == "acceptance" and os.environ["GITHUB_RUN_ATTEMPT"] != "1":
            raise ValueError("A retried workflow cannot acquire another lease")
        return dict(validate(values, os.environ["GITHUB_SHA"]), operation=operation)
    if os.environ["GITHUB_EVENT_NAME"] != "push" or os.environ["GITHUB_REF"] != "refs/heads/" + BRANCH:
        return {"operation": "none"}
    if os.environ["GITHUB_RUN_ATTEMPT"] != "1":
        raise ValueError("The dated push authorization is valid for the first attempt only")
    head = os.environ["GITHUB_SHA"]
    changes = git("diff-tree", "--no-commit-id", "--name-status", "-r", head).splitlines()
    if changes != ["A\t" + MARKER]:
        raise ValueError("Paid push must add only the dated marker, with no other source changes")
    values = json.loads(Path(MARKER).read_text())
    if values.get("source_sha") != git("rev-parse", head + "^"):
        raise ValueError("The marker must name its parent source commit")
    if values.get("operation") != "acceptance":
        raise ValueError("The marker must explicitly request acceptance")
    endpoint = (f"https://api.github.com/repos/{REPOSITORY}/actions/workflows/single-frontier-acceptance.yml/runs"
                f"?branch={BRANCH}&event=push&per_page=100")
    request = Request(endpoint, headers={"Authorization": "Bearer " + os.environ["GH_TOKEN"],
                                         "Accept": "application/vnd.github+json"})
    with urlopen(request, timeout=30) as response:
        runs = json.load(response)["workflow_runs"]
    if any(str(run["id"]) != os.environ["GITHUB_RUN_ID"] and run["head_sha"] == head for run in runs):
        raise ValueError("This authorization commit already has a workflow run")
    return dict(validate(values, values["source_sha"]), operation="acceptance")


if __name__ == "__main__":
    request = resolve()
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
        for name, value in request.items():
            output.write(f"{name}={value}\n")
    print(json.dumps(request, indent=2))
