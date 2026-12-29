"""Upload only public measurement tables, directly from GitHub Actions."""
import hashlib
import json
import os
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import urlopen

from huggingface_hub import HfApi, CommitOperationAdd, get_token


GITHUB = "TryDotAtwo/MultiGPUBeamSearch"
REPO = "TryDotAtwo/MultiGPUBeamSearch-results"
ROOT = "https://huggingface.co"
FOLDER = "owner-exchange-20261226"
SESSION = "owner-reuse-20261229"


def public(path):
    with urlopen(ROOT + path, timeout=30) as response:
        return response.read()


def add_configs(existing, configs):
    """Append new measurement configs without replacing existing card metadata."""
    import yaml

    if existing is None:
        body = (f"# MultiGPUBeamSearch results\n\n[Project](https://github.com/{GITHUB}) · "
                f"[Measurement notes](measurements/{FOLDER}/README.md)\n")
        meta = {"configs": []}
    else:
        prefix, sep, rest = existing.decode().partition("---\n")
        front, end, body = rest.partition("---\n")
        if prefix or not sep or not end:
            raise ValueError("Missing dataset card front matter")
        meta = yaml.safe_load(front)
    entries = meta["configs"]
    current = {row["config_name"]: row["data_files"] for row in entries}
    for name, pattern in configs.items():
        if name in current:
            if current[name] != pattern:
                raise ValueError("Existing dataset config has different files")
        else:
            entries.append(dict(config_name=name, data_files=pattern))
    if existing is not None and len(entries) == len(current):
        return existing
    return ("---\n" + yaml.safe_dump(meta, sort_keys=False, allow_unicode=True)
            + "---\n" + body).encode()


def main():
    if os.getenv("GITHUB_REPOSITORY") != GITHUB or os.getenv("GITHUB_ACTIONS") != "true":
        raise SystemExit("Use the project workflow")
    ref = "refs/heads/codex/publish-owner-results"
    if (os.getenv("GITHUB_EVENT_NAME") != "push" or os.getenv("GITHUB_REF") != ref
            or os.getenv("GITHUB_WORKFLOW_REF") != f"{GITHUB}/.github/workflows/publish-owner-results.yml@{ref}"
            or os.getenv("HF_OIDC_RESOURCE") != "datasets/" + REPO or os.getenv("HF_TOKEN")):
        raise SystemExit("Expected the dedicated GitHub publisher and one dataset identity")
    sha = os.environ["GITHUB_SHA"]
    collection = os.getenv("BEAM_PUBLIC_COLLECTION", FOLDER)
    source = Path("test_results") / collection
    folder = "measurements/" + collection
    files = {}
    tables = {"routing": "partition", "layers": "layers", "capacity": "capacity",
              "wire": "wire", "frontiers": "frontiers", "matched": "matched",
              "retired": "retired", "selector": "selector", "reference": "reference",
              "projection": "projection", "hash": "hash", "working": "working",
              "kernels": "kernels", "categorical": "categorical", "merge": "merge",
              "cls": "cls", "boundary": "boundary", "ordinary": "ordinary",
              "staging": "staging", "lifetime": "lifetime", "eager": "eager",
              "envelope": "envelope", "envelope_timings": "envelope_timings",
              "history_transfer": "history_transfer", "layer_admission": "layer_admission",
              "inference_reuse": "inference_reuse", "native_admission": "native_admission"}
    required = {"partition"}
    if collection == SESSION:
        # This run does not regenerate the earlier routing measurements.
        required = {"worker_reuse", "direct_projection", "slot_admission",
                    "auto_full_layers", "rotation_replay"}
        tables = {name: name for name in sorted(required)}
    elif collection == "owner-frontier-20261229":
        required = {"worker_reuse", "auto_full_layers", "rotation_replay", "frontier_storage", "frontier_ancestry", "frontier_placement", "worker_retention"}
        tables = {name: name for name in sorted(required)}
    elif collection == "owner-solutions-20261229":
        required = {"worker_reuse", "rotation_replay", "solution_capture", "arena_checks", "solution_paths", "public_collection"}
        tables = {name: name for name in sorted(required)}
    elif collection == "owner-ordinal-20261229":
        required = {"worker_reuse", "worker_retention", "ordinal_decisions", "arena_checks",
                    "rotation_replay", "ordinal_cycle", "auto_full_layers", "ordinal_sizing",
                    "frontier_ancestry", "ordinal_storage", "ordinal_full_layers"}
        tables = {name: name for name in sorted(required)}
    elif collection != FOLDER:
        raise ValueError("unknown public collection")
    for table in tables.values():
        name = table + ".jsonl"
        path = source / name
        if path.is_file():
            content = path.read_bytes()
            if not content or not all(isinstance(json.loads(line), dict) for line in content.splitlines()):
                raise ValueError(name)
            files[folder + "/" + name] = content
    if any(f"{folder}/{table}.jsonl" not in files for table in required):
        raise ValueError("Missing public measurements")
    if (source / "README.md").is_file():
        files[folder + "/README.md"] = (source / "README.md").read_text().replace(
            "../../docs/", f"https://github.com/{GITHUB}/blob/{sha}/docs/").replace(
            "../../tools/", f"https://github.com/{GITHUB}/blob/{sha}/tools/").replace(
            "../../.github/", f"https://github.com/{GITHUB}/blob/{sha}/.github/").encode()
    # Owner setup creates the dataset once. This job can only update its content.
    token = get_token()
    if not token:
        raise SystemExit("The Hub did not issue a dataset token. Check the trusted publisher.")
    api = HfApi(endpoint=ROOT, token=token)
    info = api.dataset_info(REPO, token=False)
    if info.private or info.gated or info.id != REPO:
        raise RuntimeError("Expected the public project dataset")
    configs = {config: f"measurements/*/{name}.jsonl" for config, name in tables.items()
               if f"{folder}/{name}.jsonl" in files}
    has_card = any(row.rfilename == "README.md" for row in info.siblings or [])
    existing = public(f"/datasets/{REPO}/resolve/{info.sha}/README.md") if has_card else None
    card = add_configs(existing, configs)
    if existing != card:
        files["README.md"] = card
    operations = [CommitOperationAdd(path_in_repo=path, path_or_fileobj=content)
                  for path, content in files.items()]
    result = api.create_commit(repo_id=REPO, repo_type="dataset", operations=operations,
        commit_message=f"Publish public beam results from {sha[:12]}", parent_commit=info.sha)
    rev = result.oid
    for path, content in files.items():
        for delay in (0, 2, 5, 10):
            time.sleep(delay)
            try:
                if public(f"/datasets/{REPO}/resolve/{rev}/{path}") == content:
                    print(path, len(content), hashlib.sha256(content).hexdigest())
                    break
            except HTTPError as exc:
                if exc.code != 404:
                    raise
        else:
            raise RuntimeError(f"Anonymous verification failed for {path}")
    print(f"https://huggingface.co/datasets/{REPO}/tree/{rev}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        status = getattr(error, "code", None) or getattr(getattr(error, "response", None), "status_code", None)
        raise SystemExit(f"PUBLISH_FAILURE {type(error).__name__} HTTP {status or '-'}") from None
