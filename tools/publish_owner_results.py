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


def public(path):
    with urlopen(ROOT + path, timeout=30) as response:
        return response.read()


def main():
    if os.getenv("GITHUB_REPOSITORY") != GITHUB or os.getenv("GITHUB_ACTIONS") != "true":
        raise SystemExit("Use the project workflow")
    ref = "refs/heads/codex/publish-owner-results"
    if (os.getenv("GITHUB_EVENT_NAME") != "push" or os.getenv("GITHUB_REF") != ref
            or os.getenv("GITHUB_WORKFLOW_REF") != f"{GITHUB}/.github/workflows/publish-owner-results.yml@{ref}"
            or os.getenv("HF_OIDC_RESOURCE") != "datasets/" + REPO or os.getenv("HF_TOKEN")):
        raise SystemExit("Expected the dedicated GitHub publisher and one dataset identity")
    sha = os.environ["GITHUB_SHA"]
    source = Path("test_results") / FOLDER
    folder = "measurements/" + FOLDER
    files = {}
    tables = {"routing": "partition", "layers": "layers", "capacity": "capacity",
              "wire": "wire", "frontiers": "frontiers", "matched": "matched",
              "retired": "retired", "selector": "selector"}
    for table in tables.values():
        name = table + ".jsonl"
        path = source / name
        if path.is_file():
            content = path.read_bytes()
            if not content or not all(isinstance(json.loads(line), dict) for line in content.splitlines()):
                raise ValueError(name)
            files[folder + "/" + name] = content
    if folder + "/partition.jsonl" not in files:
        raise ValueError("Missing partition measurements")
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
    if not any(row.rfilename == "README.md" for row in info.siblings or []):
        configs = "".join(
            f"- config_name: {config}\n  data_files: measurements/*/{table}.jsonl\n"
            for config, table in tables.items() if folder + "/" + table + ".jsonl" in files)
        files["README.md"] = (
            f"---\nconfigs:\n{configs}---\n# MultiGPUBeamSearch results\n\n"
            + f"[Project](https://github.com/{GITHUB}) · [Measurement notes](measurements/{FOLDER}/README.md)\n"
        ).encode()
    operations = [CommitOperationAdd(path_in_repo=path, path_or_fileobj=content)
                  for path, content in files.items()]
    result = api.create_commit(repo_id=REPO, repo_type="dataset", operations=operations,
        commit_message=f"Publish public routing results from {sha[:12]}", parent_commit=info.sha)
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
