"""Upload only public measurement tables, directly from GitHub Actions."""
import hashlib
import json
import os
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import urlopen

from huggingface_hub import HfApi, CommitOperationAdd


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
    if not os.getenv("HF_TOKEN"):
        raise SystemExit("GitHub Actions has no HF publishing credential")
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
            "../../docs/", f"https://github.com/{GITHUB}/blob/{sha}/docs/").encode()
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(REPO, repo_type="dataset", private=False, exist_ok=True)
    info = api.dataset_info(REPO, token=False)
    if info.private or info.id.lower() != REPO.lower():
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
    main()
