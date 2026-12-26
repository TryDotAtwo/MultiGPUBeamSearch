"""One owner login provisions a repository-specific GitHub Actions publisher.

Use a private cloud session controlled by the Hub account owner. No access
token, refresh token or device credential is printed or written to disk.
"""
from __future__ import annotations

import json
import os
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

from huggingface_hub import HfApi, constants

ROOT = "https://huggingface.co"
ACCOUNT = "TryDotAtwo"
REPO = f"{ACCOUNT}/MultiGPUBeamSearch"
DATASET = REPO + "-results"
REF = "refs/heads/codex/publish-owner-results"
FILE = ".github/workflows/publish-owner-results.yml"
ENDPOINT = f"{ROOT}/api/datasets/{DATASET}/settings/trusted-publishers"
POLICY = {
    "issuerUrl": "https://token.actions.githubusercontent.com",
    "claims": {
        name: {"kind": "eq", "value": value}
        for name, value in {
            "repository": REPO, "ref": REF, "event_name": "push",
            "workflow_ref": f"{REPO}/{FILE}@{REF}",
        }.items()
    },
    "permissions": ["repo.content.write"],
}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def provision(token):
    """Leave other repository grants intact, including a narrower read grant."""
    api = HfApi(endpoint=ROOT, token=token)
    if api.whoami()["name"] != ACCOUNT:
        raise SystemExit("The requested Hub account is not signed in. No changes made.")
    api.create_repo(DATASET, repo_type="dataset", private=False, exist_ok=True)
    info = api.dataset_info(DATASET)
    if info.id != DATASET or info.private or info.gated:
        raise SystemExit("Expected an ungated public dataset. Existing visibility left intact.")
    print("PUBLIC_DATASET", info.id, flush=True)
    opener = build_opener(NoRedirect())

    def request(method):
        payload = json.dumps(POLICY).encode() if method == "POST" else None
        req = Request(ENDPOINT, data=payload, method=method, headers={
            "Authorization": "Bearer " + token, "Content-Type": "application/json"})
        with opener.open(req, timeout=30) as response:
            if method == "GET":
                return json.load(response)

    def registered():
        rows = request("GET")
        if not isinstance(rows, list):
            raise SystemExit("Unexpected trusted publishers response")
        return any(row.get("issuerUrl") == POLICY["issuerUrl"] and
                   row.get("claims") == POLICY["claims"] and
                   row.get("permissions") == POLICY["permissions"] for row in rows)

    if not registered():
        request("POST")
        if not registered():
            raise SystemExit("Hub did not return the requested publisher")
    print("PUBLISHER_READY", DATASET, REF, FILE, flush=True)


def authorize():
    # Use the Hub's own device flow, keeping the account session in memory.
    from huggingface_hub.utils._oauth_device import poll_device_token, request_device_code
    device = request_device_code()
    link = device["verification_uri_complete"]
    parsed = urlparse(link)
    if parsed.scheme != "https" or parsed.netloc != "huggingface.co":
        raise SystemExit("Unexpected sign-in origin")
    print("OWNER_APPROVAL", link, device["user_code"], int(device["expires_in"]), flush=True)
    auth = poll_device_token(device)
    provision(auth["access_token"])


if __name__ == "__main__":
    if os.getenv("GITHUB_ACTIONS") or constants.ENDPOINT.rstrip("/") != ROOT:
        raise SystemExit("Run owner login only in a private session against the production Hub")
    if os.getenv("HF_DEBUG", "").lower() in {"1", "yes", "true", "on"}:
        raise SystemExit("Disable HTTP debugging before authorization")
    try:
        authorize()
    except Exception as exc:
        status = getattr(exc, "code", None) or getattr(getattr(exc, "response", None), "status_code", None)
        raise SystemExit(f"HF_AUTH_FAILURE {type(exc).__name__} HTTP {status or '-'}") from None
