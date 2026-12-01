"""Read and price candidate hosts for the permutation CUDA acceptance."""
import datetime
import json
import math
import os
import urllib.error
import urllib.request

API = "https://console.vast.ai/api/v0"
DISK_GB = 40
MAX_CAMPAIGN_HOURS = 1
DOWNLOAD_GB = 10
UPLOAD_GB = 1


def api(method, path, payload=None):
    key = os.environ.get("VAST_API_KEY")
    if not key:
        raise SystemExit("The Vast Actions secret is missing")
    req = urllib.request.Request(
        f"{API}{path}", method=method,
        headers={
            "Authorization": f"Bearer {key}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        },
        data=json.dumps(payload).encode() if payload is not None else None,
    )
    with urllib.request.urlopen(req, timeout=20) as response:
        return json.load(response)


def offers():
    rows = api("POST", "/bundles/", {
        "gpu_name": {"in": ["RTX_3060", "RTX 3060"]},
        "num_gpus": {"eq": 2},
        "rentable": {"eq": True},
        "rented": {"eq": False},
        "type": "ondemand",
        "allocated_storage": DISK_GB,
        "limit": 100,
        "order": [["dph_total", "asc"]],
    })["offers"]
    money = ("dph_total", "inet_down_cost", "inet_up_cost")
    fields = ("id", "gpu_name", "num_gpus", *money, "storage_cost",
              "storage_total_cost", "cpu_cores_effective", "cpu_ram",
              "cuda_max_good", "disk_space", "reliability", "end_date",
              "duration", "verified", "verification", "gpu_ram")
    quotes = []
    for row in rows:
        if (
            row.get("gpu_name", "").replace("_", " ").lower() != "rtx 3060"
            or row.get("num_gpus") != 2
            or row.get("rentable") is not True or row.get("rented") is True
            or not all(type(row.get(k)) in (int, float) and math.isfinite(row[k])
                       and row[k] >= 0 for k in money)
            or row["dph_total"] <= 0
        ):
            continue
        quote = {k: row.get(k) for k in fields}
        quote["budget_estimate_dollars"] = round(
            MAX_CAMPAIGN_HOURS * row["dph_total"]
            + DOWNLOAD_GB * row["inet_down_cost"] + UPLOAD_GB * row["inet_up_cost"], 4
        )
        quotes.append(quote)
    return sorted(quotes, key=lambda row: row["budget_estimate_dollars"])


def main():
    try:
        rows = offers()
    except urllib.error.HTTPError as error:
        raise SystemExit(f"Vast offer query failed with HTTP {error.code}") from None
    print(json.dumps({
        "checked_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "storage_gb": DISK_GB,
        "planning_download_gb": DOWNLOAD_GB,
        "planning_upload_gb": UPLOAD_GB,
        "rentable_dual_rtx_3060_count": len(rows),
        "verified_dual_rtx_3060_count": sum(
            row["verified"] is True or row["verification"] == "verified" for row in rows
        ),
        "offers": rows[:15],
    }, indent=2))


if __name__ == "__main__":
    main()
