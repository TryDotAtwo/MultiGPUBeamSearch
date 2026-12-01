"""Focused lifecycle check for the one-instance placement campaign."""

import contextlib
from decimal import Decimal
import io
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import vast_permutation_campaign as campaign


class CampaignTest(unittest.TestCase):
    def test_lost_create_response_and_failed_search_clean_up_only_the_new_instance(self):
        label = campaign.campaign_label(1234, 1)
        old = {"id": 40, "label": "unrelated-existing-lease"}
        new = {"id": 41, "label": label}
        rows = {40: old}
        calls = []

        def api(method, path, payload=None):
            calls.append((method, path))
            if (method, path) == ("PUT", "/asks/12/"):
                self.assertEqual(payload["label"], label)
                rows[41] = new
                raise URLError("response lost after create")
            if (method, path) == ("GET", "/instances/"):
                return {"instances": list(rows.values())}
            if (method, path) == ("GET", "/instances/41/"):
                if 41 not in rows:
                    return {"instances": None}
                return {"instances": rows[41]}
            if (method, path) == ("DELETE", "/instances/41/"):
                del rows[41]
                return {"success": True}
            self.fail(f"unexpected provider call {method} {path}")

        quote = {"id": 12, "dph_total": 0.13, "inet_down_cost": 0.01, "inet_up_cost": 0.01,
                 "budget_estimate_dollars": 0.24, "disk_space": 100,
                 "duration": 7200, "cuda_max_good": 13.2}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.tar.gz"
            source.write_bytes(b"campaign input")
            args = SimpleNamespace(offer="12", max_rate=Decimal("0.15"), source=source,
                                   deadline_epoch=None, result_dir=root, image=campaign.DEFAULT_IMAGE)
            with (
                patch.dict(os.environ, {"GITHUB_SHA": "a" * 40}),
                patch.object(campaign, "api", side_effect=api),
                patch.object(campaign, "offers", return_value=[quote]),
                patch.object(campaign.time, "sleep"),
                patch.object(campaign.subprocess, "run"),
                patch.object(campaign, "connect", return_value=(["ssh"], Decimal("0.13"))),
                patch.object(campaign, "remote_run", side_effect=RuntimeError("fixture failed")),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                with self.assertRaisesRegex(RuntimeError, "fixture failed"):
                    campaign.run(args, label)
            self.assertIn('"state": "destroyed"', (root / "cleanup.json").read_text(encoding="utf-8"))
            self.assertIn('"test_state": "failed"', (root / "campaign.json").read_text(encoding="utf-8"))
        self.assertEqual(rows, {40: old})
        self.assertEqual(calls.count(("PUT", "/asks/12/")), 1)
        delete = calls.index(("DELETE", "/instances/41/"))
        self.assertGreaterEqual(calls[delete + 1:].count(("GET", "/instances/41/")), 2)

    def test_exact_absence_is_read_only_and_rejects_a_stale_detail(self):
        label = campaign.campaign_label(1234, 1)
        row = {"id": 41, "label": label}
        detail = {"instances": None}
        empty_inventory = {"instances": [{"id": 40, "label": "another-campaign"}]}
        with patch.object(campaign.time, "sleep"):
            with patch.object(campaign, "api", side_effect=[detail, empty_inventory] * 2) as api:
                result = campaign.verify_absence(label, 41, campaign.time.time() + 120)
                self.assertEqual(result, {"label": label, "instance_id": 41, "state": "absent"})
                self.assertEqual([call.args for call in api.call_args_list],
                                 [("GET", "/instances/41/"), ("GET", "/instances/")] * 2)
            with patch.object(campaign, "api", side_effect=[detail, {"instances": [row]}]):
                with self.assertRaisesRegex(RuntimeError, "still present"):
                    campaign.verify_absence(label, 41, campaign.time.time() + 120)

    def test_detail_does_not_treat_an_error_or_malformed_response_as_absence(self):
        deadline = campaign.time.time() + 120
        for value in ({}, {"instances": None, "error": "unauthorized"}, {"instances": {"id": 40}}):
            with self.subTest(value=value), patch.object(campaign, "api", return_value=value):
                with self.assertRaisesRegex(RuntimeError, "did not return the requested instance"):
                    campaign.show(41, deadline)
        with patch.object(campaign, "api", side_effect=HTTPError("", 404, "not found", {}, None)):
            self.assertIsNone(campaign.show(41, deadline))

    def test_uses_whole_ssh_endpoint_pairs(self):
        row = {"public_ipaddr": "192.0.2.12", "ports": {"22/tcp": [{"HostPort": "1022"}]},
               "ssh_host": "proxy.example", "ssh_port": 2022}
        self.assertEqual(campaign.ssh_endpoints(row), [("192.0.2.12", "1022"), ("proxy.example", "2022")])
        row.pop("ports")
        self.assertEqual(campaign.ssh_endpoints(row), [("proxy.example", "2022")])


if __name__ == "__main__":
    unittest.main()
