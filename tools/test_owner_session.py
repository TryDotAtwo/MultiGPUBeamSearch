"""No rental or API access. Exercise the live session loop with a virtual clock."""
from __future__ import annotations

import subprocess
import unittest
from pathlib import Path
import tempfile

from owner_retention import Cost, Gap, Restore, decide, forecast
from owner_session import Lease, serve, state_change
from owner_session_transport import APPLY, previous_gaps


class TestSession(unittest.TestCase):
    def test_return_loss_and_storage_queue(self):
        options = dict(regime="x", history=(Gap("x", 60, 60), Gap("x", 30, 30)),
            cold=Cost(600, 1), attach=Cost(10, 0.01), remaining_usd=1, horizon=600,
            running_hourly=1)
        self.assertEqual(decide(**options)["action"], "run")
        self.assertEqual(decide(**options, finished=True)["action"], "release")
        self.assertEqual(decide(**options, elapsed=61)["action"], "release")
        self.assertEqual(decide(**dict(options, history=(Gap("other", 5, 5),)))["action"], "release")
        self.assertEqual(decide(**dict(options, remaining_usd=0.001))["action"], "release")
        expensive = dict(options, running_hourly=360, stopped_hourly=0.01)
        self.assertEqual(decide(**expensive)["action"], "release")
        revivable = Restore((Cost(40, 0.02),), (Cost(10, 0.01),))
        choice = decide(**expensive, restore=revivable)
        self.assertEqual(choice["action"], "stop")
        slow = Restore((Cost(40, 0.02),), (Cost(900, 0.01),))
        self.assertEqual(decide(**expensive, restore=slow)["action"], "release")
        self.assertLess(choice["selected"]["return_probability"], 1)
        self.assertGreater(choice["selected"]["no_return_cost_usd"], 0)
        # An uncertain return can make a guaranteed saving unprofitable.
        narrow = dict(options, history=(Gap("x", 60, 60),), running_hourly=54)
        self.assertEqual(decide(**narrow)["action"], "release")
        self.assertEqual(decide(**narrow, ready=True)["action"], "run")
        self.assertEqual(decide(**options, earliest=601)["action"], "release")

    def test_reprice_on_absence_and_use_one_copy_of_each_receipt(self):
        # A long hold pays at the beginning because many early arrivals
        # displace setup. It no longer pays if none of them arrived.
        history = (Gap("x", 30, 30), Gap("x", 30, 30), Gap("x", 180, 180))
        base = dict(regime="x", history=history, cold=Cost(140, 140), attach=Cost(0, 0),
                    remaining_usd=1000, horizon=300, running_hourly=3600)
        original = decide(**base)
        self.assertEqual(original["through_seconds"], 180)
        self.assertEqual(original["review_after"], 30)
        self.assertEqual(decide(**base, elapsed=30)["action"], "release")
        case = dict(environment="a", regime="b")
        reading = dict(**case, build_key="key", cold=dict(setup_seconds=60, setup_usd=1,
                       build_seconds=20, build_usd=0.1))
        row = dict(**case, run_id=7, cleanup="verified_absent", cleanup_unix=5,
                   exposures=[reading])
        observations = previous_gaps([row, row], dict(**case, create_unix=40))
        self.assertEqual(observations, [reading])
        self.assertEqual(forecast(observations, **case, build="key")[0].seconds, 80)
        self.assertEqual(forecast(observations, **case, build="other")[0].seconds, 60)

    def test_same_reservation_across_revisions(self):
        exposure = lambda start, end: dict(environment="cuda", regime="beam",
            create_unix=start, cleanup_unix=end, cleanup="verified_absent")
        history = previous_gaps([exposure(0, 10), exposure(40, 50)], exposure(110, 200))
        history.append(dict(environment="cuda", regime="beam",
                            cold=dict(setup_seconds=600, setup_usd=1)))
        clock = [0]
        events = []
        lease = Lease(0, 500, 1, 0, 1)
        plan = dict(environment="cuda", regime="beam", work_seconds=20,
                    attach=dict(seconds=2, usd=0.01))
        def execute(request, remaining):
            events.append(("execute", remaining))
            self.assertEqual(request["source"], "new")
            clock[0] += 20
            return dict(plan, finished=True)
        def poll():
            if clock[0] < 25:
                return None, None, 25
            return dict(environment="cuda", work_seconds=20, source="new"), None, 25
        def wait(seconds):
            clock[0] += seconds
        args = dict(clock=lambda: clock[0], wait=wait, poll=poll, execute=execute,
                    emit=lambda entry: events.append(entry["action"]),
                    change=events.append, release=lambda: events.append("closed"))
        serve(lease, history, plan, **args)
        self.assertEqual(events, ["run", ("execute", 475), "closed"])
        self.assertEqual(history[-1]["next_seconds"], 25)
        events.clear()
        clock[0] = 0
        args["poll"] = lambda: (None, None, 60)
        serve(lease, history, plan, **args)
        self.assertEqual(events[-1], "closed")
        self.assertLessEqual(clock[0], 60)
        self.assertIsNone(history[-1]["next_seconds"])
        # Retain the cleanup guarantee even on a failing linked revision.
        args["execute"] = lambda *_: 1 / 0
        args["poll"] = poll
        clock[0] = 25
        events.clear()
        with self.assertRaises(ZeroDivisionError):
            serve(lease, history, plan, **args)
        self.assertEqual(events, ["closed"])

    def test_stopped_session_reopens_the_original_contract(self):
        requests = []
        def api(method, url, payload):
            requests.append((method, url, payload))
            return {"success": True}
        for state in ("stopped", "running"):
            state_change(api, 123, state)
        self.assertEqual(requests, [("PUT", "/instances/123/", {"state": state})
                                    for state in ("stopped", "running")])

    def test_delta_works_outside_a_git_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "old", Path(tmp) / "new"
            a.mkdir()
            (a / "file").write_text("one\n")
            (a / "stable").write_bytes(b"unchanged")
            patch = b"diff --git a/file b/file\n--- a/file\n+++ b/file\n@@ -1 +1 @@\n-one\n+two\n"
            subprocess.run(["bash", "-c", APPLY, "--", str(a), str(b), str(len(patch))],
                           input=patch, cwd=tmp, check=True)
            self.assertEqual((b / "file").read_text(), "two\n")
            self.assertEqual((a / "file").read_text(), "one\n")
            self.assertEqual((b / "stable").read_bytes(), b"unchanged")


if __name__ == "__main__":
    unittest.main()
