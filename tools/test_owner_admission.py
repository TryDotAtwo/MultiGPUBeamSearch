"""Controller admission with a virtual lease clock and no provider calls."""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from owner_session import Lease, disposition, serve
import owner_session_transport as wire


class TestOwnerAdmission(unittest.TestCase):
    def test_wait_reserves_transfer_connection_and_work(self):
        scope = dict(environment="env", regime="beam")
        history = [dict(**scope, cold=dict(setup_seconds=200, setup_usd=200)),
                   dict(**scope, next_seconds=10, observed_until=10)]
        plan = dict(**scope, work_seconds=100, transfer_seconds=2,
                    attach=dict(seconds=2, usd=2))
        # One dollar per second makes the independent limits transparent.
        lease = Lease(0, 112, 500, 0, 3600, exit_seconds=20, evidence_usd=30)

        def action():
            return disposition(lease, history, plan, now=0, idle_since=0)["action"]

        self.assertEqual(action(), "release")  # Zero seconds left to connect.
        lease.end = 113
        self.assertEqual(action(), "run")
        plan.update(connection_seconds=2, attach=dict(seconds=4, usd=4))
        self.assertEqual(action(), "release")
        lease.end = 114
        self.assertEqual(action(), "run")  # Exactly enough for both measured stages.
        lease.budget = 163  # Need 114 active + 20 exit + 30 output.
        self.assertEqual(action(), "release")

    def test_ready_patch_uses_cash_and_clock_independently(self):
        now = [0]
        clock = lambda: now[0]
        source, target = "a" * 40, "b" * 40
        record = dict(session_ready=True, run_id="1", label="test", instance_id=7,
                      environment="env", regime="beam", source_sha=source, idle_since=0,
                      create_unix=0, session_deadline_unix=130, actual_hourly_usd=3600,
                      hourly_usd=3600, quoted_bound_usd=165, budget_usd=500,
                      noncompute_allowance_usd=30, transfer_up_per_gb=30, transfer_down_per_gb=0,
                      plan=dict(environment="env", regime="beam", attach=dict(seconds=4, usd=4)),
                      exposures=[])
        packet = dict(sequence=1, environment="env", work_seconds=100, source_sha=target, args=[])
        ctrl = SimpleNamespace(RUN="1", LABEL="test", EXIT_SECONDS=20, API_SECONDS=20,
                               POLL_SECONDS=10, REPOSITORY="example/example", OUT=Path("out"),
                               owned=lambda: [dict(id=7, dph_total=3600)], number=float,
                               save=Mock(), cleanup=Mock())

        def connect(instance, deadline, reserve, attached):
            # 130 - 20 exit - 100 work - 4 transfer. The evidence fee
            # fits the budget and cannot take 30 s from the clock.
            self.assertEqual((instance, deadline, reserve, attached), (7, 6, 30, True))
            now[0] += 2
            return ["ssh"], 3600

        def loop(*args, **kwargs):
            serve(*args, **kwargs, clock=clock, wait=self.fail)

        ctrl.connect = connect
        with (patch.dict(os.environ, GITHUB_SHA=source, GITHUB_REF_NAME="project"),
              patch.object(wire, "time", SimpleNamespace(time=clock, monotonic=clock)),
              patch.object(wire, "serve", loop),
              patch.object(wire, "update_request", return_value=packet),
              patch.object(wire, "subprocess") as processes,
              patch.object(wire, "observed_build", return_value=(None, 0)),
              patch.object(wire, "observe", return_value={"wall_seconds": 100}) as observe):
            processes.check_output.side_effect = [target + " ref", b"patch"]
            wire.run_series(ctrl, record)
        self.assertEqual(processes.run.call_args.kwargs["timeout"], 8)
        self.assertEqual(record["reserved_with_links_usd"], 60)
        self.assertEqual(record["linked"][0]["connection_seconds"], 2)
        self.assertEqual(observe.call_args.args[-1], 130)
        ctrl.cleanup.assert_called_once()
        # With a binding quote, keep its five-second price contingency
        # as well as the teardown and the additional output tariff.
        record["budget_usd"] = record["quoted_bound_usd"]
        lease = wire._owner_lease(record, ctrl.EXIT_SECONDS)
        self.assertEqual(lease.setup_window(0, 100), -20)


if __name__ == "__main__":
    unittest.main()
