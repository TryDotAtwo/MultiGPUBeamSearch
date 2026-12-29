"""Idle disposition and admission to one existing Vast reservation.

The creating Actions run is the only owner. Scheduler jobs register with
the original controller and carry source deltas. No attach, retry or new
calibration can move the cleanup deadline or authorize an additional ask.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time

from owner_retention import Cost, forecast, transition


class AdmissionClosed(RuntimeError):
    """The requested observation can no longer fit this lease."""


@dataclass
class Lease:
    started: float
    end: float
    budget: float
    reserved: float
    rate: float

    # end already excludes teardown. The dollar limit must still pay it,
    # even when new transfer fees make money the tighter constraint.
    exit_seconds: float = 0
    evidence_usd: float = 0

    def liability(self, extra_usd=0):
        return self.reserved + extra_usd + self.rate * self.exit_seconds / 3600

    def remaining(self, now, *, extra_usd=0):
        held = self.liability(extra_usd)
        if self.end <= self.started or self.budget <= held or self.rate <= 0:
            return 0
        # A byte tariff reduces only the monetary runway.
        return min(self.end - now, 3600 * (self.budget - held) / self.rate - (now - self.started))

    def setup_window(self, now, work, *, transfer_usd=0):
        return self.remaining(now, extra_usd=self.evidence_usd + transfer_usd) - work


def arrival(records, *, start, end, regime, environment, arrived, ready_at_first_check=False):
    """Record exactly one closed exposure at the next dispatch or completion."""
    if end < start:
        raise ValueError("reversed idle clock")
    row = dict(environment=environment, regime=regime, observed_until=end - start,
               next_seconds=end - start if arrived else None)
    if arrived and ready_at_first_check:
        row["ready_at_first_check"] = True
    records.append(row)


def disposition(lease, records, plan, *, now, idle_since, ready=False, suspended=False):
    """Price demand from this plan and its already observed compatible gaps."""
    if plan.get("finished") or lease.remaining(now) <= 0:
        return dict(action="release", until=now, reason="end of series or lease")
    scope = dict(regime=plan["regime"], environment=plan["environment"])
    cold, gaps = forecast(records, **scope, build=plan.get("resident_build"))
    if cold is None:
        return dict(action="run" if ready else "release", until=now,
                    reason="ready work" if ready else "no applicable cold acquisition")
    # The attach cost already includes metered time. Reserve only the
    # non-time fees in dollars and price the elapsed time exactly once.
    attach = Cost(**plan["attach"])
    connect = plan.get("connection_seconds", 0)
    transfer = plan.get("transfer_seconds", attach.seconds - connect)
    fee = plan.get("transfer_usd", max(0, attach.usd - lease.rate * attach.seconds / 3600))
    evidence = dict(regime=plan["regime"], cold=asdict(cold), gaps=[asdict(x) for x in gaps],
                    attach=plan["attach"], remaining_work_seconds=plan["work_seconds"] + transfer,
                    connection_seconds=connect,
                    stopped_hourly=plan.get("stopped_hourly"), restore=plan.get("restore"),
                    ready_not_before=plan.get("ready_not_before", now))
    return transition(evidence, now=now, original_deadline=lease.end, started=lease.started,
                      budget=lease.budget, reserved=lease.liability(lease.evidence_usd + fee),
                      hourly=lease.rate,
                      idle_since=idle_since, staged=ready, suspended=suspended)


def state_change(api, contract, state):
    if state not in ("stopped", "running"):
        raise ValueError("invalid provider state")
    result = api("PUT", f"/instances/{int(contract)}/", {"state": state})
    if not result.get("success"):
        raise RuntimeError("provider did not acknowledge the instance transition")


def serve(lease, records, plan, *, poll, execute, change, release, emit,
          clock=time.time, wait=time.sleep, idle_since=None):
    """Process sequential observations under a separate hard-deadline watchdog.

    poll returns (next_request_or_None, next_plan, seconds_until_next_poll).
    The caller supplies its actual control-plane rate limit. A running
    task has already reserved output and release time in the parent.
    """
    starting_idle = clock() if idle_since is None else idle_since
    current = None
    observed_empty = False
    sleeping = False
    original = (lease.started, lease.end, lease.budget)
    try:
        while lease.remaining(clock()) > 0:
            request, updated, retry = poll()
            now = clock()
            if not math.isfinite(retry) or retry <= 0:
                raise ValueError("invalid control-plane polling interval")
            if original != (lease.started, lease.end, lease.budget):
                raise RuntimeError("changed lease envelope")
            if updated is not None and updated != plan:
                plan = updated
                current = None
            if plan.get("finished") or lease.remaining(now) <= 0:
                return
            scope = dict(regime=plan["regime"], environment=plan["environment"])
            if request is not None:
                if request["environment"] != scope["environment"]:
                    raise RuntimeError("worker cannot accept this environment")
                work = request["work_seconds"]
                if not math.isfinite(work) or work <= 0:
                    raise ValueError("invalid observation duration")
                # Even a running worker needs a positive SSH connection window.
                if lease.setup_window(now, work) <= 0:
                    emit(dict(action="release", reason="remaining execution envelope"))
                    return
                arrival(records, start=starting_idle, end=now, arrived=True,
                        ready_at_first_check=not observed_empty, **scope)
                if sleeping:
                    change("running")
                    sleeping = False
                now = clock()
                if lease.setup_window(now, work) <= 0:
                    emit(dict(action="release", reason="restart queue exhausted the work window"))
                    return
                try:
                    plan = execute(request, lease.remaining(now, extra_usd=lease.evidence_usd))
                except AdmissionClosed as error:
                    emit(dict(action="release", reason=str(error)))
                    return
                starting_idle = clock()
                current = None
                observed_empty = False
                continue
            # An already queued job is evidence that the environment was
            # reused. It does not measure a delay after an empty queue.
            observed_empty = True
            if current is None or current["review_at"] <= now:
                current = disposition(lease, records, plan, now=now, idle_since=starting_idle,
                                      suspended=sleeping)
                emit(current)
                if current["action"] == "release" or current["until"] <= now:
                    arrival(records, start=starting_idle, end=now, arrived=False, **scope)
                    return
                if current["action"] == "stop" and not sleeping:
                    change("stopped")
                    sleeping = True
                elif current["action"] == "run" and sleeping:
                    # A sleeping worker has lost availability. A changed
                    # plan must price an actual restart before assuming it.
                    return
            delay = min(retry, current["review_at"] - clock(), lease.remaining(clock()))
            if delay > 0:
                wait(delay)
    finally:
        release()
