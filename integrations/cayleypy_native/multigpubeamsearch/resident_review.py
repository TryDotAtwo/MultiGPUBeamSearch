"""Price giving up an admitted worker group before the next real request."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

from .errors import NativeBackendError


def _positive(seconds):
    return type(seconds) in (float, int) and math.isfinite(seconds) and seconds > 0


@dataclass(frozen=True)
class ResidentReview:
    control: dict
    setup: float
    admission: float
    shutdown: float | None = None

    @classmethod
    def prepared(cls, outcome, observation, wall, *, working=False, shutdown=None):
        if not observation or working:
            return None
        profile = outcome.metadata.get('profile') or {}
        control = profile.get('inference_calibration') or {}
        sig = control.get('signature') or {}
        search = outcome.metadata.get('native_seconds')
        admission = observation[3]
        if (not _positive(search) or not _positive(admission) or wall <= search
                or not control.get('records') or not control.get('parent_batch')
                or not sig.get('inference_domain')
                or sig.get('requested_beam_width') != outcome.effective_beam_width):
            return None
        # Charge preparation including the first admission. Do not charge a
        # previous optional experiment or its extra admission a second time.
        setup = wall - search
        prior = profile.get('inference_exploration') or {}
        if prior.get('elapsed_admission_seconds', 0.) > admission:
            setup -= admission
        for row in prior.get('decisions', ()):
            if row.get('reason') == 'offer' and _positive(row.get('elapsed_seconds')):
                setup -= row['elapsed_seconds']
        if not _positive(setup):
            return None
        return cls(deepcopy(control), setup, admission, shutdown)

    def quote(self, tracker, contract, devices, options, workers):
        from .autotune import cached_comparison, cached_targets
        from .inference_extension import explore

        began = time.monotonic()
        sig = self.control['signature']
        width = sig['requested_beam_width']
        stop = self.shutdown
        if not _positive(stop):
            stop = getattr(workers, 'close_grace_seconds', None)
        if not _positive(stop) or sig['world_size'] != len(devices):
            return dict(action='retain', reason='no_comparable_restart_cost')
        work = tracker.work.for_start(contract.start)
        # The last live admission can contain an actual failed trial at K.
        # A timing projection alone cannot reverse a capacity rejection
        # inside that very allocation. Fresh admissions reset this evidence.
        attempts = self.control.get('inference_admission', {}).get('attempts', ())
        refused = sorted({a['parent_batch'] for a in attempts if a.get('admitted') is False})
        def cached(pair, domain):
            return cached_comparison(sig, contract, options, width, devices, pair,
                                     domain, include_mismatch=True)

        deadline = began + options.calibration_pipeline_seconds
        _, trace = explore(self.control, width=width, moves=contract.move_count,
            depth=tracker.depth, work_for=lambda _: work, probe=None, deadline=deadline,
            trial_limit=options.calibration_seconds, cached=cached,
            known_targets=lambda batch: cached_targets(options, batch),
            restart_seconds=self.setup + stop, prepared_admission=self.admission,
            refused=refused)
        choice = trace[-1] if trace else {}
        action = choice.get('resident_action', 'retain')
        elapsed = time.monotonic() - began
        quote = dict(action=action, decisions=trace, selection_seconds=elapsed,
                     setup_seconds=self.setup, shutdown_seconds=stop,
                     shutdown_source='observed' if _positive(self.shutdown) else 'grace',
                     refused_by_live_admission=refused, width=width)
        if action != 'retain':
            gain = (choice['expected_net_seconds'] if action == 'reopen_for_comparison'
                    else choice['workload_forecast']['net_seconds'])
            quote['net_seconds'] = gain - elapsed
            if gain <= elapsed:
                quote.update(action='retain', reason='decision_cost_absorbs_gain')
        return quote


def review(prepared, tracker, contract, devices, options, workers):
    if prepared is None or tracker is None:
        return None
    try:
        return prepared.quote(tracker, contract, devices, options, workers)
    except (OSError, ValueError, TypeError, KeyError, OverflowError, NativeBackendError) as exc:
        # Advisory cache reads can fail. Never take down an admitted group
        # on the strength of an absent or uninterpretable price.
        return dict(action='retain', reason='incomplete_quote', error_type=type(exc).__name__)


def record(directory, quote, outcome):
    if quote is None:
        return
    profile = outcome.metadata.get('profile') or {}
    deployed = (profile.get('inference_calibration') or {}).get('parent_batch')
    quote.update(deployed_batch=deployed, effective_width=outcome.effective_beam_width)
    try:
        Path(directory, 'resident-decision.json').write_text(
            json.dumps(quote, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    except (OSError, TypeError, ValueError):
        pass  # A diagnostic is never a condition for committing a terminal.
