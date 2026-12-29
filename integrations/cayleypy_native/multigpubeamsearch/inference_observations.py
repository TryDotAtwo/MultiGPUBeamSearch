"""Timing shape belongs to a specific loaded helper and every measured rank."""
import math

from .calibration_stats import InferenceRange, Measurement
from .component_observations import LEGACY_MINIMUM, RANGE_MINIMUM, RANGE_PROTOCOL


def valid_readings(row):
    seconds = row.get("seconds")
    if not isinstance(seconds, (tuple, list)):
        return False
    if "sample_protocol" not in row and "repeats" not in row:
        return len(seconds) >= LEGACY_MINIMUM
    repeats = row.get("repeats")
    extra = row.get("eager_dispatch_seconds", {})
    if (row.get("sample_protocol") != RANGE_PROTOCOL or type(repeats) is not int
            or repeats < RANGE_MINIMUM or not isinstance(extra, dict)):
        return False
    return all(isinstance(values, (list, tuple)) and len(values) == repeats and
               all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in values)
               for values in (seconds, *extra.values()))


def matches_timing(signature, rows):
    if "inference_sample_protocol" not in signature and "inference_repeats" not in signature:
        return all("sample_protocol" not in row and "repeats" not in row for row in rows)
    repeats = signature.get("inference_repeats")
    return (signature.get("inference_sample_protocol") == RANGE_PROTOCOL
            and type(repeats) is int and repeats >= RANGE_MINIMUM
            and all(row.get("sample_protocol") == RANGE_PROTOCOL
                    and row.get("repeats") == repeats and valid_readings(row) for row in rows))


def timing_samples(signature, rows, batch, parents, *, throttled=False):
    if not rows or not matches_timing(signature, rows):
        raise ValueError("incomplete or incompatible inference timing")
    sample = InferenceRange if "inference_sample_protocol" in signature else Measurement
    # A legacy helper did not declare an exact count. Retain its existing
    # common-prefix behavior. For the new format every length is identical.
    return [sample(str(batch), parents, tuple(row["seconds"][i] for row in rows),
                   True, True, throttled=throttled)
            for i in range(min(len(row["seconds"]) for row in rows))]
