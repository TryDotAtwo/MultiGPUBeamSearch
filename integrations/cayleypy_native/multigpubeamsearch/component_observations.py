"""One timing protocol and a complete set of readings across all ranks."""
import math

RANGE_PROTOCOL = "observed-range-v1"
# Estimating within-profile dispersion requires at least two readings.
RANGE_MINIMUM = 2
# Unversioned binaries supply five readings after a timed warm-up.
LEGACY_MINIMUM = 5


def cohort_size(rows):
    if not rows:
        raise ValueError("missing component timing cohort")
    mode = rows[0].get("component_sample_protocol")
    if mode != RANGE_PROTOCOL and "component_sample_protocol" in rows[0]:
        raise ValueError("unknown component timing protocol")
    count = len(rows[0]["stream3_seconds"])
    if count < (RANGE_MINIMUM if mode else LEGACY_MINIMUM):
        raise ValueError("incomplete component timing cohort")
    volumes = [x["items"] for x in rows[0]["transport"]]
    for row in rows:
        if [x["items"] for x in row["transport"]] != volumes:
            raise ValueError("mixed component transport volumes")
        if (row.get("component_sample_protocol") != mode
                or ("component_sample_protocol" in row) != (mode is not None)):
            raise ValueError("mixed component timing protocol")
        readings = [row[k] for k in ("stream3_seconds", "stream4_group_seconds", "union_seconds")]
        for transfer in row["transport"]:
            if type(transfer["items"]) is not int or transfer["items"] <= 0:
                raise ValueError("invalid component transport volume")
            readings.append(transfer["seconds"])
        for values in readings:
            if len(values) != count or any(type(v) not in (float, int)
                                           or not math.isfinite(v) or v <= 0 for v in values):
                raise ValueError("invalid component timing cohort")
    return count
