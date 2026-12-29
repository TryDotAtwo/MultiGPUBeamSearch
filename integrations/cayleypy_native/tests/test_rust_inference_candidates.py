import pytest

from multigpubeamsearch import autotune, rust_control
from multigpubeamsearch.errors import NativeUnavailable


def _native_extension():
    try:
        return rust_control.extension()
    except NativeUnavailable:
        pytest.skip("Rust extension is not built in this CPU job")


def _balanced(cap):
    return [(cap + (1 << j) - 1) >> j for j in range((cap-1).bit_length()+1)]


def _interior(winner, cap, visited):
    xs = sorted({0, *visited, winner, cap + 1})
    pos = xs.index(winner)
    return [(winner+n)//2 for n in (xs[pos+1], xs[pos-1]) if abs(n-winner) > 1]


@pytest.mark.parametrize("cap", [1, 17, 256, 1000, 1536, 8192, 65536])
def test_rust_coarse_order_matches_existing_python_policy(cap):
    native = _native_extension()
    builder = getattr(native, "inference_coarse_batches", None)
    assert callable(builder), "Rust coarse inference candidate builder is missing"
    assert builder(cap) == _balanced(cap)


@pytest.mark.parametrize(
    "winner,cap,visited",
    [
        (1024, 1536, {32, 64, 128, 256, 512, 1024, 1536}),
        (1, 1, {1}),
        (37, 90, {32, 37}),
        (4095, 65536, {4095, 8192}),
    ],
)
def test_rust_refinement_order_matches_existing_python_policy(winner, cap, visited):
    native = _native_extension()
    builder = getattr(native, "inference_refinement_batches", None)
    assert callable(builder), "Rust inference refinement builder is missing"
    assert builder(winner, cap, sorted(visited)) == _interior(
        winner, cap, visited
    )


def test_public_coarse_policy_uses_rust_builder(monkeypatch):
    expected = [8192, 256]
    monkeypatch.setattr(
        rust_control, "inference_coarse_batches", lambda cap: expected, raising=False
    )
    assert autotune.coarse_batches(8192) == expected


def test_public_refinement_policy_uses_rust_builder(monkeypatch):
    expected = [800]
    monkeypatch.setattr(
        rust_control, "inference_refinement_batches",
        lambda winner, cap, visited: expected, raising=False,
    )
    assert autotune.refinement_batches(1024, 1536, {32, 64}) == expected


def test_python_candidate_policy_remains_as_fallback(monkeypatch):
    monkeypatch.setattr(
        rust_control, "inference_coarse_batches", lambda cap: None, raising=False
    )
    monkeypatch.setattr(
        rust_control, "inference_refinement_batches",
        lambda winner, cap, visited: None, raising=False,
    )
    assert autotune.coarse_batches(8192) == _balanced(8192)
    assert autotune.refinement_batches(1024, 1536, {32, 64}) == (
        _interior(1024, 1536, {32, 64})
    )

def _legacy_probe_time_allowance(records, default=12.0):
    estimates = [10 * max(row["seconds"]) + 3 for row in records if row.get("seconds")]
    return max(default, max(estimates, default=default))


@pytest.mark.parametrize(
    "records,default,expected",
    [
        ([], 12.0, 12.0),
        ([[], [0.1, 0.2], [0.3]], 12.0, 12.0),
        ([[0.15, 0.25]], 1.0, 5.5),
        ([[], []], 4.25, 4.25),
    ],
)
def test_rust_probe_time_allowance_matches_existing_formula(records, default, expected):
    native = _native_extension()
    builder = getattr(native, "inference_probe_time_allowance", None)
    assert callable(builder), "Rust inference probe-time allowance is missing"
    assert builder(records, default) == pytest.approx(expected)


def test_public_probe_time_allowance_uses_rust_builder(monkeypatch):
    expected = 23.75
    monkeypatch.setattr(
        rust_control,
        "inference_probe_time_allowance",
        lambda records, default=12.0: expected,
        raising=False,
    )
    assert autotune.probe_time_allowance([{"seconds": [0.2]}], default=3.0) == expected


def test_python_probe_time_allowance_remains_as_fallback(monkeypatch):
    monkeypatch.setattr(
        rust_control,
        "inference_probe_time_allowance",
        lambda records, default=12.0: None,
        raising=False,
    )
    records = [{"seconds": [0.1, 0.25]}, {"seconds": []}, {"seconds": [0.3]}]
    assert autotune.probe_time_allowance(records, default=4.0) == (
        _legacy_probe_time_allowance(records, default=4.0)
    )
