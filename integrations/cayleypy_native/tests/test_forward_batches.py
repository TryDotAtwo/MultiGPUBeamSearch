"""Match the actual dispatcher followed by NativeEnsemble::score."""
import json
from types import SimpleNamespace

import pytest

from multigpubeamsearch import adaptive_profiles, pipeline_cache, pipeline_profiles, shared_profiles
from multigpubeamsearch.beam_geometry import Shape
from multigpubeamsearch.calibration_stats import Measurement
from multigpubeamsearch.pipeline_probe import NativePipelineProbe
from test_pipeline_cache import full_receipt, receipt


def chunks(n, outer, micro):
    return [min(micro, min(outer, n - slot) - offset)
            for slot in range(0, n, outer)
            for offset in range(0, min(outer, n - slot), micro)]


def environment(outer):
    return dict(BEAM_B_MICRO=str(outer), BEAM_ENSEMBLE_INFERENCE_MICRO="4",
                BEAM_SHARD_COUNT="1", BEAM_STREAM3_RING_SLOTS="2",
                BEAM_STREAM4_ACTIVE_SORT_SLOTS="1", BEAM_STREAM4_BATCH_CANDIDATES="1024")


@pytest.mark.parametrize("width,world,outer", [(12, 1, 6), (12, 1, 8), (11, 2, 6), (13, 2, 6), (19, 2, 10)])
def test_registry_and_proposals_preserve_every_rank_prefix(width, world, outer):
    local = (width + world - 1) // world
    valid = all(chunks(n, outer, 4) == chunks(n, 4, 4) for n in range(1, local + 1))
    proposed = environment(outer)
    profile = dict(inference=dict(parent_batch=4), pipeline=dict(environment=proposed),
                   compatibility=dict(beam=width, world_size=world))
    assert shared_profiles.pipeline_environment(profile, 4) == (proposed if valid else None)
    shape = Shape(width, world, 4, 3, 16)
    context = dict(budget_bytes=64 << 20, hardware=[dict(sm_count=1)])
    rows, _ = adaptive_profiles.proposals(shape, environment(4), context, shared=proposed)
    assert ("registry" in dict(rows)) == valid
    if valid:
        neighbors, _ = adaptive_profiles.proposals(shape, proposed, context, fine=True)
        rows += neighbors
    for _, row in rows:
        assert chunks(local, int(row["BEAM_B_MICRO"]), 4) == chunks(local, 4, 4)


def test_explicit_shortlist_skips_changed_partition_and_keeps_valid_grouping(tmp_path):
    measured = []

    def admit(width, env):
        return [dict(WORLD_SIZE=1, LOCAL_RANK=0, GLOBAL_BEAM_WIDTH_EFFECTIVE=width,
                     BEAM_WIDTH_ALIGNMENT=1, SHARD_COUNT=1, B_MICRO=int(env["BEAM_B_MICRO"]),
                     STREAM4_BATCH_ALIGNMENT=1024, estimated_required_device_bytes=1, gpu_budget_bytes=2)]

    def measure(env, plans):
        outer = plans[0]["B_MICRO"]
        measured.append(outer)
        assert chunks(12, outer, 4) == [4, 4, 4]
        return [Measurement("", 12, (1 / outer,), True, True)] * 5

    probe = NativePipelineProbe("runner", dict(environment(4), BEAM_BLEND_DIR="ensemble"),
        12, 1, tmp_path, ["unused"], 16, deadline=float("inf"), verify=lambda *_: True,
        planning_session=SimpleNamespace(admit=admit))
    with pytest.raises(ValueError, match="partition"):
        probe.admit(environment(6))
    with pytest.raises(ValueError, match="differs"):
        probe.measure(environment(6), probe.admit(environment(4)))
    chosen = pipeline_profiles.tune_pipeline(4, environment(4),
        admit=lambda env: admit(12, env), measure=measure, deadline=float("inf"),
        candidate_profiles=[("split", environment(6)), ("grouped", environment(8))])
    assert "split" in chosen["rejected"] and measured == [4, 8]
    assert chosen["environment"] == environment(8)


@pytest.mark.parametrize("outer,factor,group,valid", [
    (384, 1, True, False), (512, 1, True, True), (513, 1, True, True),
    (256, 3, False, True), (512, 3, False, False),
])
def test_cache_partition_matches_native_and_legacy(monkeypatch, tmp_path, outer, factor, group, valid):
    from multigpubeamsearch import _beam_runtime
    for factory in (receipt, full_receipt):
        identity, data, plans = factory()
        if factory is receipt:
            identity["adaptive_context"] = dict(outer_rows_per_parent=factor,
                                                outer_may_group_forwards=group)
        elif not group:
            continue
        data["environment"]["BEAM_B_MICRO"] = str(outer * factor)
        for plan in plans:
            plan["B_MICRO"] = outer
        native = _beam_runtime.validate_pipeline_profile_receipt(json.dumps(data), json.dumps(identity))
        assert native is (valid if factory is receipt else None)
        assert pipeline_cache._valid_receipt_python(data, identity) is valid
        path = tmp_path / (factory.__name__ + ".json")
        path.write_text(json.dumps(data))
        calls = []
        with monkeypatch.context() as patch:
            if factory is receipt:
                # A wheel predating partition checks might accept the stale record.
                patch.setattr(pipeline_cache, "_native_component_receipt", lambda *_: True)
            hit = pipeline_cache.read_profile(path, identity, lambda env: calls.append(env) or plans)
        assert bool(hit) is valid and len(calls) == int(valid)
