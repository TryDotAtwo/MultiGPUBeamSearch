"""Installed PyO3 decides. CUDA devices and executables are protocol fixtures."""
from dataclasses import replace
import json
from types import SimpleNamespace as NS

import pytest
import torch
from multigpubeamsearch import NativeOptions, backend, build, inference_backend, rust_control
from multigpubeamsearch.errors import NativeBackendError, NativeUnavailable


def test_installation_decides_before_build_and_sets_the_slot(monkeypatch, tmp_path):
    native = rust_control.extension()
    assert native.INFERENCE_PLAN_POLICY == "cohort-shape-v2"
    selected = []
    real = native.resolve_inference_plan

    def observe(payload):
        result = real(payload)
        selected.append((json.loads(payload), json.loads(result)))
        return result

    monkeypatch.setattr(native, "resolve_inference_plan", observe)
    monkeypatch.setattr(inference_backend, "_legacy_plan",
                        lambda *a: pytest.fail("entered the old-wheel fallback"))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda d: "irrelevant")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: (8, 6))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: NS(
        multi_processor_count=(3, 5)[d], max_threads_per_multi_processor=1536))
    seen = []

    def prepare(contract, model, options, arch, path):
        seen.append((options.inference_backend, arch))
        return tmp_path / "runner", {"inference_backend": options.inference_backend}

    monkeypatch.setattr(build, "ensure_runner", prepare)
    contract = NS(move_count=3, state_len=4)
    model = NS(backend="mlp", manifest=dict(output_dim=3, dtype="fp16"))
    run = backend.prepare_runtime(contract, model, NativeOptions(autotune=False),
                                  tmp_path, (0, 1))
    assert len(selected) == 1
    request, plan = selected[0]
    assert native.resolve_inference_backend(json.dumps(request)) == plan["backend"] == "libtorch"
    assert seen == [(plan["backend"], (86,))]
    assert run.profile["policy"] == plan["policy"] == "cohort-resident-rows-v2"
    assert run.profile["inference_row_limit"] == plan["inference_row_limit"] == 5 * 1536
    env, slot = backend.microbatch_environment(contract, model, 100_000, 2,
        row_limit=run.profile["inference_row_limit"], inference_backend=run.profile["inference_backend"])
    assert int(env["BEAM_B_MICRO"]) == slot["derived_parent_batch"] == 5 * 1536
    assert slot["derived_candidates_per_slot"] == 3 * 5 * 1536


def test_auto_uses_the_available_artifact_but_still_validates_it(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda d: "irrelevant")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: (8, 6))
    runner = tmp_path / "runner"
    runner.write_bytes(b"fixture")
    runner.chmod(0o755)
    contract = NS(move_count=8, state_len=4)
    model = NS(backend="mlp", manifest=dict(output_dim=8, dtype="fp16"))
    options = NativeOptions(runner_path=runner, autotune=False)
    sidecar = tmp_path / "native-build.json"
    sidecar.write_text(json.dumps(dict(schema_version=1, shape=build.shape_contract(contract),
        backend="mlp", inference_backend="libtorch", cuda_architectures=[86],
        binary_sha256=build.file_sha256(runner))))
    runtime = backend.prepare_runtime(contract, model, options, tmp_path, (0,))
    assert runtime.profile["inference_backend"] == "libtorch"
    with pytest.raises(NativeUnavailable, match="existing runner"):
        backend.prepare_runtime(contract, model, replace(options, inference_backend="cutlass"), tmp_path, (0,))
    runner.write_bytes(b"modified")
    with pytest.raises(NativeBackendError, match="SHA256"):
        backend.prepare_runtime(contract, model, options, tmp_path, (0,))


def test_new_choices_reach_old_wheels_and_rejections_are_final(monkeypatch, tmp_path):
    contract = NS(move_count=5)
    model = NS(backend="mlp", manifest=dict(output_dim=5, dtype="fp16"))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: (8, 0))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(rust_control, "extension", lambda: NS())
    plan, _ = inference_backend.inference_plan(contract, model, NativeOptions(), (0,), 8192)
    assert plan["backend"] == "libtorch"

    def reject(payload):
        raise RuntimeError("unsupported artifact")

    monkeypatch.setattr(rust_control, "extension", lambda: NS(
        INFERENCE_PLAN_POLICY="cohort-shape-v2", resolve_inference_plan=reject))
    with pytest.raises(NativeUnavailable, match="unsupported artifact"):
        inference_backend.inference_plan(contract, model, NativeOptions(), (0,), 8192)
