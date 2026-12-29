"""Actual CPU subprocess fixtures validate protocol only, never native CUDA."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from cayleypy_native.backend import child_environment, parse_terminal, run_native, run_process, runtime_devices
from cayleypy_native.errors import NativeBackendError, NativeUnavailable
from cayleypy_native.options import NativeOptions


@pytest.fixture(autouse=True)
def fixture_device_names(monkeypatch):
    # These protocol fixtures mock CUDA capabilities and runner execution.
    # Do not accidentally query a physical GPU while describing those devices.
    import torch
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "Protocol fixture GPU")


class ReplayContract:
    move_count = 2

    def replay(self, path):
        return tuple(path) == (1,)


@pytest.mark.parametrize("solved", [False, True])
def test_direct_trivial_native_result_does_not_create_run_dir(tmp_path, solved):
    blocked_cache = tmp_path / "cache-is-a-file"
    blocked_cache.write_text("must remain untouched")
    contract = SimpleNamespace(replay=lambda path: solved)

    outcome = run_native(
        contract,
        None,
        NativeOptions(),
        1,
        1 if solved else 0,
        blocked_cache / "run",
        (),
    )

    assert outcome.path == (() if solved else None)
    assert outcome.run_dir is None
    assert blocked_cache.read_text() == "must remain untouched"


def test_native_options_delegate_to_rust_validator_when_available(monkeypatch, tmp_path):
    from multigpubeamsearch import rust_control

    calls = []

    def validate_options(payload):
        calls.append(json.loads(payload))
        return payload

    monkeypatch.setattr(
        rust_control,
        "extension",
        lambda: SimpleNamespace(validate_options=validate_options),
    )

    NativeOptions(cache_dir=tmp_path, devices=(2, 0), stream3_owner_tiled=True, stream5_shared_slot=True)

    assert len(calls) == 1
    assert calls[0]["cache_dir"] == str(tmp_path.resolve())
    assert calls[0]["devices"] == [2, 0]
    for name in ("stream3_owner_tiled", "stream5_shared_slot"):
        assert name not in calls[0]  # The Rust options schema rejects unknown fields.
        with pytest.raises(ValueError, match=name + " must be boolean"):
            NativeOptions(**{name: 1})


def test_native_options_keep_python_validation_for_old_extensions(monkeypatch):
    from multigpubeamsearch import rust_control

    monkeypatch.setattr(rust_control, "extension", lambda: SimpleNamespace())

    with pytest.raises(ValueError, match="solution_mode must be first or collect"):
        NativeOptions(solution_mode="unknown")


def test_native_options_keep_python_validation_when_extension_import_fails(monkeypatch):
    from multigpubeamsearch import rust_control

    def failed_import():
        raise ImportError("native extension dependency is unavailable")

    monkeypatch.setattr(rust_control, "extension", failed_import)

    with pytest.raises(ValueError, match="solution_mode must be first or collect"):
        NativeOptions(solution_mode="unknown")


def test_native_options_keep_python_fallback_outside_rust_integer_ranges(monkeypatch):
    from multigpubeamsearch import rust_control

    calls = []
    monkeypatch.setattr(
        rust_control,
        "extension",
        lambda: SimpleNamespace(validate_options=lambda payload: calls.append(payload)),
    )

    NativeOptions(num_gpus=65536)

    assert calls == []


def test_native_options_propagate_rust_validation_errors(monkeypatch):
    from multigpubeamsearch import rust_control

    def reject(_payload):
        raise ValueError("invalid Rust option")

    monkeypatch.setattr(
        rust_control,
        "extension",
        lambda: SimpleNamespace(validate_options=reject),
    )

    with pytest.raises(ValueError, match="invalid Rust option"):
        NativeOptions()


def test_rust_extension_exposes_native_options_validator():
    from multigpubeamsearch.rust_control import extension

    native = extension()
    result = json.loads(native.validate_options(json.dumps({"cache_dir": ".local/cache"})))
    assert result["cache_dir"] == ".local/cache"
    with pytest.raises(ValueError, match="invalid touch BFS bounds"):
        native.validate_options(json.dumps({"cache_dir": ".local/cache", "touch_bfs_radius": 13}))


def invoke_fixture(tmp_path, text, *, code=0):
    """Explicitly fake producer, run by the real subprocess lifetime helper."""
    log = tmp_path / "fake-native.log"
    script = "import sys; print(" + repr(text) + "); sys.exit(" + str(code) + ")"
    run_process([sys.executable, "-c", script], cwd=tmp_path, env=dict(os.environ), timeout=10, log_path=log)
    return log


def test_real_subprocess_valid_path_parses_and_replays(tmp_path):
    log = invoke_fixture(tmp_path, "GLOBAL_BEAM_WIDTH_EFFECTIVE=1024\nB_MICRO=682\nSTREAM1_ROWS_PER_JOB=2046\nSTREAM3_BATCH_CANDIDATES=2046\npuzzle_solved=1 puzzle_id=0 seconds=0.1 solution_length=1 found_depth=1 touch_depth=0 solution=m1")
    path, width, metadata = parse_terminal(log, ReplayContract())
    assert (path, width) == ((1,), 1024)
    assert metadata["native_seconds"] == 0.1
    assert metadata["observed_parent_batch"] == 682
    assert metadata["observed_inference_rows"] == 2046
    assert json.loads(log.with_suffix(".log.command.json").read_text())[0] == sys.executable


def test_real_subprocess_not_found_is_distinct_from_crash(tmp_path):
    log = invoke_fixture(tmp_path, "puzzle_solved=0 puzzle_id=0 seconds=0.2 solution_length=-1 solution=")
    assert parse_terminal(log, ReplayContract())[:2] == (None, None)
    assert parse_terminal(log, ReplayContract())[2]["observed_parent_batch"] is None
    with pytest.raises(NativeBackendError, match="rc=7"):
        invoke_fixture(tmp_path, "puzzle_solved=0 puzzle_id=0 seconds=0 solution_length=-1 solution=", code=7)


@pytest.mark.parametrize("record,reason", [
    ("startup only", "without a terminal"),
    ("puzzle_solved=1 bad", "malformed"),
    ("puzzle_solved=1 puzzle_id=0 seconds=0 solution_length=1 solution=m0", "replay"),
    ("puzzle_solved=1 puzzle_id=0 seconds=0 solution_length=2 solution=m1", "length"),
    ("puzzle_solved=1 puzzle_id=0 seconds=nan solution_length=1 solution=m1", "time"),
    ("puzzle_solved=1 puzzle_id=0 seconds=bad solution_length=1 solution=m1", "time"),
    ("puzzle_solved=1 puzzle_id=0 seconds=0 solution_length=1 solution=weird-name", "synthetic"),
    ("puzzle_solved=1 puzzle_id=0 seconds=0 solution_length=1 solution=m3", "IDs"),
    ("puzzle_solved=0 puzzle_id=0 seconds=0 solution_length=-1 solution=m1", "inconsistent"),
])
def test_bad_protocol_never_looks_like_not_found(tmp_path, record, reason):
    log = invoke_fixture(tmp_path, record)
    with pytest.raises(NativeBackendError, match=reason):
        parse_terminal(log, ReplayContract())


def test_terminal_solution_cannot_exceed_requested_step_budget(tmp_path):
    contract = SimpleNamespace(move_count=2, replay=lambda path: tuple(path) == (0, 1))
    log = invoke_fixture(
        tmp_path,
        "puzzle_solved=1 puzzle_id=0 seconds=0.1 solution_length=2 solution=m0.m1",
    )
    with pytest.raises(NativeBackendError, match="max_steps"):
        parse_terminal(log, contract, max_steps=1)


def test_timeout_terminates_real_process(tmp_path):
    with pytest.raises(NativeBackendError, match="timed out"):
        run_process([sys.executable, "-c", "import time; print('fake waiting', flush=True); time.sleep(30)"],
                    cwd=tmp_path, env=dict(os.environ), timeout=0.2, log_path=tmp_path / "timeout.log")


def test_child_environment_isolated_and_maps_visible_indices(tmp_path):
    original = {"PATH": "safe", "BEAM_REPAIR_SOLUTIONS_CSV": "unrelated.csv", "BEAM_WEIGHT_DIR": "wrong",
                "WORLD_SIZE": "8", "RANK": "3", "CUDA_VISIBLE_DEVICES": "GPU-a,GPU-b,GPU-c",
                "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_LAUNCH_BLOCKING": "1", "NCCL_DEBUG": "TRACE",
                "STREAM4_BATCH_ALIGNMENT": "999", "TORCHELASTIC_RUN_ID": "inherited", "PUBLISH_RESULTS": "1"}
    env = child_environment((2, 0), tmp_path, original)
    assert env["CUDA_VISIBLE_DEVICES"] == "GPU-c,GPU-a"
    assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert env["BEAM_NCCL_ID_FILE"] == str(tmp_path / "nccl-id.bin")
    assert not any(k in env for k in ("RANK", "WORLD_SIZE", "BEAM_WEIGHT_DIR", "BEAM_REPAIR_SOLUTIONS_CSV",
                                     "CUDA_LAUNCH_BLOCKING", "NCCL_DEBUG", "STREAM4_BATCH_ALIGNMENT", "PUBLISH_RESULTS"))
    assert original["WORLD_SIZE"] == "8"


@pytest.mark.parametrize("moves,outputs,world,beam,parents,rows", [
    (3, 1, 2, 7, 4, 12), (24, 24, 2, 7, 4, 4), (24, 1, 2, 7, 4, 96),
    (255, 255, 8, 1, 1, 1), (24, 24, 3, 30000, 8192, 8192),
])
def test_microbatch_uses_largest_real_rank(moves, outputs, world, beam, parents, rows):
    from cayleypy_native.backend import microbatch_environment
    env, metadata = microbatch_environment(SimpleNamespace(move_count=moves),
        SimpleNamespace(manifest={"output_dim": outputs}), beam, world)
    assert int(env.get("BEAM_B_MICRO", "8192")) == rows
    assert metadata["derived_parent_batch"] == parents
    assert metadata["derived_candidates_per_slot"] == parents * moves
    assert set(env) <= {"BEAM_B_MICRO"}


@pytest.mark.parametrize("heads,inner", [([1, 8], 2), ([8, 1], 2), ([8, 8], 11)])
def test_microbatch_blend_slot_counts_parents_and_chunks_scalar_work(heads, inner):
    from cayleypy_native.backend import microbatch_environment
    model = SimpleNamespace(backend="ensemble", manifest={
        "output_dim": heads[0], "ensemble_output_dims": heads, "ensemble": {"models": [{}, {}]}})
    env, metadata = microbatch_environment(SimpleNamespace(move_count=8), model, 21, 2, row_limit=17)
    assert env["BEAM_B_MICRO"] == "11"
    assert int(env.get("BEAM_ENSEMBLE_INFERENCE_MICRO", "11")) == inner
    assert metadata["inference_parent_batch"] == inner
    assert metadata["derived_candidates_per_slot"] == 88


def test_microbatch_rejects_partial_scalar_expansion_and_bounds_signed_union():
    from cayleypy_native.backend import microbatch_environment
    contract = SimpleNamespace(move_count=3)
    with pytest.raises(NativeUnavailable, match="one parent"):
        microbatch_environment(contract, SimpleNamespace(manifest={"output_dim": 1}), 7, 2, row_limit=2)
    env, metadata = microbatch_environment(contract, SimpleNamespace(manifest={"output_dim": 3}),
        2**31, 1, row_limit=2**32 - 1)
    parents = int(env["BEAM_B_MICRO"])
    assert 2 * parents * 3 < 2**31 <= 2 * (parents + 1) * 3
    assert not metadata["adjusted_for_small_beam"]


def test_microbatch_cutlass_flat_epilogue_accounts_for_unsigned_launch_rounding():
    from cayleypy_native.backend import microbatch_environment
    # (2**16 - 8) * (2**16 + 8) fits uint32 until launch adds 255.
    rows = 2**16 - 8
    model = SimpleNamespace(backend="mlp", manifest={"output_dim": 8, "hd2": 2**16 + 8})
    args = (SimpleNamespace(move_count=8), model, rows, 1)
    env, _ = microbatch_environment(*args, row_limit=rows, inference_backend="cutlass")
    assert int(env["BEAM_B_MICRO"]) == rows - 1
    model.manifest["normalization"] = "layernorm"
    env, _ = microbatch_environment(*args, row_limit=rows, inference_backend="cutlass")
    assert int(env["BEAM_B_MICRO"]) == rows


@pytest.mark.parametrize("moves,outputs,beam", [(3, 1, 65536), (24, 1, 65536), (24, 24, 2**24)])
def test_fitting_beam_keeps_native_default_microbatch(moves, outputs, beam):
    from cayleypy_native.backend import microbatch_environment
    env, metadata = microbatch_environment(SimpleNamespace(move_count=moves),
        SimpleNamespace(manifest={"output_dim": outputs}), beam, 2)
    assert env == {}
    assert metadata["configured_row_budget"] == 8192
    assert not metadata["adjusted_for_small_beam"]


@pytest.mark.parametrize(
    "max_steps,radius,expected",
    [(1, 12, (1, 0)), (4, 12, (1, 3)), (4, 2, (2, 2)), (4, 0, (4, 0))],
)
def test_touch_bfs_depth_budget_reserves_suffix_inside_max_steps(max_steps, radius, expected):
    from cayleypy_native.backend import native_depth_budget

    assert native_depth_budget(max_steps, radius) == expected


def test_native_depth_budget_uses_rust_extension_when_available(monkeypatch):
    import cayleypy_native.backend as backend
    from multigpubeamsearch import rust_control

    calls = []

    def native_budget(max_steps, radius):
        calls.append((max_steps, radius))
        return 77, 2

    monkeypatch.setattr(
        rust_control,
        "extension",
        lambda: SimpleNamespace(native_depth_budget=native_budget),
    )

    assert backend.native_depth_budget(4, 2) == (77, 2)
    assert calls == [(4, 2)]


def test_native_depth_budget_keeps_python_fallback_without_rust_method(monkeypatch):
    import cayleypy_native.backend as backend
    from multigpubeamsearch import rust_control

    monkeypatch.setattr(rust_control, "extension", lambda: SimpleNamespace())

    assert backend.native_depth_budget(4, 12) == (1, 3)


def test_rust_extension_exposes_native_depth_budget():
    from multigpubeamsearch.rust_control import extension

    native = extension()
    assert native.native_depth_budget(4, 12) == (1, 3)
    assert native.native_depth_budget(0, 12) == (0, 0)


@pytest.mark.parametrize(
    "max_steps,radius,expected",
    [
        (2**64, 3, (2**64 - 3, 3)),
        (10, 2**32, (1, 9)),
    ],
)
def test_native_depth_budget_falls_back_outside_rust_integer_ranges(
    monkeypatch, max_steps, radius, expected
):
    import cayleypy_native.backend as backend
    from multigpubeamsearch import rust_control

    calls = []

    def native_budget(max_steps, radius):
        calls.append((max_steps, radius))
        return 77, 2

    monkeypatch.setattr(
        rust_control,
        "extension",
        lambda: SimpleNamespace(native_depth_budget=native_budget),
    )

    assert backend.native_depth_budget(max_steps, radius) == expected
    assert calls == []


def test_touch_bfs_entry_budget_uses_rust_extension_when_available(monkeypatch):
    import cayleypy_native.backend as backend
    from multigpubeamsearch import rust_control

    calls = []

    def native_budget(move_count, radius, max_entries):
        calls.append((move_count, radius, max_entries))
        return 77

    monkeypatch.setattr(
        rust_control,
        "extension",
        lambda: SimpleNamespace(touch_bfs_worst_case_entries=native_budget),
    )

    assert backend.touch_bfs_worst_case_entries(3, 2, 100) == 77
    assert calls == [(3, 2, 100)]


def test_touch_bfs_entry_budget_keeps_python_fallback_without_rust_method(monkeypatch):
    import cayleypy_native.backend as backend
    from multigpubeamsearch import rust_control

    monkeypatch.setattr(rust_control, "extension", lambda: SimpleNamespace())

    assert backend.touch_bfs_worst_case_entries(3, 2, 13) == 13


@pytest.mark.parametrize(
    "move_count,radius,max_entries,expected",
    [
        (2**32, 0, 2, 1),
        (1, 13, 14, 14),
        (1, 1, 2**64, 2),
    ],
)
def test_touch_bfs_entry_budget_falls_back_outside_rust_ranges(
    monkeypatch, move_count, radius, max_entries, expected
):
    import cayleypy_native.backend as backend
    from multigpubeamsearch import rust_control

    calls = []

    def native_budget(*args):
        calls.append(args)
        return 77

    monkeypatch.setattr(
        rust_control,
        "extension",
        lambda: SimpleNamespace(touch_bfs_worst_case_entries=native_budget),
    )

    assert backend.touch_bfs_worst_case_entries(move_count, radius, max_entries) == expected
    assert calls == []


def test_rust_extension_exposes_touch_bfs_entry_budget():
    from multigpubeamsearch.rust_control import extension

    native = extension()
    assert native.touch_bfs_worst_case_entries(3, 2, 13) == 13
    assert native.touch_bfs_worst_case_entries(33, 1, 34) == 34
    with pytest.raises(ValueError, match="touch BFS entries capacity exceeded"):
        native.touch_bfs_worst_case_entries(3, 2, 12)


@pytest.mark.parametrize("value", [0, -1, True, 1.5, 2**64])
def test_touch_bfs_entry_budget_must_be_a_positive_integer(value):
    with pytest.raises(ValueError, match="touch_bfs_max_entries"):
        NativeOptions(touch_bfs_max_entries=value)


def test_runtime_unavailable_before_process_creation(monkeypatch, tmp_path):
    import cayleypy_native.backend as backend
    monkeypatch.setattr(backend.platform, "system", lambda: "Windows")
    with pytest.raises(NativeUnavailable, match="Linux"):
        runtime_devices(object(), NativeOptions(cache_dir=tmp_path))
    monkeypatch.setattr(backend.platform, "system", lambda: "Linux")
    monkeypatch.setenv("LOCAL_RANK", "0")
    with pytest.raises(NativeUnavailable, match="torchrun"):
        runtime_devices(object(), NativeOptions(cache_dir=tmp_path))


def test_runtime_devices_supports_pypi_graph_device_and_explicit_override(monkeypatch, tmp_path):
    import torch
    import cayleypy_native.backend as backend
    import cayleypy_native.build as build
    monkeypatch.setattr(backend.platform, "system", lambda: "Linux")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(build, "prerequisites", lambda options: None)
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "TORCHELASTIC_RUN_ID"):
        monkeypatch.delenv(key, raising=False)
    options = NativeOptions(cache_dir=tmp_path)
    assert runtime_devices(SimpleNamespace(device=torch.device("cuda:1")), options) == (1,)
    assert runtime_devices(SimpleNamespace(device=torch.device("cpu")), options) == (0, 1)
    assert runtime_devices(SimpleNamespace(device=torch.device("cpu")),
                           NativeOptions(cache_dir=tmp_path, devices=(0,))) == (0,)


def test_touch_bfs_capability_uses_the_effective_radius_during_preparation(monkeypatch, tmp_path):
    import torch
    import cayleypy_native.build as build
    from cayleypy_native.backend import prepare_runtime

    contract = SimpleNamespace(move_count=33)
    options = NativeOptions(cache_dir=tmp_path, touch_bfs_radius=1)
    with pytest.raises(NativeUnavailable, match="32 generators"):
        prepare_runtime(contract, object(), options, tmp_path, (0,))

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: (8, 0))
    monkeypatch.setattr(build, "ensure_runner", lambda *args: (tmp_path / "runner", {"test_only": True}))
    model = SimpleNamespace(backend="mlp", manifest={"dtype": "fp16", "output_dim": 1})
    runtime = prepare_runtime(contract, model, options, tmp_path, (0,), touch_bfs_radius=0)
    assert runtime.build_metadata == {"test_only": True}


def test_runtime_preparation_rechecks_cached_nccl_bytes(monkeypatch, tmp_path):
    import hashlib
    import torch
    import cayleypy_native.build as build
    from multigpubeamsearch import nccl_digest
    from cayleypy_native.backend import prepare_runtime

    source, cache_root = tmp_path / "source", tmp_path / "cache"
    (source / "tools").mkdir(parents=True)
    (source / "CMakeLists.txt").write_text("production_runner", encoding="utf-8")
    (source / "tools" / "production_runner.cu").write_text("", encoding="utf-8")
    build_dir = cache_root / "builds" / "fixture"
    build_dir.mkdir(parents=True)
    (build_dir / "native-build.json").write_text("{}", encoding="utf-8")
    include, libdir = tmp_path / "include", tmp_path / "lib"
    include.mkdir()
    libdir.mkdir()
    (include / "nccl.h").write_bytes(b"header")
    library = libdir / "libnccl.so.2"
    library.write_bytes(b"first nccl bytes")
    monkeypatch.setattr(build, "_nccl_locations", lambda: [(include, libdir)])
    monkeypatch.setattr(build, "prerequisites", lambda options: dict(cxx="c++", nvcc="nvcc", cmake="cmake"))
    monkeypatch.setattr(build, "source_digest", lambda *args, **kwargs: "source")
    monkeypatch.setattr(build, "toolchain_identity", lambda programs: {})
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: (8, 0))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda d: "mock GPU")
    specifications = []
    current_specification = []
    actual_build_key = build.build_key

    def capture_key(specification):
        specifications.append((specification["nccl"], actual_build_key(specification)))
        current_specification[:] = [dict(specification)]
        return "fixture"

    monkeypatch.setattr(build, "build_key", capture_key)
    monkeypatch.setattr(build, "validate_runner",
                        lambda *args: dict(current_specification[0], build_key="fixture"))
    partitions = []
    original_partition = nccl_digest._digest_partition

    def capture_partition(*args):
        partitions.append(True)
        return original_partition(*args)

    monkeypatch.setattr(nccl_digest, "_digest_partition", capture_partition)
    digest_cache = nccl_digest.ChunkDigestCache(chunk_bytes=4, workers=2)
    options = NativeOptions(source_dir=source, cutlass_dir=tmp_path, cache_dir=cache_root,
                            inference_backend="cutlass", autotune=False)
    model = SimpleNamespace(backend="mlp", manifest={"dtype": "fp16", "output_dim": 1})
    contract = SimpleNamespace(state_len=8, move_count=2)
    for _ in range(2):
        prepare_runtime(contract, model, options, tmp_path / "run", (0,), nccl_digest_cache=digest_cache)
    assert partitions
    assert specifications[0] == specifications[1]
    library.write_bytes(b"other nccl bytes")
    prepare_runtime(contract, model, options, tmp_path / "run", (0,), nccl_digest_cache=digest_cache)
    assert specifications[-1][0]["library_sha256"] == hashlib.sha256(library.read_bytes()).hexdigest()
    assert specifications[-1][1] != specifications[0][1]


def test_touch_bfs_worst_case_allocation_is_rejected_before_cuda_or_build(monkeypatch, tmp_path):
    import torch
    from cayleypy_native.backend import prepare_runtime

    monkeypatch.setattr(torch.cuda, "get_device_capability",
                        lambda device: pytest.fail("unsafe touch-BFS reached CUDA preparation"))
    model = SimpleNamespace(backend="mlp", manifest={"dtype": "fp16", "output_dim": 1})
    options = NativeOptions(cache_dir=tmp_path, touch_bfs_radius=5,
                            touch_bfs_max_entries=1_048_576)
    with pytest.raises(NativeUnavailable, match="worst-case.*1,048,576"):
        prepare_runtime(SimpleNamespace(move_count=24), model, options, tmp_path, (0,))


def test_bf16_requires_sm80_before_build_or_launch(monkeypatch, tmp_path):
    import torch
    from cayleypy_native.backend import prepare_runtime
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: (7, 5) if d == 1 else (8, 6))
    with pytest.raises(NativeUnavailable, match="BF16.*SM80"):
        prepare_runtime(SimpleNamespace(move_count=24), SimpleNamespace(backend="mlp", manifest={"dtype": "bf16", "output_dim": 1}),
                        NativeOptions(cache_dir=tmp_path), tmp_path, (0, 1))


def test_fp16_requires_sm75_before_build_or_launch(monkeypatch, tmp_path):
    import torch
    from cayleypy_native.backend import prepare_runtime
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: (6, 1))
    model = SimpleNamespace(backend="mlp", manifest={"dtype": "fp16", "output_dim": 1})
    with pytest.raises(NativeUnavailable, match="SM75"):
        prepare_runtime(SimpleNamespace(move_count=3), model, NativeOptions(cache_dir=tmp_path), tmp_path, (0,))


@pytest.mark.parametrize("outputs", [2, 3, 18])
def test_q_head_alignment_is_unavailable_before_build_or_launch(tmp_path, outputs):
    from cayleypy_native.backend import prepare_runtime
    model = SimpleNamespace(backend="mlp", manifest={"dtype": "fp16", "output_dim": outputs})
    with pytest.raises(NativeUnavailable, match="Q-head.*multiple of 8"):
        prepare_runtime(SimpleNamespace(move_count=outputs), model,
                        NativeOptions(cache_dir=tmp_path, inference_backend="cutlass"), tmp_path, (0,))


@pytest.mark.parametrize("outputs", [1, 8, 24])
def test_scalar_and_aligned_q_heads_reach_build_preparation(monkeypatch, tmp_path, outputs):
    import torch
    import cayleypy_native.build as build
    from cayleypy_native.backend import prepare_runtime
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: (8, 6))
    monkeypatch.setattr(build, "ensure_runner", lambda *args: (tmp_path / "test-only-runner", {"test_only": True}))
    model = SimpleNamespace(backend="mlp", manifest={"dtype": "fp16", "output_dim": outputs})
    runtime = prepare_runtime(SimpleNamespace(move_count=24 if outputs == 1 else outputs), model,
                              NativeOptions(cache_dir=tmp_path), tmp_path, (0,))
    assert runtime.architectures == (86,)
    assert runtime.build_metadata == {"test_only": True}


@pytest.mark.skipif(os.name != "posix", reason="Linux process-group behavior requires POSIX")
def test_timeout_kills_descendant_process(tmp_path):
    import time
    marker = tmp_path / "child-survived"
    child = f"import time; from pathlib import Path; time.sleep(1.2); Path({str(marker)!r}).write_text('survived')"
    parent = f"import subprocess,sys,time; subprocess.Popen([sys.executable,'-c',{child!r}]); time.sleep(30)"
    with pytest.raises(NativeBackendError, match="timed out"):
        run_process([sys.executable, "-c", parent], cwd=tmp_path, env=dict(os.environ), timeout=0.3,
                    log_path=tmp_path / "tree-timeout.log")
    time.sleep(1.3)
    assert not marker.exists()


@pytest.mark.parametrize('model_backend,discover,k1,k2', [
    ('mlp', False, 12, 'auto'), ('ensemble', False, 12, 'auto'),
    ('ensemble', True, 12, 'auto'), ('ensemble', True, 1, 2)])
def test_run_native_writes_unquoted_id_quoted_state_and_preserves_move_order(
        monkeypatch, tmp_path, model_backend, discover, k1, k2):
    import torch
    import cayleypy_native.backend as backend
    import cayleypy_native.build as build
    contract = SimpleNamespace(state_len=2, move_count=2, start=(1, 0), center=(0, 1), graph_hash="graph",
        replay=lambda path: tuple(path) == (1,),
        to_puzzle_info=lambda: {"central_state": [0, 1], "generators": {"m0": [0, 1], "m1": [1, 0]}})
    model = SimpleNamespace(weights_dir=tmp_path / "weights", backend="mlp", artifact_hash="model", manifest={"dtype": "fp16", "output_dim": 1})
    model.backend = model_backend
    if model_backend == 'ensemble':
        model.manifest['ensemble'] = {'models': [{'weights_dir': 'member'}]}
        model.manifest['ensemble_output_dims'] = [1]
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: (7, 5))
    nccl_dir = tmp_path / "test-only-nccl"
    nccl_dir.mkdir()
    nccl_library = nccl_dir / "libnccl.so.2"
    nccl_library.write_bytes(b"test-only library bytes")
    original_nccl = nccl_library.read_bytes()
    nccl_sha = build.file_sha256(nccl_library)
    fake_runner = tmp_path / "test-only-runner"
    fake_runner.write_bytes(b"test-only runner bytes")
    monkeypatch.setattr(build, "ensure_runner", lambda *args: (fake_runner,
                        {"test_only": True, "binary_sha256": build.file_sha256(fake_runner),
                         "nccl": {"library": str(nccl_library), "library_sha256": nccl_sha}}))
    monkeypatch.setenv("LD_LIBRARY_PATH", "/unrelated/library/path")
    observed = {}

    def fake_process(command, **kwargs):
        assert (kwargs["cwd"] / "test_results").is_dir(), "native solution logging requires private test_results"
        assert Path(command[0]) == kwargs["cwd"] / "production_runner"
        assert Path(command[0]).read_bytes() == b"test-only runner bytes"
        nccl_library.write_bytes(b"replacement after verified NCCL snapshot")
        loader_dirs = kwargs["env"]["LD_LIBRARY_PATH"].split(os.pathsep)
        assert Path(loader_dirs[0]) == kwargs["cwd"] / "runtime-libs"
        assert (Path(loader_dirs[0]) / "libnccl.so.2").read_bytes() == original_nccl
        observed.update(command=command, **kwargs)
        kwargs["log_path"].write_text("GLOBAL_BEAM_WIDTH_EFFECTIVE=1000\npuzzle_solved=1 puzzle_id=0 seconds=0.1 solution_length=1 solution=m1\n")
        return 0.1

    monkeypatch.setattr(backend, "run_process", fake_process)
    # This protocol fixture uses a labelled fake model; real byte rehashing has
    # its own artifact-backed regression test below.
    monkeypatch.setattr(backend, "verify_prepared_model", lambda *args: None)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    if discover:
        monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda d: SimpleNamespace(
            multi_processor_count=10, max_threads_per_multi_processor=1536, total_memory=1 << 30))
        from multigpubeamsearch import autotune,maximum_beam,inference_admission,pipeline_autotune
        measured=[]
        prepare = backend.prepare_runtime
        def restricted_profile(*args, **kwargs):
            runtime = prepare(*args, **kwargs)
            # A cold profile too small for a scalar expansion cannot cap a
            # measured blend. The admitted parent below evaluates two children.
            runtime.profile["inference_row_limit"] = 1
            return runtime
        monkeypatch.setattr(backend, "prepare_runtime", restricted_profile)
        def inference(contract,model,runtime,options,devices,width,*args,domain,
                      forward_depth_limit, unresolved_width_ceiling):
            assert forward_depth_limit == 1 and unresolved_width_ceiling is None
            assert args[-1]["BEAM_STREAM2_SUFFIX_RADIUS"] == str(0 if k2 == "auto" else k2)
            assert width == 1000 and domain['probe_cap'] == 1
            assert not {"BEAM_B_MICRO", "BEAM_ENSEMBLE_INFERENCE_MICRO"}.intersection(args[-1])
            return dict(parent_batch=1,reserve_bytes=100,phase='inference_verified',
                estimate={'median':.0001},signature={'requested_beam_width':width})
        monkeypatch.setattr(autotune,'tune_inference',inference)
        monkeypatch.setattr(maximum_beam,'capacity_seed',lambda x:dict(x))
        def capacity(*args,**kwargs):
            # Mutating probe state must not leak into the real execution.
            args[3]['BEAM_SHARD_COUNT']='128'
            return dict(effective_beam=8192,profile={'BEAM_SHARD_COUNT':'128'},
                search_complete=False,wall_seconds=.1)
        monkeypatch.setattr(maximum_beam,'discover_capacity',capacity)
        class Session:
            def close(self):pass
        monkeypatch.setattr(inference_admission,'admit_inference',
            lambda *args,**kwargs:(args[-1],Session()))
        def downstream(contract,model,runtime,options,devices,width,run,env,*args,**kwargs):
            measured.append(width)
            if width==1000:assert 'BEAM_SHARD_COUNT' not in env
            return dict(phase='pipeline_measured',pipeline_verified=True,
                measurement_scope='full_requested_frontier',
                environment={'BEAM_B_MICRO':'1','BEAM_ENSEMBLE_INFERENCE_MICRO':'1'})
        monkeypatch.setattr(pipeline_autotune,'tune_downstream',downstream)
    options = NativeOptions(cache_dir=tmp_path, touch_bfs_radius=k1, touch_bfs_max_entries=12345,
        stream2_suffix_radius=k2, stream2_suffix_backend="composed_permutations",
        autotune=discover,calibration_discover_capacity=discover,calibration_full_frontier=discover,
        report_calibration=False)
    outcome = backend.run_native(contract, model, options, 1000, 4, tmp_path / "run", (0,))
    assert outcome.path == (1,)
    if discover:
        assert measured==[1000]
        capacity_report=outcome.metadata['profile']['maximum_beam']
        assert capacity_report.get('full_step_verified',False) is False
        assert capacity_report['search_complete'] is False
        assert outcome.metadata['requested_beam_width']==1000
        assert capacity_report['execution_width_changed'] is False
    assert (tmp_path / "run/test.csv").read_text() == 'initial_state_id,initial_state\n0,"1,0"\n'
    assert list(json.loads((tmp_path / "run/puzzle_info.json").read_text())["generators"]) == ["m0", "m1"]
    assert observed["command"][-5:] == ["0", "1", "1000", "1", "0"]
    assert observed["env"]["BEAM_RUNTIME_CONFIG_MODE"] == "auto"
    if model_backend == 'ensemble':
        assert observed['env']['BEAM_STREAM1_EXECUTOR'] == 'libtorch_eager'
        assert observed['env']['BEAM_BLEND_DIR'] == str(model.weights_dir)
    reverse, scan = (3, 0) if k2 == "auto" else (1, 2)
    assert observed["env"]["BEAM_SOLVED_NEIGHBORHOOD_RADIUS"] == str(reverse)
    assert observed["env"]["BEAM_STREAM2_SUFFIX_RADIUS"] == str(scan)
    assert observed["env"]["BEAM_STREAM2_SUFFIX_BACKEND"] == "composed_permutations"
    assert observed["env"]["BEAM_AUTO_GOAL"] == "0"
    assert observed["env"]["BEAM_SOLVED_NEIGHBORHOOD_MAX_ENTRIES"] == "12345"
    assert outcome.metadata["requested_max_steps"] == 4
    assert outcome.metadata["native_forward_depth_limit"] == 1
    assert outcome.metadata["configured_touch_bfs_radius"] == k1
    assert outcome.metadata["effective_touch_bfs_radius"] == reverse
    assert outcome.metadata["effective_stream2_suffix_radius"] == scan
    assert json.loads((tmp_path / "run/runtime-config.json").read_text())["search_budget"] == {
        "requested_max_steps": 4,
        "native_forward_depth_limit": 1,
        "configured_touch_bfs_radius": k1,
        "effective_touch_bfs_radius": reverse,
        "configured_stream2_suffix_radius": k2,
        "effective_stream2_suffix_radius": scan,
        "stream2_suffix_backend": "composed_permutations",
        "goal_automatic": False,
        "touch_bfs_max_entries": 12345,
        "touch_bfs_worst_case_entries": 15 if k2 == "auto" else 3,
    }
    expected_parents = 1 if discover else 1000
    rows_per_parent = 2 if model_backend == "mlp" else 1
    assert int(observed["env"]["BEAM_B_MICRO"]) == expected_parents * rows_per_parent
    assert outcome.metadata["microbatch"]["derived_parent_batch"] == expected_parents
    assert observed["env"]["BEAM_HISTORY_MODE"] == "disk"
    assert observed["env"]["LD_LIBRARY_PATH"] == str(tmp_path / "run/runtime-libs") + os.pathsep + "/unrelated/library/path"
    monkeypatch.setattr(backend, "run_process", lambda *args, **kwargs: pytest.fail("changed NCCL must prevent launch"))
    with pytest.raises(NativeBackendError, match="NCCL library changed"):
        backend.run_native(contract, model, options, 1000, 4, tmp_path / "run-replaced", (0,))


def test_worker_uses_private_model_and_runner_snapshots_before_launch(monkeypatch, tmp_path):
    import cayleypy_native.backend as backend
    from cayleypy_native.backend import PreparedRuntime
    from cayleypy_native.build import file_sha256, shape_contract
    from cayleypy_native.models import NativeModel, prepare_model

    contract = SimpleNamespace(
        state_len=2,
        num_classes=2,
        move_count=2,
        start=(1, 0),
        center=(0, 1),
        graph_hash="a" * 64,
        replay=lambda path: tuple(path) == (1,),
        to_puzzle_info=lambda: {"central_state": [0, 1], "generators": {"m0": [0, 1], "m1": [1, 0]}},
    )
    weights = tmp_path / "caller-weights"
    weights.mkdir()
    manifest = {
        "state_len": 2,
        "num_classes": 2,
        "hd1": 8,
        "hd2": 8,
        "nrd": 1,
        "output_dim": 1,
        "dtype": "fp16",
        "normalization": "batchnorm_folded",
        "graph_hash": contract.graph_hash,
    }
    (weights / "manifest.json").write_text(json.dumps(manifest))
    counts = {
        "input_weight_hxk": 32,
        "input_bias": 8,
        "hidden_weight_hxk": 64,
        "hidden_bias": 8,
        "output_weight_hxk": 8,
        "output_bias": 1,
        "residual0_fc1_weight_hxk": 64,
        "residual0_fc1_bias": 8,
        "residual0_fc2_weight_hxk": 64,
        "residual0_fc2_bias": 8,
    }
    for name, count in counts.items():
        (weights / f"{name}.fp16").write_bytes(b"\0" * (count * 2))
    model = prepare_model(NativeModel(weights, contract.graph_hash), contract, NativeOptions(), tmp_path / "prepare")

    runner = tmp_path / "runner"
    runner.write_bytes(b"test-only runner")
    nccl_library = tmp_path / "libnccl.so.2"
    nccl_library.write_bytes(b"test-only NCCL")
    metadata = {
        "shape": shape_contract(contract),
        "backend": "mlp",
        "binary_sha256": file_sha256(runner),
        "nccl": {"library": str(nccl_library), "library_sha256": file_sha256(nccl_library)},
    }
    runtime = PreparedRuntime(runner, metadata, (75,))
    original_runner = runner.read_bytes()
    (weights / "output_bias.fp16").write_bytes(b"\x01\x00")  # Same-size caller mutation.

    def fake_process(command, **kwargs):
        launched_runner = Path(command[0])
        assert launched_runner == kwargs["cwd"] / "production_runner"
        assert launched_runner != runner.resolve()
        assert launched_runner.read_bytes() == original_runner
        runner.write_bytes(b"replacement after verified launch snapshot")
        assert launched_runner.read_bytes() == original_runner
        launched_weights = Path(kwargs["env"]["BEAM_WEIGHT_DIR"])
        assert launched_weights == model.weights_dir
        assert launched_weights != weights.resolve()
        assert (launched_weights / "output_bias.fp16").read_bytes() == b"\x00\x00"
        kwargs["log_path"].write_text(
            "GLOBAL_BEAM_WIDTH_EFFECTIVE=16\n"
            "puzzle_solved=1 puzzle_id=0 seconds=0.1 solution_length=1 solution=m1\n"
        )
        return 0.1

    monkeypatch.setattr(backend, "run_process", fake_process)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    outcome = backend.run_native(contract, model, NativeOptions(cache_dir=tmp_path), 16, 2,
                                 tmp_path / "run", (0,), runtime=runtime)
    assert outcome.path == (1,)

    runner.write_bytes(original_runner)
    (model.weights_dir / "output_bias.fp16").write_bytes(b"\x02\x00")
    monkeypatch.setattr(backend, "run_process",
                        lambda *a, **k: pytest.fail("changed private snapshot reached worker launch"))
    with pytest.raises(NativeBackendError, match="model artifact changed before launch"):
        backend.run_native(contract, model, NativeOptions(cache_dir=tmp_path), 16, 2,
                           tmp_path / "run-tampered", (0,), runtime=runtime)


def _rank_stream_fixture(root, rank, *, terminal=False, beam=8192):
    directory = root / "test-session" / "attempt_0" / str(rank)
    directory.mkdir(parents=True)
    stdout = f"WORLD_SIZE=2\nLOCAL_RANK={rank}\nCUDA_DEVICE_LOCAL_RANK={rank}\nGLOBAL_BEAM_WIDTH_EFFECTIVE={beam}\n"
    if terminal:
        stdout += "puzzle_solved=1 puzzle_id=0 seconds=0.1 solution_length=1 solution=m1\n"
    (directory / "stdout.log").write_text(stdout)
    (directory / "stderr.log").write_text(f"rank {rank} diagnostic\n")


@pytest.mark.parametrize("mode, owner", [
    ("success", {}),
    ("success", {"stream3_owner_tiled": True}),
    ("success", {"stream5_shared_slot": True}),
    ("failed_partial", {}),
    ("successful_missing_rank", {}),
])
def test_multirank_redirects_merge_even_on_failure(monkeypatch, tmp_path, mode, owner):
    import torch
    import multigpubeamsearch.local_launcher as local_launcher
    import cayleypy_native.backend as backend
    import cayleypy_native.build as build
    contract = SimpleNamespace(state_len=2, move_count=2, start=(1, 0), center=(0, 1), graph_hash="graph",
        replay=lambda path: tuple(path) == (1,),
        to_puzzle_info=lambda: {"central_state": [0, 1], "generators": {"m0": [0, 1], "m1": [1, 0]}})
    model = SimpleNamespace(weights_dir=tmp_path / "weights", backend="mlp", artifact_hash="model",
                            manifest={"dtype": "fp16", "output_dim": 1})
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: (7, 5))
    fake_runner = tmp_path / "test-only-runner"
    fake_runner.write_bytes(b"test-only runner bytes")
    nccl_library = tmp_path / "libnccl.so.2"
    nccl_library.write_bytes(b"test-only NCCL")
    monkeypatch.setattr(build, "ensure_runner", lambda *args: (
        fake_runner, {"test_only": True, "binary_sha256": build.file_sha256(fake_runner),
                      "nccl": {"library": str(nccl_library),
                               "library_sha256": build.file_sha256(nccl_library)}}))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    run = tmp_path / "run"
    options = NativeOptions(cache_dir=tmp_path, **owner)
    monkeypatch.setenv("BEAM_STREAM3_OWNER_TILED", "1")
    monkeypatch.setenv("BEAM_STREAM5_SHARED_SLOT", "1")

    def fake_process(command, **kwargs):
        assert (kwargs["cwd"] / "test_results").is_dir()
        assert kwargs['worker_logs'] == run / 'worker-logs'
        assert kwargs['world_size'] == 2
        assert kwargs["env"].get("BEAM_STREAM3_OWNER_TILED") == ("1" if owner.get("stream3_owner_tiled") else None)
        assert kwargs["env"].get("BEAM_STREAM5_SHARED_SLOT") == ("1" if owner.get("stream5_shared_slot") else None)
        assert str(run / "production_runner") in command
        assert (run / "production_runner").read_bytes() == b"test-only runner bytes"
        assert kwargs["log_path"] == run / "launcher.log"
        kwargs["log_path"].write_text("test-only launcher diagnostic\n")
        _rank_stream_fixture(run / "worker-logs", 0, terminal=True, beam=7)
        if mode == "success":
            _rank_stream_fixture(run / "worker-logs", 1, beam=7)
        if mode == "failed_partial":
            raise NativeBackendError("native process failed rc=7")
        return 0.2

    monkeypatch.setattr(local_launcher, "run_local_ranks", fake_process)
    # This log-merging fixture uses a labelled fake model rather than weights.
    monkeypatch.setattr(backend, "verify_prepared_model", lambda *args: None)
    if mode == "success":
        result = backend.run_native(contract, model, options, 7, 1, run, (0, 1))
        assert result.path == (1,) and result.metadata["worker_logs_complete"]
        assert len(result.metadata["worker_streams"]) == 4
    else:
        reason = "rc=7" if mode == "failed_partial" else "incomplete native worker logs"
        with pytest.raises(NativeBackendError, match=reason):
            backend.run_native(contract, model, options, 7, 1, run, (0, 1))
    combined = (run / "native.log").read_text()
    assert "[launcher]" in combined and "test-only launcher diagnostic" in combined
    assert "[rank 0 stdout.log]" in combined and "[rank 0 stderr.log]" in combined
    assert "rank 0 diagnostic" in combined
    if mode != "success":
        assert "[log collection diagnostics]" in combined


def test_rank_log_collection_rejects_unexpected_rank_and_does_not_read_it(tmp_path):
    from cayleypy_native.backend import collect_worker_logs
    root = tmp_path / "worker-logs"
    for rank in range(3):
        _rank_stream_fixture(root, rank)
    (root / "test-session" / "attempt_0" / "2" / "stdout.log").write_text("UNEXPECTED_LOG_MUST_NOT_BE_READ")
    launcher, combined = tmp_path / "launcher.log", tmp_path / "native.log"
    launcher.write_text("launcher\n")
    with pytest.raises(NativeBackendError, match="rank directory set"):
        collect_worker_logs(root, launcher, combined, 2, strict=True)
    assert "UNEXPECTED_LOG_MUST_NOT_BE_READ" not in combined.read_text()


def test_rank_log_collection_does_not_follow_stream_symlink(tmp_path):
    from cayleypy_native.backend import collect_worker_logs
    root = tmp_path / "worker-logs"
    _rank_stream_fixture(root, 0)
    _rank_stream_fixture(root, 1)
    outside = tmp_path / "unrelated.log"
    outside.write_text("UNRELATED_LOG_MUST_NOT_BE_READ")
    redirected = root / "test-session" / "attempt_0" / "1" / "stdout.log"
    redirected.unlink()
    try:
        redirected.symlink_to(outside)
    except OSError:
        pytest.skip("creating a symlink is not permitted on this host")
    launcher, combined = tmp_path / "launcher.log", tmp_path / "native.log"
    launcher.write_text("launcher\n")
    with pytest.raises(NativeBackendError, match="unsafe rank stream"):
        collect_worker_logs(root, launcher, combined, 2, strict=True)
    assert "UNRELATED_LOG_MUST_NOT_BE_READ" not in combined.read_text()
