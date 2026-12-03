"""The experimental Rust session owns rank workers behind NativeSession."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from multigpubeamsearch.contracts import GraphContract
from multigpubeamsearch.errors import NativeBackendError
from multigpubeamsearch.options import NativeOptions, NativeOutcome
from multigpubeamsearch.persistent import NativeSession


def test_unknown_session_engine_is_rejected():
    with pytest.raises(ValueError, match="engine"):
        NativeSession(engine="unknown")


def test_compiled_rust_preparation_identity_builder_round_trips_fields():
    from multigpubeamsearch import rust_control
    from multigpubeamsearch.errors import NativeUnavailable

    try:
        runtime = rust_control.extension()
    except NativeUnavailable as error:
        if os.environ.get("REQUIRE_RUST_PREPARATION_IDENTITY") == "1":
            raise AssertionError(
                "installed-wheel gate requires the compiled Rust preparation API"
            ) from error
        pytest.skip("Rust extension is not built in this CPU-only job")

    assert getattr(runtime, "PREPARATION_IDENTITY_SCHEMA_VERSION", 0) >= 3
    build = getattr(runtime, "build_preparation_identity", None)
    assert callable(build), "Rust preparation identity builder is missing"
    runtime_build = {"binary_sha256": "c" * 64, "inference_backend": "cutlass"}
    result = build(
        "a" * 64,
        [4, 4, 2],
        [0, 1],
        [[1, 0]],
        "b" * 64,
        [17],
        "mlp",
        [0, 1],
        False,
        64,
        4,
        json.dumps({"inference_backend": "auto"}, sort_keys=True),
        "0,1",
        "PCI_BUS_ID",
        json.dumps(runtime_build),
    )
    assert json.loads(result) == {
        "graph_hash": "a" * 64,
        "geometry": [4, 4, 2],
        "center": [0, 1],
        "generators": [[1, 0]],
        "model_artifact_hash": "b" * 64,
        "artifact_sizes": [17],
        "model_backend": "mlp",
        "devices": [0, 1],
        "binding_scope": False,
        "beam_width": 64,
        "max_steps": 4,
        "options": {"inference_backend": "auto"},
        "cuda_visible_devices": "0,1",
        "cuda_device_order": "PCI_BUS_ID",
        "runtime_build": runtime_build,
    }


def test_compiled_rust_preparation_identity_uses_structured_options():
    from multigpubeamsearch import rust_control
    from multigpubeamsearch.errors import NativeUnavailable

    try:
        runtime = rust_control.extension()
    except NativeUnavailable as error:
        if os.environ.get("REQUIRE_RUST_PREPARATION_IDENTITY") == "1":
            raise AssertionError(
                "installed-wheel gate requires the compiled Rust preparation API"
            ) from error
        pytest.skip("Rust extension is not built in this CPU-only job")

    assert getattr(runtime, "PREPARATION_IDENTITY_SCHEMA_VERSION", 0) >= 3
    build = getattr(runtime, "build_preparation_identity", None)
    assert callable(build), "Rust preparation identity builder is missing"
    plan = {
        "backend": "cutlass",
        "policy": "cutlass-default-v1",
        "inference_row_limit": 8192,
    }
    options = {
        "inference_backend": "cutlass",
        "calibration_frontier_max_states": 1234,
        "source_dir": "/remote/project",
        "resolved_inference_plan": plan,
    }
    identity_json = build(
        "a" * 64,
        [4, 4, 2],
        [0, 1],
        [[1, 0]],
        "b" * 64,
        [17],
        "mlp",
        [0],
        False,
        64,
        4,
        json.dumps(options, sort_keys=True, allow_nan=False),
        "0",
        "PCI_BUS_ID",
        json.dumps({"binary_sha256": "c" * 64}),
    )
    identity = json.loads(identity_json)
    assert identity["options"] == {
        "inference_backend": "cutlass",
        "calibration_frontier_max_states": 1234,
        "source_dir": "/remote/project",
    }
    assert identity["resolved_inference_plan"] == plan
    assert "options_repr" not in identity

    session = runtime.SearchSession()
    assert session.begin_preparation(identity_json) is False
    session.remember_preparation(identity_json)
    assert session.begin_preparation(identity_json) is True
    changed_plan = dict(plan, inference_row_limit=4096)
    options["resolved_inference_plan"] = changed_plan
    changed_identity = build(
        "a" * 64,
        [4, 4, 2],
        [0, 1],
        [[1, 0]],
        "b" * 64,
        [17],
        "mlp",
        [0],
        False,
        64,
        4,
        json.dumps(options, sort_keys=True, allow_nan=False),
        "0",
        "PCI_BUS_ID",
        json.dumps({"binary_sha256": "c" * 64}),
    )
    assert session.begin_preparation(changed_identity) is False
    session.close()


def test_legacy_preparation_identity_extension_is_not_used_for_typed_identity(monkeypatch):
    from multigpubeamsearch import rust_control

    calls = []
    legacy = SimpleNamespace(build_preparation_identity=lambda *args: calls.append(args))
    monkeypatch.setattr(rust_control, "extension", lambda: legacy)

    assert rust_control.supports_preparation_identity() is False
    result = rust_control.build_preparation_identity(
        graph_hash="a" * 64,
        geometry=(2, 2, 1),
        center=(0, 1),
        generators=((1, 0),),
        model_artifact_hash="b" * 64,
        artifact_sizes=(17,),
        model_backend="mlp",
        devices=(0,),
        binding_scope=False,
        beam_width=64,
        max_steps=4,
        options={"inference_backend": "auto"},
        cuda_visible_devices=None,
        cuda_device_order=None,
        runtime_build=None,
    )
    assert result is None
    assert calls == []


def test_compiled_rust_session_identity_builder_round_trips_fields():
    from multigpubeamsearch import rust_control
    from multigpubeamsearch.errors import NativeUnavailable

    try:
        runtime = rust_control.extension()
    except NativeUnavailable:
        pytest.skip("Rust extension is not built in this CPU-only job")

    build = getattr(runtime, "build_session_identity", None)
    assert callable(build), "Rust session identity builder is missing"
    runtime_build = {
        "binary_sha256": "c" * 64,
        "native_library_sha256": "d" * 64,
        "rust_worker_sha256": "e" * 64,
        "abi_version": 1,
    }
    options = {
        "timeout_seconds": 300,
        "python_session_identity": {"geometry": [2, 2, 1], "binding_scope": False},
    }
    result = build(
        [0, 1], [[1, 0]], "a" * 64, "b" * 64, "mlp", [0, 1], 64, 4,
        json.dumps(runtime_build), json.dumps(options), "0,1", "PCI_BUS_ID",
    )
    assert json.loads(result) == {
        "graph": {"center": [0, 1], "generators": [[1, 0]]},
        "graph_hash": "a" * 64,
        "model_artifact_hash": "b" * 64,
        "model_backend": "mlp",
        "devices": [0, 1],
        "beam_width": 64,
        "max_steps": 4,
        "runtime_build": runtime_build,
        "options": options,
        "cuda_visible_devices": "0,1",
        "cuda_device_order": "PCI_BUS_ID",
    }


def test_rust_session_rejects_stale_terminal_protocol_before_native_build(tmp_path, monkeypatch):
    from multigpubeamsearch import native_library, rust_control
    from multigpubeamsearch.errors import NativeUnavailable
    from multigpubeamsearch.rust_resident import RustResidentWorkers

    monkeypatch.setattr(rust_control, 'extension', lambda: SimpleNamespace(SearchSession=object))
    monkeypatch.setattr(native_library, 'ensure_native_library',
                        lambda *args: pytest.fail('stale runtime must not trigger a native build'))
    with pytest.raises(NativeUnavailable, match='terminal-result v1'):
        RustResidentWorkers(['runner', '0', '4', '64'], contract=None, model=None,
            options=None, max_steps=4, devices=(0,), runtime=object(), run_dir=tmp_path,
            env={}, world=1)


@pytest.mark.parametrize("world", [1, 2])
def test_rust_session_reuses_and_releases_rank_owner(tmp_path, monkeypatch, world):
    from multigpubeamsearch import models, native_library, rust_control

    calls, owners, identity_builds = [], [], []
    session_identity_builds = []
    monkeypatch.setattr(models, "verify_prepared_model", lambda *args: None)
    worker = tmp_path / "beam-runner"
    library = tmp_path / "libbeam_native.so"
    monkeypatch.setattr(rust_control, "worker_executable", lambda: worker)
    monkeypatch.setattr(native_library, "ensure_native_library", lambda *args: (
        calls.append(args) or library,
        {"library_sha256": "d" * 64, "specification": {"worker_sha256": "e" * 64}},
    ))

    class Owner:
        def __init__(self):
            self.pids = list(range(100, 100 + world))
            self.closed = False
            self.identity = None
            self.prepared_identity = None
            self.preparation_checks = []
            self.preparation_begins = []
            self.preparation_resets = 0
            self.preparation_records = []
            self.preparation_results = []
            self.prepared_metadata = None
            self.last_outcome = None
            self.last_outcome_path = None
            self.count = 0
            self.requests = []
            self.fail = False
            owners.append(self)

        def begin_preparation(self, identity):
            self.preparation_begins.append(identity)
            if identity == self.prepared_identity:
                return True
            self.prepared_identity = None
            self.identity = None
            self.count = 0
            self.preparation_resets += 1
            return False

        def preparation_matches(self, identity):
            self.preparation_checks.append(identity)
            return identity == self.prepared_identity

        def remember_preparation(self, identity):
            self.preparation_records.append(identity)
            self.prepared_identity = identity

        def remember_preparation_result(self, identity, metadata):
            prepared = json.loads(metadata)
            self.preparation_results.append((identity, prepared))
            self.prepared_identity = identity
            self.prepared_metadata = prepared
            if self.last_outcome_path is None:
                return False
            self.last_outcome["metadata"] = prepared
            self.last_outcome_path.write_text(json.dumps(self.last_outcome), encoding="utf-8")
            return True

        def run(self, identity, launch, start, run_dir, timeout, metadata):
            if self.fail:
                raise RuntimeError("injected rank failure")
            identity = json.loads(identity)
            reused = identity == self.identity
            if not reused:
                self.identity = identity
                self.count = 0
            self.count += 1
            self.requests.append((identity, json.loads(launch), start, timeout))
            Path(run_dir, "native.log").write_text(
                "GLOBAL_BEAM_WIDTH_EFFECTIVE=64\n"
                "puzzle_solved=1 puzzle_id=0 seconds=0.1 solution_length=1 solution=m0\n"
            )
            result_metadata = dict(self.prepared_metadata or {})
            result_metadata.update({"native_seconds": 0.1, "terminal_records": 1,
                "observed_parent_batch": None, "observed_inference_rows": None,
                "observed_stream3_batch_candidates": None})
            result_metadata["persistent_session"] = {
                "reused": reused, "worker_pids": list(self.pids), "request_count": self.count}
            self.last_outcome = {"path": [0], "effective_beam_width": 64,
                "elapsed_seconds": 0.1, "metadata": result_metadata}
            self.last_outcome_path = Path(run_dir) / "native-outcome.json"
            self.last_outcome_path.write_text(json.dumps(self.last_outcome), encoding="utf-8")
            return json.dumps(self.last_outcome)

        def close(self):
            self.closed = True
            self.pids = []

    def build_preparation_identity(*values):
        identity_builds.append(values)
        names = (
            "graph_hash", "geometry", "center", "generators", "model_artifact_hash",
            "artifact_sizes", "model_backend", "devices", "binding_scope", "beam_width",
            "max_steps", "options_json", "cuda_visible_devices", "cuda_device_order",
            "runtime_build",
        )
        identity = dict(zip(names, values))
        identity["options"] = json.loads(identity.pop("options_json"))
        identity["resolved_inference_plan"] = identity["options"].pop(
            "resolved_inference_plan", None
        )
        if identity["runtime_build"] is not None:
            identity["runtime_build"] = json.loads(identity["runtime_build"])
        return json.dumps(identity, sort_keys=True)

    def build_session_identity(*values):
        session_identity_builds.append(values)
        names = (
            "center", "generators", "graph_hash", "model_artifact_hash", "model_backend",
            "devices", "beam_width", "max_steps", "runtime_build", "options",
            "cuda_visible_devices", "cuda_device_order",
        )
        identity = dict(zip(names, values))
        identity["runtime_build"] = json.loads(identity["runtime_build"])
        identity["options"] = json.loads(identity["options"])
        center = identity.pop("center")
        generators = identity.pop("generators")
        identity["graph"] = {"center": center, "generators": generators}
        return json.dumps(identity, sort_keys=True)
    monkeypatch.setattr(rust_control, "extension", lambda: SimpleNamespace(
        SearchSession=Owner, SEARCH_TERMINAL_RESULT_VERSION=1,
        PREPARATION_IDENTITY_SCHEMA_VERSION=3,
        build_preparation_identity=build_preparation_identity,
        build_session_identity=build_session_identity))
    contract = GraphContract(2, 2, ((1, 0),), ("swap",), (0, 1), (1, 0), "a" * 64)
    model = SimpleNamespace(artifact_hash="b" * 64, backend="mlp")
    runtime = SimpleNamespace(
        runner=tmp_path / "runner",
        architectures=(86,),
        build_metadata={"binary_sha256": "c" * 64},
        profile={
            "inference_backend": "cutlass",
            "policy": "cutlass-default-v1",
            "inference_row_limit": 8192,
        },
    )
    options = NativeOptions(cache_dir=tmp_path)
    def reject_python_repr(self):
        raise AssertionError("Rust-owned preparation identity must not use Python repr(options)")
    monkeypatch.setattr(NativeOptions, "__repr__", reject_python_repr)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    session = NativeSession(engine="rust")

    def execute(contract, model, options, beam, depth, run_dir, devices, *, runtime):
        session.launch(["old-runner", "0", str(depth), str(beam)], contract=contract,
                       run_dir=run_dir, env={"TEST_ENV": "retained"}, world=len(devices), timeout=5)
        return NativeOutcome((0,), 0.1, beam, run_dir,
                             {"requested_beam_width": beam, "profile": {}, "terminal_records": 1,
                              "callback_metadata_owner": "python-execute"})

    def run(number, current_options=options):
        directory = tmp_path / f"run-{number}"
        directory.mkdir()
        return session.run(execute, contract, model, current_options, 64, 4, directory,
                           tuple(range(world)), runtime=runtime)

    try:
        first, second = run(1), run(2)
        assert not first.metadata["persistent_session"]["reused"]
        assert second.metadata["persistent_session"]["reused"]
        assert second.metadata["persistent_session"]["request_count"] == 2
        assert second.metadata["callback_metadata_owner"] == "python-execute"
        assert len(owners) == len(calls) == 1
        identity, launch, start, timeout = owners[0].requests[0]
        assert identity["graph"] == {"center": [0, 1], "generators": [[1, 0]]}
        assert identity["devices"] == list(range(world)) and identity["beam_width"] == 64
        assert identity["runtime_build"]["native_library_sha256"] == "d" * 64
        python_identity = identity["options"]["python_session_identity"]
        assert python_identity["geometry"] == [2, 2, 1]
        assert python_identity["artifact_sizes"] == []
        assert python_identity["binding_scope"] is False
        assert python_identity["resolved_inference_plan"] == {
            "backend": "cutlass",
            "policy": "cutlass-default-v1",
            "inference_row_limit": 8192,
        }
        assert launch["command"] == [str(worker), "0", "4", "64"]
        assert launch["protocol_command"] == [str(worker), "--resident-protocol-info"]
        assert launch["environment"]["BEAM_NATIVE_LIBRARY"] == str(library)
        assert launch["environment"]["TEST_ENV"] == "retained"
        assert start == [1, 0] and timeout == 5
        runtime.profile["inference_row_limit"] = 4096
        changed_plan = run(3)
        assert not changed_plan.metadata["persistent_session"]["reused"]
        assert changed_plan.metadata["persistent_session"]["request_count"] == 1
        assert owners[0].requests[2][0]["options"]["python_session_identity"]["resolved_inference_plan"]["inference_row_limit"] == 4096
        assert len(owners) == 1 and not owners[0].closed

        model.artifact_hash = "f" * 64
        changed_model = run(4)
        assert not changed_model.metadata["persistent_session"]["reused"]
        assert changed_model.metadata["persistent_session"]["request_count"] == 1
        assert len(owners) == 1 and not owners[0].closed
        assert len(owners[0].requests) == 4
        assert owners[0].preparation_checks == []
        assert len(owners[0].preparation_begins) == 3
        assert owners[0].preparation_resets == 2
        assert owners[0].preparation_records == []
        assert len(owners[0].preparation_results) == 3
        assert owners[0].preparation_begins[0] == owners[0].preparation_results[0][0]
        assert owners[0].preparation_begins[1] != owners[0].preparation_results[0][0]
        assert owners[0].preparation_begins[1] == owners[0].preparation_results[1][0]
        assert owners[0].preparation_begins[2] != owners[0].preparation_results[1][0]
        assert owners[0].preparation_begins[2] == owners[0].preparation_results[2][0]
        assert json.loads(owners[0].preparation_results[0][0])["resolved_inference_plan"] == {
            "backend": "cutlass",
            "policy": "cutlass-default-v1",
            "inference_row_limit": 8192,
        }
        assert json.loads(owners[0].preparation_results[1][0])["resolved_inference_plan"]["inference_row_limit"] == 4096
        assert owners[0].preparation_results[0][1]["callback_metadata_owner"] == "python-execute"
        expected_first_session = {
            "reused": False, "worker_pids": list(range(100, 100 + world)),
            "request_count": 1,
        }
        assert owners[0].preparation_results[0][1]["persistent_session"] == expected_first_session
        assert owners[0].last_outcome["metadata"] == first.metadata
        assert json.loads(owners[0].preparation_begins[0]) == {
            "graph_hash": "a" * 64,
            "geometry": [2, 2, 1],
            "center": [0, 1],
            "generators": [[1, 0]],
            "model_artifact_hash": "b" * 64,
            "artifact_sizes": [],
            "model_backend": "mlp",
            "devices": list(range(world)),
            "binding_scope": False,
            "beam_width": 64,
            "max_steps": 4,
            "options": rust_control.options_descriptor(options),
            "resolved_inference_plan": {
                "backend": "cutlass",
                "policy": "cutlass-default-v1",
                "inference_row_limit": 8192,
            },
            "cuda_visible_devices": "0,1",
            "cuda_device_order": "PCI_BUS_ID",
            "runtime_build": {"binary_sha256": "c" * 64},
        }
        assert owners[0].requests[3][0]["model_artifact_hash"] == "f" * 64
        assert len(identity_builds) == 4
        assert len(session_identity_builds) == 3
        assert session_identity_builds[2][3] == "f" * 64
        assert session_identity_builds[0][0:6] == (
            [0, 1], [[1, 0]], "a" * 64, "b" * 64, "mlp", list(range(world)))
        assert json.loads(session_identity_builds[0][9])["python_session_identity"]["geometry"] == [2, 2, 1]
        nested_options = json.loads(session_identity_builds[0][9])["python_session_identity"]
        assert nested_options["options"] == rust_control.options_descriptor(options)
        assert nested_options["resolved_inference_plan"] == {
            "backend": "cutlass",
            "policy": "cutlass-default-v1",
            "inference_row_limit": 8192,
        }
        assert "options_repr" not in nested_options
        assert identity_builds[0][0:4] == ("a" * 64, [2, 2, 1], [0, 1], [[1, 0]])
        assert identity_builds[0][4:8] == ("b" * 64, [], "mlp", list(range(world)))
        owners[0].fail = True
        with pytest.raises(NativeBackendError, match="injected rank failure"):
            run(5)
        assert owners[0].closed
    finally:
        session.close()
    assert all(owner.closed for owner in owners)


def test_native_session_defers_outcome_file_only_to_capable_rust_owner(tmp_path, monkeypatch):
    from multigpubeamsearch import backend, persistent

    class Worker:
        def __init__(self, capable):
            self.capable = capable

        def can_finalize_preparation_result(self):
            return self.capable

    rust_session = NativeSession(engine="rust")
    rust_session._workers = Worker(True)
    monkeypatch.setattr(persistent, "current_session", lambda: rust_session)
    outcome = NativeOutcome((2, 3), 0.25, 64, tmp_path, {"owner": "rust"})

    assert rust_session.defer_native_outcome_write() is True
    assert backend._persist_native_outcome(tmp_path, outcome) is False
    assert not (tmp_path / "native-outcome.json").exists()

    rust_session._workers = Worker(False)
    assert rust_session.defer_native_outcome_write() is False
    assert backend._persist_native_outcome(tmp_path, outcome) is True
    target = tmp_path / "native-outcome.json"
    assert target.read_text(encoding="utf-8").endswith("\n")
    saved = json.loads(target.read_text(encoding="utf-8"))
    assert saved == {
        "path": [2, 3],
        "elapsed_seconds": 0.25,
        "effective_beam_width": 64,
        "metadata": {"owner": "rust"},
    }


def test_python_session_keeps_python_outcome_writer(tmp_path, monkeypatch):
    from multigpubeamsearch import backend, persistent

    session = NativeSession(engine="python")
    session._workers = SimpleNamespace(can_finalize_preparation_result=lambda: True)
    monkeypatch.setattr(persistent, "current_session", lambda: session)
    outcome = NativeOutcome(None, 0.0, None, tmp_path, {"owner": "python"})

    assert session.defer_native_outcome_write() is False
    assert backend._persist_native_outcome(tmp_path, outcome) is True
    assert json.loads((tmp_path / "native-outcome.json").read_text(encoding="utf-8"))["metadata"] == {
        "owner": "python"
    }


def test_rust_session_owner_compares_typed_preparation_identity_when_extension_is_built():
    from multigpubeamsearch import rust_control
    from multigpubeamsearch.errors import NativeUnavailable

    try:
        extension = rust_control.extension()
    except (NativeUnavailable, ImportError):
        pytest.skip("PyO3 extension is not built in this environment")
    identity = json.dumps({
        "graph_hash": "a" * 64,
        "geometry": [2, 2, 1],
        "center": [0, 1],
        "generators": [[1, 0]],
        "model_artifact_hash": "b" * 64,
        "artifact_sizes": [17],
        "model_backend": "mlp",
        "devices": [0, 1],
        "binding_scope": False,
        "beam_width": 64,
        "max_steps": 4,
        "options": {"inference_backend": "auto"},
        "cuda_visible_devices": "0,1",
        "cuda_device_order": "PCI_BUS_ID",
        "runtime_build": {"binary_sha256": "c" * 64, "inference_backend": "cutlass"},
    })
    reordered = json.dumps(dict(reversed(list(json.loads(identity).items()))))
    changed = json.loads(identity)
    changed["model_artifact_hash"] = "d" * 64
    owner = extension.SearchSession()
    try:
        assert owner.begin_preparation(identity) is False
        owner.remember_preparation_result(
            identity,
            json.dumps({"profile": {"calibration_total_wall_seconds": 12.0}}),
        )
        assert owner.begin_preparation(reordered) is True
        assert owner.begin_preparation(json.dumps(changed)) is False
        assert owner.preparation_matches(identity) is False
        with pytest.raises(RuntimeError):
            owner.begin_preparation("{}")
    finally:
        owner.close()


def test_rust_resident_keeps_python_fallback_for_older_search_session_extensions():
    from multigpubeamsearch.rust_resident import RustResidentWorkers

    owner = SimpleNamespace()
    workers = RustResidentWorkers.__new__(RustResidentWorkers)
    workers._owner = owner
    assert workers.begin_preparation("identity") is None
    assert workers.preparation_matches("identity") is None
    assert workers.remember_preparation("identity") is False
    assert workers.remember_preparation_result("identity", {}) is False

    older_owner = SimpleNamespace(preparation_matches=lambda identity: identity == "identity")
    workers._owner = older_owner
    assert workers.begin_preparation("identity") is None
    assert workers.preparation_matches("identity") is True


def test_rust_session_rejects_launch_without_prepared_context(tmp_path):
    session = NativeSession(engine="rust")
    with pytest.raises(NativeBackendError, match="prepared"):
        session.launch(["runner", "0", "4", "64"], contract=None, run_dir=tmp_path,
                       env={}, world=1, timeout=1)
    session.close()


@pytest.mark.parametrize("defer", [False, True])
def test_backend_native_outcome_file_uses_rust_owner_when_available(tmp_path, monkeypatch, defer):
    from multigpubeamsearch import backend, persistent

    session = SimpleNamespace(defer_native_outcome_write=lambda: defer)
    monkeypatch.setattr(persistent, "current_session", lambda: session)
    outcome = NativeOutcome((2, 3), 0.25, 64, tmp_path, {"owner": "rust"})

    written = backend._persist_native_outcome(tmp_path, outcome)

    target = tmp_path / "native-outcome.json"
    assert written is (not defer)
    assert target.exists() is (not defer)
    if not defer:
        saved = json.loads(target.read_text(encoding="utf-8"))
        assert saved == {
            "path": [2, 3],
            "elapsed_seconds": 0.25,
            "effective_beam_width": 64,
            "metadata": {"owner": "rust"},
        }



def test_native_session_cancel_reaches_only_active_rust_owner():
    from multigpubeamsearch.rust_resident import RustResidentWorkers

    calls = []
    owner = SimpleNamespace(cancel=lambda: calls.append("cancel"), close=lambda: calls.append("close"))
    workers = RustResidentWorkers.__new__(RustResidentWorkers)
    workers._owner = owner
    session = NativeSession(engine="rust")
    try:
        assert session.cancel() is False
        session._workers = workers
        session._run_owner = 12345
        assert session.cancel() is True
        assert calls == ["cancel"]
        session._run_owner = None
    finally:
        session.close()
    assert calls == ["cancel", "close"]



def test_rust_resident_cancel_handles_missing_extension_method():
    from multigpubeamsearch.rust_resident import RustResidentWorkers

    workers = RustResidentWorkers.__new__(RustResidentWorkers)
    workers._owner = SimpleNamespace()
    assert workers.cancel() is False


def test_compiled_rust_preparation_identity_builder_accepts_auto_max():
    from multigpubeamsearch import rust_control
    from multigpubeamsearch.errors import NativeUnavailable

    try:
        runtime = rust_control.extension()
    except NativeUnavailable as error:
        if "not installed" in str(error):
            pytest.skip("Rust extension is not built in this CPU-only job")
        raise
    assert runtime.PREPARATION_IDENTITY_AUTO_MAX_VERSION == 1
    identity = rust_control.build_preparation_identity(
        graph_hash="a" * 64,
        geometry=(2, 2, 1),
        center=(0, 1),
        generators=((1, 0),),
        model_artifact_hash="b" * 64,
        artifact_sizes=(17,),
        model_backend="mlp",
        devices=(0, 1),
        binding_scope=False,
        beam_width="max",
        max_steps=4,
        options={"inference_backend": "auto"},
        cuda_visible_devices="0,1",
        cuda_device_order="PCI_BUS_ID",
        runtime_build={"binary_sha256": "c" * 64, "inference_backend": "cutlass"},
    )
    assert isinstance(identity, str)
    assert json.loads(identity)["beam_width"] == "max"

    owner = runtime.SearchSession()
    try:
        assert owner.begin_preparation(identity) is False
        owner.remember_preparation(identity)
        assert owner.preparation_matches(identity) is True
    finally:
        owner.close()


def test_auto_max_identity_builder_requires_explicit_extension_capability(monkeypatch):
    from multigpubeamsearch import rust_control

    builder_calls = []
    legacy_runtime = SimpleNamespace(
        build_preparation_identity=lambda *args: builder_calls.append(args)
    )
    monkeypatch.setattr(rust_control, "extension", lambda: legacy_runtime)

    assert rust_control.supports_auto_max_preparation_identity() is False
    result = rust_control.build_preparation_identity(
        graph_hash="a" * 64,
        geometry=(2, 2, 1),
        center=(0, 1),
        generators=((1, 0),),
        model_artifact_hash="b" * 64,
        artifact_sizes=(17,),
        model_backend="mlp",
        devices=(0,),
        binding_scope=False,
        beam_width="max",
        max_steps=4,
        options={"inference_backend": "auto"},
        cuda_visible_devices=None,
        cuda_device_order=None,
        runtime_build=None,
    )
    assert result is None
    assert builder_calls == []


def test_old_rust_owner_never_receives_auto_max_preparation_json(tmp_path, monkeypatch):
    from multigpubeamsearch import models, persistent, rust_control

    monkeypatch.setattr(rust_control, "supports_auto_max_preparation_identity", lambda: False)
    monkeypatch.setattr(
        rust_control,
        "build_preparation_identity",
        lambda **kwargs: pytest.fail("old extension must not build an auto-max key"),
    )
    monkeypatch.setattr(persistent, "requires_mlp_host_binding", lambda *args, **kwargs: False)
    monkeypatch.setattr(models, "verify_prepared_model", lambda *args, **kwargs: None)

    class NumericOnlyOwner:
        pids = [101]
        sequence = 1
        _last_reused = False

        def configure(self, *args, **kwargs):
            raise AssertionError("the retained owner should not be reconfigured")

        def _reject_typed_preparation(self, identity):
            raise AssertionError("old numeric-only owner received an auto-max key")

        begin_preparation = _reject_typed_preparation
        preparation_matches = _reject_typed_preparation
        remember_preparation = _reject_typed_preparation
        remember_preparation_result = _reject_typed_preparation

        def close(self):
            return None

    contract = SimpleNamespace(
        graph_hash="graph-hash", state_len=1, num_classes=1, move_count=1,
        center=(0,), generators=((0,),), start=(1,),
    )
    model = SimpleNamespace(artifact_hash="model-hash", artifact_sizes=(), backend="mlp")
    options = NativeOptions(cache_dir=tmp_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    session = NativeSession(engine="rust")
    session._workers = NumericOnlyOwner()

    def execute(*args, **kwargs):
        session._pending["launch_started"] = True
        return NativeOutcome(None, 0.01, 64, run_dir, {"terminal_records": 1})

    try:
        outcome = session.run(
            execute, contract, model, options, "max", 4, run_dir, (0,),
            runtime=SimpleNamespace(build_metadata={}),
        )
        assert outcome.effective_beam_width == 64
        assert outcome.metadata["persistent_session"]["worker_pids"] == [101]
    finally:
        session.close()


@pytest.mark.skipif(os.name != "posix", reason="the fixture launches a shebang worker")
@pytest.mark.parametrize("world", [1, 2])
def test_installed_public_session_uses_real_rust_owner_for_reuse_invalidation_and_cancellation(
    tmp_path, monkeypatch, world
):
    """Exercise NativeSession.run with the installed PyO3 owner and CPU rank workers."""
    import sys
    import threading
    import time

    from multigpubeamsearch import (
        models,
        native_library,
        persistent as persistent_module,
        rust_control,
    )
    from multigpubeamsearch.errors import NativeUnavailable

    try:
        extension = rust_control.extension()
    except (NativeUnavailable, ImportError) as error:
        if os.environ.get("REQUIRE_RUST_PREPARATION_IDENTITY") == "1":
            raise AssertionError(
                "installed-wheel gate requires the compiled Rust SearchSession"
            ) from error
        pytest.skip("Rust extension is not built in this CPU-only job")
    assert callable(getattr(extension, "SearchSession", None))
    assert getattr(extension, "SEARCH_TERMINAL_RESULT_VERSION", None) == 1

    def _process_exists(pid):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        return True

    def graph_contract(size):
        center = list(range(size))
        start = center.copy()
        start[0], start[1] = start[1], start[0]
        swap = list(range(size))
        swap[0], swap[1] = swap[1], swap[0]
        graph = rust_control.build_graph_contract(center, start, [swap], ["swap"])
        assert graph is not None
        return GraphContract(
            graph["state_len"],
            graph["num_classes"],
            tuple(tuple(row) for row in graph["generators"]),
            ("swap",),
            tuple(graph["center"]),
            tuple(graph["start"]),
            graph["graph_hash"],
        )

    worker = tmp_path / "synthetic-resident-worker"
    worker.write_text(
        f"#!{sys.executable}\n"
        + r'''import json, os, sys, time
from pathlib import Path

if "--resident-protocol-info" in sys.argv:
    if len(os.environ.get("BEAM_EXPECTED_GRAPH_HASH", "")) != 64:
        raise SystemExit("missing Rust graph binding")
    print(json.dumps({
        "protocol": "resident-search-v1",
        "loaded_graph_binding": 1,
    }), flush=True)
    raise SystemExit(0)

session = Path(os.environ["BEAM_SESSION_DIR"])
rank = int(os.environ["RANK"])
sequence = 0
while not (session / "stop").exists():
    request_path = session / f"request-{sequence}.json"
    if not request_path.is_file():
        time.sleep(0.002)
        continue
    request = json.loads(request_path.read_text(encoding="utf-8"))
    if (session / "block-next").exists():
        (session / f"blocked-{rank}").write_text("ready", encoding="utf-8")
        while not (session / "stop").exists():
            time.sleep(0.002)
        (session / f"stopped-{rank}").write_text("stopped", encoding="utf-8")
        break
    start = request["start"]
    run_dir = Path(request["run_dir"])
    beam = os.environ["FIXTURE_BEAM"]
    text = f"GLOBAL_BEAM_WIDTH_EFFECTIVE={beam}\n"
    if rank == 0 and start[:2] == [1, 0]:
        text += (
            "puzzle_solved=1 puzzle_id=0 seconds=0.1 "
            "solution_length=1 solution=m0\n"
        )
    (run_dir / f"resident-rank-{rank}.log").write_text(text, encoding="utf-8")
    receipt = session / f"done-{sequence}-{rank}.json"
    temporary = receipt.with_suffix(".tmp")
    temporary.write_text(
        json.dumps({"sequence": sequence, "rank": rank}), encoding="utf-8"
    )
    temporary.replace(receipt)
    sequence += 1
''',
        encoding="utf-8",
    )
    worker.chmod(0o755)
    runner = tmp_path / "runner-placeholder"
    runner.write_text("synthetic runner identity\n", encoding="utf-8")
    library = tmp_path / "libbeam_native.so"
    library.write_bytes(b"synthetic library handle")

    monkeypatch.setattr(models, "verify_prepared_model", lambda *args: None)
    monkeypatch.setattr(persistent_module, "requires_mlp_host_binding", lambda *args: False)
    monkeypatch.setattr(rust_control, "worker_executable", lambda: worker)
    monkeypatch.setattr(
        native_library,
        "ensure_native_library",
        lambda *args: (
            library,
            {
                "library_sha256": "d" * 64,
                "specification": {"worker_sha256": "e" * 64},
            },
        ),
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ",".join(str(i) for i in range(world)))
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

    contract = graph_contract(4)
    model = SimpleNamespace(
        artifact_hash="b" * 64,
        artifact_sizes=(17,),
        backend="mlp",
    )
    runtime = SimpleNamespace(
        runner=runner,
        architectures=(86,),
        build_metadata={"binary_sha256": "c" * 64},
        profile={
            "inference_backend": "libtorch",
            "policy": "libtorch-default-v1",
            "inference_row_limit": 8192,
        },
    )
    options = NativeOptions(cache_dir=tmp_path / "cache", timeout_seconds=8)
    session = NativeSession(engine="rust")
    preparation_callbacks = []
    cancel_thread = None
    observers = []

    def execute(current_contract, current_model, current_options, beam, depth,
                run_dir, devices, *, runtime):
        preparation_callbacks.append((current_model.artifact_hash, current_contract.graph_hash))
        elapsed = session.launch(
            [str(runtime.runner), "0", str(depth), str(beam)],
            contract=current_contract,
            run_dir=run_dir,
            env={"FIXTURE_BEAM": str(beam)},
            world=len(devices),
            timeout=current_options.timeout_seconds,
            runtime=runtime,
        )
        path, effective_width, terminal = session.terminal_result(
            run_dir / "native.log", current_contract, max_steps=depth
        )
        metadata = dict(terminal)
        metadata["profile"] = {"calibration_total_wall_seconds": 12.0}
        return NativeOutcome(path, elapsed, effective_width, run_dir, metadata)

    def run(label, current_contract=contract):
        run_dir = tmp_path / label
        run_dir.mkdir()
        return session.run(
            execute,
            current_contract,
            model,
            options,
            64,
            1,
            run_dir,
            tuple(range(world)),
            runtime=runtime,
        )

    try:
        first = run("same-identity-first")
        assert isinstance(session._workers._owner, extension.SearchSession)
        first_pids = tuple(first.metadata["persistent_session"]["worker_pids"])
        assert len(first_pids) == world
        assert first.metadata["persistent_session"]["reused"] is False
        assert first.metadata["persistent_session"]["request_count"] == 1
        assert first.path == (0,) and contract.replay(first.path)

        second = run("same-identity-second")
        assert tuple(second.metadata["persistent_session"]["worker_pids"]) == first_pids
        assert second.metadata["persistent_session"]["reused"] is True
        assert second.metadata["persistent_session"]["request_count"] == 2
        assert second.metadata["profile"]["calibration_total_wall_seconds"] == 0.0
        assert tuple(second.path) == tuple(first.path) and contract.replay(second.path)
        assert len(preparation_callbacks) == 1

        runtime.profile["inference_row_limit"] = 4096
        changed_plan = run("changed-plan")
        plan_pids = tuple(changed_plan.metadata["persistent_session"]["worker_pids"])
        assert plan_pids and plan_pids != first_pids
        assert changed_plan.metadata["persistent_session"]["reused"] is False
        assert changed_plan.metadata["persistent_session"]["request_count"] == 1
        assert len(preparation_callbacks) == 2

        model.artifact_hash = "f" * 64
        changed_model = run("changed-model")
        model_pids = tuple(changed_model.metadata["persistent_session"]["worker_pids"])
        assert model_pids and model_pids != plan_pids
        assert changed_model.metadata["persistent_session"]["reused"] is False
        assert changed_model.metadata["persistent_session"]["request_count"] == 1
        assert len(preparation_callbacks) == 3

        changed_geometry = run("changed-geometry", graph_contract(5))
        geometry_pids = tuple(changed_geometry.metadata["persistent_session"]["worker_pids"])
        assert geometry_pids and geometry_pids != model_pids
        assert changed_geometry.metadata["persistent_session"]["reused"] is False
        assert changed_geometry.metadata["persistent_session"]["request_count"] == 1
        assert len(preparation_callbacks) == 4
        assert tuple(changed_geometry.path) == (0,)
        assert graph_contract(5).replay(changed_geometry.path)

        # Hold the live resident ranks inside one request, cancel through the
        # public session API, and require Rust to stop and reap the whole group.
        session_dir = tmp_path / "changed-geometry" / "resident-session"
        assert session_dir.is_dir()
        (session_dir / "block-next").touch()
        cancelled_pids = tuple(session._workers.pids)
        assert len(cancelled_pids) == world and len(set(cancelled_pids)) == world
        cancellation_outcome = []

        def cancelled_search():
            try:
                run("cancelled-search", graph_contract(5))
            except BaseException as error:
                cancellation_outcome.append(error)
            else:
                cancellation_outcome.append(None)

        cancel_thread = threading.Thread(target=cancelled_search, daemon=True)
        cancel_thread.start()
        blocked_paths = [session_dir / f"blocked-{rank}" for rank in range(world)]
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not all(path.is_file() for path in blocked_paths):
            if not cancel_thread.is_alive():
                break
            time.sleep(0.01)
        assert all(path.is_file() for path in blocked_paths), "not every rank entered the held request"
        rust_owner = session._workers._owner
        observations = {}

        def observe_owner(name, started):
            started.set()
            observations[name] = getattr(rust_owner, name)

        # Both getters wait for the Rust session mutex. That wait must leave
        # the GIL available so this thread can cancel the held request.
        for name in ("pids", "closed"):
            started = threading.Event()
            observer = threading.Thread(target=observe_owner, args=(name, started), daemon=True)
            observers.append(observer)
            observer.start()
            assert started.wait(timeout=1.0), f"{name} observer did not start"
        time.sleep(0.02)
        assert all(observer.is_alive() for observer in observers), "getter finished before cancellation"
        assert session.cancel() is True
        cancel_thread.join(timeout=8.0)
        assert not cancel_thread.is_alive(), "cancelled resident search did not return"
        for observer in observers:
            observer.join(timeout=1.0)
            assert not observer.is_alive(), "session observer did not return after cancellation"
        assert isinstance(observations.get("pids"), list)
        assert isinstance(observations.get("closed"), bool)
        assert len(cancellation_outcome) == 1
        assert isinstance(cancellation_outcome[0], NativeBackendError)
        assert "cancel" in str(cancellation_outcome[0]).lower()
        assert session.closed and session._workers is None
        assert rust_owner.closed is True

        stopped_paths = [session_dir / f"stopped-{rank}" for rank in range(world)]
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            alive = [pid for pid in cancelled_pids if _process_exists(pid)]
            if not alive and all(path.is_file() for path in stopped_paths):
                break
            time.sleep(0.01)
        assert all(path.is_file() for path in stopped_paths), "Rust did not stop every resident rank"
        assert not [pid for pid in cancelled_pids if _process_exists(pid)], "cancelled rank process was not reaped"

        # Cancellation closes this session. A fresh Rust session must still
        # start a complete healthy worker group and independently replay its result.
        session = NativeSession(engine="rust")
        recovered = run("healthy-after-cancel", graph_contract(5))
        recovered_metadata = recovered.metadata["persistent_session"]
        recovered_pids = tuple(recovered_metadata["worker_pids"])
        assert len(recovered_pids) == world and len(set(recovered_pids)) == world
        assert not set(recovered_pids).intersection(cancelled_pids)
        assert recovered_metadata["reused"] is False
        assert recovered_metadata["request_count"] == 1
        assert tuple(recovered.path) == (0,) and graph_contract(5).replay(recovered.path)
    finally:
        if cancel_thread is not None and cancel_thread.is_alive():
            session.cancel()
            cancel_thread.join(timeout=10.0)
            assert not cancel_thread.is_alive(), "cancellation cleanup left the search thread active"
        for observer in observers:
            observer.join(timeout=1.0)
        if not session.closed:
            session.close()

@pytest.mark.skipif(os.name != "posix", reason="the fixture launches a shebang worker")
@pytest.mark.parametrize("world", [1, 2])
def test_installed_public_beam_search_and_cayleypy_method_select_compiled_rust_owner(tmp_path, monkeypatch, world):
    """Exercise package-level beam_search through the installed Rust session owner."""
    import sys

    from multigpubeamsearch import (
        backend as backend_module,
        beam_search as public_beam_search,
        bootstrap,
        dispatch as dispatch_module,
        models,
        native_library,
        persistent as persistent_module,
        rust_control,
        rust_resident,
    )
    from multigpubeamsearch.errors import NativeUnavailable
    from multigpubeamsearch.options import NativeOptions, NativeOutcome

    try:
        extension = rust_control.extension()
    except (NativeUnavailable, ImportError) as error:
        if os.environ.get("REQUIRE_RUST_PREPARATION_IDENTITY") == "1":
            raise AssertionError(
                "installed-wheel public search requires the compiled Rust SearchSession"
            ) from error
        pytest.skip("Rust extension is not built in this CPU-only job")
    assert callable(getattr(extension, "SearchSession", None))
    assert getattr(extension, "SEARCH_TERMINAL_RESULT_VERSION", None) == 1
    project = extension.project_public_permutation_result
    projections = []

    def observe(*args):
        projections.append(args)
        return project(*args)

    monkeypatch.setattr(extension, "project_public_permutation_result", observe)

    definition = SimpleNamespace(
        is_permutation_group=lambda: True,
        state_size=4,
        central_state=[0, 1, 2, 3],
        generators_permutations=[[1, 0, 2, 3]],
        generator_names=["swap"],
    )
    graph = SimpleNamespace(definition=definition)
    model = SimpleNamespace(
        artifact_hash="b" * 64,
        artifact_sizes=(17,),
        backend="mlp",
        manifest={"output_dim": 1, "heuristic": "installed-public-rust"},
    )
    alternate_model = SimpleNamespace(
        artifact_hash="f" * 64,
        artifact_sizes=(17,),
        backend="mlp",
        manifest={"output_dim": 1, "heuristic": "installed-public-rust"},
    )
    models_by_artifact = {model.artifact_hash: model, alternate_model.artifact_hash: alternate_model}
    default_predictor = SimpleNamespace(artifact_hash=model.artifact_hash)
    options = NativeOptions(cache_dir=tmp_path / "cache", timeout_seconds=8)
    runner = tmp_path / "runner-placeholder"
    runner.write_text("synthetic runner identity\n", encoding="utf-8")
    library = tmp_path / "libbeam_native.so"
    library.write_bytes(b"synthetic library handle")
    runtime = SimpleNamespace(
        runner=runner,
        architectures=(86,),
        build_metadata={
            "binary_sha256": "c" * 64,
            "inference_backend": "libtorch",
        },
        profile={
            "inference_backend": "libtorch",
            "policy": "libtorch-default-v1",
            "inference_row_limit": 8192,
        },
    )

    worker = tmp_path / "synthetic-public-worker"
    worker.write_text(
        f"#!{sys.executable}\n"
        + r'''import json, os, sys, time
from pathlib import Path

if "--resident-protocol-info" in sys.argv:
    if len(os.environ.get("BEAM_EXPECTED_GRAPH_HASH", "")) != 64:
        raise SystemExit("missing Rust graph binding")
    print(json.dumps({
        "protocol": "resident-search-v1",
        "loaded_graph_binding": 1,
    }), flush=True)
    raise SystemExit(0)

session = Path(os.environ["BEAM_SESSION_DIR"])
rank = int(os.environ["RANK"])
sequence = 0
while not (session / "stop").exists():
    request_path = session / f"request-{sequence}.json"
    if not request_path.is_file():
        time.sleep(0.002)
        continue
    request = json.loads(request_path.read_text(encoding="utf-8"))
    start = request["start"]
    run_dir = Path(request["run_dir"])
    beam = os.environ["FIXTURE_BEAM"]
    text = f"GLOBAL_BEAM_WIDTH_EFFECTIVE={beam}\n"
    if rank == 0 and os.environ.get("FIXTURE_SOLVED") == "1":
        text += (
            "puzzle_solved=1 puzzle_id=0 seconds=0.1 "
            "solution_length=1 solution=m0\n"
        )
    (run_dir / f"resident-rank-{rank}.log").write_text(text, encoding="utf-8")
    receipt = session / f"done-{sequence}-{rank}.json"
    temporary = receipt.with_suffix(".tmp")
    temporary.write_text(
        json.dumps({"sequence": sequence, "rank": rank}), encoding="utf-8"
    )
    temporary.replace(receipt)
    sequence += 1
''',
        encoding="utf-8",
    )
    worker.chmod(0o755)

    monkeypatch.setattr(bootstrap, "prepare_sources", lambda current: current)
    monkeypatch.setattr(dispatch_module, "runtime_devices", lambda *args: tuple(range(world)))
    monkeypatch.setattr(
        dispatch_module, "prepare_model",
        lambda predictor, *args, **kwargs: models_by_artifact[
            getattr(predictor, "artifact_hash", model.artifact_hash)
        ],
    )
    monkeypatch.setattr(dispatch_module, "prepare_runtime", lambda *args, **kwargs: runtime)
    monkeypatch.setattr(models, "verify_prepared_model", lambda *args: None)
    monkeypatch.setattr(persistent_module, "requires_mlp_host_binding", lambda *args: False)
    monkeypatch.setattr(rust_control, "worker_executable", lambda: worker)
    monkeypatch.setattr(
        native_library,
        "ensure_native_library",
        lambda *args: (
            library,
            {
                "library_sha256": "d" * 64,
                "specification": {"worker_sha256": "e" * 64},
            },
        ),
    )

    launched_owners = []
    native_workers = []
    session_type = persistent_module.NativeSession
    worker_type = rust_resident.RustResidentWorkers

    class RecordingNativeSession(session_type):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            launched_owners.append(self)

    class RecordingRustResidentWorkers(worker_type):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            native_workers.append(self)

    monkeypatch.setattr(persistent_module, "NativeSession", RecordingNativeSession)
    monkeypatch.setattr(rust_resident, "RustResidentWorkers", RecordingRustResidentWorkers)

    native_calls = []

    def run_native_once(contract, current_model, current_options, beam_width, max_steps,
                        run_dir, devices, *, runtime=None, admitted_budget=None):
        session = persistent_module.current_session()
        assert session is not None and session._engine == "rust"
        native_calls.append(contract.graph_hash)
        elapsed = session.launch(
            [str(runtime.runner), "0", str(max_steps), str(beam_width)],
            contract=contract,
            run_dir=run_dir,
            env={"FIXTURE_BEAM": str(beam_width), "FIXTURE_SOLVED": "1"},
            world=len(devices),
            timeout=current_options.timeout_seconds,
            runtime=runtime,
        )
        path, effective_width, terminal = session.terminal_result(
            run_dir / "native.log", contract, max_steps=max_steps
        )
        metadata = dict(terminal)
        metadata["profile"] = {"calibration_total_wall_seconds": 12.0}
        return NativeOutcome(path, elapsed, effective_width, run_dir, metadata)

    monkeypatch.setattr(backend_module, "_run_native_once", run_native_once)

    result = public_beam_search(
        graph,
        backend="native",
        native_options=options,
        predictor=default_predictor,
        start_state=[1, 0, 2, 3],
        beam_width=64,
        max_steps=1,
        return_path=True,
    )

    from multigpubeamsearch.contracts import GraphContract

    contract = GraphContract.from_graph(graph, [1, 0, 2, 3])
    assert result.path == [0] and contract.replay(result.path)
    assert result.path_found and result.path_length == 1
    assert result.solutions == ((0,),)
    assert projections == [(1, True, 1)]
    assert result.native_metadata["backend"] == "native"
    assert result.native_metadata["devices"] == list(range(world))
    persistent = result.native_metadata["persistent_session"]
    pids = persistent["worker_pids"]
    assert len(pids) == world and len(set(pids)) == world
    assert persistent["reused"] is False and persistent["request_count"] == 1
    assert len(native_calls) == 1 and native_calls[0] == contract.graph_hash
    assert len(launched_owners) == 1 and launched_owners[0].closed
    assert len(native_workers) == 1
    assert isinstance(native_workers[0]._owner, extension.SearchSession)

    # Exercise the opt-in CayleyPy method used by notebooks and Kaggle.
    from cayleypy import CayleyGraph, PermutationGroups

    graph_via_method = CayleyGraph(PermutationGroups.lrx(4), device="cpu", random_seed=42)
    center = list(range(4))
    base_contract = GraphContract.from_graph(graph_via_method, center)
    method_start = [None] * base_contract.state_len
    for output_index, source_index in enumerate(base_contract.generators[0]):
        method_start[source_index] = base_contract.center[output_index]
    method_contract = GraphContract.from_graph(graph_via_method, method_start)
    assert method_contract.replay([0])

    dispatch_module.disable_native()
    try:
        dispatch_module.enable_native(options, default_backend="native")
        graph_method_result = graph_via_method.beam_search(
            predictor=default_predictor,
            start_state=method_start,
            beam_width=64,
            max_steps=1,
            return_path=True,
        )
    finally:
        dispatch_module.disable_native()

    assert graph_method_result.path == [0]
    assert method_contract.replay(graph_method_result.path)
    assert projections == [(1, True, 1)] * 2
    assert graph_method_result.native_metadata["backend"] == "native"
    assert graph_method_result.native_metadata["devices"] == list(range(world))
    method_session = graph_method_result.native_metadata["persistent_session"]
    method_pids = method_session["worker_pids"]
    assert len(method_pids) == world and len(set(method_pids)) == world
    assert method_session["reused"] is False and method_session["request_count"] == 1
    assert len(native_calls) == 2 and native_calls[1] == method_contract.graph_hash
    assert len(launched_owners) == 2 and launched_owners[1].closed
    assert len(native_workers) == 2
    assert isinstance(native_workers[1]._owner, extension.SearchSession)

    # The notebook-facing session method also reaches the package dispatch,
    # reuses workers for an identical request, and replaces them on geometry change.
    session = RecordingNativeSession(engine="rust")
    session_graph = graph
    session_contract = contract

    def session_search(current_graph, start_state, current_predictor=default_predictor, *, return_path=True):
        return session.beam_search(
            current_graph,
            backend="native",
            native_options=options,
            predictor=current_predictor,
            start_state=start_state,
            beam_width=64,
            max_steps=1,
            return_path=return_path,
        )

    try:
        first_session_result = session_search(session_graph, [1, 0, 2, 3])
        first_session_persistent = first_session_result.native_metadata["persistent_session"]
        first_session_pids = tuple(first_session_persistent["worker_pids"])
        assert len(first_session_pids) == world
        assert first_session_persistent["reused"] is False
        assert first_session_persistent["request_count"] == 1
        assert first_session_result.path == [0] and session_contract.replay(first_session_result.path)

        second_session_result = session_search(session_graph, [1, 0, 2, 3], return_path=False)
        second_session_persistent = second_session_result.native_metadata["persistent_session"]
        assert tuple(second_session_persistent["worker_pids"]) == first_session_pids
        assert second_session_persistent["reused"] is True
        assert second_session_persistent["request_count"] == 2
        assert second_session_result.path_found and second_session_result.path_length == 1
        assert second_session_result.path is None
        assert second_session_result.solutions == ((0,),)
        assert session_contract.replay(second_session_result.solutions[0])
        assert projections[-2:] == [(1, True, 1), (1, False, 1)]
        metadata = second_session_result.native_metadata
        assert metadata["replay_valid"] is True
        assert metadata["status"] == "found"
        assert metadata["scoring"] == "scalar_children"
        sidecar = Path(metadata["run_dir"]) / "adapter-result.json"
        assert json.loads(sidecar.read_text()) == json.loads(json.dumps(metadata, default=str))

        changed_model_predictor = SimpleNamespace(artifact_hash=alternate_model.artifact_hash)
        changed_model_result = session_search(
            session_graph, [1, 0, 2, 3], current_predictor=changed_model_predictor,
        )
        changed_model_persistent = changed_model_result.native_metadata["persistent_session"]
        changed_model_pids = tuple(changed_model_persistent["worker_pids"])
        assert len(changed_model_pids) == world and changed_model_pids != first_session_pids
        assert changed_model_persistent["reused"] is False
        assert changed_model_persistent["request_count"] == 1
        assert changed_model_result.path == [0]
        assert session_contract.replay(changed_model_result.path)

        wider_definition = SimpleNamespace(
            is_permutation_group=lambda: True,
            state_size=5,
            central_state=[0, 1, 2, 3, 4],
            generators_permutations=[[1, 0, 2, 3, 4]],
            generator_names=["swap"],
        )
        wider_graph = SimpleNamespace(definition=wider_definition)
        from multigpubeamsearch.contracts import GraphContract

        wider_contract = GraphContract.from_graph(wider_graph, [1, 0, 2, 3, 4])
        changed_geometry_result = session_search(
            wider_graph, [1, 0, 2, 3, 4], current_predictor=changed_model_predictor,
        )
        changed_persistent = changed_geometry_result.native_metadata["persistent_session"]
        changed_pids = tuple(changed_persistent["worker_pids"])
        assert len(changed_pids) == world and changed_pids != first_session_pids
        assert changed_persistent["reused"] is False
        assert changed_persistent["request_count"] == 1
        assert changed_geometry_result.path == [0]
        assert wider_contract.replay(changed_geometry_result.path)
    finally:
        session.close()
    assert session.closed
    assert len(launched_owners) == 3
    assert len(native_workers) == 3
    assert isinstance(native_workers[2]._owner, extension.SearchSession)


@pytest.mark.parametrize("stale", [None, "worker_sha256", "library_sha256", "width"])
def test_installed_real_resident_worker_binds_loaded_images(tmp_path, monkeypatch, stale):
    from multigpubeamsearch import native_library, rust_control
    from multigpubeamsearch.build import file_sha256
    from multigpubeamsearch.rust_resident import RustResidentWorkers

    fixture = os.environ.get("MGBS_TEST_RESIDENT_IMAGE_LIBRARY")
    if not fixture:
        pytest.skip("CPU resident ABI fixture is only built by the installed-wheel check")
    library = Path(fixture)
    worker = rust_control.worker_executable()
    true_digests = {"worker_sha256": file_sha256(worker), "library_sha256": file_sha256(library)}
    expected = dict(true_digests)
    if stale in true_digests:
        expected[stale] = "0" * 64
    monkeypatch.setattr(native_library, "ensure_native_library", lambda *args: (
        library, {
            "library_sha256": expected["library_sha256"],
            "specification": {"worker_sha256": expected["worker_sha256"]},
        },
    ))
    center = list(range(96))
    start = [1, 0, *center[2:]]
    graph = rust_control.build_graph_contract(center, start, [start], ["swap"])
    contract = SimpleNamespace(center=graph["center"], generators=graph["generators"],
                               graph_hash=graph["graph_hash"])
    runtime = SimpleNamespace(
        runner=tmp_path / "unused-standalone-runner",
        architectures=(86,),
        build_metadata={"binary_sha256": "a" * 64},
    )
    model = SimpleNamespace(backend="mlp", artifact_hash="b" * 64)
    session = RustResidentWorkers(
        ["unused-standalone-runner", "resident-image-fixture", "1", "64"],
        contract=contract, model=model, options=NativeOptions(cache_dir=tmp_path),
        max_steps=1, devices=(0, 1), runtime=runtime, run_dir=tmp_path,
        env=dict(os.environ, MGBS_ACCEPTANCE_RANK_TRACE="1"), world=2,
        solve_width=64 if stale == "width" else None,
        requested_beam=63 if stale == "width" else None,
    )
    try:
        first = tmp_path / "first"
        first.mkdir()
        if stale == "width":
            with pytest.raises(NativeBackendError, match="final beam width differs"):
                session.submit(start, first, timeout=8.0)
            assert session.pids == []
            assert not (first / "resident-protocol.log").exists()
            assert not (first / "resident-session").exists()
            return
        if stale is not None:
            with pytest.raises(NativeBackendError, match="resident worker exited"):
                session.submit(start, first, timeout=8.0)
            assert session.pids == []
            key = "Rust worker" if stale == "worker_sha256" else "CUDA library"
            logs = first / "resident-session"
            assert not list(logs.glob("done-*.json"))
            for rank in range(2):
                log = (logs / f"bootstrap-{rank}.log").read_text()
                assert f"strict resident {key} digest mismatch" in log
                assert "RESIDENT_IMAGE_FIXTURE_PREPARED" not in log
            return

        pids = None
        for sequence, run_dir in enumerate((first, tmp_path / "second")):
            run_dir.mkdir(exist_ok=True)
            session.submit(start, run_dir, timeout=8.0)
            path, width, terminal = session.take_terminal(run_dir)
            assert path == (0,) and width == 64
            if pids is None:
                pids = list(session.pids)
                assert len(set(pids)) == 2
            assert session.pids == pids
            expected_rows = [
                {"sequence": sequence, "rank": rank,
                 "image": {"pid": pid, "digests": true_digests}}
                for rank, pid in enumerate(pids)
            ]
            assert terminal["resident_rank_images"] == expected_rows
            assert json.loads((run_dir / "native-outcome.json").read_text())[
                "metadata"
            ]["resident_rank_images"] == expected_rows
            assert session._last_reused is (sequence == 1)
    finally:
        session.close()


def _assert_prepared_rank_environment(job_dir, initial_dir, visible, order):
    expected = {
        "fixture_CUDA_VISIBLE_DEVICES": visible,
        "fixture_CUDA_DEVICE_ORDER": order,
        "fixture_BEAM_NCCL_ID_FILE": str(initial_dir / "nccl-id.bin"),
    }
    for rank in range(2):
        log = (job_dir / f"resident-rank-{rank}.log").read_text(encoding="utf-8")
        observed = dict(line.split("=", 1) for line in log.splitlines()
                        if line.startswith("fixture_"))
        assert observed == expected


@pytest.mark.parametrize("receipt", [None, "valid", "missing", "wrong", "duplicate"])
def test_installed_public_managed_solve_uses_prepared_rust_job(tmp_path, monkeypatch, receipt):
    _run_managed_solve_fixture(tmp_path, monkeypatch, receipt)


def _run_managed_solve_fixture(tmp_path, monkeypatch, receipt, *, on_reuse=None):
    from multigpubeamsearch import (
        backend, beam_search, bootstrap, dispatch, model_snapshot, models,
        native_library, persistent, rust_control,
    )
    from multigpubeamsearch.build import file_sha256, shape_contract

    library_path = os.environ.get("MGBS_TEST_RESIDENT_IMAGE_LIBRARY")
    if not library_path:
        pytest.skip("CPU resident ABI fixture is only built by the installed-wheel check")
    native = rust_control.extension()
    assert native.RESIDENT_PREPARED_LAUNCH_VERSION == 1
    admit = native.admit_permutation_search
    budgets = []
    configure_calls = []
    publications = []
    rust_owner = native.SearchSession

    class ConfiguredSession:
        def __init__(self):
            self.inner = rust_owner()

        def __getattr__(self, key):
            return getattr(self.inner, key)

        def configure_resident_launch(self, *args):
            configure_calls.append(None)
            self.inner.configure_resident_launch(*args)

        def publish_configured_outcome(self, run_dir, identity=None, metadata=None):
            directory = Path(run_dir)
            target = directory / "native-outcome.json"
            assert not target.exists()
            session = persistent.current_session()
            assert isinstance(session._operation_gate, native.PublicSearchOperation)
            assert session.cancel() is False
            assert not session._operation_gate.cancellation_requested()
            self.inner.publish_configured_outcome(directory, identity, metadata)
            assert target.is_file()
            publications.append((directory, identity is not None))

        def run(self, *args):
            pytest.fail("the installed runtime must submit to its configured Rust session")

    monkeypatch.setattr(native, "SearchSession", ConfiguredSession)

    def observe_admission(*args):
        route, budget = admit(*args)
        assert route == "search"
        budgets.append(json.loads(budget.describe()))
        return route, budget

    monkeypatch.setattr(native, "admit_permutation_search", observe_admission)
    monkeypatch.setattr(native, "resolve_permutation_admission", lambda *args: pytest.fail(
        "the installed runtime must use the admitted budget handle"
    ))
    library = Path(library_path)
    worker = rust_control.worker_executable()
    center = list(range(96))
    start = [1, 0, *center[2:]]
    graph = SimpleNamespace(definition=SimpleNamespace(
        is_permutation_group=lambda: True, state_size=96, central_state=center,
        generators_permutations=[start], generator_names=["swap"],
    ))
    contract = GraphContract.from_graph(graph, start)
    model = SimpleNamespace(
        artifact_hash="b" * 64, artifact_sizes=(17,), backend="mlp",
        weights_dir=tmp_path / "weights",
        manifest={"output_dim": 1, "heuristic": "resident-abi-cpu-fixture"},
    )
    runner = tmp_path / "standalone"
    runner.write_text("#!/bin/sh\nexit 99\n")
    nccl = tmp_path / "libnccl.so"
    nccl.write_bytes(b"unused NCCL fixture")
    runtime = backend.PreparedRuntime(
        runner, {
            "shape": shape_contract(contract), "backend": "mlp",
            "inference_backend": "cutlass" if receipt is not None else "libtorch",
            "binary_sha256": file_sha256(runner),
            "nccl": {"library": str(nccl), "library_sha256": file_sha256(nccl)},
        }, (86,),
    )
    monkeypatch.setenv("MGBS_TEST_PREPARED_RESIDENT",
                       "signal-after-outcome" if on_reuse is not None else "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-first,GPU-second")
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    child_environment = backend.child_environment

    def stale_rank_environment(devices, run_dir, environ=None):
        return dict(child_environment(devices, run_dir, environ),
                    CUDA_VISIBLE_DEVICES="GPU-stale", CUDA_DEVICE_ORDER="stale",
                    BEAM_NCCL_ID_FILE=str(tmp_path / "stale-id.bin"))

    monkeypatch.setattr(backend, "child_environment", stale_rank_environment)
    if receipt is not None:
        # Exercise the configured binding protocol without a real CUTLASS model.
        monkeypatch.setattr(model_snapshot, "requires_mlp_host_binding", lambda *args: True)
        monkeypatch.setattr(persistent, "requires_mlp_host_binding", model_snapshot.requires_mlp_host_binding)
        monkeypatch.setenv("MGBS_TEST_MLP_RECEIPT", receipt)
        monkeypatch.setattr(backend, "_verify_mlp_host_binding", lambda *args: pytest.fail(
            "the installed Rust session must own MLP host binding verification"
        ))
    monkeypatch.setattr(bootstrap, "prepare_sources", lambda current: current)
    monkeypatch.setattr(dispatch, "runtime_devices", lambda *args: (0, 1))
    monkeypatch.setattr(dispatch, "prepare_model", lambda *args: model)
    monkeypatch.setattr(dispatch, "prepare_runtime", lambda *args, **kwargs: runtime)
    monkeypatch.setattr(models, "verify_prepared_model", lambda *args: None)
    monkeypatch.setattr(backend, "verify_prepared_model", lambda *args: None)
    monkeypatch.setattr(native_library, "ensure_native_library", lambda *args: (
        library, {
            "library_sha256": file_sha256(library),
            "specification": {"worker_sha256": file_sha256(worker)},
        },
    ))

    prepare_fixed = rust_control.prepare_fixed_solve_after_snapshot
    misleading_commands = []

    def misleading_command(*args, **kwargs):
        launch, reports = prepare_fixed(*args, **kwargs)
        misleading_commands.append(launch["command"])
        return dict(launch, command=[str(runner), "9", "9", "99"]), reports

    monkeypatch.setattr(rust_control, "prepare_fixed_solve_after_snapshot", misleading_command)
    monkeypatch.setattr(backend, "search_policy_environment", lambda *args: {
        "BEAM_SOLVE_BUCKET_MODE": "0", "BEAM_SOLVED_NEIGHBORHOOD_RADIUS": "41",
    })
    options = NativeOptions(
        cache_dir=tmp_path / "cache", autotune=False, timeout_seconds=8,
        touch_bfs_radius=2, touch_bfs_max_entries=20, solution_mode="collect",
        collect_extra_depths=2, max_collected_solutions=4,
    )
    def solve():
        return beam_search(
            graph, backend="native", native_options=options, start_state=start,
            predictor=model, beam_width=64, max_steps=5, return_path=True,
        )

    # Inject after consuming a real terminal from the installed Rust owner.
    def reject_terminal(session, *, cancel):
        original = session.terminal_result
        directories = []

        def intercept(log_path, contract, **kwargs):
            terminal = original(log_path, contract, **kwargs)
            assert terminal[:2] == ((0,), 64)
            directories.append(Path(log_path).parent)
            if cancel:
                assert session.cancel() is True
                return terminal
            raise NativeBackendError("injected post-terminal failure")

        expected = "cancelled" if cancel else "injected post-terminal failure"
        with monkeypatch.context() as patch:
            patch.setattr(session, "terminal_result", intercept)
            with pytest.raises(NativeBackendError, match=expected):
                solve()
        failed_dir, = directories
        assert (failed_dir / "native.log").is_file()
        assert (failed_dir / "adapter-error.json").is_file()
        assert not (failed_dir / "native-outcome.json").exists()
        assert not (failed_dir / "adapter-result.json").exists()
        assert session._workers is None
        assert not publications

    if receipt is None and on_reuse is None:
        with NativeSession(engine="rust") as cancelled_session:
            reject_terminal(cancelled_session, cancel=True)
            assert cancelled_session.closed

    ranks = None
    initial_dir = None
    with NativeSession(engine="rust") as native_session:
        if receipt is None and on_reuse is None:
            # Hold depth and radius fixed so only native request binding can reject this.
            def different_move_count(at_goal, max_steps, moves, radius, max_entries):
                return admit(at_goal, max_steps, moves + 1, radius, max_entries)

            with monkeypatch.context() as mismatch:
                mismatch.setattr(native, "admit_permutation_search", different_move_count)
                with pytest.raises(NativeBackendError, match="budget does not match the resident request"):
                    solve()
        if receipt in ("missing", "wrong", "duplicate"):
            problem = "missing" if receipt == "missing" else "invalid"
            with pytest.raises(NativeBackendError, match=f"receipt {problem} for rank 1"):
                solve()
            assert not list(tmp_path.rglob("native-outcome.json"))
            assert not list(tmp_path.rglob("adapter-result.json"))
            monkeypatch.setenv("MGBS_TEST_MLP_RECEIPT", "valid")
        if receipt == "valid":
            reject_terminal(native_session, cancel=False)
        configured_before_pair = len(configure_calls)
        accepted = []
        for index in range(2):
            result = solve()
            assert result.path_found and result.path == [0]
            assert result.native_metadata["effective_beam_width"] == 64
            assert result.native_metadata["native_forward_depth_limit"] == 3
            assert result.native_metadata["effective_touch_bfs_radius"] == 2
            assert contract.replay(result.path)
            if receipt is not None:
                expected = {"artifact_hash": model.artifact_hash, "ranks": 2}
                assert result.native_metadata["mlp_host_binding"] == expected
            session = result.native_metadata["persistent_session"]
            assert session["reused"] is (index == 1)
            assert session["request_count"] == index + 1
            assert len(set(session["worker_pids"])) == 2
            job_dir = Path(result.native_metadata["run_dir"])
            persisted = json.loads((job_dir / "native-outcome.json").read_text())
            assert persisted["path"] == [0]
            assert persisted["effective_beam_width"] == 64
            assert persisted["metadata"]["persistent_session"] == session
            assert persisted["metadata"]["model_manifest"] == model.manifest
            if receipt is not None:
                assert persisted["metadata"]["mlp_host_binding"] == expected
            accepted.append((job_dir, index == 0))
            if ranks is None:
                ranks = session["worker_pids"]
                initial_dir = job_dir
            assert session["worker_pids"] == ranks
            _assert_prepared_rank_environment(job_dir, initial_dir, "GPU-first,GPU-second", "<unset>")
        assert publications == accepted
        assert len(configure_calls) == configured_before_pair + 1
        if on_reuse is not None:
            on_reuse(ranks, job_dir)
            return
        if receipt is None:
            owner = native_session._workers._owner
            budget = admit(False, 5, 1, 2, 20)[1]
            with pytest.raises(RuntimeError, match="missing field"):
                owner.configure_resident_launch("{}", "{}", start, budget)
            stale_dir = tmp_path / "stale-launch"
            assert owner.pids == []
            with pytest.raises(RuntimeError, match="no configured resident launch"):
                owner.run_configured(start, stale_dir, 5)
            assert not stale_dir.exists()
            recovered = solve()
            assert recovered.path == [0] and contract.replay(recovered.path)
            new_session = recovered.native_metadata["persistent_session"]
            assert new_session["reused"] is False and new_session["request_count"] == 1
            assert len(set(new_session["worker_pids"])) == 2
            assert publications[-1] == (Path(recovered.native_metadata["run_dir"]), True)
    assert misleading_commands
    assert len(budgets) == (4 if receipt is None else 3)
    assert all(budget["native_forward_depth_limit"] == 3
               and budget["effective_touch_bfs_radius"] == 2 for budget in budgets)



def _hold_resident_owner_fixture(root):
    import signal

    def ready(pids, job_dir):
        cleanup = job_dir / "release-rank-cleanup"
        for rank, pid in enumerate(pids):
            ready_path = root / f"owner-rank-{rank}.json"
            temporary = ready_path.with_suffix(".tmp")
            temporary.write_text(json.dumps({"pid": pid, "cleanup": str(cleanup)}))
            temporary.rename(ready_path)
        signal.pause()

    with pytest.MonkeyPatch.context() as patch:
        _run_managed_solve_fixture(root, patch, None, on_reuse=ready)


@pytest.mark.skipif(not hasattr(os, "pidfd_open"), reason="requires Linux pidfd")
@pytest.mark.parametrize("mode", ["resident", "direct"])
def test_installed_native_ranks_exit_after_python_owner_is_killed(tmp_path, mode):
    import select
    import signal
    import subprocess
    import sys
    import time
    from contextlib import ExitStack

    if not os.environ.get("MGBS_TEST_RESIDENT_IMAGE_LIBRARY"):
        pytest.skip("owner-death fixtures require the installed-wheel check")
    source = Path(__file__).resolve()
    if mode == "direct":
        source = source.with_name("test_preparation.py")
    entry = (
        "import runpy, sys; from pathlib import Path; "
        "runpy.run_path(sys.argv[1])[sys.argv[2]](Path(sys.argv[3]))"
    )
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    log_path = tmp_path / "python-owner.log"
    ready = [tmp_path / f"owner-rank-{rank}.json" for rank in range(2)]
    with log_path.open("w") as log, ExitStack() as descriptors:
        owner = subprocess.Popen(
            [sys.executable, "-c", entry, str(source), f"_hold_{mode}_owner_fixture", str(tmp_path)],
            cwd=tmp_path, env=env, stdout=log, stderr=subprocess.STDOUT,
        )
        ranks = {}
        try:
            deadline = time.monotonic() + 30
            while not all(path.is_file() for path in ready):
                assert owner.poll() is None and time.monotonic() < deadline, log_path.read_text()
                time.sleep(0.02)
            pids = {json.loads(path.read_text())["pid"] for path in ready}
            assert len(pids) == 2
            for pid in pids:
                fd = os.pidfd_open(pid)
                descriptors.callback(os.close, fd)
                poll = select.poll()
                poll.register(fd, select.POLLIN)
                assert not poll.poll(0), f"{mode} rank {pid} exited before the Python owner"
                ranks[fd] = poll

            owner.kill()
            assert owner.wait(timeout=5) == -signal.SIGKILL
            for poll in ranks.values():
                assert poll.poll(3000), f"{mode} rank survived SIGKILL of the Python owner"
        finally:
            if owner.poll() is None:
                owner.kill()
                owner.wait(timeout=5)
            # Release blocked executables even if the parent-death guard regresses.
            for path in ready:
                if path.is_file():
                    Path(json.loads(path.read_text())["cleanup"]).touch()
            for fd, poll in ranks.items():
                if not poll.poll(500):
                    try:
                        signal.pidfd_send_signal(fd, signal.SIGKILL)
                    except ProcessLookupError:
                        pass


@pytest.mark.parametrize("ensemble", [False, True], ids=["mlp", "ensemble"])
def test_installed_prepared_search_cli_public_producer(tmp_path, monkeypatch, ensemble):
    import shutil
    import subprocess

    import cayleypy_native
    from multigpubeamsearch import (
        NativeEnsemble, NativeModel, backend, bootstrap, dispatch, local_launcher, models, native_library,
        prepare_search_job, rust_control,
    )
    from multigpubeamsearch.build import file_sha256, shape_contract
    from multigpubeamsearch.contracts import GraphContract
    from multigpubeamsearch.hamming import write_hamming_artifact

    fixture = os.environ.get("MGBS_TEST_RESIDENT_IMAGE_LIBRARY")
    if not fixture:
        pytest.skip("CPU resident ABI fixture is only built by the installed-wheel check")
    native = rust_control.extension()
    admit = native.admit_mlp_artifact
    admissions = []

    def observe_admission(path, manifest, graph_hash, dimensions, dtype, record_pins):
        admissions.append((path, record_pins))
        return admit(path, manifest, graph_hash, dimensions, dtype, record_pins)

    monkeypatch.setattr(native, "admit_mlp_artifact", observe_admission)
    assert cayleypy_native.prepare_search_job is prepare_search_job
    entry = shutil.which("multigpubeamsearch")
    assert entry is not None, "installed wheel must expose its public CLI"
    library = tmp_path / "managed-native.so"
    shutil.copyfile(fixture, library)
    worker = rust_control.worker_executable()
    center = list(range(96))
    start = [1, 0, *center[2:]]
    graph = SimpleNamespace(definition=SimpleNamespace(
        is_permutation_group=lambda: True, state_size=96, central_state=center,
        generators_permutations=[start], generator_names=["swap"],
    ))
    runner = tmp_path / "standalone"
    runner.write_text("#!/bin/sh\nexit 99\n", encoding="utf-8")
    nccl = tmp_path / "libnccl.so"
    nccl.write_bytes(b"unused NCCL fixture")

    def runtime(contract, model, *args, **kwargs):
        return backend.PreparedRuntime(
            runner, {
                "shape": shape_contract(contract), "backend": model.backend,
                "inference_backend": "libtorch", "binary_sha256": file_sha256(runner),
                "nccl": {"library": str(nccl), "library_sha256": file_sha256(nccl)},
            }, (86,),
        )

    monkeypatch.setattr(bootstrap, "prepare_sources", lambda options: options)
    monkeypatch.setattr(dispatch, "runtime_devices", lambda *args: (0, 1))
    monkeypatch.setattr(dispatch, "prepare_runtime", runtime)
    monkeypatch.setattr(native_library, "ensure_native_library", lambda *args: (
        library, {
            "library_sha256": file_sha256(library),
            "specification": {"worker_sha256": file_sha256(worker)},
        },
    ))
    monkeypatch.setattr(local_launcher, "run_local_ranks", lambda *args, **kwargs: pytest.fail(
        "job preparation must not run the final search"
    ))
    monkeypatch.setenv("PRIVATE_TOKEN_FIXTURE", "ambient-secret")
    monkeypatch.setenv("BEAM_PRIVATE_TOKEN_FIXTURE", "ambient-control-secret")
    monkeypatch.delenv("MGBS_ACCEPTANCE_RANK_TRACE", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-second,GPU-first")
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setenv("LD_LIBRARY_PATH", "relative-libs")
    options = NativeOptions(
        cache_dir=tmp_path / "cache", autotune=False, timeout_seconds=8,
        touch_bfs_radius=2, touch_bfs_max_entries=20, solution_mode="collect",
        collect_extra_depths=2, max_collected_solutions=4,
    )
    job_path, output_dir = tmp_path / "emitted-job.json", tmp_path / "result"
    request = dict(start_state=start, beam_width=64, max_steps=5, native_options=options,
                   job_path=job_path, output_dir=output_dir)
    contract = GraphContract.from_graph(graph, start)
    if ensemble:
        members = tuple(NativeModel(write_hamming_artifact(contract, tmp_path / f"model-{rank}"),
                                    contract.graph_hash)
                        for rank in range(2))
        request.update(predictor=NativeEnsemble(members, (0.25, 0.75)), use_child_scores=True)
    with pytest.raises(ValueError, match="preparation cache"):
        prepare_search_job(graph, **dict(request, output_dir=options.cache_dir))
    assert not job_path.exists() and not options.cache_dir.exists()
    assert prepare_search_job(graph, **request) == job_path
    assert not output_dir.exists()
    encoded = job_path.read_text(encoding="utf-8")
    job = json.loads(encoded)
    assert job["version"] == 1 and job["requested_beam"] == 64
    assert job["identity"]["beam_width"] == 64 and job["identity"]["max_steps"] == 5
    assert job["start_state"] == start and job["run_dir"] == str(output_dir)
    assert "ambient-secret" not in encoded and "ambient-control-secret" not in encoded
    environment = job["environment"]
    build = job["identity"]["runtime_build"]
    assert job["native_library"] == str(library)
    assert build["prepared_resident_image_bound"] is True
    assert "MGBS_ACCEPTANCE_RANK_TRACE" not in environment
    digests = {"worker_sha256": file_sha256(worker), "library_sha256": file_sha256(library)}
    puzzle = Path(environment["BEAM_PUZZLE_INFO_JSON"])
    assert puzzle.is_file() and Path(environment["BEAM_TEST_CSV"]).is_file()
    weight_dir = Path(environment["BEAM_WEIGHT_DIR"])
    assert (weight_dir / "manifest.json").is_file()
    binding = build["prepared_model_binding"]
    root = Path(binding["root"])
    if ensemble:
        assert root == Path(environment["BEAM_BLEND_DIR"])
        manifest = json.loads((root / "ensemble.json").read_text())
        first, second = [root / row["weights_dir"] for row in manifest["models"]]
        assert first == weight_dir == root / binding["first_member"]
        changed_weights = second / "output_bias.fp16"
    else:
        assert root == weight_dir and binding["first_member"] is None
        changed_weights = weight_dir / "output_bias.fp16"
    by_name = {file["path"]: file for file in binding["files"]}
    pin = by_name[changed_weights.relative_to(root).as_posix()]
    assert (pin["bytes"], pin["sha256"]) == (2, file_sha256(changed_weights))
    assert admissions and any(record_pins for _, record_pins in admissions)
    model_root = changed_weights.parent
    rust_model = models._validate_artifact(model_root, contract, "mlp", record_pins=True)
    with monkeypatch.context() as legacy:
        legacy.delattr(native, "admit_mlp_artifact")
        python_model = models._validate_artifact(model_root, contract, "mlp", record_pins=True)
    assert rust_model == python_model

    valid_bias = changed_weights.read_bytes()
    try:
        for invalid_bias, expected in ((b"\x00", "wrong length"),
                                       (b"\x00\x7c", "non-finite values")):
            changed_weights.write_bytes(invalid_bias)
            with pytest.raises(NativeBackendError, match=expected) as rust_error:
                models._validate_artifact(model_root, contract, "mlp", record_pins=True)
            with monkeypatch.context() as legacy:
                legacy.delattr(native, "admit_mlp_artifact")
                with pytest.raises(NativeBackendError, match=expected) as python_error:
                    models._validate_artifact(model_root, contract, "mlp", record_pins=True)
            assert str(rust_error.value) == str(python_error.value)
    finally:
        changed_weights.write_bytes(valid_bias)

    assert str(puzzle.parent / "relative-libs") in environment["LD_LIBRARY_PATH"].split(os.pathsep)
    with pytest.raises(FileExistsError):
        prepare_search_job(graph, **request)
    assert job_path.read_text(encoding="utf-8") == encoded

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools"))
    from permutation_acceptance import execute_prepared_cli

    rejected_dir = tmp_path / "invalid-model"
    rejected_job = tmp_path / "invalid-model.json"

    def reject_model(changes, reason):
        rejected_job.write_text(json.dumps(dict(job, **changes, run_dir=str(rejected_dir))),
                                encoding="utf-8")
        result = subprocess.run([entry, "search", "--job", str(rejected_job)],
                                cwd=tmp_path, capture_output=True, text=True, timeout=20)
        assert result.returncode != 0 and reason in result.stderr, result.stderr
        assert not rejected_dir.exists()

    original_weights = changed_weights.read_bytes()
    changed_weights.write_bytes(b"\x00\x3c")  # A different finite FP16 value of the same length.
    assert original_weights == b"\x00\x00"
    reject_model({}, "prepared model artifact " + changed_weights.relative_to(root).as_posix())
    changed_weights.write_bytes(original_weights)
    if ensemble:
        reject_model({"environment": dict(environment, BEAM_WEIGHT_DIR=str(second))},
                     "prepared model binding does not match the loader paths")

    # Trailing bytes change the binding while the native ABI remains loadable.
    with library.open("ab") as image:
        image.write(b"changed after preparation")
    assert file_sha256(library) != digests["library_sha256"]
    stale_dir = tmp_path / "stale-image"
    stale_job = tmp_path / "stale-job.json"
    stale_job.write_text(json.dumps(dict(job, run_dir=str(stale_dir))), encoding="utf-8")
    rejected = subprocess.run(
        [entry, "search", "--job", str(stale_job)],
        cwd=tmp_path, capture_output=True, text=True, timeout=20,
    )
    assert rejected.returncode != 0, rejected.stdout
    assert "resident worker exited" in rejected.stderr
    rank_logs = (stale_dir / "resident-session").glob("bootstrap-*.log")
    assert any("strict resident CUDA library digest mismatch" in log.read_text() for log in rank_logs)
    assert not (stale_dir / "native-outcome.json").exists()

    # An older version 1 job still uses its existing path-based loader.
    legacy = json.loads(encoded)
    legacy_build = legacy["identity"]["runtime_build"]
    del legacy_build["prepared_resident_image_bound"]
    del legacy_build["prepared_model_binding"]
    legacy_dir = tmp_path / "legacy"
    legacy["run_dir"] = str(legacy_dir)
    legacy_job = tmp_path / "legacy-job.json"
    legacy_job.write_text(json.dumps(legacy), encoding="utf-8")
    legacy_outcome = execute_prepared_cli(entry, legacy_job, legacy_dir, timeout=20)
    assert legacy_outcome["path"] == [0]

    shutil.copyfile(fixture, library)
    outcome = execute_prepared_cli(entry, job_path, output_dir, timeout=20)
    command = [entry, "search", "--job", str(job_path)]
    assert outcome["path"] == [0]
    assert [start[i] for i in job["identity"]["graph"]["generators"][0]] == center
    assert outcome["effective_beam_width"] == 64
    metadata = outcome["metadata"]
    assert metadata["replay_valid"] and metadata["devices"] == [0, 1]
    pids = metadata["persistent_session"]["worker_pids"]
    assert len(pids) == len(set(pids)) == 2
    assert metadata["resident_rank_images"] == [
        {"sequence": 0, "rank": rank, "image": {"pid": pid, "digests": digests}}
        for rank, pid in enumerate(pids)
    ]
    assert all(not Path(f"/proc/{pid}").exists() for pid in pids)
    _assert_prepared_rank_environment(output_dir, output_dir, "GPU-second,GPU-first", "PCI_BUS_ID")
    durable_path = output_dir / "native-outcome.json"
    durable = durable_path.read_text(encoding="utf-8")
    assert json.loads(durable) == outcome
    repeated = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=20)
    assert repeated.returncode != 0
    assert durable_path.read_text(encoding="utf-8") == durable


def test_installed_prepared_search_cli(tmp_path, monkeypatch):
    import errno
    import shutil
    import signal
    import subprocess
    import time

    from multigpubeamsearch import native_library, rust_control
    from multigpubeamsearch.build import file_sha256

    fixture = os.environ.get("MGBS_TEST_RESIDENT_IMAGE_LIBRARY")
    if not fixture:
        pytest.skip("CPU resident ABI fixture is only built by the installed-wheel check")
    library = Path(fixture).resolve()
    worker = rust_control.worker_executable()
    native = rust_control.extension()
    check_layout = native.check_native_layout
    checked_moves = []

    def observed_check(report, state_len, storage_len, move_count, alignment):
        checked_moves.append(move_count)
        return check_layout(report, state_len, storage_len, move_count, alignment)

    monkeypatch.setattr(native, "check_native_layout", observed_check)
    shape = {"state_len": 96, "storage_len": 112, "move_count": 1, "alignment": 16}
    assert native_library._inspect(worker, library, shape, tmp_path)["move_count"] == 1
    with pytest.raises(NativeBackendError, match=r"required=.*move_count: 2.*available=.*move_count: 1"):
        native_library._inspect(worker, library, dict(shape, move_count=2), tmp_path)
    assert checked_moves == [1, 2]

    monkeypatch.setenv("MGBS_TEST_BAD_LAYOUT_HEADER", "1")
    with pytest.raises(NativeBackendError, match="native ABI layout header mismatch"):
        native_library._inspect(worker, library, shape, tmp_path)
    monkeypatch.delenv("MGBS_TEST_BAD_LAYOUT_HEADER")
    center = list(range(96))
    start = [1, 0, *center[2:]]
    graph = rust_control.build_graph_contract(center, start, [start], ["swap"])
    digests = {"worker_sha256": file_sha256(worker), "library_sha256": file_sha256(library)}
    job_path = tmp_path / "prepared-job.json"
    job = {
        "version": 1,
        "identity": {
            "graph": {"center": center, "generators": [start]},
            "graph_hash": graph["graph_hash"],
            "model_artifact_hash": "b" * 64,
            "model_backend": "mlp",
            "runtime_build": {
                "binary_sha256": digests["worker_sha256"],
                "rust_worker_sha256": digests["worker_sha256"],
                "native_library_sha256": digests["library_sha256"],
            },
            "devices": [0, 1],
            "cuda_visible_devices": "GPU-second,GPU-first",
            "cuda_device_order": "PCI_BUS_ID",
            "beam_width": 64,
            "max_steps": 5,
            "options": {
                "touch_bfs_radius": 2,
                "touch_bfs_max_entries": 20,
                "solution_mode": "collect",
                "collect_extra_depths": 2,
                "max_collected_solutions": 4,
            },
        },
        "native_library": str(library),
        "requested_beam": 64,
        "environment": {
            "MGBS_TEST_PREPARED_RESIDENT": "1",
            "MGBS_ACCEPTANCE_RANK_TRACE": "1",
            "CUDA_VISIBLE_DEVICES": "GPU-stale",
            "CUDA_DEVICE_ORDER": "stale",
            "BEAM_NCCL_ID_FILE": str(tmp_path / "stale-id.bin"),
            "BEAM_SOLVE_BUCKET_MODE": "0",
            "BEAM_SOLVED_NEIGHBORHOOD_RADIUS": "41",
        },
        "run_dir": str(tmp_path / "success"),
        "start_state": start,
        "timeout_ms": 8_000,
    }
    entry = shutil.which("multigpubeamsearch")
    assert entry is not None
    command = [entry, "search", "--job", str(job_path)]

    def invoke(request):
        job_path.write_text(json.dumps(request), encoding="utf-8")
        return subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=20)

    completed = invoke(job)
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout)
    run_dir = Path(job["run_dir"])
    _assert_prepared_rank_environment(run_dir, run_dir, "GPU-second,GPU-first", "PCI_BUS_ID")
    outcome_path = run_dir / "native-outcome.json"
    durable = outcome_path.read_text(encoding="utf-8")
    assert result == json.loads(durable)
    assert result["path"] == [0]
    replayed = start
    for move in result["path"]:
        replayed = [replayed[i] for i in job["identity"]["graph"]["generators"][move]]
    assert replayed == center
    assert result["effective_beam_width"] == 64
    meta = result["metadata"]
    assert meta["devices"] == [0, 1] and meta["replay_valid"] is True
    assert meta["graph_hash"] == graph["graph_hash"]
    session = meta["persistent_session"]
    assert session["request_count"] == 1 and session["reused"] is False
    pids = session["worker_pids"]
    assert len(pids) == len(set(pids)) == 2
    assert meta["resident_rank_images"] == [
        {"sequence": 0, "rank": rank, "image": {"pid": pid, "digests": digests}}
        for rank, pid in enumerate(pids)
    ]
    assert all(not Path(f"/proc/{pid}").exists() for pid in pids)
    assert invoke(job).returncode != 0
    assert outcome_path.read_text(encoding="utf-8") == durable

    invalid_dir = tmp_path / "invalid-width"
    rejected = invoke(dict(job, requested_beam=63, run_dir=str(invalid_dir)))
    assert rejected.returncode != 0
    assert "final beam width differs" in rejected.stderr
    assert not invalid_dir.exists()

    other_moves = [start, [0, 1, 3, 2, *center[4:]]]
    other_graph = rust_control.build_graph_contract(center, start, other_moves, ["swap", "swap_right"])
    other_identity = dict(
        job["identity"], graph={"center": center, "generators": other_moves},
        graph_hash=other_graph["graph_hash"],
    )
    other_environment = dict(job["environment"], BEAM_EXPECTED_NATIVE_GEOMETRY=json.dumps(
        {"state_len": 96, "move_count": 1},
    ))
    mismatch_dir = tmp_path / "wrong-native-shape"
    rejected = invoke(dict(job, identity=other_identity, environment=other_environment,
                           run_dir=str(mismatch_dir)))
    assert rejected.returncode != 0 and rejected.stdout == ""
    bootstrap = "\n".join(
        log.read_text(encoding="utf-8")
        for log in (mismatch_dir / "resident-session").glob("bootstrap-*.log")
    )
    assert "native ABI layout mismatch" in bootstrap
    assert "required=PermutationLayout" in bootstrap and "move_count: 2" in bootstrap
    assert "RESIDENT_IMAGE_FIXTURE_PREPARED" not in bootstrap
    assert not (mismatch_dir / "native-outcome.json").exists()

    aligned_environment = dict(job["environment"], MGBS_TEST_OVERALIGNED_LAYOUT="1")
    aligned_dir = tmp_path / "custom-alignment"
    custom = invoke(dict(job, environment=aligned_environment, run_dir=str(aligned_dir)))
    assert custom.returncode == 0, custom.stderr
    assert json.loads(custom.stdout)["path"] == [0]
    built = dict(job["identity"], runtime_build=dict(
        job["identity"]["runtime_build"], shape=shape,
    ))
    alignment_dir = tmp_path / "wrong-native-alignment"
    rejected = invoke(dict(job, identity=built, environment=aligned_environment,
                           run_dir=str(alignment_dir)))
    assert rejected.returncode != 0 and rejected.stdout == ""
    bootstrap = "\n".join(
        log.read_text(encoding="utf-8")
        for log in (alignment_dir / "resident-session").glob("bootstrap-*.log")
    )
    assert "native ABI layout mismatch" in bootstrap
    assert "state_alignment: 16" in bootstrap and "state_alignment: 32" in bootstrap
    assert "RESIDENT_IMAGE_FIXTURE_PREPARED" not in bootstrap

    wide_graph = rust_control.build_graph_contract(
        center, start, [start] * 33, [f"g{index}" for index in range(33)],
    )
    wide_identity = dict(
        job["identity"], graph={"center": center, "generators": [start] * 33},
        graph_hash=wide_graph["graph_hash"],
    )
    packing_dir = tmp_path / "invalid-packing"
    rejected = invoke(dict(job, identity=wide_identity, run_dir=str(packing_dir)))
    assert rejected.returncode != 0
    assert "touch BFS suffix move packing" in rejected.stderr
    assert not packing_dir.exists()

    missing_library = str(tmp_path / "missing-library.so")
    clamped = invoke(dict(job, identity=dict(wide_identity, max_steps=1),
                          native_library=missing_library, run_dir=str(packing_dir)))
    assert clamped.returncode != 0
    assert "prepared native library is unavailable" in clamped.stderr
    assert not packing_dir.exists()

    for state, expected_path, flag in (
        (center, [], "already_solved"), (start, None, "budget_exhausted"),
    ):
        terminal_dir = tmp_path / flag
        terminal = invoke(dict(job, identity=dict(wide_identity, max_steps=0),
                               start_state=state, native_library=missing_library,
                               run_dir=str(terminal_dir)))
        assert terminal.returncode == 0, terminal.stderr
        result = json.loads(terminal.stdout)
        assert result["path"] == expected_path
        assert result["metadata"][flag] is True
        assert not terminal_dir.exists()

    for mode in ("cancel", "cancel-during-log-merge", "signal-after-outcome"):
        cancel_dir = tmp_path / mode
        outcome_file = cancel_dir / "native-outcome.json"
        release_cleanup = cancel_dir / "release-rank-cleanup"
        waiting = dict(job["environment"], MGBS_TEST_PREPARED_RESIDENT=mode)
        job_path.write_text(json.dumps(dict(job, environment=waiting, run_dir=str(cancel_dir),
                                           timeout_ms=20_000)), encoding="utf-8")
        process = subprocess.Popen(command, cwd=tmp_path, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True)
        log_writer = None
        try:
            deadline = time.monotonic() + 8
            if mode == "cancel":
                waiting_paths = [cancel_dir / f"resident-waiting-{rank}" for rank in range(2)]
                while not all(path.exists() for path in waiting_paths):
                    assert process.poll() is None and time.monotonic() < deadline
                    time.sleep(0.01)
            elif mode == "signal-after-outcome":
                while not outcome_file.is_file():
                    assert process.poll() is None and time.monotonic() < deadline
                    time.sleep(0.01)
            else:
                # Opening the writer succeeds once Rust has both receipts and
                # starts reading the rank-1 log. Hold the log open until SIGTERM.
                fifo = cancel_dir / "resident-rank-1.log"
                while log_writer is None:
                    try:
                        log_writer = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
                    except OSError as error:
                        if error.errno not in (errno.ENOENT, errno.ENXIO):
                            raise
                        assert process.poll() is None and time.monotonic() < deadline
                        time.sleep(0.01)
            children = Path(f"/proc/{process.pid}/task/{process.pid}/children")
            active = children.read_text().split()
            assert len(set(active)) == 2
            process.send_signal(signal.SIGTERM)
            if log_writer is not None:
                os.write(log_writer, b"GLOBAL_BEAM_WIDTH_EFFECTIVE=64\n")
                os.close(log_writer)
                log_writer = None
            if mode == "signal-after-outcome":
                release_cleanup.touch()
            stdout, stderr = process.communicate(timeout=10)
            if mode == "signal-after-outcome":
                assert process.returncode == 0, stderr
                result = json.loads(stdout)
                assert result["path"] == [0]
                assert result == json.loads(outcome_file.read_text(encoding="utf-8"))
            else:
                assert process.returncode == 128 + signal.SIGTERM, (mode, stderr)
                assert not stdout and not outcome_file.exists()
                assert not (cancel_dir / "native-outcome.tmp").exists()
            assert all(not Path(f"/proc/{pid}").exists() for pid in active)
        finally:
            if log_writer is not None:
                os.close(log_writer)
            if process.poll() is None:
                if mode == "signal-after-outcome" and cancel_dir.is_dir():
                    release_cleanup.touch()
                process.terminate()
                process.communicate(timeout=10)
