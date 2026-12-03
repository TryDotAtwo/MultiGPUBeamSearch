import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from cayleypy import CayleyGraph, PermutationGroups

from cayleypy_native import NativeModel, NativeOptions, prepare_native
from cayleypy_native.contracts import GraphContract
from cayleypy_native.errors import NativeBackendError, NativeUnavailable
from cayleypy_native.models import prepare_model
import cayleypy_native.preparation as preparation


def make_artifact(directory):
    directory.mkdir()
    manifest = dict(state_len=4, num_classes=4, hd1=16, hd2=8, nrd=1,
                    output_dim=1, dtype="fp16", normalization="batchnorm_folded")
    (directory / "manifest.json").write_text(json.dumps(manifest))
    counts = dict(input_weight_hxk=256, input_bias=16, hidden_weight_hxk=128,
                  hidden_bias=8, output_weight_hxk=8, output_bias=1)
    for fc in (1, 2):
        counts[f"residual0_fc{fc}_weight_hxk"] = 64
        counts[f"residual0_fc{fc}_bias"] = 8
    for name, count in counts.items():
        (directory / f"{name}.fp16").write_bytes(bytes(count * 2))
    return directory


@pytest.fixture
def configured(tmp_path, monkeypatch):
    return _configure_preparation(tmp_path, monkeypatch)


def _configure_preparation(tmp_path, monkeypatch):
    monkeypatch.setattr("cayleypy_native.bootstrap.prepare_sources", lambda options: options)
    graph = CayleyGraph(PermutationGroups.lrx(4), device="cpu", random_seed=1729)
    weights = make_artifact(tmp_path / "source_weights")
    runner = tmp_path / "fake_production_runner"
    runner.write_bytes(b"unit-test fake binary; never executed")
    runner.chmod(runner.stat().st_mode | 0o111)
    metadata = {"schema_version": 1, "shape": {"state_len": 4, "storage_len": 16, "move_count": 3, "alignment": 16},
                "backend": "mlp", "cuda_architectures": [75], "build_key": "test-fixture",
                "binary_sha256": hashlib.sha256(runner.read_bytes()).hexdigest()}
    calls = []
    monkeypatch.setattr(preparation, "runtime_devices", lambda *args: (0, 1))

    def runtime(contract, model, options, run_dir, devices):
        calls.append(contract)
        assert contract.start == contract.center
        assert devices == (0, 1)
        return SimpleNamespace(runner=runner, build_metadata=metadata, architectures=(75,))

    monkeypatch.setattr(preparation, "prepare_runtime", runtime)
    options = NativeOptions(cache_dir=tmp_path / "cache", source_dir=tmp_path / "source",
                            cutlass_dir=tmp_path / "cutlass", devices=(0, 1))
    return graph, NativeModel.for_graph(graph, weights), options, calls


def test_prepare_creates_owned_pinned_snapshot_without_search_or_patch(configured):
    graph, model, options, calls = configured
    original = CayleyGraph.beam_search
    prepared = prepare_native(graph, model, native_options=options)
    assert CayleyGraph.beam_search is original
    assert len(calls) == 1
    assert prepared.model.weights_dir != model.weights_dir
    assert prepared.model.fallback is None
    assert prepared.options.runner_path.parent.parent == prepared.preparation_dir
    assert prepared.options.devices == (0, 1)
    assert prepared.options.source_dir is None and prepared.options.cutlass_dir is None
    assert prepared.model.expected_artifact_hash and len(prepared.runner_sha256) == 64
    assert (prepared.preparation_dir / "native-preparation.json").is_file()
    contract = GraphContract.from_graph(graph, [1, 0, 2, 3])
    # Modifying the caller's old weights cannot modify the prepared snapshot.
    (model.weights_dir / "output_bias.fp16").write_bytes(b"\x01\x00")
    observed = prepare_model(prepared.model, contract, prepared.options, prepared.preparation_dir / "unused")
    assert observed.artifact_hash == prepared.model.expected_artifact_hash



@pytest.mark.parametrize("pipeline_phase", [
    None, "component_calibrated", "admission_rank_order", "admission_rank_order_legacy",
    "calibrated_batch_legacy", "calibrated_batch_error",
    "diagnostic_only", "capacity_rust", "capacity_legacy", "downstream_failure", "fatal_admission",
    "maximum", "maximum_cached", "maximum_cached_legacy", "maximum_working_failure",
    "bundle_legacy", "bundle_nccl_mismatch", "bundle_runner_mismatch", "bundle_results_link",
    "bundle_runner_collision", "terminal_legacy",
])
def test_installed_public_prepared_runner_uses_rust_local_supervisor(
    configured, monkeypatch, tmp_path, pipeline_phase, *, owner_probe=False,
):
    import os
    import sys
    from dataclasses import replace

    from multigpubeamsearch import beam_search, disable_native, enable_native
    from multigpubeamsearch import (
        autotune, backend, dispatch, inference_admission, local_launcher, maximum_beam,
        persistent, pipeline_autotune, pipeline_cache, rust_control, working_capacity,
    )

    if os.name != "posix":
        pytest.skip("CPU fixture uses an executable shebang")
    try:
        runtime_extension = rust_control.extension()
        assert callable(getattr(runtime_extension, "run_local_search_ranks", None))
        assert persistent._rust_resident_available()
    except NativeUnavailable:
        if os.environ.get("REQUIRE_RUST_PREPARATION_IDENTITY") == "1":
            raise
        pytest.skip("Rust rank supervisor is not installed")

    bundle_case = pipeline_phase if (pipeline_phase or "").startswith("bundle_") else None
    if bundle_case is not None:
        pipeline_phase = None
    legacy_terminal = pipeline_phase == "terminal_legacy"
    if legacy_terminal:
        pipeline_phase = None
    rust_parser = getattr(runtime_extension, "parse_terminal", None)
    assert callable(rust_parser)
    rust_terminal_calls = []
    python_terminal_calls = []
    python_parser = backend.parse_terminal

    def observe_rust_terminal(path, graph, start, max_steps):
        rust_terminal_calls.append((Path(path), start, max_steps))
        return rust_parser(path, graph, start, max_steps)

    def observe_python_terminal(path, contract, *, max_steps):
        if not legacy_terminal:
            pytest.fail("direct prepared search used the Python terminal parser")
        python_terminal_calls.append(Path(path))
        return python_parser(path, contract, max_steps=max_steps)

    if legacy_terminal:
        monkeypatch.delattr(runtime_extension, "parse_terminal")
    else:
        monkeypatch.setattr(runtime_extension, "parse_terminal", observe_rust_terminal)
    monkeypatch.setattr(backend, "parse_terminal", observe_python_terminal)

    legacy_batch = pipeline_phase == "calibrated_batch_legacy"
    failed_batch = pipeline_phase == "calibrated_batch_error"
    if legacy_batch or failed_batch:
        pipeline_phase = "component_calibrated"
    batch_projections = []
    native_batch = getattr(runtime_extension, "resolve_calibrated_batch", None)
    if pipeline_phase is not None:
        if not callable(native_batch):
            if os.environ.get("REQUIRE_RUST_PUBLIC_INFERENCE_ADMISSION") == "1":
                pytest.fail("installed wheel lacks measured Rust batch projection")
            pytest.skip("installed Rust calibrated batch projection required")
        if legacy_batch:
            monkeypatch.delattr(runtime_extension, "resolve_calibrated_batch")
        else:
            def project_batch(*args):
                batch_projections.append(args)
                if failed_batch:
                    model_name, output_dim, _, parent_batch, reserve = args
                    return native_batch(model_name, output_dim, 0, parent_batch, reserve)
                return native_batch(*args)

            def unexpected_python_batch(*args):
                pytest.fail("calibrated batch fell back to Python")

            monkeypatch.setattr(runtime_extension, "resolve_calibrated_batch", project_batch)
            monkeypatch.setattr(rust_control, "_calibrated_batch_python", unexpected_python_batch)
    native_bundle = getattr(runtime_extension, "prepare_runtime_bundle", None)
    if not callable(native_bundle):
        if os.environ.get("REQUIRE_RUST_RUNTIME_BUNDLE") == "1":
            pytest.fail("installed wheel lacks Rust runtime artifact preparation")
        pytest.skip("installed Rust runtime artifact preparation required")
    bundle_calls = []

    def prepare_bundle(*args):
        bundle_calls.append(Path(args[0]))
        return native_bundle(*args)

    def unexpected_bundle_fallback(*args):
        pytest.fail("installed Rust runtime bundle fell back to Python")

    if bundle_case == "bundle_legacy":
        monkeypatch.delattr(runtime_extension, "prepare_runtime_bundle")
    else:
        monkeypatch.setattr(runtime_extension, "prepare_runtime_bundle", prepare_bundle)
        monkeypatch.setattr(backend, "snapshot_runtime_runner", unexpected_bundle_fallback)
        monkeypatch.setattr(backend, "snapshot_runtime_nccl", unexpected_bundle_fallback)
    inherited_loader = str(tmp_path / "inherited-libraries")
    monkeypatch.setenv("LD_LIBRARY_PATH", inherited_loader)

    assert runtime_extension.FIXED_SOLVE_LAUNCH_VERSION == 1
    native_launch = runtime_extension.resolve_fixed_solve_launch
    native_prepare = getattr(runtime_extension, 'prepare_fixed_solve_after_snapshot', None)
    if not callable(native_prepare):
        if os.environ.get('REQUIRE_RUST_FIXED_PREPARATION') == '1':
            pytest.fail('installed wheel lacks fixed-width Rust preparation')
        pytest.skip('installed Rust fixed-width preparation required')
    rust_launches = []
    rust_preparations = []
    live_planners = []
    rank_order = pipeline_phase in ("admission_rank_order", "admission_rank_order_legacy")
    legacy_qualification = pipeline_phase == "admission_rank_order_legacy"
    admitted_batch = 3 if rank_order else 1
    if rank_order:
        pipeline_phase = "component_calibrated"
    failed_downstream = pipeline_phase == 'downstream_failure'
    fatal_admission = pipeline_phase == 'fatal_admission'
    actual_admission = pipeline_phase in ('component_calibrated', 'downstream_failure', 'fatal_admission')
    strict_trace = pipeline_phase == 'component_calibrated'
    trace_scope = {
        "MGBS_ACCEPTANCE_RANK_TRACE": "1",
        "MGBS_ACCEPTANCE_RUN_ID": "installed-preparation",
        "MGBS_ACCEPTANCE_CASE_ID": "two-rank-phase-scope",
        "MGBS_ACCEPTANCE_SOURCE_SHA": "c" * 40,
        "MGBS_ACCEPTANCE_WHEEL_SHA256": "d" * 64,
    }
    rust_admissions = []
    rust_qualifications = []
    diagnostic_runs = []
    real_capacity = pipeline_phase in ("capacity_rust", "capacity_legacy")
    if real_capacity:
        import torch

        discover = getattr(runtime_extension, "discover_public_capacity", None)
        if not callable(discover):
            if os.environ.get("REQUIRE_RUST_FIXED_PREPARATION") == "1":
                pytest.fail("installed wheel lacks Rust capacity discovery")
            pytest.skip("installed Rust capacity discovery required")
        if pipeline_phase == "capacity_legacy":
            monkeypatch.delattr(runtime_extension, "discover_public_capacity")
        else:
            def unexpected_capacity_fallback(*args):
                pytest.fail("installed Rust capacity discovery fell back to Python")
            monkeypatch.setattr(maximum_beam, "_discover_capacity_python", unexpected_capacity_fallback)
        monkeypatch.setenv("MGBS_TEST_CAPACITY_SEARCH", "1")
        child_environment = backend.child_environment

        def capacity_child_environment(*args, **kwargs):
            env = child_environment(*args, **kwargs)
            env["BEAM_STREAM4_BATCH_ALIGNMENT"] = "2"
            return env

        monkeypatch.setattr(backend, "child_environment", capacity_child_environment)
        monkeypatch.setattr(
            torch.cuda, "get_device_properties",
            lambda device: SimpleNamespace(total_memory=(136, 200)[device]),
        )
    if actual_admission:
        native_admit = getattr(runtime_extension, 'admit_public_inference', None)
        if not callable(native_admit):
            if os.environ.get('REQUIRE_RUST_PUBLIC_INFERENCE_ADMISSION') == '1':
                pytest.fail('installed wheel lacks Rust inference admission')
            pytest.skip('installed Rust inference admission required')

        qualify = getattr(runtime_extension, "qualify_public_inference", None)
        if not callable(qualify):
            if os.environ.get("REQUIRE_RUST_PUBLIC_INFERENCE_ADMISSION") == "1":
                pytest.fail("installed wheel lacks Rust inference qualification")
            pytest.skip("installed Rust inference qualification required")

        if legacy_qualification:
            monkeypatch.delattr(runtime_extension, "qualify_public_inference")
        else:
            def observe_qualification(*args):
                result = qualify(*args)
                assert result is not None
                rust_qualifications.append([row[0] for row in result])
                return result

            def unexpected_qualification_fallback(*args):
                pytest.fail("installed Rust inference qualification fell back to Python")

            monkeypatch.setattr(runtime_extension, "qualify_public_inference", observe_qualification)
            monkeypatch.setattr(
                inference_admission, "_measured_candidates_python", unexpected_qualification_fallback,
            )

        def observe_admission(candidates, admit, rejected_type):
            attempted = []
            rust_admissions.append(attempted)
            def attempt(candidate):
                attempted.append(candidate['parent_batch'])
                return admit(candidate)
            return native_admit(candidates, attempt, rejected_type)

        def unexpected_admission_fallback(*args):
            pytest.fail('installed Rust inference admission fell back to Python')

        monkeypatch.setattr(runtime_extension, 'admit_public_inference', observe_admission)
        monkeypatch.setattr(inference_admission, '_admit_python', unexpected_admission_fallback)
    if fatal_admission:
        monkeypatch.setenv('MGBS_TEST_INVALID_ADMISSION', '1')
    legacy_maximum = pipeline_phase == 'maximum_cached_legacy'
    failed_reference = pipeline_phase == 'maximum_working_failure'
    cached = pipeline_phase in ('maximum_cached', 'maximum_cached_legacy')
    maximum = pipeline_phase == 'maximum' or cached or failed_reference
    rust_maximum_calls = []
    rust_maximum_launches = []
    rust_refinements = []
    rust_working = []
    if maximum:
        assert runtime_extension.MAXIMUM_REFINEMENT_VERSION == 1
        assert runtime_extension.WORKING_FRONTIER_VERSION == 1
        native_refine = runtime_extension.refine_maximum_frontier
        native_working = runtime_extension.choose_working_frontier
        native_maximum = getattr(runtime_extension, 'prepare_maximum_solve_after_snapshot', None)
        if not callable(native_maximum):
            if os.environ.get('REQUIRE_RUST_MAXIMUM_PREPARATION') == '1':
                pytest.fail('installed wheel lacks maximum-width Rust preparation')
            pytest.skip('installed Rust maximum-width preparation required')

        def observe_maximum(request, *providers):
            rust_maximum_calls.append(json.loads(request))
            response = native_maximum(request, *providers)
            rust_maximum_launches.append((json.loads(response[0]), response[1]))
            return response

        if legacy_maximum:
            monkeypatch.delattr(runtime_extension, 'prepare_maximum_solve_after_snapshot')
        else:
            monkeypatch.setattr(runtime_extension, 'prepare_maximum_solve_after_snapshot', observe_maximum)

        def observe_refinement(*args):
            result = native_refine(*args)
            rust_refinements.append(result)
            return result

        def observe_working(*args):
            result = native_working(*args)
            rust_working.append(result)
            return result

        monkeypatch.setattr(runtime_extension, "refine_maximum_frontier", observe_refinement)
        monkeypatch.setattr(runtime_extension, "choose_working_frontier", observe_working)

    def observe_rust_launch(request):
        response = native_launch(request)
        rust_launches.append((json.loads(request), json.loads(response)))
        return response

    def observe_fixed_prepare(request, *providers):
        result = native_prepare(request, *providers)
        rust_preparations.append((json.loads(request), json.loads(result[0])))
        return result

    monkeypatch.setattr(runtime_extension, "resolve_fixed_solve_launch", observe_rust_launch)
    monkeypatch.setattr(runtime_extension, "prepare_fixed_solve_after_snapshot", observe_fixed_prepare)
    graph, model, options, _ = configured
    original_runtime = preparation.prepare_runtime

    def build_prepared_fixture(*args):
        runtime = original_runtime(*args)
        runtime.runner.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "rank = int(os.environ['RANK'])\n"
            "private_runner = Path(sys.argv[0])\n"
            "assert private_runner.name == 'production_runner' and private_runner.stat().st_mode & 0o777 == 0o700\n"
            "private_nccl = private_runner.parent / 'runtime-libs' / 'libnccl.so.2'\n"
            "assert private_nccl.read_bytes() == b'fixture only: the Python executable uses no NCCL'\n"
            "assert private_nccl.stat().st_mode & 0o777 == 0o500\n"
            f"assert os.environ['LD_LIBRARY_PATH'] == str(private_nccl.parent) + ':' + {inherited_loader!r}\n"
            "if os.environ.get('BEAM_CALIBRATION_PLAN_SESSION') == '1':\n"
            "    assert not any(key.startswith('MGBS_ACCEPTANCE_') for key in os.environ)\n"
            "    root = Path(os.environ['BEAM_NCCL_ID_FILE']).parent\n"
            "    assert sys.argv[1:] == ['0', '1', '1024', '2', str(rank)]\n"
            "    batch = int(os.environ['BEAM_ENSEMBLE_INFERENCE_MICRO'])\n"
            "    assert int(os.environ['BEAM_B_MICRO']) == 3 * batch\n"
            "    capacity = os.environ.get('MGBS_TEST_CAPACITY_SEARCH') == '1'\n"
            "    if not capacity:\n"
            f"        peak = 1 if batch == {admitted_batch} else batch\n"
            "        assert int(os.environ['BEAM_ENSEMBLE_RESERVE_BYTES']) == (512 << 20) + peak\n"
            "    print(json.dumps(dict(ready=True, rank=rank, component_protocol='persistent-exact-capacity-v1')), flush=True)\n"
            "    if capacity:\n"
            "        with (root / f'queries-{rank}.jsonl').open('w') as queries:\n"
            "            for line in sys.stdin:\n"
            "                request = json.loads(line)\n"
            "                beam, env = request['beam'], request['environment']\n"
            "                shards = int(env['BEAM_SHARD_COUNT'])\n"
            "                flush = int(env['BEAM_STREAM4_BATCH_CANDIDATES'])\n"
            "                assert flush in (16, 20)\n"
            "                assert env == dict(BEAM_SHARD_COUNT=str(shards), BEAM_B_MICRO='3',\n"
            "                    BEAM_STREAM3_RING_SLOTS='2', BEAM_STREAM4_ACTIVE_SORT_SLOTS='1',\n"
            "                    BEAM_STREAM4_BATCH_CANDIDATES=str(flush))\n"
            "                assert beam % (4 * shards) == 0\n"
            "                print(json.dumps([shards, beam]), file=queries)\n"
            "                limits = {1: 8, 2: 16, 3: 12, 4: 0} if flush == 16 else {1: 4, 2: 8, 3: 12, 4: 0}\n"
            "                if rank == 1 and beam > limits[shards]:\n"
            "                    row = dict(capacity_rejected=True, reason='fixture exact memory limit')\n"
            "                else:\n"
            "                    row = dict(admitted=True, plan=dict(GLOBAL_BEAM_WIDTH_EFFECTIVE=beam,\n"
            "                        BEAM_WIDTH_ALIGNMENT=4*shards, WORLD_SIZE=2, LOCAL_RANK=rank, B_MICRO=3,\n"
            "                        SHARD_COUNT=shards, STREAM4_BATCH_ALIGNMENT=2,\n"
            "                        SHARD_CAPACITY_CANDIDATES=15+rank*4,\n"
            "                        estimated_required_device_bytes=beam, gpu_budget_bytes=17))\n"
            "                print(json.dumps(row), flush=True)\n"
            "        sys.exit(0)\n"
            "    for line in sys.stdin:\n"
            "        request = json.loads(line)\n"
            "        assert request['beam'] == 11\n"
            "        if batch == 2 and rank == 1:\n"
            "            if os.environ.get('MGBS_TEST_INVALID_ADMISSION') == '1':\n"
            "                row = dict(admitted=False)\n"
            "            else:\n"
            "                row = dict(capacity_rejected=True, reason='required=12 available=11')\n"
            "        else:\n"
            "            row = dict(admitted=True, plan=dict(GLOBAL_BEAM_WIDTH_EFFECTIVE=11, "
            "BEAM_WIDTH_ALIGNMENT=1, WORLD_SIZE=2, LOCAL_RANK=rank, B_MICRO=batch*3, SHARD_COUNT=1, "
            "STREAM4_BATCH_ALIGNMENT=1, estimated_required_device_bytes=512, gpu_budget_bytes=1024))\n"
            "        print(json.dumps(row), flush=True)\n"
            "    (root / f'closed-{rank}').touch()\n"
            "    sys.exit(0)\n"
            "if os.environ.get('BEAM_EXPECT_ADMITTED_OWNER') == '1':\n"
            "    assert all((Path.cwd() / 'inference-admission' / str(batch) / f'closed-{peer}').is_file() "
            f"for batch in ({admitted_batch}, 2) for peer in (0, 1))\n"
            "    assert os.environ['BEAM_B_MICRO'] == '10'\n"
            f"    assert os.environ['BEAM_ENSEMBLE_INFERENCE_MICRO'] == '{admitted_batch}'\n"
            "    assert int(os.environ['BEAM_ENSEMBLE_RESERVE_BYTES']) == (512 << 20) + 1\n"
            "assert sys.argv[4:] == [os.environ['WORLD_SIZE'], os.environ['RANK']]\n"
            f"owner_probe = {(str(tmp_path) if owner_probe else None)!r}\n"
            "if owner_probe is not None:\n"
            "    import time\n"
            "    root = Path(owner_probe)\n"
            "    ready = root / f'owner-rank-{rank}.json'\n"
            "    cleanup = root / 'release-rank-cleanup'\n"
            "    temporary = ready.with_suffix('.tmp')\n"
            "    temporary.write_text(json.dumps(dict(pid=os.getpid(), cleanup=str(cleanup))))\n"
            "    temporary.rename(ready)\n"
            "    while not cleanup.is_file():\n"
            "        time.sleep(0.02)\n"
            "if os.environ.get('MGBS_TEST_STRICT_TRACE') == '1':\n"
            "    trace = {key: value for key, value in os.environ.items() if key.startswith('MGBS_ACCEPTANCE_')}\n"
            "    assert os.environ['BEAM_SHARD_COUNT'] == '64'\n"
            "    (Path.cwd() / f'trace-rank-{rank}.json').write_text(json.dumps(trace))\n"
            "print('GLOBAL_BEAM_WIDTH_EFFECTIVE=' + sys.argv[3])\n"
            "print('BEAM_B_MICRO=' + os.environ['BEAM_B_MICRO'])\n"
            "print('NATIVE_FORWARD_DEPTH=' + sys.argv[2])\n"
            "assert 'BEAM_TEST_DIAGNOSTIC_MARKER' not in os.environ\n"
            "if os.environ['RANK'] == '0':\n"
            "    print('puzzle_solved=1 puzzle_id=0 seconds=0.1 solution_length=1 solution=m0')\n"
            "elif os.environ.get('MGBS_TEST_CONTRADICTORY_TERMINAL') == '1':\n"
            "    print('puzzle_solved=0 puzzle_id=0 seconds=0.2 solution_length=-1 solution=')\n",
            encoding="utf-8",
        )
        runtime.build_metadata["binary_sha256"] = hashlib.sha256(runtime.runner.read_bytes()).hexdigest()
        return runtime

    monkeypatch.setattr(preparation, "prepare_runtime", build_prepared_fixture)
    prepared = prepare_native(
        graph, model,
        native_options=replace(options, autotune=False, timeout_seconds=45 if owner_probe else 10),
    )
    runner = prepared.options.runner_path
    metadata = json.loads(runner.with_name("native-build.json").read_text(encoding="utf-8"))
    nccl_source = tmp_path / "fixture-nccl-bytes"
    nccl_source.write_bytes(b"fixture only: the Python executable uses no NCCL")
    nccl = tmp_path / "fixture-nccl"
    nccl.symlink_to(nccl_source)
    metadata["nccl"] = {"library": str(nccl), "library_sha256": hashlib.sha256(nccl.read_bytes()).hexdigest()}
    if bundle_case == "bundle_nccl_mismatch":
        nccl_source.write_bytes(b"NCCL changed after validation")
    elif bundle_case == "bundle_runner_mismatch":
        metadata["binary_sha256"] = "e" * 64
    external_results = tmp_path / "external-results"
    external_results.mkdir()
    (external_results / "sentinel").write_bytes(b"untouched")
    if strict_trace:
        for key, value in trace_scope.items():
            monkeypatch.setenv(key, value)
        monkeypatch.setenv("MGBS_TEST_STRICT_TRACE", "1")
        metadata.update(acceptance_rank_trace=True, build_key="a" * 64)

    def verify_prepared_runtime(contract, model, options, run_dir, devices, **kwargs):
        assert options.runner_path == runner
        assert hashlib.sha256(runner.read_bytes()).hexdigest() == prepared.runner_sha256
        if bundle_case == "bundle_results_link":
            (run_dir / "test_results").symlink_to(external_results, target_is_directory=True)
        elif bundle_case == "bundle_runner_collision":
            (run_dir / "production_runner").write_bytes(b"existing runner")
        return backend.PreparedRuntime(runner, metadata, (75,))

    def forbidden(*args, **kwargs):
        pytest.fail("prepared executable used an implicit resident session or Python rank supervisor")

    monkeypatch.setattr(dispatch, "runtime_devices", lambda *args: (0, 1))
    monkeypatch.setattr(dispatch, "prepare_runtime", verify_prepared_runtime)
    monkeypatch.setattr(persistent, "NativeSession", forbidden)
    monkeypatch.setattr(local_launcher, "subprocess", SimpleNamespace(Popen=forbidden))

    definition = GraphContract.from_graph(graph, graph.definition.central_state)
    start = list(definition.center)
    for index, source in enumerate(definition.generators[0]):
        start[source] = definition.center[index]
    contract = GraphContract.from_graph(graph, start)
    assert contract.start != contract.center

    search_options = prepared.options
    beam = 3
    measures = []
    inference_run_dirs = []
    admissions = []
    reference_widths = []
    reference_failure_dirs = []
    reference_failure = ValueError("working reference failed")
    if pipeline_phase is not None:
        beam = "max" if maximum else 11
        search_options = replace(
            search_options, autotune=True, calibration_discover_capacity=not maximum and not rank_order,
            report_calibration=False,
        )
        metadata["calibration_binary_name"] = "stream1_native_mlp_benchmark"
        if real_capacity:
            metadata["plan_calibration_protocol"] = "json-session-v1"
        identity = dict.fromkeys((
            "graph", "models", "inference_backend", "runner", "probe", "gpu_uuids", "torch",
            "cuda", "precision", "topology_sha256", "hardware_sha256",
        ), "prepared-runner-fixture")
        identity["world_size"] = 2

        def full_step(width, median, selection="full"):
            return dict(phase="pipeline_measured", pipeline_verified=True,
                        measurement_scope="full_requested_frontier", requested_beam_effective=width,
                        selection=selection, estimate={"median": median}, environment={"BEAM_B_MICRO": "10"})

        def measure(*args):
            width = args[5]
            inference_run_dirs.append(args[6])
            if maximum:
                parent_batch, reserve = (1, 20) if width == 1_048_576 else (2, 40)
            else:
                assert width == beam
                parent_batch, reserve = (2, 40) if actual_admission else (1, 20)
            report = dict(parent_batch=parent_batch, reserve_bytes=reserve,
                          estimate={"median": .0001}, signature=dict(identity, requested_beam_width=width))
            if rank_order:
                report["signature"].update(schema=6, gpu_uuids=["a", "b"], device_indices=[0, 1])
                complete_telemetry = dict(throttled=False, errors=[], samples=[
                    [dict(uuid="GPU-A", throttled=False), dict(uuid="GPU-B", throttled=False)]
                    for _ in range(2)
                ])
                report["gpu_telemetry"] = {str(batch): complete_telemetry for batch in (2, 4, 5, 3, 1)}
                report["gpu_telemetry"]["6"] = {"throttled": False}
                cohorts = [
                    (2, (0, 1), (.25, .25), 2),
                    (4, (0,), (.03125,), 1),
                    (5, (0, 0), (.03125, .03125), 1),
                    (6, (0, 1), (.03125, .03125), 1),
                    (3, (0, 1), (.125, .125), 1),
                    (1, (0, 1), (.0625, .125), 1),
                ]
                report["records"] = [
                    dict(batch=batch, device=rank, parents=64, seconds=[seconds] * 5,
                         correctness_passed=True, numeric_error=0, torch_reserved_peak_bytes=peak)
                    for batch, ranks, times, peak in cohorts
                    for rank, seconds in zip(ranks, times, strict=True)
                ]
                next(row for row in report["records"] if row["batch"] == 3)["seconds"].append(0.0)
            elif actual_admission:
                report["records"] = [
                    dict(batch=batch, device=rank, parents=64, seconds=[seconds] * 5,
                         correctness_passed=True, numeric_error=0, torch_reserved_peak_bytes=batch)
                    for batch, seconds in ((2, 0.1), (1, 0.2)) for rank in (0, 1)
                ]
            measures.append(report)
            return report

        def probe_capacity(*args, **kwargs):
            env = args[3]
            if maximum:
                assert kwargs["working"]
                batch = int(env["BEAM_ENSEMBLE_INFERENCE_MICRO"])
                capacity = dict(effective_beam={1: 32, 2: 24}[batch],
                                profile={"BEAM_B_MICRO": env["BEAM_B_MICRO"]},
                                plans=({"used_bytes": 1}, {"used_bytes": 2}))
                admissions.append(capacity)
                return capacity
            # Run on a detached diagnostic environment and report a different width.
            if actual_admission:
                assert tuple(env[key] for key in (
                    "BEAM_B_MICRO", "BEAM_ENSEMBLE_INFERENCE_MICRO", "BEAM_ENSEMBLE_RESERVE_BYTES",
                )) == ("6", "2", "40")
                initial = json.loads((args[5] / "runtime-config.json").read_text())["microbatch"]
                assert tuple(initial[key] for key in (
                    "configured_row_budget", "derived_parent_batch", "derived_candidates_per_slot",
                )) == (6, 2, 6)
            env["BEAM_TEST_DIAGNOSTIC_MARKER"] = "1"
            diagnostic_runs.append(args[5])
            return dict(effective_beam=23, profile={"BEAM_TEST_DIAGNOSTIC_MARKER": "1"})

        def admit(contract, model, runtime, options, devices, width, run_dir, env, runner, calibration,
                  *, retain_session):
            assert retain_session and width == beam
            calibration.update(parent_batch=2, reserve_bytes=40)
            env.update(BEAM_B_MICRO=str(2 * contract.move_count),
                       BEAM_ENSEMBLE_INFERENCE_MICRO="2", BEAM_ENSEMBLE_RESERVE_BYTES="40")
            return calibration, SimpleNamespace(close=lambda: None)

        def pipeline(contract, model, runtime, options, devices, width, run_dir, env, runner,
                     calibration, *, planning_session=None):
            assert width == (24 if maximum else 11)
            assert env["BEAM_B_MICRO"] == (str(3 * admitted_batch) if actual_admission else "6")
            if maximum:
                assert calibration is measures[-1]
                assert isinstance(admissions[-1]["plans"], tuple)
                return full_step(width, 5.0)
            if actual_admission:
                assert calibration is measures[-1] and calibration["parent_batch"] == admitted_batch
                if rank_order:
                    assert calibration["estimate"]["median"] == .125 / 128
                    assert calibration["estimate"]["repeats"] == 5
                receipt = calibration['inference_admission']
                assert receipt['requested_beam'] == 11
                assert [row['admitted'] for row in receipt['attempts']] == [False, True]
                assert receipt['attempts'][0]['reason'] == 'required=12 available=11'
                assert isinstance(planning_session._native, runtime_extension.PlanningSession)
                pids = planning_session.pids
                assert len(set(pids)) == 2
                assert planning_session.admit(11, {}) == receipt['plans']
                assert planning_session.pids == pids
                live_planners.append((planning_session._native, run_dir))
                env['BEAM_EXPECT_ADMITTED_OWNER'] = '1'
                if failed_downstream:
                    raise measurement_failure
            return {"phase": pipeline_phase, "environment": {"BEAM_B_MICRO": "10"}}

        monkeypatch.setattr(autotune, "tune_inference", measure)
        monkeypatch.setattr(maximum_beam, "capacity_seed", lambda data: data)
        if not real_capacity:
            monkeypatch.setattr(maximum_beam, "discover_capacity", probe_capacity)
        if not actual_admission:
            monkeypatch.setattr(inference_admission, "admit_inference", admit)
        monkeypatch.setattr(pipeline_autotune, "tune_downstream", pipeline)
        if cached:
            profiles = search_options.cache_dir / "pipeline-profiles"
            profiles.mkdir(parents=True, exist_ok=True)
            # Model the receipt-validation boundary while exercising the actual
            # cache scan, cohort matching and largest eligible reference.
            monkeypatch.setattr(pipeline_cache, "valid_receipt", lambda *args: True)
            for name, width, model_identity in (
                ("smaller", 8, identity["models"]), ("largest", 10, identity["models"]),
                ("wrong-model", 16, "different-model"),
            ):
                receipt = full_step(width, 4.0)
                receipt["cache_identity"] = dict(
                    full_frontier=True, parent_batch=2, signature=dict(identity, models=model_identity),
                )
                (profiles / f"{name}.json").write_text(json.dumps(receipt), encoding="utf-8")
            monkeypatch.setattr(working_capacity, "measure_reference", forbidden)
        elif maximum:
            def reference(contract, model, runtime, options, devices, runner, env, profile, width, run_dir):
                reference_widths.append(width)
                assert env["BEAM_B_MICRO"] == profile["environment"]["BEAM_B_MICRO"] == "10"
                if failed_reference:
                    reference_failure_dirs.append(run_dir)
                    raise reference_failure
                return full_step(width, {12: 2.0, 6: 1.6}[width], "working-reference")

            monkeypatch.setattr(working_capacity, "measure_reference", reference)

    search = dict(predictor=prepared.model, start_state=start, beam_width=beam, max_steps=1, return_path=True)
    measurement_failure = ValueError("downstream fixture measurement failed")
    bundle_failure = {
        "bundle_nccl_mismatch": "native NCCL library changed",
        "bundle_runner_mismatch": "native runner changed",
        "bundle_results_link": "native result directory must remain inside",
        "bundle_runner_collision": "private native runner snapshot already exists",
    }.get(bundle_case)
    if bundle_failure is not None:
        with pytest.raises(NativeBackendError, match=bundle_failure) as raised:
            beam_search(graph, backend="native", native_options=search_options, **search)
        run_dir, = bundle_calls
        assert isinstance(raised.value.__cause__, RuntimeError)
        assert json.loads((run_dir / "adapter-error.json").read_text()) == {
            "type": "NativeBackendError", "error": str(raised.value),
        }
        assert (run_dir / "runtime-config.json").is_file()
        assert not (run_dir / "worker-logs").exists()
        assert not (run_dir / "launcher.log").exists()
        assert not (run_dir / "runtime-libs").exists()
        assert not (run_dir / ".production_runner.tmp").exists()
        assert not rust_preparations
        snapshot = run_dir / "production_runner"
        if bundle_case == "bundle_runner_collision":
            assert snapshot.read_bytes() == b"existing runner"
        else:
            assert not snapshot.exists()
        if bundle_case == "bundle_results_link":
            assert (run_dir / "test_results").is_symlink()
            assert [path.name for path in external_results.iterdir()] == ["sentinel"]
        return
    if failed_batch:
        with pytest.raises(NativeBackendError, match="positive move and parent counts") as raised:
            beam_search(graph, backend="native", native_options=search_options, **search)
        assert isinstance(raised.value.__cause__, RuntimeError)
        assert batch_projections == [("mlp", 1, 3, 2, 40)]
        assert not bundle_calls and not diagnostic_runs and not rust_admissions
        assert len(inference_run_dirs) == 1
        run_dir = inference_run_dirs[0]
        assert not (run_dir / "runtime-config.json").exists()
        assert not (run_dir / "inference-admission").exists()
        assert not (run_dir / "launcher.log").exists()
        return

    if fatal_admission:
        with pytest.raises(RuntimeError, match="native planner returned invalid admission receipt") as raised:
            beam_search(graph, backend="native", native_options=search_options, **search)
        assert type(raised.value) is RuntimeError
        assert rust_admissions == [[2]] and not live_planners
        assert len(diagnostic_runs) == 1
        run_dir = diagnostic_runs[0]
        admission_dir = run_dir / 'inference-admission'
        assert all((admission_dir / '2' / f'closed-{rank}').is_file() for rank in (0, 1))
        assert not (admission_dir / '1').exists()
        assert not (run_dir / 'launcher.log').exists()
        return

    if failed_downstream:
        with pytest.raises(ValueError, match="downstream fixture measurement failed") as raised:
            beam_search(graph, backend="native", native_options=search_options, **search)
        assert raised.value is measurement_failure
        assert rust_admissions == [[2, 1]]
        assert len(live_planners) == 1
        planner, run_dir = live_planners[0]
        assert planner.exit_codes() == [0, 0]
        assert not (run_dir / 'launcher.log').exists()
        return

    if failed_reference:
        with pytest.raises(NativeBackendError, match="working reference failed") as raised:
            beam_search(graph, backend="native", native_options=search_options, **search)
        assert raised.value.__cause__ is reference_failure
        assert len(rust_maximum_calls) == len(rust_refinements) == 1
        assert not rust_maximum_launches and not rust_launches
        assert reference_widths == [12]
        assert len(reference_failure_dirs) == 1
        run_dir = reference_failure_dirs[0]
        evidence = json.loads((run_dir / "maximum-beam.json").read_text(encoding="utf-8"))
        assert evidence["effective_beam"] == 24 and evidence["full_step_verified"] is True
        assert evidence["capacity_scope"] == "full-step verified; efficiency unconfirmed"
        assert evidence["working_capacity_failure"] == str(reference_failure)
        assert "working_capacity" not in evidence
        assert not (run_dir / "launcher.log").exists()
        return

    direct = beam_search(graph, backend="native", native_options=search_options, **search)
    enable_native(search_options)
    try:
        hooked = graph.beam_search(backend="auto", **search)
    finally:
        disable_native()
    effective_beam = (24 if cached else 12) if maximum else beam
    assert len(bundle_calls) == (0 if bundle_case == "bundle_legacy" else 2)
    result_logs = [Path(result.native_metadata["log_path"]) for result in (direct, hooked)]
    if legacy_terminal:
        assert python_terminal_calls == result_logs and not rust_terminal_calls
    else:
        assert rust_terminal_calls == [(log, list(contract.start), 1) for log in result_logs]
    for result in (direct, hooked):
        run_directory = Path(result.native_metadata["log_path"]).parent
        assert (run_directory / "production_runner").read_bytes() == runner.read_bytes()
        assert result.path_found and contract.replay(result.path)
        assert result.native_metadata["devices"] == [0, 1]
        assert result.native_metadata["worker_logs_complete"]
        assert result.native_metadata["terminal_records"] == 1
        assert result.native_metadata["native_seconds"] == 0.1
        assert len(result.native_metadata["worker_streams"]) == 4
        assert result.native_metadata["effective_beam_width"] == effective_beam
        assert result.native_metadata["execution_parameters"]["NATIVE_FORWARD_DEPTH"] == 1
        if strict_trace:
            run_directory = Path(result.native_metadata["log_path"]).parent
            expected_trace = dict(trace_scope, MGBS_ACCEPTANCE_BUILD_KEY=metadata["build_key"],
                                  MGBS_ACCEPTANCE_BINARY_SHA256=metadata["binary_sha256"])
            for rank in (0, 1):
                trace_path = run_directory / f"trace-rank-{rank}.json"
                assert json.loads(trace_path.read_text()) == expected_trace
        if pipeline_phase is not None:
            selected = maximum or pipeline_phase == "component_calibrated"
            expected_rows = 10 if selected else 6
            microbatch = result.native_metadata["microbatch"]
            assert result.native_metadata["profile"]["pipeline_autotuned"] is selected
            capacity = result.native_metadata["profile"].get("maximum_beam")
            if maximum:
                assert result.native_metadata["requested_beam_width"] == "max"
                assert capacity["full_step_boundary_beam"] == 24
                assert capacity["effective_beam"] == effective_beam
                assert capacity["execution_profile"] == {"BEAM_B_MICRO": "10"}
                assert result.native_metadata["profile"]["pipeline_calibration"]["requested_beam_effective"] == effective_beam
                assert result.native_metadata["profile"]["inference_calibration"]["signature"]["requested_beam_width"] == 24
                assert capacity["inference_refinement"] == [
                    dict(beam=32, parent_batch=2, reserve_bytes=40, readmitted=True),
                    dict(beam=24, parent_batch=2, reserve_bytes=40, readmitted=False),
                ]
            elif rank_order:
                assert capacity is None
                assert {path.name for path in (run_directory / "inference-admission").iterdir()} == {
                    "2", "3", "selection.json",
                }
            else:
                assert capacity["execution_width_changed"] is False
                assert capacity["effective_beam"] == (16 if real_capacity else 23)
                assert capacity["requested_execution_beam"] == 11
                if real_capacity:
                    assert isinstance(capacity["plans"], tuple)
                    assert isinstance(capacity["memory_ceiling"]["plans"], tuple)
                    report = json.loads((run_directory / "maximum-beam.json").read_text())
                    assert report["effective_beam"] == report["memory_ceiling"]["effective_beam"] == 16
                    assert report["profile"]["BEAM_SHARD_COUNT"] == "2"
                    assert report["search_complete"] is True
                    assert report["full_step_verified"] is False
                    assert report["probes"] == 5
                    assert report["rejected"] == [{
                        "shards": 4, "reason": "no frontier admitted within the search budget",
                    }]
                    assert [plan["LOCAL_RANK"] for plan in report["plans"]] == [0, 1]
                    for rank in range(2):
                        trace = run_directory / "capacity-session" / f"queries-{rank}.jsonl"
                        assert [json.loads(line) for line in trace.read_text().splitlines()] == [
                            [1, 8], [1, 12], [2, 8], [2, 16], [3, 12], [4, 16],
                        ]
            assert microbatch["configured_row_budget"] == expected_rows
            assert microbatch["derived_parent_batch"] == expected_rows // contract.move_count
            assert microbatch["derived_candidates_per_slot"] == (9 if selected else 6)
            assert result.native_metadata["execution_parameters"]["BEAM_B_MICRO"] == expected_rows

    if real_capacity:
        working_dir = tmp_path / "working"
        working_dir.mkdir()
        bundle_dir = result_logs[0].parent
        working_env = backend.child_environment((0, 1), working_dir)
        working_env.update(
            BEAM_B_MICRO="3", BEAM_ENSEMBLE_INFERENCE_MICRO="1", BEAM_STREAM4_BATCH_CANDIDATES="64",
            LD_LIBRARY_PATH=f"{bundle_dir / 'runtime-libs'}:{inherited_loader}",
        )
        working = maximum_beam.discover_capacity(
            contract, SimpleNamespace(build_metadata=metadata), (0, 1), working_env,
            bundle_dir / "production_runner", working_dir, seconds=10, working=True,
        )
        assert working["effective_beam"] == 12
        assert working["memory_ceiling"]["effective_beam"] == 16
        assert working["profile"]["BEAM_SHARD_COUNT"] == "3"
        assert working["profile"]["BEAM_STREAM4_BATCH_CANDIDATES"] == "20"
        assert working["probes"] == 10
        assert working["search_complete"] is True
        assert working["flush_policy"] == "at least one admitted survivor slab per flush"

    if pipeline_phase == "component_calibrated":
        if legacy_batch:
            assert not batch_projections
        else:
            assert {
                ("mlp", 1, 3, 2, 40),
                ("mlp", 1, 3, 2, (512 << 20) + 2),
                ("mlp", 1, 3, admitted_batch, (512 << 20) + 1),
            } <= set(batch_projections)
            _, env, microbatch = native_batch("ensemble", 0, 3, 9, 123)
            assert env["BEAM_B_MICRO"] == "9"
            assert microbatch["derived_candidates_per_slot"] == 27
            with pytest.raises(RuntimeError, match="exceeds uint64"):
                native_batch("mlp", 1, 3, 1 << 63, 123)

    if maximum:
        assert len(rust_refinements) == 2
        if legacy_maximum:
            assert not rust_maximum_calls
            assert [request["beam_width"] for request, _ in rust_launches] == [24, 24]
            launches = [(launch, request["beam_width"]) for request, launch in rust_launches]
        else:
            assert not rust_launches
            assert len(rust_maximum_calls) == len(rust_maximum_launches) == 2
            assert all(row["plan"]["calibration_beam_width"] == 1_048_576 for row in rust_maximum_calls)
            launches = rust_maximum_launches
        for launch, width in launches:
            assert width == effective_beam
            assert launch["command"][1:] == ["0", "1", str(width)]
            if cached:
                assert launch["applied_pipeline"]["environment"] == {"BEAM_B_MICRO": "10"}
                assert launch["applied_pipeline"]["microbatch"]["derived_parent_batch"] == 3
            else:
                assert launch["applied_pipeline"] is None
        assert [row["signature"]["requested_beam_width"] for row in measures] == [1_048_576, 32, 24] * 2
        assert len(rust_working) == 2
        for chosen, report, efficiency in rust_working:
            assert chosen == report["requested_beam_effective"] == effective_beam
            assert efficiency["throughput_retention"] == pytest.approx(0.8)
            if cached:
                assert efficiency["reference"]["receipt"] == "largest.json"
                assert efficiency["comparisons"] == []
            else:
                assert efficiency["reference"]["beam"] == 6
                assert [row["tested_beam"] for row in efficiency["comparisons"]] == [24, 12]
        if cached:
            assert not reference_widths
            return
        assert reference_widths == [12, 6] * 2

        marker = ValueError("working reference failed")

        def failed_provider(*args):
            raise marker

        with pytest.raises(ValueError, match="working reference failed") as raised:
            working_capacity.choose_working_capacity(
                {"effective_beam": 24}, full_step(24, 5.0), measures[-1], tmp_path / "no-receipts",
                measure=failed_provider,
            )
        assert raised.value is marker

        with pytest.raises(RuntimeError, match="did not converge"):
            maximum_beam.refine_maximum({}, {}, tune=forbidden, discover=forbidden, max_rounds=0)
        limited_rounds = []

        def new_reserve(width, index):
            limited_rounds.append(("tune", width, index))
            return dict(signature={"requested_beam_width": width}, parent_batch=1, reserve_bytes=21)

        def smaller_width(report, index):
            limited_rounds.append(("admit", report["reserve_bytes"], index))
            return {"effective_beam": 15}

        with pytest.raises(RuntimeError, match="did not converge"):
            maximum_beam.refine_maximum({"effective_beam": 16}, {"parent_batch": 1, "reserve_bytes": 20},
                                        tune=new_reserve, discover=smaller_width, max_rounds=1)
        assert limited_rounds == [("tune", 16, 0), ("admit", 21, 0)]

        with pytest.raises(ValueError, match="not bound to the exact frontier"):
            missing_width = lambda width, index: {"signature": {"requested_beam_width": width + 1}}
            maximum_beam.refine_maximum({"effective_beam": 16}, {}, tune=missing_width, discover=forbidden)
        previous = dict(parent_batch=1, reserve_bytes=20)

        def unverified(width, index):
            return dict(signature={"requested_beam_width": width},
                        rejected={"1": "GPU telemetry missing"})

        with pytest.raises(RuntimeError, match="cannot confirm inference winner"):
            maximum_beam.refine_maximum({"effective_beam": 16}, previous, tune=unverified, discover=forbidden)

        def interrupted(*args):
            raise KeyboardInterrupt("calibration cancelled")

        with pytest.raises(KeyboardInterrupt, match="calibration cancelled"):
            maximum_beam.refine_maximum({"effective_beam": 16}, previous, tune=interrupted, discover=forbidden)
        return

    assert not rust_launches
    assert len(rust_preparations) == 2
    for request, launch in rust_preparations:
        assert request["plan"]["calibration_beam_width"] == beam
        assert launch["command"][1:] == ["0", "1", str(beam)]
        assert (launch["applied_pipeline"] is not None) is (pipeline_phase == "component_calibrated")
    if actual_admission:
        assert rust_admissions == [[2, admitted_batch], [2, admitted_batch]]
        expected_candidates = [2, 3, 1] if rank_order else [2, 1]
        assert rust_qualifications == ([] if legacy_qualification else [expected_candidates] * 2)
        assert len(live_planners) == 2
        assert all(owner.exit_codes() == [0, 0] for owner, _ in live_planners)

    if pipeline_phase is None and bundle_case is None and not legacy_terminal:
        monkeypatch.setenv("MGBS_TEST_CONTRADICTORY_TERMINAL", "1")
        with pytest.raises(NativeBackendError, match="contradictory terminal paths"):
            beam_search(graph, backend="native", native_options=search_options, **search)
        assert len(rust_terminal_calls) == 3
        bad_log, bad_start, bad_limit = rust_terminal_calls[-1]
        assert bad_log not in result_logs and bad_start == list(contract.start) and bad_limit == 1
        assert "puzzle_solved=0" in bad_log.read_text(encoding="utf-8")
        assert not (bad_log.parent / "native-outcome.json").exists()
        assert not (bad_log.parent / "adapter-result.json").exists()


def test_same_size_snapshot_mutation_is_error_not_fallback(configured):
    graph, model, options, _ = configured
    prepared = prepare_native(graph, model, native_options=options)
    (prepared.model.weights_dir / "output_bias.fp16").write_bytes(b"\x01\x00")
    with pytest.raises(NativeBackendError, match="hash"):
        prepare_model(prepared.model, GraphContract.from_graph(graph, [1, 0, 2, 3]), prepared.options,
                      prepared.preparation_dir / "unused")


def test_fallback_is_only_retained_when_explicitly_passed(configured):
    graph, model, options, _ = configured
    fallback = object()
    prepared = prepare_native(graph, model, native_options=options, fallback=fallback)
    assert prepared.model.fallback is fallback
    assert model.fallback is None


def test_unknown_runtime_is_strict_and_does_not_export(configured, monkeypatch):
    graph, model, options, calls = configured
    def unavailable(*args):
        raise NativeUnavailable("fixture no CUDA")
    monkeypatch.setattr(preparation, "runtime_devices", unavailable)
    monkeypatch.setattr(preparation, "prepare_model", lambda *args: pytest.fail("export after runtime rejection"))
    with pytest.raises(NativeUnavailable, match="no CUDA"):
        prepare_native(graph, model, native_options=options, fallback=object())
    assert not calls
    assert not options.cache_dir.exists()


def test_prepare_rejects_touch_bfs_bound_before_cuda_or_export(tmp_path, monkeypatch):
    contract = SimpleNamespace(move_count=24)
    monkeypatch.setattr(preparation.GraphContract, "from_graph", lambda *args: contract)

    def forbidden(*args, **kwargs):
        pytest.fail("unsupported touch-BFS must be rejected before CUDA, model export, or build")

    for name in ("runtime_devices", "prepare_model", "prepare_runtime"):
        monkeypatch.setattr(preparation, name, forbidden)
    options = NativeOptions(cache_dir=tmp_path / "cache", touch_bfs_radius=12)
    graph = SimpleNamespace(definition=SimpleNamespace(central_state=(0,)))
    with pytest.raises(NativeUnavailable, match="worst-case host allocation"):
        prepare_native(graph, object(), native_options=options)
    assert not options.cache_dir.exists()


def test_loaded_model_export_runs_once_and_repeated_validation_uses_snapshot(configured, monkeypatch):
    graph, source_model, options, calls = configured
    loaded_predictor = object()
    original_prepare = preparation.prepare_model
    exported = []
    def prepare(predictor, contract, current_options, run_dir):
        if predictor is loaded_predictor:
            exported.append(predictor)
            # Labelled exporter boundary fixture; real exporter is covered by test_models.
            weights = make_artifact(run_dir / "weights")
            return original_prepare(NativeModel.for_graph(graph, weights), contract, current_options, run_dir)
        return original_prepare(predictor, contract, current_options, run_dir)
    monkeypatch.setattr(preparation, "prepare_model", prepare)
    prepared = prepare_native(graph, loaded_predictor, native_options=options)
    contract = GraphContract.from_graph(graph, [1, 0, 2, 3])
    for index in range(2):
        original_prepare(prepared.model, contract, prepared.options, prepared.preparation_dir / f"run{index}")
    assert len(exported) == 1 and len(calls) == 1
    assert prepared.model.fallback is None


@pytest.mark.parametrize("tamper", [None, "runner", "calibration executable"])
def test_installed_prepare_native_runner_snapshot(configured, monkeypatch, tamper):
    import os
    import stat

    from multigpubeamsearch.calibration_session import _rust_probe_runtime

    if not callable(getattr(_rust_probe_runtime(), "prepare_runner_snapshot", None)):
        if os.environ.get("REQUIRE_RUST_PREPARED_RUNNER_SNAPSHOT") == "1":
            pytest.fail("installed Rust extension has no prepared runner snapshot")
        pytest.skip("requires the installed Rust extension")

    graph, model, options, _ = configured
    original_runtime = preparation.prepare_runtime
    original_copy = preparation.shutil.copy2
    helper_name = "stream1_native_mlp_benchmark"
    sources = {}

    def runtime(*args):
        result = original_runtime(*args)
        runner = result.runner
        runner.chmod(0o751)
        helper = runner.with_name(helper_name)
        helper.write_bytes(b"calibration fixture")
        helper.chmod(0o640)
        result.build_metadata.update(
            calibration_binary_name=helper.name,
            calibration_binary_sha256=hashlib.sha256(helper.read_bytes()).hexdigest(),
        )
        sources.update(runner=runner, helper=helper, metadata=result.build_metadata)
        if tamper is not None:
            changed = runner if tamper == "runner" else helper
            content = changed.read_bytes()
            changed.write_bytes(bytes([content[0] ^ 1]) + content[1:])
        return result

    def copy_weights_only(source, target, *args, **kwargs):
        if Path(source) in (sources.get("runner"), sources.get("helper")):
            pytest.fail("prepared executable was copied by Python")
        return original_copy(source, target, *args, **kwargs)

    monkeypatch.setattr(preparation, "prepare_runtime", runtime)
    monkeypatch.setattr(preparation.shutil, "copy2", copy_weights_only)

    if tamper is None:
        prepared = prepare_native(graph, model, native_options=options)
        runner = prepared.options.runner_path
        helper = runner.with_name(helper_name)
        assert runner.name == sources["runner"].name
        assert stat.S_IMODE(runner.stat().st_mode) == 0o751
        assert stat.S_IMODE(helper.stat().st_mode) == 0o640
        assert helper.read_bytes() == sources["helper"].read_bytes()
        assert prepared.runner_sha256 == sources["metadata"]["binary_sha256"]
        assert json.loads(runner.with_name("native-build.json").read_text()) == sources["metadata"]
    else:
        with pytest.raises(NativeBackendError, match=f"{tamper} changed while"):
            prepare_native(graph, model, native_options=options)
        root, = (options.cache_dir / "prepared").iterdir()
        error = json.loads((root / "native-preparation-error.json").read_text())
        assert error["type"] == "NativeBackendError"
        assert not (root / "native-preparation.json").exists()
        assert not (root / "bin").exists()
        assert not (root / ".bin.tmp").exists()


def test_snapshot_binary_is_checked_after_copy(configured, monkeypatch):
    monkeypatch.setattr(preparation, "_rust_runner_snapshot", lambda *_: None)
    graph, model, options, _ = configured
    original_copy = preparation.shutil.copy2
    def corrupt_binary(source, destination, *args, **kwargs):
        result = original_copy(source, destination, *args, **kwargs)
        if "fake_production_runner" == Path(source).name:
            Path(destination).write_bytes(b"corrupted copied binary")
        return result
    monkeypatch.setattr(preparation.shutil, "copy2", corrupt_binary)
    with pytest.raises(NativeBackendError, match="SHA256"):
        prepare_native(graph, model, native_options=options)
    errors = list(options.cache_dir.glob("prepared/*/native-preparation-error.json"))
    assert len(errors) == 1


@pytest.mark.parametrize("pin", ["", "abc", "z" * 64, 3])
def test_artifact_hash_pin_must_be_sha256(tmp_path, pin):
    with pytest.raises(ValueError, match="expected_artifact_hash"):
        NativeModel(tmp_path, "graph", None, "mlp", pin)


def _hold_direct_owner_fixture(root):
    with pytest.MonkeyPatch.context() as patch:
        configured = _configure_preparation(root, patch)
        test_installed_public_prepared_runner_uses_rust_local_supervisor(
            configured, patch, root, None, owner_probe=True,
        )
        pytest.fail("direct rank owner returned before the supervisor was killed")
