"""Coarse adapters to the Rust owner; model export remains in PyTorch.

The comparative migration tests call these adapters directly. Public launch
switching is a separate acceptance stage.
"""
from dataclasses import asdict
import importlib
import json
import math
import os
from pathlib import Path
from .errors import NativeBackendError, NativeUnavailable


def extension():
    import_error = None
    for name in ('multigpubeamsearch._beam_runtime', '_beam_runtime'):
        try:
            module = importlib.import_module(name)
        except ModuleNotFoundError as error:
            if error.name != name:
                import_error = error
            continue
        except ImportError as error:
            import_error = error
            continue
        if getattr(module, 'ABI_VERSION', None) != 1 or not hasattr(module, 'InferenceCalibration'):
            raise NativeUnavailable('Rust runtime is incompatible; rebuild the matching PyO3 module')
        return module
    if import_error is not None:
        raise NativeUnavailable('the matching Rust/PyO3 runtime could not be loaded') from import_error
    raise NativeUnavailable('the matching Rust/PyO3 runtime is not installed')


def resolve_inference_plan(request):
    """Decode a typed native decision. Only older extensions may lack v2."""
    try:
        native = extension()
    except (NativeUnavailable, ImportError):
        return None
    version = getattr(native, "INFERENCE_PLAN_POLICY", None)
    if version is None:
        return None
    if version != "cohort-shape-v2":
        raise NativeUnavailable("the installed Rust runtime uses a different inference policy")
    try:
        result = native.resolve_inference_plan(json.dumps(request, allow_nan=False))
        plan = json.loads(result)
    except (RuntimeError, ValueError, TypeError, AttributeError) as exc:
        raise NativeUnavailable(str(exc)) from exc
    if (not isinstance(plan, dict) or set(plan) != {"backend", "policy", "inference_row_limit"}
            or plan["backend"] not in ("cutlass", "libtorch")
            or not isinstance(plan["policy"], str) or not plan["policy"]
            or type(plan["inference_row_limit"]) is not int
            or not 0 < plan["inference_row_limit"] <= (1 << 32) - 1):
        raise NativeUnavailable("Rust runtime returned an invalid inference plan")
    return plan


def resolve_inference_backend(request):
    """Compatibility entry point for callers requesting the route alone."""
    plan = resolve_inference_plan(request)
    return None if plan is None else plan["backend"]


def worker_executable():
    """Return this distribution's worker without loading the CUDA engine."""
    name = 'beam-runner.exe' if os.name == 'nt' else 'beam-runner'
    path = Path(__file__).resolve().parent / '_bin' / name
    if not path.is_file() or not os.access(path, os.X_OK):
        raise NativeUnavailable('the matching Rust worker is missing or not executable; reinstall the package')
    return path


def options_descriptor(options):
    from .options import _CUDA_FLAGS
    values = asdict(options)
    # The legacy inference ABI has no suffix planner. Only the numeric
    # explicit reservation is part of it. Search launch owns the joint plan.
    from .goal_budget import entry_limit, fixed
    values['touch_bfs_radius'] = fixed(options.touch_bfs_radius)
    values['touch_bfs_max_entries'] = entry_limit(options)
    values.pop('stream2_suffix_radius', None)
    values.pop('stream2_suffix_backend', None)
    # The scheduled adapter passes the rendezvous to run_cluster_rank.
    values.pop("cluster_shared_dir", None)
    values.pop("cluster_run_id", None)
    if values.get("calibration_max_batch") is None:
        values.pop("calibration_max_batch", None)
    # The strict beam-core options schema predates these CUDA runtime switches.
    # They are validated by NativeOptions and travel in the job environment.
    for name in _CUDA_FLAGS:
        values.pop(name, None)
    # Keep ordinary validation and numeric probes readable by older wheels.
    # The symbolic frontier request below always pins its objective explicitly.
    if values.get("maximum_objective") == "width":
        values.pop("maximum_objective")
    # An older strict options schema does not know the index-sort switch.
    if values['experimental_index_sort'] is False:
        values.pop('experimental_index_sort')
    return {name: str(value) if isinstance(value, Path) else value
            for name, value in values.items()}


def supports_auto_max_preparation_identity():
    """Whether this extension can decode the auto-max preparation request token."""
    try:
        native = extension()
    except (NativeUnavailable, ImportError):
        return False
    version = getattr(native, 'PREPARATION_IDENTITY_AUTO_MAX_VERSION', 0)
    return type(version) is int and version >= 1


def build_preparation_identity(*, graph_hash, geometry, center, generators,
                               model_artifact_hash, artifact_sizes, model_backend,
                               devices, binding_scope, beam_width, max_steps,
                               options_repr, cuda_visible_devices, cuda_device_order,
                               runtime_build):
    """Build the typed resident-session identity in Rust when supported."""
    try:
        native = extension()
    except (NativeUnavailable, ImportError):
        return None
    builder = getattr(native, 'build_preparation_identity', None)
    if not callable(builder):
        return None
    runtime_build_json = (None if runtime_build is None
                          else json.dumps(runtime_build, sort_keys=True))
    try:
        if type(beam_width) is str and beam_width == 'max':
            version = getattr(native, 'PREPARATION_IDENTITY_AUTO_MAX_VERSION', 0)
            if type(version) is not int or version < 1:
                return None
            native_beam_width = beam_width
        else:
            native_beam_width = int(beam_width)
        result = builder(
            graph_hash,
            [None if value is None else int(value) for value in geometry],
            None if center is None else [int(value) for value in center],
            None if generators is None else [
                [int(value) for value in move] for move in generators],
            model_artifact_hash,
            None if artifact_sizes is None else [int(size) for size in artifact_sizes],
            model_backend,
            [int(device) for device in devices],
            bool(binding_scope),
            native_beam_width,
            int(max_steps),
            options_repr,
            cuda_visible_devices,
            cuda_device_order,
            runtime_build_json,
        )
    except (TypeError, ValueError, OverflowError):
        # Older Python-compatible values remain on the existing typed wire path.
        return None
    return result if isinstance(result, str) else None


def build_session_identity(*, center, generators, graph_hash, model_artifact_hash,
                           model_backend, devices, beam_width, max_steps,
                           runtime_build, options, cuda_visible_devices,
                           cuda_device_order):
    """Build the typed resident launch identity in Rust when supported."""
    try:
        native = extension()
    except (NativeUnavailable, ImportError):
        return None
    builder = getattr(native, 'build_session_identity', None)
    if not callable(builder):
        return None
    try:
        result = builder(
            [int(value) for value in center],
            [[int(value) for value in move] for move in generators],
            graph_hash,
            model_artifact_hash,
            model_backend,
            [int(device) for device in devices],
            int(beam_width),
            int(max_steps),
            json.dumps(runtime_build),
            json.dumps(options),
            cuda_visible_devices,
            cuda_device_order,
        )
    except (TypeError, ValueError, OverflowError):
        return None
    return result if isinstance(result, str) else None

def _native_options_supported(options):
    # Keep Python's historical acceptance of values that its public validator
    # permits but beam-core cannot represent in its fixed-width fields.
    if type(options.warn_on_fallback) is not bool:
        return False
    if type(options.num_gpus) is int and options.num_gpus > 65535:
        return False
    if options.devices is not None and (
        len(options.devices) > 65535
        or any(type(device) is int and device > (1 << 32) - 1 for device in options.devices)
    ):
        return False
    if (
        type(options.calibration_frontier_max_states) is int
        and options.calibration_frontier_max_states >= 1 << 64
    ):
        return False
    for name in (
        'timeout_seconds',
        'build_timeout_seconds',
        'calibration_seconds',
        'calibration_pipeline_seconds',
    ):
        value = getattr(options, name)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= float(1 << 64):
            return False
    return True


def validate_options(options):
    """Validate public options in beam-core when the matching API is present."""
    if not _native_options_supported(options):
        return False
    try:
        payload = json.dumps(options_descriptor(options), allow_nan=False)
    except (TypeError, ValueError, OverflowError):
        return False
    try:
        native = extension()
    except (NativeUnavailable, ImportError):
        return False
    validator = getattr(native, 'validate_options', None)
    if validator is None:
        return False
    try:
        validator(payload)
    except ValueError:
        # Rust decides validity for supported configurations. For rejected
        # inputs, run the compatibility validator so existing Python error
        # messages remain stable at the public API boundary.
        options._validate_python()
        raise
    return True


def _tag_search_value(value):
    if type(value) is int:
        return {"kind": "int", "value": str(value)}
    if type(value) is bool:
        return {"kind": "bool", "value": value}
    if type(value) is str:
        return {"kind": "str", "value": value}
    if type(value) is float:
        return {"kind": "float", "value": repr(value)}
    if value is None:
        return {"kind": "none", "value": None}
    return {"kind": "other", "value": None}


def validate_search_controls(params):
    """Delegate normalized public search-control checks to beam-core when available."""
    beam_mode = params["beam_mode"]
    history_depth = params["history_depth"]
    # Python permits user-defined equality for these two legacy fields. Keep
    # that edge case on the compatibility path instead of changing its result.
    if type(beam_mode) not in (str, bool, int, float) and beam_mode is not None:
        return False
    if type(history_depth) not in (str, bool, int, float) and history_depth is not None:
        return False
    request = {
        "beam_width": _tag_search_value(params["beam_width"]),
        "max_steps": _tag_search_value(params["max_steps"]),
        "beam_mode": _tag_search_value(beam_mode),
        "history_depth": _tag_search_value(history_depth),
        "destination_state_present": params["destination_state"] is not None,
        "bfs_result_for_mitm_present": params["bfs_result_for_mitm"] is not None,
        "return_path": _tag_search_value(params["return_path"]),
        "use_child_scores": _tag_search_value(params["use_child_scores"]),
    }
    try:
        native = extension()
    except (NativeUnavailable, ImportError):
        return False
    validator = getattr(native, "validate_search_controls", None)
    if validator is None:
        return False
    try:
        status, message = validator(json.dumps(request, allow_nan=False))
    except (TypeError, ValueError, OverflowError):
        return False
    if status == "valid":
        return True
    if status == "invalid":
        raise ValueError(message)
    if status == "unsupported":
        raise NativeUnavailable(message)
    raise NativeBackendError("Rust search-control validator returned an unknown status")


def build_graph_contract(center, start, generators, generator_names):
    """Build a validated permutation contract when the extension supports it."""
    try:
        native = extension()
    except (NativeUnavailable, ImportError):
        return None
    builder = getattr(native, "build_graph_contract", None)
    if builder is None:
        return None
    request = {
        "center": [str(value) for value in center],
        "start": [str(value) for value in start],
        "generators": [[str(value) for value in row] for row in generators],
        "generator_name_count": len(generator_names),
    }
    try:
        return json.loads(builder(json.dumps(request, allow_nan=False)))
    except (TypeError, ValueError, OverflowError) as error:
        raise NativeUnavailable(str(error)) from error



def write_search_inputs(contract, run_dir):
    """Write legacy runner task files through Rust when this extension supports it."""
    try:
        native = extension()
    except (NativeUnavailable, ImportError):
        return False
    writer = getattr(native, "write_search_inputs", None)
    if not callable(writer):
        return False
    try:
        request = {
            "center": [str(value) for value in contract.center],
            "start": [str(value) for value in contract.start],
            "generators": [[str(value) for value in row] for row in contract.generators],
            "generator_name_count": len(contract.generator_names),
        }
    except AttributeError:
        return False
    try:
        writer(json.dumps(request, allow_nan=False), str(run_dir))
    except (TypeError, ValueError, OverflowError) as error:
        raise NativeUnavailable(str(error)) from error
    return True


def inference_coarse_batches(cap):
    """Use Rust candidate ordering when this extension exposes the optional API."""
    try:
        native = extension()
    except (NativeUnavailable, ImportError):
        return None
    if getattr(native, "INFERENCE_BATCH_POLICY", None) != "launch-bisection-v1":
        return None
    builder = getattr(native, "inference_coarse_batches", None)
    if not callable(builder):
        return None
    try:
        result = builder(cap)
    except (TypeError, ValueError, OverflowError):
        return None
    if type(result) is not list or any(type(value) is not int for value in result):
        return None
    return result


def inference_refinement_batches(winner, cap, visited):
    """Use Rust refinement ordering for ordinary integer candidate sets."""
    if type(visited) not in (set, frozenset, list, tuple):
        return None
    if any(type(value) is not int for value in visited):
        return None
    try:
        native = extension()
    except (NativeUnavailable, ImportError):
        return None
    if getattr(native, "INFERENCE_BATCH_POLICY", None) != "launch-bisection-v1":
        return None
    builder = getattr(native, "inference_refinement_batches", None)
    if not callable(builder):
        return None
    try:
        result = builder(winner, cap, sorted(set(visited)))
    except (TypeError, ValueError, OverflowError):
        return None
    if type(result) is not list or any(type(value) is not int for value in result):
        return None
    return result


def inference_probe_time_allowance(records, default=12.0):
    """Use the Rust formula for the ordinary timing records emitted by autotune."""
    if type(records) not in (list, tuple) or type(default) is not float:
        return None
    if not math.isfinite(default):
        return None

    normalized = []
    for row in records:
        if type(row) is not dict:
            return None
        try:
            seconds = row.get("seconds")
            if not seconds:
                continue
        except Exception:
            return None
        if type(seconds) not in (list, tuple):
            return None
        if any(type(value) not in (int, float) for value in seconds):
            return None
        try:
            values = [float(value) for value in seconds]
        except (OverflowError, TypeError, ValueError):
            return None
        if any(not math.isfinite(value) or value <= 0.0 for value in values):
            return None
        normalized.append(values)

    try:
        native = extension()
    except (NativeUnavailable, ImportError):
        return None
    builder = getattr(native, "inference_probe_time_allowance", None)
    if not callable(builder):
        return None
    try:
        result = builder(normalized, default)
    except (TypeError, ValueError, OverflowError):
        return None
    if type(result) not in (int, float) or not math.isfinite(result):
        return None
    return float(result)



def inference_capacity_cache_reusable(previous, current):
    """Apply Rust cache policy to ordinary per-GPU memory snapshots."""
    for snapshot in (previous, current):
        if snapshot is None:
            continue
        if type(snapshot) is not dict:
            return None
        if any(
            type(uuid) is not str
            or type(free_memory) is not int
            or free_memory < 0
            or free_memory > 0xFFFF_FFFF_FFFF_FFFF
            for uuid, free_memory in snapshot.items()
        ):
            return None
    try:
        native = extension()
    except (NativeUnavailable, ImportError):
        return None
    builder = getattr(native, "inference_capacity_cache_reusable", None)
    if not callable(builder):
        return None
    try:
        result = builder(
            json.dumps(previous, sort_keys=True),
            json.dumps(current, sort_keys=True),
        )
    except (TypeError, ValueError, OverflowError):
        return None
    return result if type(result) is bool else None



def inference_select_compatible(samples, baseline, *, timing=None):
    """Pass a versioned range only with an independently bound helper count."""
    if type(samples) not in (list, tuple) or type(baseline) is not str:
        return None
    from .calibration_stats import Estimate, Measurement, InferenceRange
    from .component_observations import RANGE_MINIMUM, RANGE_PROTOCOL

    transaction = {}
    if timing is not None:
        repeats = timing.get("inference_repeats")
        if (timing.get("inference_sample_protocol") != RANGE_PROTOCOL or
                type(repeats) is not int or repeats < RANGE_MINIMUM):
            return None
        transaction = dict(inference_sample_protocol=RANGE_PROTOCOL, inference_repeats=repeats)
    sample = InferenceRange if transaction else Measurement
    normalized = []
    for row in samples:
        if type(row) is not sample:
            return None
        if (
            type(row.profile) is not str
            or type(row.parents) is not int
            or row.parents <= 0
            or row.parents > (1 << 53)
            or type(row.seconds_by_rank) not in (tuple, list)
            or type(row.correctness_passed) is not bool
            or type(row.memory_admitted) is not bool
            or type(row.throttled) is not bool
        ):
            return None
        if any(type(value) is not float or not math.isfinite(value) or value <= 0.0
               for value in row.seconds_by_rank):
            return None
        if row.seconds_by_rank:
            per_parent = max(row.seconds_by_rank) / row.parents
            if not math.isfinite(per_parent) or per_parent <= 0.0:
                return None
        normalized.append(asdict(row))

    try:
        native = extension()
    except (NativeUnavailable, ImportError):
        return None
    # Older wheels reject complete cohorts by relative MAD or use an
    # unrelated minimum gain. They must not set the live comparison policy.
    if getattr(native, "INFERENCE_GAIN_POLICY", None) != "observed-range-v2":
        return None
    if transaction and getattr(native, "INFERENCE_SAMPLE_PROTOCOL", None) != RANGE_PROTOCOL:
        return None
    builder = getattr(native, "inference_select_compatible", None)
    if not callable(builder):
        return None
    try:
        request = json.dumps(
            {"baseline": baseline, "samples": normalized, **transaction},
            allow_nan=False,
            separators=(",", ":"),
        )
        selected, rejected = json.loads(builder(request))
        if type(selected) is not dict or type(rejected) is not dict:
            return None
        if any(type(key) is not str or type(value) is not str
               for key, value in rejected.items()):
            return None
        return Estimate(**selected), rejected
    except (TypeError, ValueError, OverflowError):
        return None


def _inference_request(contract, model, runtime, options, devices, beam_width,
                       run_dir, environment, *, capacity_bootstrap=False, pair=None):
    from .autotune import calibration_signature
    from .options import owner_environment
    from .build import file_sha256
    from .models import verify_prepared_model
    from .shared_profiles import lookup
    verify_prepared_model(model, contract)
    helper = runtime.runner.parent / runtime.build_metadata.get(
        'calibration_binary_name', 'stream1_ensemble_benchmark')
    files = []
    for name in model.artifact_files:
        path = model.weights_dir / name
        files.append(dict(path=str(path), sha256=file_sha256(path), bytes=path.stat().st_size))
    if model.backend == 'ensemble':
        manifest = dict(model.manifest['ensemble'])
        manifest['models'] = [dict(entry, weights_dir=str(model.weights_dir / entry['weights_dir']))
                              for entry in manifest['models']]
    else:
        manifest = dict(weights_dir=str(model.weights_dir))
    request = dict(options=options_descriptor(options),
        graph=dict(center=contract.center, generators=contract.generators),
        helper=dict(path=str(helper), sha256=runtime.build_metadata.get('calibration_binary_sha256'), bytes=None),
        artifacts=files, probe_manifest=manifest, ensemble=model.backend == 'ensemble',
        signature=calibration_signature(contract, model, runtime, devices, beam_width),
        beam_width=beam_width, protocol=runtime.build_metadata.get('calibration_protocol', 'oneshot'),
        capacity_bootstrap=capacity_bootstrap, run_dir=str(Path(run_dir).resolve()),
        environment=dict(environment, **owner_environment(options, len(devices))),
        shared_profile=None if capacity_bootstrap or pair is not None else
            lookup(contract, model, runtime, options, devices, beam_width))
    from .inference_domain import probe_domain
    domain = probe_domain(contract, model, runtime, options, devices, bootstrap=capacity_bootstrap)
    if pair is not None:
        if getattr(extension(), 'INFERENCE_TRIAL_POLICY', None) != 'requested-pair-v1':
            raise NativeUnavailable("native inference control cannot verify paired keys")
        if (capacity_bootstrap or len(pair) != 2 or pair[0] == pair[1]
                or any(type(b) is not int or b <= 0 for b in pair)
                or max(pair) > min(domain['legal'], (beam_width + len(devices) - 1) // len(devices))):
            raise ValueError("invalid native inference comparison")
        request.update(probe_pair=list(pair), probe_start=list(map(int, contract.start)))
        domain = dict(domain, source='priced_launch_comparison', probe_cap=max(pair))
    request["signature"]["inference_domain"] = domain
    # Carry the concrete value across the boundary even when the caller
    # requested automatic sizing. The worker must not revert to its default.
    request["options"]["calibration_max_batch"] = domain["probe_cap"]
    return request


def tune_inference(contract, model, runtime, options, devices, beam_width,
                   run_dir, environment, *, capacity_bootstrap=False, pair=None):
    """Run one control or one explicitly priced comparison, including key checks."""
    from .models import verify_prepared_model
    request = _inference_request(contract, model, runtime, options, devices, beam_width,
                                 run_dir, environment, capacity_bootstrap=capacity_bootstrap, pair=pair)
    try:
        result = json.loads(extension().InferenceCalibration(json.dumps(request)).run())
    except (RuntimeError, ValueError) as error:
        raise NativeBackendError(str(error)) from error
    verify_prepared_model(model, contract)
    return result


def calibrate_frontier(contract, model, runtime, options, devices, beam_width,
                       run_dir, environment, runner):
    """Transfer one job; Rust owns all admission, calibration and width loops."""
    import torch
    from .models import verify_prepared_model
    initial = beam_width
    if beam_width == 'max':
        from .inference_domain import probe_domain
        initial = probe_domain(contract, model, runtime, options, devices)["probe_cap"] * len(devices)
    domain = None
    if contract is not None and (beam_width == "max" or options.calibration_discover_capacity):
        from .permutation_frontier import layer_domain
        # Standalone calibration has no search horizon. Only use the
        # time-independent action bound, supplied from the actual start.
        domain = layer_domain(contract, ceiling=((1 << 32) - 1) * len(devices))
        if beam_width == "max":
            initial = min(initial, domain["upper_bound"])
    inference = _inference_request(contract, model, runtime, options, devices, initial,
        run_dir, environment)
    if beam_width == "max":
        # Never let a previous extension silently substitute the historical
        # four-fifths rule when width is the requested objective.
        inference["options"]["maximum_objective"] = options.maximum_objective
    hardware = [torch.cuda.get_device_properties(device) for device in devices]
    execution = dict(runner=dict(path=str(Path(runner).resolve()),
            sha256=runtime.build_metadata['binary_sha256'], bytes=None),
        row_factor=contract.move_count if model.backend == 'mlp' and model.manifest['output_dim'] == 1 else 1,
        hardware=dict(sm_count=min(p.multi_processor_count for p in hardware),
            l2_bytes=min(getattr(p, 'L2_cache_size', getattr(p, 'l2_cache_size', 0)) for p in hardware)),
        physical_bytes=runtime.build_metadata['shape']['storage_len'], puzzle_id=0,
        grow=runtime.build_metadata.get('frontier_calibration_protocol') == 'natural-growth-v1',
        fixtures=[], cwd=str(Path.cwd()), gpu_memory_bytes=[p.total_memory for p in hardware])
    if domain is not None:
        execution["frontier_ceiling"] = domain["upper_bound"]
    try:
        result = json.loads(extension().FrontierCalibration(json.dumps(dict(
            beam_width=beam_width, inference=inference, execution=execution))).run())
    except (RuntimeError, ValueError) as error:
        raise NativeBackendError(str(error)) from error
    verify_prepared_model(model, contract)
    return result


def tune_downstream(contract, model, runtime, options, devices, beam_width,
                    run_dir, environment, runner, inference):
    import torch
    from .build import file_sha256
    from .models import verify_prepared_model
    verify_prepared_model(model, contract)
    files = []
    for name in model.artifact_files:
        path = model.weights_dir / name
        files.append(dict(path=str(path), sha256=file_sha256(path), bytes=path.stat().st_size))
    hardware = [torch.cuda.get_device_properties(device) for device in devices]
    row_factor = contract.move_count if model.backend == 'mlp' and model.manifest['output_dim'] == 1 else 1
    from .options import owner_environment
    from .pipeline_profiles import single_frontier
    launch = dict(environment, **owner_environment(options, len(devices)))
    plans = inference.get("inference_admission", {}).get("plans")
    if plans:
        arena = single_frontier(plans, launch.get("BEAM_SINGLE_FRONTIER"))
        if arena is not None:
            launch["BEAM_SINGLE_FRONTIER"] = arena
    request = dict(options=options_descriptor(options),
        graph=dict(center=contract.center, generators=contract.generators),
        runner=dict(path=str(Path(runner).resolve()), sha256=runtime.build_metadata['binary_sha256'], bytes=None),
        artifacts=files, inference=inference, environment=launch, beam_width=beam_width,
        row_factor=row_factor, hardware=dict(sm_count=min(p.multi_processor_count for p in hardware),
            l2_bytes=min(getattr(p, 'L2_cache_size', getattr(p, 'l2_cache_size', 0)) for p in hardware)),
        run_dir=str(Path(run_dir).resolve()), cwd=str(Path.cwd()),
        physical_bytes=runtime.build_metadata['shape']['storage_len'], puzzle_id=0,
        grow=runtime.build_metadata.get('frontier_calibration_protocol') == 'natural-growth-v1', fixtures=[])
    try:
        result = json.loads(extension().DownstreamCalibration(json.dumps(request)).run())
    except (RuntimeError, ValueError) as error:
        raise NativeBackendError(str(error)) from error
    verify_prepared_model(model, contract)
    return result


