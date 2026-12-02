"""Opt-in dispatch; auto fallback ends before the native worker starts."""
from __future__ import annotations

import inspect
import functools
import json
from pathlib import Path
import shutil
import threading
import uuid
import warnings
from dataclasses import replace

from cayleypy import CayleyGraph
import cayleypy
from cayleypy.algo.beam_search import BeamSearchAlgorithm

from .backend import prepare_runtime, resolve_permutation_admission, run_native, runtime_devices
from .contracts import GraphContract
from .errors import NativeBackendError, NativeFallbackWarning, NativeUnavailable
from .models import NativeModel, NativeEnsemble, prepare_model
from .options import NativeOptions, NativeOutcome
from .results import NativeBeamSearchResult

_LOCK = threading.RLock()
_ORIGINAL = None
_INSTALLED = None
_SESSION = None
_REGISTRATION = None
_OPTIONS = NativeOptions()
_DEFAULT_BACKEND = "auto"
_MODES = {"auto", "native", "torch"}
_SUPPORTED = {"start_state", "destination_state", "beam_mode", "predictor", "beam_width", "max_steps",
              "history_depth", "return_path", "bfs_result_for_mitm", "use_child_scores", "verbose"}


def _registry_api():
    """Feature-detect the public hook; published CayleyPy 0.1.0 predates it."""
    names = ("register_beam_search_backend", "unregister_beam_search_backend", "get_beam_search_backend",
             "set_default_beam_search_backend", "get_default_beam_search_backend")
    return cayleypy if all(callable(getattr(cayleypy, name, None)) for name in names) else None


def _original_search():
    if _ORIGINAL is not None:
        return _ORIGINAL
    api = _registry_api()
    return api.get_beam_search_backend("torch") if api is not None else CayleyGraph.beam_search


def _check_registration(registration):
    api = registration["api"]
    try:
        owned = all(api.get_beam_search_backend(name) is callback
                    for name, callback in registration["callbacks"].items())
    except (ValueError, KeyError):
        owned = False
    if not owned or api.get_default_beam_search_backend() != registration["default"]:
        raise RuntimeError("CayleyPy backend registration/default was changed by another integration")


def _enable_registry(api, options, default):
    global _REGISTRATION
    if _REGISTRATION is not None:
        _check_registration(_REGISTRATION)
        api.set_default_beam_search_backend(default)
        _REGISTRATION["session"]["options"] = options
        _REGISTRATION["default"] = default
        return
    session = {"options": options}
    original = api.get_beam_search_backend("torch")

    def callback_for(mode):
        def callback(graph, **kwargs):
            with _LOCK:
                selected = kwargs.pop("native_options", session["options"])
            if not isinstance(selected, NativeOptions):
                raise TypeError("native_options must be NativeOptions")
            return _search(original, graph, kwargs, selected, mode)
        return callback

    callbacks = {name: callback_for(name) for name in ("native", "auto")}
    added = []
    try:
        for name, callback in callbacks.items():
            api.register_beam_search_backend(name, callback)
            added.append(name)
        previous = api.set_default_beam_search_backend(default)
    except BaseException:
        for name in reversed(added):
            api.unregister_beam_search_backend(name)
        raise
    _REGISTRATION = {"api": api, "callbacks": callbacks, "session": session,
                     "previous": previous, "default": default}


def _mode(value):
    if not isinstance(value, str) or value not in _MODES:
        raise ValueError("backend must be 'auto', 'native', or 'torch'")
    return value


def _torch_call(original, graph, kwargs):
    params = dict(kwargs)
    predictor = params.get("predictor")
    if isinstance(predictor, (NativeModel, NativeEnsemble)):
        if predictor.fallback is None:
            raise NativeUnavailable("NativeModel has no CayleyPy fallback predictor; use backend='native' on a supported runtime")
        params["predictor"] = predictor.fallback
    return original(graph, **params)


def _parameters(kwargs):
    # Respect upstream's actual signature; typos must not disappear in **kwargs.
    signature = inspect.signature(BeamSearchAlgorithm.search)
    upstream_kwargs = dict(kwargs)
    adapter_only = {}
    if "use_child_scores" not in signature.parameters:
        # CayleyPy 0.1.0 predates child-scored Torch search, but native Q
        # models already own this option. Keep validating every other keyword
        # against the installed upstream signature.
        adapter_only["use_child_scores"] = upstream_kwargs.pop("use_child_scores", False)
    bound = signature.bind(None, **upstream_kwargs)
    bound.apply_defaults()
    params = dict(bound.arguments)
    params.pop("self", None)
    params.update(adapter_only)
    params.setdefault("use_child_scores", False)  # Published CayleyPy 0.1.0 predates this option.
    unknown = set(params) - _SUPPORTED
    if unknown:
        raise NativeUnavailable("native does not implement upstream options: " + ", ".join(sorted(unknown)))
    from .rust_control import validate_search_controls

    if validate_search_controls(params):
        return params
    for name in ("beam_width", "max_steps"):
        value = params[name]
        if name=='beam_width' and type(value) is str and value=='max':
            continue
        if type(value) is not int or value < (1 if name == "beam_width" else 0):
            raise ValueError(f"{name} must be an integer {'> 0' if name == 'beam_width' else '>= 0'}")
        maximum = (1 << (64 if name == "beam_width" else 32)) - 1
        if value > maximum:
            raise ValueError(f"{name} exceeds native integer range ({maximum})")
    if params["beam_mode"] != "simple":
        raise NativeUnavailable("native does not implement the upstream advanced mode; use beam_mode='simple'")
    if params["history_depth"] != 0:
        raise NativeUnavailable("upstream history_depth is a taboo policy, not native reconstruction history")
    if params["destination_state"] is not None:
        raise NativeUnavailable("native adapter currently targets graph.central_state; destination_state is not supported")
    if params["bfs_result_for_mitm"] is not None:
        raise NativeUnavailable("upstream BfsResult hashes cannot be reused by native; configure touch_bfs_radius instead")
    for name in ("return_path", "use_child_scores"):
        if type(params.get(name, False)) is not bool:
            raise ValueError(f"{name} must be bool")
    return params


def _project_public_result(primary_length, return_path, model_output_dim):
    from .rust_control import extension

    try:
        project = getattr(extension(), "project_public_permutation_result", None)
    except NativeUnavailable:
        project = None
    if project is not None:
        return project(primary_length, return_path, model_output_dim)

    found = primary_length is not None
    return {
        "path_found": found,
        "path_length": primary_length if found else 0,
        "show_path": found and (return_path or primary_length == 0),
        "replay_valid": True if found else None,
        "status": "found" if found else "not_found_within_budget",
        "scoring": "not_evaluated" if model_output_dim is None else (
            "scalar_children" if model_output_dim == 1 else "parent_q"
        ),
    }


def _write_metadata(path: Path, metadata):
    path.write_text(json.dumps(metadata, indent=2, default=str) + "\n", encoding="utf-8")


def _create_run_dir(options: NativeOptions) -> Path:
    run_dir = options.cache_dir / "runs" / uuid.uuid4().hex
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        raise NativeUnavailable(f"native cache run directory is unavailable: {error}") from error
    return run_dir


def _discard_fallback_run(run_dir: Path | None) -> None:
    if run_dir is None:
        return
    try:
        if run_dir.is_symlink():
            run_dir.unlink()
        else:
            shutil.rmtree(run_dir)
    except OSError:
        pass


def _search(original, graph, kwargs, options, mode):
    from .persistent import current_session
    mode = _mode(mode)
    session = current_session()
    if session is None:
        # A pinned executable has no resident C ABI. The direct path still uses
        # Rust rank supervision when the installed wheel supports it.
        if mode in ("native", "auto") and options.runner_path is None and _rust_resident_available():
            from .persistent import NativeSession

            with NativeSession(engine="rust") as rust_session:
                with rust_session.search_scope():
                    return _search_impl(original, graph, kwargs, options, mode)
        return _search_impl(original, graph, kwargs, options, mode)
    with session.search_scope(cancellable=mode != "torch"):
        return _search_impl(original, graph, kwargs, options, mode)


def _rust_resident_available():
    from .persistent import _rust_resident_available as available

    return available()


def _search_impl(original, graph, kwargs, options, mode, *, prepared_job=None):
    mode = _mode(mode)
    if 'reflect_mode' in kwargs or 'reflection_source' in kwargs:
        from .reflection import reflected_search
        return reflected_search(lambda values: _search_impl(original, graph, values, options, mode), graph, kwargs, mode)
    native_fields = {"bfs_radius": "touch_bfs_radius", "bfs_max_entries": "touch_bfs_max_entries",
                     "solution_mode": "solution_mode", "collect_extra_depths": "collect_extra_depths",
                     "max_collected_solutions": "max_collected_solutions"}
    supplied = {name: kwargs[name] for name in native_fields if name in kwargs}
    if supplied:
        if mode != "native":
            raise ValueError("native search controls require backend='native'; they cannot silently fall back")
        kwargs = {name: value for name, value in kwargs.items() if name not in supplied}
        options = replace(options, **{native_fields[name]: value for name, value in supplied.items()})
    if mode == "torch":
        return _torch_call(original, graph, kwargs)
    from .persistent import current_session
    session = current_session()
    if session is not None:
        session._cancel_if_requested()
    # NativeUnavailable is recoverable only inside the capability/preparation phase.
    run_dir = None
    model_snapshot_info = None
    try:
        params = _parameters(kwargs)
        contract = GraphContract.from_graph(graph, params["start_state"])
        route, admitted_budget = resolve_permutation_admission(
            contract, options, params["max_steps"], at_goal=contract.start == contract.center
        )
        if prepared_job is not None and route != "search":
            raise NativeUnavailable("prepared search jobs require a noncentral start and positive max_steps")
        devices, model, runtime = (), None, None
        if route == "search":
            devices = runtime_devices(graph, options)
            from .bootstrap import prepare_sources
            options = prepare_sources(options)
            run_dir = _create_run_dir(options)
            if session is not None and session.model_snapshot_cache is not None:
                session.model_snapshot_cache.last = None
            predictor = params["predictor"]
            if (mode == "native" and session is not None and session.model_snapshot_cache is not None
                    and type(predictor) is NativeModel and predictor.backend == "mlp"):
                with session.prepare_model_snapshot() as cache:
                    model = prepare_model(predictor, contract, options, run_dir, _snapshot_cache=cache)
                    model_snapshot_info = dict(cache.last)
            else:
                model = prepare_model(predictor, contract, options, run_dir)
            if model.manifest["output_dim"] != 1 and not params["use_child_scores"]:
                raise NativeUnavailable("native Q models require use_child_scores=True")
            digest_cache = None if session is None else session.nccl_digest_cache
            runtime_kwargs = {"admitted_budget": admitted_budget}
            if digest_cache is None:
                runtime = prepare_runtime(contract, model, options, run_dir, devices, **runtime_kwargs)
            else:
                with session.prepare_nccl_identity() as digest_cache:
                    runtime_kwargs["nccl_digest_cache"] = digest_cache
                    runtime = prepare_runtime(contract, model, options, run_dir, devices, **runtime_kwargs)
    except NativeUnavailable as exc:
        if session is not None:
            session._cancel_if_requested()
        if mode == "native":
            raise
        _discard_fallback_run(run_dir)
        predictor = kwargs.get("predictor")
        if isinstance(predictor, (NativeModel, NativeEnsemble)) and predictor.fallback is None:
            raise NativeUnavailable(f"{exc}; NativeModel has no fallback predictor") from exc
        if session is not None:
            session.commit_torch_fallback()
        if options.warn_on_fallback:
            warnings.warn(f"CayleyPy native unavailable; using torch search: {exc}", NativeFallbackWarning, stacklevel=3)
        return _torch_call(original, graph, kwargs)

    try:
        if session is not None:
            session._cancel_if_requested()
        if prepared_job is not None:
            from .backend import _run_native_once

            return _run_native_once(
                contract, model, options, params["beam_width"], params["max_steps"], run_dir, devices,
                runtime=runtime, admitted_budget=admitted_budget, prepared_job=prepared_job,
            )
        if route == "already_at_goal":
            outcome = NativeOutcome((), 0.0, None, run_dir, {"execution": route})
        elif route == "zero_depth_budget":
            outcome = NativeOutcome(None, 0.0, None, run_dir, {"execution": route})
        else:
            outcome = run_native(contract, model, options, params["beam_width"], params["max_steps"], run_dir, devices,
                                 runtime=runtime, admitted_budget=admitted_budget)
        primary = outcome.path
        if primary is not None and not contract.replay(primary):
            raise NativeBackendError("native solution failed independent graph replay")
        metadata = dict(outcome.metadata)
        if model_snapshot_info is not None:
            metadata["model_snapshot"] = dict(session.model_snapshot_cache.last)
        projection = _project_public_result(
            None if primary is None else len(primary), params["return_path"],
            None if model is None else model.manifest["output_dim"],
        )
        metadata.update({"backend": "native", "graph_hash": contract.graph_hash,
                         "inference_backend": None if runtime is None else runtime.build_metadata.get("inference_backend"),
                         "heuristic": None if model is None else model.manifest.get("heuristic"),
                         "model_hash": None if model is None else model.artifact_hash,
                         "requested_beam_width": params["beam_width"], "effective_beam_width": outcome.effective_beam_width,
                         "devices": list(devices), "elapsed_seconds": outcome.elapsed_seconds,
                         "run_dir": None if outcome.run_dir is None else str(outcome.run_dir),
                         "replay_valid": projection["replay_valid"],
                         "scoring": projection["scoring"],
                         "status": projection["status"]})
        if run_dir is not None:
            _write_metadata(run_dir / "adapter-result.json", metadata)
        path = list(primary) if projection["show_path"] else None
        solutions = tuple(tuple(row["path"]) for row in metadata.get("collected_solutions", []))
        if not solutions and projection["path_found"]:
            solutions = (tuple(primary),)
        return NativeBeamSearchResult(
            projection["path_found"], projection["path_length"], path, {}, graph.definition,
            native_metadata=metadata, solutions=solutions,
        )
    except BaseException as exc:
        if run_dir is not None:
            try:
                _write_metadata(run_dir / "adapter-error.json", {"type": type(exc).__name__, "error": str(exc)})
            except OSError:
                pass  # Preserve the original failure, including cancellation.
        raise


def beam_search(graph, *, backend="native", native_options=None, **kwargs):
    """Run dispatch once without patching CayleyPy; the original kwargs remain unchanged on fallback."""
    with _LOCK:
        original = _original_search()
        options = _OPTIONS if native_options is None else native_options
    if not isinstance(options, NativeOptions):
        raise TypeError("native_options must be NativeOptions")
    return _search(original, graph, kwargs, options, backend)


def prepare_search_job(graph, *, start_state, beam_width, max_steps, job_path, output_dir,
                       predictor=None, native_options=None, use_child_scores=False):
    """Prepare one managed local permutation search for the installed Rust CLI."""
    from .persistent import current_session
    from .rust_control import extension

    with _LOCK:
        options = _OPTIONS if native_options is None else native_options
    if not isinstance(options, NativeOptions):
        raise TypeError("native_options must be NativeOptions")
    if current_session() is not None or options.runner_path is not None:
        raise NativeUnavailable("prepared jobs use managed native runners outside an active NativeSession")
    if not callable(getattr(extension(), "write_prepared_search_job", None)):
        raise NativeUnavailable("the installed Rust runtime cannot write prepared search jobs")

    job_path = Path(job_path).expanduser()
    output_dir = Path(output_dir).expanduser()
    for path in (job_path, output_dir):
        if path.is_symlink() or path.exists():
            raise FileExistsError(path)
    job_path, output_dir = job_path.resolve(), output_dir.resolve()
    if job_path.is_relative_to(output_dir):
        raise ValueError("job_path must be outside the fresh output_dir")
    if options.cache_dir.is_relative_to(output_dir):
        raise ValueError("the preparation cache must be outside the fresh output_dir")
    if not output_dir.parent.is_dir():
        raise FileNotFoundError(output_dir.parent)
    return _search_impl(
        None, graph, dict(start_state=start_state, beam_width=beam_width, max_steps=max_steps,
                         predictor=predictor, use_child_scores=use_child_scores),
        options, "native", prepared_job=(job_path, output_dir),
    )


def _make_installed_search(original, session):
    @functools.wraps(original)
    def installed(graph, **kwargs):
        # The session remains valid for methods already bound before disable_native.
        with _LOCK:
            options, default = session["options"], session["default"]
        mode = kwargs.pop("backend", default)
        options = kwargs.pop("native_options", options)
        if not isinstance(options, NativeOptions):
            raise TypeError("native_options must be NativeOptions")
        return _search(original, graph, kwargs, options, mode)
    return installed


def enable_native(options=None, *, default_backend="native"):
    """Enable explicit backend dispatch, using CayleyPy's public hook when available.

    Older releases use a reversible in-memory wrapper. No download, build,
    CUDA work or file creation happens here.
    """
    global _ORIGINAL, _OPTIONS, _DEFAULT_BACKEND, _INSTALLED, _SESSION
    _mode(default_backend)
    if options is not None and not isinstance(options, NativeOptions):
        raise TypeError("options must be NativeOptions")
    with _LOCK:
        api = _registry_api()
        if api is not None and _ORIGINAL is None:
            selected = options or NativeOptions()
            _enable_registry(api, selected, default_backend)
            _OPTIONS, _DEFAULT_BACKEND = selected, default_backend
            return
        if _ORIGINAL is not None and CayleyGraph.beam_search is not _INSTALLED:
            raise RuntimeError("CayleyGraph.beam_search was replaced by another integration")
        if _ORIGINAL is None:
            _ORIGINAL = CayleyGraph.beam_search
            _SESSION = {}
            _INSTALLED = _make_installed_search(_ORIGINAL, _SESSION)
            CayleyGraph.beam_search = _INSTALLED
        _OPTIONS = options or NativeOptions()
        _DEFAULT_BACKEND = default_backend
        _SESSION.update(options=_OPTIONS, default=_DEFAULT_BACKEND)


def disable_native():
    """Restore the method captured by enable_native; do not overwrite another integration's patch."""
    global _ORIGINAL, _OPTIONS, _DEFAULT_BACKEND, _INSTALLED, _SESSION, _REGISTRATION
    with _LOCK:
        if _REGISTRATION is not None:
            _check_registration(_REGISTRATION)
            api = _REGISTRATION["api"]
            api.set_default_beam_search_backend(_REGISTRATION["previous"])
            for name in reversed(_REGISTRATION["callbacks"]):
                api.unregister_beam_search_backend(name)
            _REGISTRATION = None
        if _ORIGINAL is not None:
            if CayleyGraph.beam_search is not _INSTALLED:
                raise RuntimeError("CayleyGraph.beam_search was replaced by another integration")
            CayleyGraph.beam_search = _ORIGINAL
            _ORIGINAL = None
            _INSTALLED = None
            _SESSION = None
        _OPTIONS = NativeOptions()
        _DEFAULT_BACKEND = "auto"
