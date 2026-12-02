"""Bridge a public session to Rust-owned rank processes."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

from .errors import NativeBackendError, NativeUnavailable


# The remaining Rust metadata describes its session rather than a terminal
# record; Python assembles that part of the public result itself.
TERMINAL_FIELDS = (
    'native_seconds', 'terminal_records', 'collected_solutions', 'collection_status',
    'observed_parent_batch', 'observed_parent_batch_by_rank_values',
    'observed_inference_rows', 'observed_inference_rows_by_rank_values',
    'observed_stream3_batch_candidates', 'observed_stream3_batch_candidates_by_rank_values',
    'resident_rank_images',
)


def _resident_launch(
    command, *, contract, model, options, max_steps, devices, runtime, run_dir,
    env, world, session_identity=None, solve_width=None, requested_beam=None, output_dir=None,
    prepared_model_pins=None,
):
    if runtime is None or len(command) != 4 or world != len(devices):
        raise NativeBackendError("Rust resident launch has incomplete prepared inputs")
    from .native_library import ensure_native_library
    from .rust_control import build_session_identity, extension, options_descriptor, worker_executable

    module = extension()
    if (not hasattr(module, 'SearchSession')
            or getattr(module, 'SEARCH_TERMINAL_RESULT_VERSION', None) != 1):
        raise NativeUnavailable('the matching Rust runtime lacks terminal-result v1; rebuild the PyO3 module')
    library, receipt = ensure_native_library(contract, model, options, runtime.architectures,
        run_dir, runtime.runner, runtime.build_metadata)
    worker = worker_executable()
    build = dict(runtime.build_metadata, native_library_sha256=receipt['library_sha256'],
                 rust_worker_sha256=receipt['specification']['worker_sha256'], abi_version=1)
    if prepared_model_pins is not None:
        first_member = None
        if model.backend == "ensemble":
            first_member = Path(model.manifest["ensemble"]["models"][0]["weights_dir"]).as_posix()
        build["prepared_model_binding"] = dict(
            root=str(model.weights_dir),
            first_member=first_member,
            files=[dict(path=name, bytes=size, sha256=sha256) for name, size, sha256 in prepared_model_pins],
        )
    rust_launch = (solve_width is not None
                   and getattr(module, "RESIDENT_PREPARED_LAUNCH_VERSION", None) == 1)
    effective_width = solve_width if rust_launch else int(command[3])
    identity_options = options_descriptor(options)
    if session_identity is not None:
        identity_options = dict(identity_options)
        identity_options['python_session_identity'] = session_identity
    cuda_visible_devices = os.environ.get('CUDA_VISIBLE_DEVICES')
    cuda_device_order = os.environ.get('CUDA_DEVICE_ORDER')
    identity_json = build_session_identity(
        center=contract.center,
        generators=contract.generators,
        graph_hash=contract.graph_hash,
        model_artifact_hash=model.artifact_hash,
        model_backend=model.backend,
        devices=devices,
        beam_width=effective_width,
        max_steps=max_steps,
        runtime_build=build,
        options=identity_options,
        cuda_visible_devices=cuda_visible_devices,
        cuda_device_order=cuda_device_order,
    )
    if identity_json is None:
        identity = dict(graph=dict(center=contract.center, generators=contract.generators),
            graph_hash=contract.graph_hash, model_artifact_hash=model.artifact_hash,
            model_backend=model.backend, devices=list(devices), beam_width=effective_width,
            max_steps=max_steps, runtime_build=build, options=identity_options,
            cuda_visible_devices=cuda_visible_devices, cuda_device_order=cuda_device_order)
        identity_json = json.dumps(identity)
    cwd = str(Path(run_dir if output_dir is None else output_dir).resolve())
    if rust_launch:
        launch = dict(worker=str(worker), native_library=str(library),
                      requested_beam=requested_beam, environment=env, cwd=cwd)
    else:
        launch = dict(command=[str(worker), *map(str, command[1:])],
                      protocol_command=[str(worker), '--resident-protocol-info'],
                      environment=dict(env, BEAM_NATIVE_LIBRARY=str(library)), cwd=cwd)
    return module, identity_json, json.dumps(launch), rust_launch


def write_prepared_resident_job(job_path, output_dir, command, *, contract, options, **prepared):
    module, identity_json, launch_json, rust_launch = _resident_launch(
        command, contract=contract, options=options, output_dir=output_dir, **prepared,
    )
    emit = getattr(module, "write_prepared_search_job", None)
    if not rust_launch or not callable(emit):
        raise NativeUnavailable("the installed Rust runtime cannot write prepared search jobs")
    try:
        emit(job_path, identity_json, launch_json, list(contract.start), options.timeout_seconds)
    except (RuntimeError, ValueError, TypeError, OverflowError) as error:
        raise NativeBackendError(f"could not write prepared search job: {error}") from error
    return job_path


class RustResidentWorkers:
    """Submit whole searches; CUDA and the rank group live outside Python."""

    def __init__(self, command, *, contract, model, options, max_steps, devices,
                 runtime, run_dir, env, world, session_identity=None,
                 solve_width=None, requested_beam=None, admitted_budget=None):
        self._owner = None
        self.sequence = 0
        self._terminal = None
        self._outcome = None
        self._metadata_owned = False
        self._last_reused = False
        self.configure(command, contract=contract, model=model, options=options,
            max_steps=max_steps, devices=devices, runtime=runtime, run_dir=run_dir,
            env=env, world=world, session_identity=session_identity,
            solve_width=solve_width, requested_beam=requested_beam, admitted_budget=admitted_budget)

    def configure(self, command, *, contract, model, options, max_steps, devices,
                  runtime, run_dir, env, world, session_identity=None,
                  solve_width=None, requested_beam=None, admitted_budget=None):
        module, identity_json, launch_json, rust_launch = _resident_launch(
            command, contract=contract, model=model, options=options, max_steps=max_steps,
            devices=devices, runtime=runtime, run_dir=run_dir, env=env, world=world,
            session_identity=session_identity, solve_width=solve_width, requested_beam=requested_beam,
        )
        owner = self._owner if self._owner is not None else module.SearchSession()
        self._owner = owner
        configure_resident = getattr(owner, "configure_resident_launch", None)
        self._configured = False
        self._deferred = False
        self._legacy_launch = None
        if rust_launch and admitted_budget is not None and callable(configure_resident):
            try:
                configure_resident(identity_json, launch_json, list(contract.start), admitted_budget)
            except (RuntimeError, ValueError, TypeError, OverflowError) as error:
                raise NativeBackendError(f'Rust resident configuration failed: {error}') from error
            self._configured = True
            self._deferred = (
                callable(getattr(owner, "run_configured_deferred", None))
                and callable(getattr(owner, "publish_configured_outcome", None))
            )
        else:
            self._legacy_launch = (identity_json, launch_json, admitted_budget if rust_launch else None)
        self._terminal = None
        self._outcome = None
        self._metadata_owned = False
        self._last_reused = False

    @property
    def pids(self):
        return self._owner.pids

    def begin_preparation(self, identity):
        """Let Rust retain or invalidate the prepared rank group."""
        begin = getattr(self._owner, 'begin_preparation', None)
        if not callable(begin):
            return None
        result = begin(identity)
        return result if type(result) is bool else None

    def preparation_matches(self, identity):
        """Ask a capable Rust owner whether the prepared session identity matches."""
        check = getattr(self._owner, 'preparation_matches', None)
        if not callable(check):
            return None
        result = check(identity)
        return result if type(result) is bool else None

    def remember_preparation(self, identity):
        """Record the prepared identity in Rust; return false for older extensions."""
        remember = getattr(self._owner, 'remember_preparation', None)
        if not callable(remember):
            return False
        remember(identity)
        return True

    def remember_preparation_result(self, identity, metadata):
        """Let capable Rust owners retain the full prepared result metadata."""
        remember = getattr(self._owner, 'remember_preparation_result', None)
        if not callable(remember):
            return False
        if type(metadata) is not dict:
            raise NativeBackendError('Rust resident preparation metadata must be an object')
        finalized = remember(identity, json.dumps(metadata))
        if finalized is not True:
            return False
        self._metadata_owned = True
        self._outcome = None
        self._terminal = None
        return True

    @property
    def can_cancel(self):
        return callable(getattr(self._owner, 'cancel', None))

    def cancel(self):
        """Forward cancellation to a capable Rust session owner."""
        if not self.can_cancel:
            return False
        try:
            self._owner.cancel()
        except RuntimeError as error:
            raise NativeBackendError(f'Rust resident cancellation failed: {error}') from error
        return True

    def can_finalize_preparation_result(self):
        """Whether this run has a Rust outcome and its owner exposes finalization."""
        return (self._outcome is not None and (self._deferred
                or callable(getattr(self._owner, 'remember_preparation_result', None))))

    @property
    def defers_publication(self):
        return self._deferred

    def publish_deferred_outcome(self, directory, identity=None, metadata=None):
        try:
            self._owner.publish_configured_outcome(
                Path(directory).resolve(), identity,
                None if metadata is None else json.dumps(metadata),
            )
        except (RuntimeError, ValueError, TypeError, OSError, OverflowError) as error:
            raise NativeBackendError(f'Rust resident publication failed: {error}') from error
        self._metadata_owned = True
        self._outcome = None
        self._terminal = None

    def submit(self, start, directory, *, timeout):
        self._terminal = None
        self._outcome = None
        self._last_reused = False
        try:
            directory = Path(directory).resolve()
            if self._deferred:
                wire = self._owner.run_configured_deferred(list(start), directory, timeout)
            elif self._configured:
                wire = self._owner.run_configured(list(start), directory, timeout)
            else:
                identity, launch, admitted_budget = self._legacy_launch
                args = (identity, launch, list(start), directory, timeout, '{}')
                if admitted_budget is not None:
                    args += (admitted_budget,)
                wire = self._owner.run(*args)
            result = json.loads(wire)
            metadata = result['metadata']
            persistent = metadata.get('persistent_session') if type(metadata) is dict else None
            reused = persistent.get('reused') if type(persistent) is dict else None
            sequence = persistent.get('request_count') if type(persistent) is dict else None
            expected_sequence = self.sequence + 1 if reused is True else 1
            elapsed = result['elapsed_seconds']
            native_seconds = metadata['native_seconds']
            records = metadata['terminal_records']
            width = result['effective_beam_width']
            path = result['path']
            valid_time = lambda n: type(n) in (int, float) and math.isfinite(n) and n >= 0
            if (type(metadata) is not dict or type(reused) is not bool
                    or type(sequence) is not int or sequence != expected_sequence
                    or not valid_time(elapsed)
                    or not valid_time(native_seconds) or type(records) is not int or records <= 0
                    or type(width) is not int or width <= 0
                    or (path is not None and (type(path) is not list
                        or any(type(move) is not int or not 0 <= move <= 0xffffffff for move in path)))):
                raise ValueError('invalid terminal result or request sequence')
            terminal = {name: metadata[name] for name in TERMINAL_FIELDS if name in metadata}
            if "mlp_host_binding" in metadata:
                terminal["mlp_host_binding"] = metadata["mlp_host_binding"]
            self._terminal = (directory, (None if path is None else tuple(path), width, terminal))
            self._outcome = (directory, result)
            self.sequence = sequence
            self._last_reused = reused
            return elapsed
        except (RuntimeError, ValueError, KeyError, TypeError, OverflowError) as error:
            raise NativeBackendError(f'Rust resident search failed: {error}') from error

    def take_terminal(self, directory):
        if self._terminal is None:
            raise NativeBackendError('Rust resident result is unavailable or already consumed')
        expected, terminal = self._terminal
        if Path(directory).resolve() != expected:
            raise NativeBackendError('Rust resident result belongs to a different directory')
        self._terminal = None
        return terminal

    def take_outcome(self, directory):
        """Return one full Rust-owned outcome for the matching run directory."""
        if not self._metadata_owned:
            return None
        if self._outcome is None:
            raise NativeBackendError('Rust resident outcome is unavailable or already consumed')
        expected, outcome = self._outcome
        if Path(directory).resolve() != expected:
            raise NativeBackendError('Rust resident outcome belongs to a different directory')
        self._outcome = None
        self._terminal = None
        return outcome

    def close(self):
        self._terminal = None
        self._outcome = None
        self._metadata_owned = False
        self._owner.close()

