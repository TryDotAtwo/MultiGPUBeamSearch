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
)


def _terminal_extension():
    from .rust_control import extension
    module = extension()
    if (not hasattr(module, 'SearchSession')
            or getattr(module, 'SEARCH_TERMINAL_RESULT_VERSION', None) != 1):
        raise NativeUnavailable('the matching Rust runtime lacks terminal-result v1; rebuild the PyO3 module')
    return module


def compact_history_supported(runtime, options, *, contract=None, model=None, run_dir=None):
    """Prepare the actual resident image before memory planning, once per launch.

    A worker-only capability is insufficient. Its native ABI query resolves both
    registration symbols in the library the rank processes will load.
    """
    from .native_library import ensure_native_library
    from .persistent import current_session

    if (runtime is None or options is None or contract is None or model is None or run_dir is None
            or getattr(options, 'runner_path', None) is not None
            or not getattr(runtime, 'runner', None) or not getattr(runtime, 'architectures', None)
            or not getattr(runtime, 'build_metadata', None)):
        return False
    session = current_session()
    pending = getattr(session, '_pending', None)
    if not isinstance(pending, dict) or getattr(session, '_engine', None) != 'rust':
        return False
    prepared = pending.get('native_history_image')
    if prepared is None:
        # Do not build a library for an extension unable to consume the result.
        _terminal_extension()
        previous = getattr(getattr(session, '_workers', None), '_native_inspection', None)
        reuse = {} if previous is None else {'_previous_inspection': previous}
        library, receipt = ensure_native_library(
            contract, model, options, runtime.architectures, run_dir, runtime.runner,
            runtime.build_metadata, **reuse)
        prepared = runtime, Path(run_dir).resolve(), library, receipt
        pending['native_history_image'] = prepared
    previous_runtime, directory, _, receipt = prepared
    if previous_runtime is not runtime or directory != Path(run_dir).resolve():
        raise NativeBackendError('resident history preparation changed within one search')
    abi = receipt.get('history_callback_abi')
    return type(abi) is int and abi == 2


def _launch_library(contract, model, options, runtime, run_dir, worker):
    from .build import file_sha256
    from .native_library import ensure_native_library
    from .persistent import current_session

    pending = getattr(current_session(), '_pending', None)
    prepared = pending.get('native_history_image') if isinstance(pending, dict) else None
    if prepared is None:
        return ensure_native_library(contract, model, options, runtime.architectures,
                                     run_dir, runtime.runner, runtime.build_metadata)
    previous_runtime, directory, library, receipt = prepared
    spec = receipt['specification']
    # Calibration may take minutes. Rebind the actual executable bytes before
    # launching. A changed pair cannot silently use the earlier memory plan.
    if (previous_runtime is not runtime or directory != Path(run_dir).resolve()
            or runtime.build_metadata.get('binary_sha256') != spec['runner_sha256']
            or not library.is_file() or file_sha256(library) != receipt['library_sha256']
            or not worker.is_file() or file_sha256(worker) != spec['worker_sha256']):
        raise NativeBackendError('native image changed after resident history planning')
    return library, receipt


class RustResidentWorkers:
    """Submit whole searches; CUDA and the rank group live outside Python."""

    def __init__(self, command, *, contract, model, options, max_steps, devices,
                 runtime, run_dir, env, world, session_identity=None):
        self._owner = None
        self.sequence = 0
        self._terminal = None
        self._outcome = None
        self._metadata_owned = False
        self._last_reused = False
        self._identity = None
        self._launch = None
        self.configure(command, contract=contract, model=model, options=options,
            max_steps=max_steps, devices=devices, runtime=runtime, run_dir=run_dir,
            env=env, world=world, session_identity=session_identity)

    def configure(self, command, *, contract, model, options, max_steps, devices,
                  runtime, run_dir, env, world, session_identity=None):
        if runtime is None or len(command) != 4 or world != len(devices):
            raise NativeBackendError("Rust resident launch has incomplete prepared inputs")
        from .options import _CUDA_FLAGS
        from .rust_control import build_session_identity, options_descriptor, worker_executable

        module = _terminal_extension()
        worker = worker_executable()
        library, receipt = _launch_library(contract, model, options, runtime, run_dir, worker)
        self._native_inspection = receipt if 'history_callback_abi' in receipt else None
        build = dict(runtime.build_metadata, native_library_sha256=receipt['library_sha256'],
                     rust_worker_sha256=receipt['specification']['worker_sha256'], abi_version=1)
        identity_options = options_descriptor(options)
        # Track the admitted mode even when memory pressure or a timed trial
        # changed it after the requested options were parsed.
        for flag in (*_CUDA_FLAGS, 'compact_history', 'direct_history'):
            key = 'BEAM_' + flag.upper()
            if key in env:
                identity_options[key] = env[key]
        for key in ('BEAM_SOLVED_NEIGHBORHOOD_RADIUS', 'BEAM_SOLVED_NEIGHBORHOOD_MAX_ENTRIES',
                    'BEAM_STREAM2_SUFFIX_RADIUS', 'BEAM_STREAM2_SUFFIX_BACKEND',
                    'BEAM_AUTO_GOAL', 'BEAM_CANONICAL_GOAL_SUFFIX'):
            if key in env:
                identity_options[key] = env[key]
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
            beam_width=int(command[3]),
            max_steps=max_steps,
            runtime_build=build,
            options=identity_options,
            cuda_visible_devices=cuda_visible_devices,
            cuda_device_order=cuda_device_order,
        )
        if identity_json is None:
            identity = dict(graph=dict(center=contract.center, generators=contract.generators),
                graph_hash=contract.graph_hash, model_artifact_hash=model.artifact_hash,
                model_backend=model.backend, devices=list(devices), beam_width=int(command[3]),
                max_steps=max_steps, runtime_build=build, options=identity_options,
                cuda_visible_devices=cuda_visible_devices, cuda_device_order=cuda_device_order)
            identity_json = json.dumps(identity)
        launch = dict(command=[str(worker), *map(str, command[1:])],
            protocol_command=[str(worker), '--resident-protocol-info'],
            environment=dict(env, BEAM_NATIVE_LIBRARY=str(library)), cwd=str(Path(run_dir).resolve()))
        owner = self._owner if self._owner is not None else module.SearchSession()
        self._owner = owner
        self._identity = identity_json
        self._launch = json.dumps(launch)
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

    def cancel(self):
        """Forward cancellation to a capable Rust session owner."""
        cancel = getattr(self._owner, 'cancel', None)
        if not callable(cancel):
            return False
        try:
            cancel()
        except RuntimeError as error:
            raise NativeBackendError(f'Rust resident cancellation failed: {error}') from error
        return True

    def can_finalize_preparation_result(self):
        """Whether this run has a Rust outcome and its owner exposes finalization."""
        return (self._outcome is not None
                and callable(getattr(self._owner, 'remember_preparation_result', None)))

    def submit(self, start, directory, *, timeout):
        self._terminal = None
        self._outcome = None
        self._last_reused = False
        try:
            result = json.loads(self._owner.run(self._identity, self._launch, list(start),
                                                Path(directory), timeout, '{}'))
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
            self._terminal = (Path(directory).resolve(),
                              (None if path is None else tuple(path), width, terminal))
            self._outcome = (Path(directory).resolve(), result)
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

    @property
    def close_grace_seconds(self):
        # A legacy owner without a shutdown quote remains reusable.
        return getattr(self._owner, 'close_grace_seconds', None)

    def close(self):
        self._terminal = None
        self._outcome = None
        self._metadata_owned = False
        self._owner.close()

