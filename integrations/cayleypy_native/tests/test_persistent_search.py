import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from multigpubeamsearch.persistent import NativeSession, current_session


def test_context_restores_and_closes():
    session = NativeSession()
    assert current_session() is None
    with session:
        assert current_session() is session
        with pytest.raises(RuntimeError, match='nested'):
            with NativeSession():
                pass
    assert current_session() is None
    assert session.closed
    session.close()
    with pytest.raises(RuntimeError, match='closed'):
        with session:
            pass


def test_explicit_notebook_call_preserves_session_and_restores_context(monkeypatch):
    from multigpubeamsearch import dispatch
    seen=[]
    def search(graph,**kwargs):
        seen.append(current_session())
        return graph
    monkeypatch.setattr(dispatch,'beam_search',search)
    session=NativeSession()
    assert session.beam_search('a')=='a'
    assert session.beam_search('b')=='b'
    assert seen==[session,session] and current_session() is None and not session.closed
    session.close()


def test_forked_owner_cannot_close_parent_workers(monkeypatch):
    import multigpubeamsearch.persistent as module
    session=NativeSession()
    monkeypatch.setattr(module.os,'getpid',lambda:session._owner_pid+1)
    with pytest.raises(RuntimeError,match='Python processes'):
        session.close()
    assert not session.closed


@pytest.mark.parametrize('state', ['closed', 'forked'])
def test_closed_or_forked_session_cannot_launch(monkeypatch, tmp_path, state):
    import multigpubeamsearch.persistent as module
    session = NativeSession()
    if state == 'closed':
        session.close()
    else:
        monkeypatch.setattr(module.os, 'getpid', lambda: session._owner_pid + 1)
    with pytest.raises(RuntimeError, match='closed' if state == 'closed' else 'Python processes'):
        session.launch(['unused'], contract=None, run_dir=tmp_path, env={}, world=1, timeout=1)


def test_transport_reuses_pids_and_isolates_logs(tmp_path):
    from multigpubeamsearch.resident_transport import ResidentWorkers
    script = tmp_path / 'worker.py'
    script.write_text('''import json,os,time
from pathlib import Path
root=Path(os.environ['BEAM_SESSION_DIR']); rank=int(os.environ['RANK']); seq=0
while not (root/'stop').exists():
 p=root/f'request-{seq}.json'
 if not p.exists(): time.sleep(.01);continue
 row=json.loads(p.read_text());out=Path(row['run_dir'])
 (out/f'resident-rank-{rank}.log').write_text(str(row['start']))
 done=root/f'done-{seq}-{rank}.json';tmp=done.with_suffix('.tmp')
 tmp.write_text(json.dumps({'sequence':seq,'rank':rank}));tmp.replace(done)
 seq+=1
''')
    import os
    workers = ResidentWorkers([sys.executable, str(script)], world=2,
        directory=tmp_path/'session', cwd=tmp_path, env=os.environ)
    try:
        for seq in range(2):
            run = tmp_path / str(seq);run.mkdir()
            workers.submit([seq], run, timeout=5)
            assert (run/'native.log').read_text().count(str([seq])) == 2
            if seq == 0:pids = workers.pids
            else:assert workers.pids == pids
    finally:workers.close()
    assert all(p.poll() is not None for p in workers.processes)


def _legacy_rust_workers(monkeypatch, owner, directory):
    from multigpubeamsearch import rust_resident

    runtime = SimpleNamespace(SearchSession=lambda: owner)
    monkeypatch.setattr(rust_resident, "_resident_launch", lambda *args, **kwargs: (
        runtime, "{}", "{}", False,
    ))
    return rust_resident.RustResidentWorkers(
        [], contract=None, model=None, options=None, max_steps=1,
        devices=(0,), runtime=None, run_dir=directory, env={}, world=1,
    )


def test_rust_resident_transfers_one_verified_result_per_matching_job(tmp_path, monkeypatch):
    import json
    from multigpubeamsearch.errors import NativeBackendError

    class Owner:
        def __init__(self):
            self.count = 0
        def run(self, *args):
            self.count += 1
            return json.dumps(dict(path=[1], effective_beam_width=64, elapsed_seconds=.2,
                metadata=dict(native_seconds=.1, terminal_records=1, observed_parent_batch=32,
                              observed_inference_rows=None, observed_stream3_batch_candidates=None,
                              persistent_session=dict(reused=self.count > 1,
                                                      request_count=self.count))))
        def close(self):pass

    worker = _legacy_rust_workers(monkeypatch, Owner(), tmp_path)
    first, second = tmp_path / 'first', tmp_path / 'second'
    first.mkdir(); second.mkdir()
    assert worker.submit((1, 0), first, timeout=5) == .2
    with pytest.raises(NativeBackendError, match='directory'):
        worker.take_terminal(second)
    path, width, metadata = worker.take_terminal(first)
    assert path == (1,) and width == 64 and metadata['native_seconds'] == .1
    assert metadata['observed_parent_batch'] == 32 and metadata['terminal_records'] == 1
    assert 'persistent_session' not in metadata
    with pytest.raises(NativeBackendError, match='result'):
        worker.take_terminal(first)
    assert worker.submit((1, 0), second, timeout=5) == .2 and worker.sequence == 2
    assert worker.take_terminal(second)[0] == (1,)


def test_rust_session_uses_worker_result_without_reparsing_log(tmp_path, monkeypatch):
    from multigpubeamsearch import backend
    from multigpubeamsearch.errors import NativeBackendError

    class Worker:
        def take_terminal(self, directory):
            assert directory == tmp_path
            return (1,), 64, {'native_seconds': .1, 'terminal_records': 1}
        def close(self):pass

    monkeypatch.setattr(backend, 'parse_terminal', lambda *a, **k: pytest.fail('duplicate log read'))
    session = NativeSession(engine='rust')
    session._workers = Worker()
    assert session.terminal_result(tmp_path / 'native.log', None, max_steps=3) == (
        (1,), 64, {'native_seconds': .1, 'terminal_records': 1})
    session.close()
    with pytest.raises(NativeBackendError, match='workers'):
        session.terminal_result(tmp_path / 'native.log', None, max_steps=3)


@pytest.mark.parametrize('failure', ['owner', 'sequence', 'invalid_path', 'nan_time'])
def test_rust_resident_rejects_failure_without_exposing_an_earlier_result(tmp_path, monkeypatch, failure):
    import json
    from multigpubeamsearch.errors import NativeBackendError

    class Owner:
        count = 0
        def run(self, *args):
            self.count += 1
            if self.count == 2 and failure == 'owner':
                raise RuntimeError('injected worker failure')
            result = dict(path=[1], effective_beam_width=64, elapsed_seconds=.2,
                          metadata=dict(native_seconds=.1, terminal_records=1,
                                        persistent_session=dict(reused=self.count > 1,
                                                                request_count=self.count)))
            if self.count == 2:
                if failure == 'sequence': result['metadata']['persistent_session']['request_count'] = 1
                if failure == 'invalid_path': result['path'] = [True]
                if failure == 'nan_time': result['elapsed_seconds'] = float('nan')
            return json.dumps(result)
        def close(self): pass

    worker = _legacy_rust_workers(monkeypatch, Owner(), tmp_path)
    worker.submit((1, 0), tmp_path, timeout=5)
    with pytest.raises(NativeBackendError):
        worker.submit((1, 0), tmp_path, timeout=5)
    assert worker.sequence == 1
    with pytest.raises(NativeBackendError, match='result'):
        worker.take_terminal(tmp_path)


def test_worker_failure_closes_whole_group(tmp_path):
    from multigpubeamsearch.resident_transport import ResidentWorkers
    from multigpubeamsearch.errors import NativeBackendError
    import os
    workers = ResidentWorkers([sys.executable, '-c', 'raise SystemExit(7)'],world=2,
        directory=tmp_path/'session',cwd=tmp_path,env=os.environ)
    with pytest.raises(NativeBackendError):
        workers.submit([0],tmp_path,timeout=5)
    assert all(p.poll() is not None for p in workers.processes)


@pytest.mark.parametrize("world", [1, 2])
def test_backend_reuses_only_compatible_resources_and_replays(tmp_path, monkeypatch, world):
    from dataclasses import replace
    from types import SimpleNamespace
    from multigpubeamsearch import models
    from multigpubeamsearch.options import NativeOptions, NativeOutcome
    from multigpubeamsearch.errors import NativeBackendError
    monkeypatch.setattr(models, 'verify_prepared_model', lambda *args: None)
    allocations=[]
    class Workers:
        pids=[123]
        sequence=1
        closed=False
        invalid=False
        def close(self):self.closed=True
        def submit(self,start,directory,timeout):
            self.sequence+=1
            (Path(directory)/'native.log').write_text(
                'GLOBAL_BEAM_WIDTH_EFFECTIVE=64\n'
                'puzzle_solved=1 puzzle_id=0 seconds=0.1 solution_length=1 solution=m1\n')
            return .1
    session=NativeSession()
    def execute(*args,**kwargs):
        worker=Workers();allocations.append(worker);session._workers=worker
        return NativeOutcome((1,),.1,64,tmp_path,dict(requested_beam_width=64,profile={},terminal_records=1))
    contract=SimpleNamespace(graph_hash='g',start=(1,0),move_count=2,replay=lambda path:tuple(path)==(1,))
    model=SimpleNamespace(artifact_hash='m',backend='mlp')
    runtime=SimpleNamespace(build_metadata={'binary_sha256':'a'})
    args=(execute,contract,model,NativeOptions(),64,4,tmp_path,tuple(range(world)))
    with session:
        first=session.run(*args,runtime=runtime)
        second=session.run(*args,runtime=runtime)
        assert len(allocations)==1 and second.metadata['persistent_session']['reused']
        changed_args = (*args[:3], replace(args[3], experimental_index_sort=True), *args[4:])
        switched = session.run(*changed_args, runtime=runtime)
        assert len(allocations) == 2 and allocations[0].closed
        assert not switched.metadata['persistent_session']['reused']
        model.artifact_hash='changed'
        session.run(*changed_args,runtime=runtime)
        assert len(allocations)==3 and allocations[1].closed
        contract.replay=lambda path:False
        with pytest.raises(NativeBackendError,match='replay'):
            session.run(*changed_args,runtime=runtime)
        assert allocations[-1].closed


@pytest.mark.parametrize('engine', ['python', 'rust'])
@pytest.mark.parametrize('executor', ['cutlass', 'libtorch'])
def test_session_restarts_when_entering_or_leaving_bound_snapshot_mode(tmp_path, monkeypatch, engine, executor):
    from types import SimpleNamespace
    from multigpubeamsearch import models
    from multigpubeamsearch.options import NativeOptions, NativeOutcome

    monkeypatch.setattr(models, 'verify_prepared_model', lambda *args: None)
    session = NativeSession(engine=engine, experimental_reuse_model_snapshot=True)
    allocations = []
    class Workers:
        pids = [101, 102]
        sequence = 1
        closed = False
        def close(self): self.closed = True
        def submit(self, start, directory, timeout):
            self.sequence += 1
            (Path(directory)/'native.log').write_text(
                'GLOBAL_BEAM_WIDTH_EFFECTIVE=64\n'
                'puzzle_solved=1 puzzle_id=0 seconds=0.1 solution_length=1 solution=m1\n')
            return .1
        def take_terminal(self, directory):
            return (1,), 64, dict(native_seconds=.1, terminal_records=1,
                                  observed_parent_batch=None, observed_inference_rows=None,
                                  observed_stream3_batch_candidates=None)

    def execute(*args, **kwargs):
        worker = Workers()
        allocations.append(worker)
        session._workers = worker
        metadata = dict(requested_beam_width=64, profile={}, terminal_records=1,
                        observed_parent_batch_by_rank_values=[32, 64])
        if session.model_snapshot_cache.last is not None and executor == 'cutlass':
            metadata['mlp_host_binding'] = {'artifact_hash': 'b'*64, 'ranks': 2}
        return NativeOutcome((1,), .1, 64, args[5], metadata)

    contract = SimpleNamespace(graph_hash='a'*64, start=(1, 0), move_count=2,
                               replay=lambda path: tuple(path) == (1,))
    model = SimpleNamespace(artifact_hash='b'*64, backend='mlp', artifact_sizes=())
    session.model_snapshot_cache._entry = ((str(tmp_path), contract.graph_hash, model.backend,
                                            model.artifact_hash, model.artifact_sizes), tmp_path)
    session.model_snapshot_cache._active = model
    runtime = SimpleNamespace(build_metadata={'binary_sha256': 'c'*64, 'inference_backend': executor})
    options = NativeOptions()
    with session:
        outputs = []
        for index, snapshot in enumerate((None, {'reused': False}, {'reused': False}, None)):
            session.model_snapshot_cache.last = snapshot
            directory = tmp_path/str(index)
            directory.mkdir()
            outputs.append(session.run(execute, contract, model, options, 64, 4, directory, (0, 1),
                                       runtime=runtime))
            if index == 1:
                if executor == 'cutlass':
                    assert len(allocations) == 2 and allocations[0].closed
                    assert outputs[-1].metadata['mlp_host_binding']['ranks'] == 2
                else:
                    assert len(allocations) == 1 and outputs[-1].metadata['persistent_session']['reused']
            if index == 2:
                assert len(allocations) == (2 if executor == 'cutlass' else 1)
                assert outputs[-1].metadata['persistent_session']['reused']
                assert 'observed_parent_batch_by_rank_values' not in outputs[-1].metadata
        if executor == 'cutlass':
            assert len(allocations) == 3 and allocations[1].closed
        else:
            assert len(allocations) == 1 and not allocations[0].closed


def test_loader_failure_preserves_diagnostic_before_starting_workers(tmp_path, monkeypatch):
    import subprocess
    from multigpubeamsearch.errors import NativeBackendError
    monkeypatch.setattr(subprocess, 'run', lambda *a, **k: subprocess.CompletedProcess(
        a[0], 127, '', 'error while loading shared libraries: libcudart.so.12'))
    with NativeSession() as session:
        with pytest.raises(NativeBackendError, match='exit 127.*libcudart'):
            session.launch(['runner'], contract=None, run_dir=tmp_path, env={}, world=2, timeout=30)
        assert session._workers is None


def test_direct_launch_failure_releases_only_its_new_worker_group(tmp_path, monkeypatch):
    import subprocess
    from types import SimpleNamespace
    from multigpubeamsearch.errors import NativeBackendError
    from multigpubeamsearch import resident_transport

    monkeypatch.setattr(subprocess, 'run', lambda *a, **k: subprocess.CompletedProcess(
        a[0], 0, '{"protocol":"resident-search-v1"}', ''))
    workers = []
    class Workers:
        closed = False
        def __init__(self, *args, **kwargs):workers.append(self)
        def submit(self, *args, **kwargs):return .01
        def close(self):self.closed = True
    monkeypatch.setattr(resident_transport, 'ResidentWorkers', Workers)
    with NativeSession() as session:
        with pytest.raises(AttributeError):
            session.launch(['runner'], contract=None, run_dir=tmp_path, env={}, world=1, timeout=1)
        assert workers[0].closed and session._workers is None
        assert session.launch(['runner'], contract=SimpleNamespace(start=(1,)), run_dir=tmp_path,
                              env={}, world=1, timeout=1) == .01
        with pytest.raises(NativeBackendError, match='already exist'):
            session.launch(['runner'], contract=SimpleNamespace(start=(1,)), run_dir=tmp_path,
                           env={}, world=1, timeout=1)
        assert session._workers is workers[1] and not workers[1].closed
    assert workers[1].closed


def test_timeout_terminates_workers(tmp_path):
    from multigpubeamsearch.resident_transport import ResidentWorkers
    from multigpubeamsearch.errors import NativeBackendError
    import os
    workers=ResidentWorkers([sys.executable,'-c','import time;time.sleep(60)'],world=1,
        directory=tmp_path/'session',cwd=tmp_path,env=os.environ)
    with pytest.raises(NativeBackendError,match='timed out'):
        workers.submit([0],tmp_path,timeout=.05)
    assert all(p.poll() is not None for p in workers.processes)


def test_activation_preserves_notebook_lifetime_and_restores_after_error():
    session=NativeSession()
    for _ in range(2):
        with session.activate():
            assert current_session() is session
        assert current_session() is None and not session.closed
    with pytest.raises(ValueError):
        with session.activate():
            raise ValueError('caller failure')
    assert current_session() is None and not session.closed
    with session.activate():
        with pytest.raises(RuntimeError,match='nested'):
            with NativeSession().activate():pass
        assert current_session() is session
    session.close()
    with pytest.raises(RuntimeError,match='closed'):
        with session.activate():pass


def test_run_rechecks_closed_after_acquiring_lock(tmp_path):
    session = NativeSession()
    class CloseBeforeAcquire:
        def acquire(self, blocking):
            session.closed = True
            return True
        def release(self):
            pass
    session._lock = CloseBeforeAcquire()
    with pytest.raises(RuntimeError, match='closed'):
        session.run(lambda *a, **k: None, None, None, None, 1, 1, tmp_path, (0,))


def test_public_scope_rejects_a_direct_run_already_in_progress(tmp_path, monkeypatch):
    import threading
    from types import SimpleNamespace
    from multigpubeamsearch import models
    from multigpubeamsearch.options import NativeOptions, NativeOutcome

    monkeypatch.setattr(models, 'verify_prepared_model', lambda *args: None)
    session = NativeSession()
    entered, resume = threading.Event(), threading.Event()
    errors = []
    class Workers:
        pids = [123]
        sequence = 1
        def close(self):pass
    def execute(*args, **kwargs):
        entered.set()
        assert resume.wait(timeout=10)
        session._workers = Workers()
        return NativeOutcome(None, .01, 1, tmp_path,
                             {'requested_beam_width': 1, 'profile': {}, 'terminal_records': 1})
    def work():
        try:
            session.run(execute, SimpleNamespace(graph_hash='graph'),
                        SimpleNamespace(artifact_hash='model', backend='mlp'),
                        NativeOptions(), 1, 1, tmp_path, (0,))
        except BaseException as error:
            errors.append(error)
    thread = threading.Thread(target=work)
    thread.start()
    try:
        assert entered.wait(timeout=10)
        with pytest.raises(RuntimeError, match='concurrent native session searches'):
            with session.search_scope():
                pass
        with pytest.raises(RuntimeError, match='concurrent native session searches'):
            session.launch(['unused'], contract=None, run_dir=tmp_path, env={}, world=1, timeout=1)
    finally:
        resume.set()
        thread.join(timeout=10)
        session.close()
    assert not thread.is_alive() and not errors


def test_pending_contender_does_not_interrupt_running_launch(tmp_path, monkeypatch):
    import threading
    from types import SimpleNamespace
    from multigpubeamsearch import models
    from multigpubeamsearch.options import NativeOptions, NativeOutcome

    monkeypatch.setattr(models, 'verify_prepared_model', lambda *args: None)
    session = NativeSession()
    started, contender_has_lock, launch_done, release_contender, release_run = [threading.Event() for _ in range(5)]
    errors = []
    class PausedLock:
        def __init__(self):self.inner = threading.Lock()
        def acquire(self, blocking):
            result = self.inner.acquire(blocking=blocking)
            if result and threading.current_thread().name == 'contender':
                contender_has_lock.set()
                assert release_contender.wait(timeout=10)
            return result
        def release(self):self.inner.release()
        def locked(self):return self.inner.locked()
    session._operation_lock = PausedLock()
    monkeypatch.setattr(session, '_launch', lambda *args, **kwargs: .01)
    def execute(*args, **kwargs):
        started.set()
        assert contender_has_lock.wait(timeout=10)
        session.launch(['runner'], contract=None, run_dir=tmp_path, env={}, world=1, timeout=1)
        launch_done.set()
        assert release_run.wait(timeout=10)
        return NativeOutcome(None, .01, 1, tmp_path,
                             {'requested_beam_width': 1, 'profile': {}, 'terminal_records': 1})
    def work():
        try:
            session.run(execute, SimpleNamespace(graph_hash='graph'),
                        SimpleNamespace(artifact_hash='model', backend='mlp'),
                        NativeOptions(), 1, 1, tmp_path, (0,))
        except BaseException as error:errors.append(error)
    def contend():
        try:
            with session.search_scope():pass
        except RuntimeError as error:errors.append(error)
    worker = threading.Thread(target=work)
    contender = threading.Thread(target=contend, name='contender')
    worker.start()
    try:
        assert started.wait(timeout=10)
        contender.start()
        assert launch_done.wait(timeout=5)
    finally:
        release_contender.set()
        contender.join(timeout=10)
        release_run.set()
        worker.join(timeout=10)
        session.close()
    assert not worker.is_alive() and not contender.is_alive()
    assert len(errors) == 1 and 'concurrent native session searches' in str(errors[0])
