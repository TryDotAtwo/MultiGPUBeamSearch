from multigpubeamsearch import calibration_session as module


def test_all_ranks_start_before_readiness_and_requests(monkeypatch, tmp_path):
    events = []

    class Session:
        def __init__(self, command, *args, **kwargs):
            self.rank = int(command[4])
            self.ready = False
            events.append(('start', self.rank))

        def receive(self, deadline):
            if not self.ready:
                assert len([e for e in events if e[0] == 'start']) == 8
                self.ready = True
                events.append(('ready', self.rank))
                return {'ready': True, 'device': self.rank}
            return {'batch': 256, 'parents': 8192, 'device': self.rank,
                    'correctness_passed': True, 'numeric_error': 0, 'seconds': [1.] * 7}

        def send(self, batch, parents):
            assert len([e for e in events if e[0] == 'ready']) == 8
            events.append(('send', self.rank))

        def close(self):
            events.append(('close', self.rank))

    monkeypatch.setattr(module, 'InferenceSession', Session)
    pool = module.EnsembleProbePool('helper', 'inputs', 8192, 8192, 8, {}, tmp_path, 999)
    rows, failures = pool.measure(256, 8192, 999)
    assert len(rows) == 8 and not failures and pool.starts == 8
    pool.close()


def test_readiness_failure_closes_every_started_rank(monkeypatch, tmp_path):
    import pytest
    closed = []

    class Session:
        def __init__(self, command, *args, **kwargs):
            self.rank = int(command[4])

        def receive(self, deadline):
            return {'ready': False, 'device': self.rank}

        def send(self, *args):
            pytest.fail('request sent before readiness')

        def close(self):
            closed.append(self.rank)

    monkeypatch.setattr(module, 'InferenceSession', Session)
    pool = module.EnsembleProbePool('helper', 'inputs', 8192, 8192, 8, {}, tmp_path, 999)
    with pytest.raises(RuntimeError, match='readiness'):
        pool.measure(256, 8192, 999)
    assert sorted(closed) == list(range(8)) and not pool.sessions


def test_failed_pool_is_not_a_rejected_batch(monkeypatch, tmp_path):
    from types import SimpleNamespace
    workspaces=[]
    sent=[]

    class Session:
        def __init__(self, command, env, log, *, deadline):
            self.capacity=int(command[2])
            self.rank=int(command[4])
            self.log=SimpleNamespace(name=str(log))
            self.request=None
            workspaces.append((self.capacity,self.rank))
            log.write_text('CUDA out of memory' if self.capacity>8 and self.rank==1 else '')

        def receive(self, deadline):
            if self.capacity>8 and self.rank==1:
                raise RuntimeError('helper exited')
            if self.request is None:
                return dict(ready=True,device=self.rank)
            batch,parents=self.request
            self.request=None
            return dict(batch=batch,parents=parents,device=self.rank,
                        correctness_passed=True,numeric_error=0,seconds=[1.]*7)

        def send(self, batch, parents):
            assert batch<=self.capacity
            self.request=batch,parents
            sent.append((batch,self.rank))

        def close(self):
            pass

    monkeypatch.setattr(module,'InferenceSession',Session)
    pool=module.EnsembleProbePool('helper','inputs',32,64,2,{},tmp_path,999)
    rows,failed=pool.measure(4,64,999)
    assert not failed and len(rows)==2 and pool.workspace_limited
    assert sent==[(4,0),(4,1)]
    rows,failed=pool.measure(16,64,999)
    assert not rows and failed and not pool.sessions
    assert pool.capacity==32
    rows,failed=pool.measure(8,64,999)
    assert not failed and len(rows)==2
    assert [size for size,rank in workspaces if rank==0]==[32,4,16,8]
    assert sent==[(4,0),(4,1),(8,0),(8,1)]
    pool.close()


def test_lifting_pressure_invalidates_a_limited_sweep_even_with_an_older_wheel(monkeypatch):
    from multigpubeamsearch import autotune, rust_control
    limited=dict(capacity_limited_search=True,initial_free_memory_mib={'gpu':8000})
    monkeypatch.setattr(autotune,'free_memory_snapshot',lambda _: {'gpu':8001})
    monkeypatch.setattr(rust_control,'inference_capacity_cache_reusable',lambda *a: True)
    assert not autotune.capacity_cache_reusable(limited,{})
    assert autotune.capacity_cache_reusable(dict(limited,capacity_limited_search=False),{})
