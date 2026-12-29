import pytest
from multigpubeamsearch.runtime_report import observed_depths


def test_only_full_complete_cohort_and_slowest_rank():
    text='[rank 0 stdout.log]\nruntime_depth_start=1 frontier_size=512\nruntime_depth_done=1 depth_sec=2\n[rank 1 stdout.log]\nruntime_depth_start=1 frontier_size=512\nruntime_depth_done=1 depth_sec=3\n'
    rows=observed_depths(text,2,1024,.001)
    assert rows[0]['full_step_seconds']==3
    assert rows[0]['stream1_reference_seconds']==1.024
    assert 'not matched' in rows[0]['measurement_scope']
    assert not observed_depths(text,3,1024,.001)
    assert not observed_depths(text,2,2048,.001)


def test_duplicate_completion_rejected():
    with pytest.raises(ValueError,match='duplicate'):
        observed_depths('runtime_depth_done=0 depth_sec=1\nruntime_depth_done=0 depth_sec=1',1,1024,.001)


def test_resident_exposure_follows_each_accepted_start(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS
    from multigpubeamsearch import models
    from multigpubeamsearch.errors import NativeBackendError
    from multigpubeamsearch.forward_work import SearchExposure, WorkHistory, workload
    from multigpubeamsearch.options import NativeOptions, NativeOutcome
    from multigpubeamsearch.persistent import NativeSession

    options = NativeOptions(cache_dir=tmp_path)
    graph = NS(start=(0, 1), graph_hash="graph", move_count=2)
    model = NS(artifact_hash="weights", backend="ensemble")
    runtime = NS(build_metadata={})
    env = dict(BEAM_B_MICRO="1", BEAM_ENSEMBLE_INFERENCE_MICRO="1")
    work = workload(graph, model, runtime, options, (0, 1), 2, 2, env)
    grouped = dict(env, BEAM_B_MICRO="2")
    assert work == workload(graph, model, runtime, options, (0, 1), 2, 2, grouped)
    assert work != workload(graph, model, runtime, options, (0, 1), 2, 2,
                            dict(env, BEAM_STREAM1_FOLDED_PROFILE="1:01"))
    tracker = SearchExposure(work, 2, 1, .01)
    session = NativeSession(engine="python")
    monkeypatch.setattr(models, 'verify_prepared_model', lambda *args: None)

    class Workers:
        pids = [1, 2]
        sequence = 1

        def submit(self, start, directory, **kwargs):
            self.sequence += 1
            timing = ["[rank 0 stderr.log]", "runtime_depth_done=0 depth_sec=17"]
            for rank in self.pids:
                n = int(rank == 1) if start[0] else 1
                timing += [f"[rank {rank-1}]",
                           f"runtime_depth_start=0 frontier_size={int(rank == 1)}",
                           "runtime_depth_done=0 depth_sec=0.1",
                           f"runtime_depth_start=1 frontier_size={n}",
                           f"runtime_depth_done=1 depth_sec={rank+1}"]
            (directory/"native.log").write_text("\n".join(timing))
            return 3.

        def close(self):
            pass

    def execute(*args, **kwargs):
        session._workers = Workers()
        session.stage_exposure(tracker, [dict(full_step_seconds=1.)], True, .4)
        capacity = dict(effective_beam=2, first_observed_layer={"depth":1},
                        full_step_source="live_search", full_step_verified=True)
        return NativeOutcome(None, 1., 2, tmp_path, dict(
            profile=dict(maximum_beam=capacity), terminal_records=2))

    def search():
        return session.run(execute, graph, model, options, 2, 2, tmp_path, (0, 1), runtime=runtime)

    records = 2
    monkeypatch.setattr(session, "terminal_result",
                        lambda *a, **k: (None, 2, dict(terminal_records=records)))
    with session:
        search()
        warm = search().metadata["profile"]
        assert warm["observed_saturated_depths"][0]["full_step_seconds"] == 3.
        assert work.read() == WorkHistory(2, 2, 2)
        assert work.observed_cost() == dict(full_step_seconds=2., admission_seconds=.4)
        graph.start = (1, 0)
        changed = search().metadata["profile"]["maximum_beam"]
        assert not changed["full_step_verified"] and "first_observed_layer" not in changed
        other = workload(graph, model, runtime, options, (0, 1), 2, 2, env)
        assert other.read() == WorkHistory(1, 0, 0)
        records = 1
        with pytest.raises(NativeBackendError, match="terminal record count"):
            search()
        assert other.read() == WorkHistory(1, 0, 0)
        assert work.read() == WorkHistory(2, 2, 2)
