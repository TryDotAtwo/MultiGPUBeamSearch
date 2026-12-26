from multigpubeamsearch.profile_heuristics import narrow, full_challengers
from multigpubeamsearch.profile_heuristics import job_counts


BASE = dict(BEAM_B_MICRO='256', BEAM_ENSEMBLE_INFERENCE_MICRO='256',
            BEAM_STREAM4_BATCH_CANDIDATES='8192')


def test_proposals_are_independent_of_labels_quota_and_pressure_boundary():
    changes = [1024, 2048, 4096, 5120, 6144, 16384, 32768]
    def proposals(reverse, ratio):
        values = changes[::-1] if reverse else changes
        rows = [('outer-'+str(i) if reverse else 'lanes-'+str(i),
                 dict(BASE, BEAM_STREAM4_BATCH_CANDIDATES=str(v))) for i,v in enumerate(values)]
        rows.extend([("duplicate", dict(rows[0][1])), ("same", dict(BASE))])
        chosen, trace = narrow(rows, BASE, dict(inference_seconds=1.,
            downstream_service_work_seconds=ratio))
        assert full_challengers(trace)==len(changes) and len(trace["omitted"])==2
        return {int(env['BEAM_STREAM4_BATCH_CANDIDATES']) for _,env in chosen}
    assert proposals(False,.049999)==proposals(True,.050001)==set(changes)


def test_pressure_is_diagnostic_only():
    for item in ({},dict(inference_seconds=float('nan'),downstream_service_work_seconds=.1)):
        rows=[('late',dict(BASE, BEAM_B_MICRO='512'))]
        selected,trace=narrow(rows,BASE,item)
        assert selected == rows and trace['isolated_downstream_to_inference'] is None


def test_jobs_distinguish_outer_dispatch_from_inference_and_sort_work():
    a=job_counts(65536,30,128,128,8,4,16384)
    b=job_counts(65536,30,256,128,4,4,16384)
    tiny=job_counts(65536,30,128,128,8,4,1024)
    assert a['outer_jobs']==512 and b['outer_jobs']==256
    assert a['model_forwards_per_model']==b['model_forwards_per_model']==512
    assert a['stream3_jobs']==b['stream3_jobs']==64
    assert tiny['gross_sort_jobs']==a['gross_sort_jobs']*16
    assert job_counts(257,3,256,128,2,1,1024)['model_forwards_per_model']==3
