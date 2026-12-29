"""Installed public dispatch and real supervisors. No physical GPU or NCCL claim."""
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS


WORKER = """#!/usr/bin/env python3
import os, sys
from pathlib import Path

env = os.environ
rank = int(env['RANK'])
assert env['WORLD_SIZE'] == '3' and env['GROUP_RANK'] == str(rank//2)
assert env['LOCAL_RANK'] == str(rank%2)
local_count = 2 if rank < 2 else 1
assert env['LOCAL_WORLD_SIZE'] == str(local_count)
assert env['CUDA_VISIBLE_DEVICES'] == ('5', '7', '1')[rank]
assert env['BEAM_CLUSTER_LAUNCH'] == '1'
assert 0 < int(env['BEAM_NCCL_RENDEZVOUS_TIMEOUT_SECONDS']) <= 30
assert env['NCCL_SOCKET_IFNAME'] == 'test-site'
assert env['BEAM_STREAM1_EXECUTOR'] == 'libtorch_eager'
assert 'BEAM_B_MICRO' not in env
assert Path(env['BEAM_NCCL_ID_FILE']).parent == Path.cwd().parent
assert Path(env['BEAM_GENERATOR_PATH']).is_file()
assert Path(env['BEAM_TEST_CSV']).is_file()
assert sys.argv[1:3] == ['0', '3'] and len(sys.argv) == 4
automatic = sys.argv[3] == 'max'
if automatic:
    assert env['CUDA_MODULE_LOADING'] == 'EAGER'
width = 31 if automatic else int(sys.argv[3])
print(f'communicator_rank={rank} world_size=3 node_local_rank={rank%2} local_world_size={local_count} cuda_ordinal=0')
print('B_MICRO=4')
print(f'GLOBAL_BEAM_WIDTH_EFFECTIVE={width}')
print(f'cluster_plan_admitted=1 planning_free_bytes=1234 global_beam={width}')
print('cluster_scorer_agreed=1')
print(f'state_identity rank={rank} status=affine_injective')
if automatic:
    print('puzzle_solved=0 puzzle_id=0 seconds=0.1 solution_length=-1 solution=')
elif rank == 2:
    print('puzzle_solved=1 puzzle_id=0 seconds=0.1 solution_length=1 solution=m0')
"""


def exercise(root, rank):
    os.environ.update(SLURM_JOB_ID='98', SLURM_STEP_ID='6', SLURM_STEP_TASKS_PER_NODE='2,1',
        SLURM_STEP_NUM_TASKS='3', SLURM_PROCID=str(rank), SLURM_NODEID=str(rank//2),
        SLURM_LOCALID=str(rank%2), CUDA_VISIBLE_DEVICES='5,7' if rank < 2 else '1',
        NCCL_SOCKET_IFNAME='test-site', BEAM_B_MICRO='99')
    import torch
    from multigpubeamsearch import backend, bootstrap, build, dispatch, models, rust_control
    from multigpubeamsearch.errors import NativeBackendError
    from multigpubeamsearch.options import NativeOptions
    from multigpubeamsearch.cluster import launch_identity
    assert launch_identity(dict(os.environ, TORCHELASTIC_RUN_ID='none'), None) == ('slurm-98-6', 0)
    assert rust_control.extension().CLUSTER_RANK_VERSION == 1
    assert rust_control.extension().INFERENCE_PLAN_POLICY == "cohort-shape-v2"
    torch.cuda.is_available = lambda: True
    torch.cuda.device_count = lambda: 2 if rank < 2 else 1
    torch.cuda.get_device_capability = lambda d: (8, 6) if rank < 2 else (7, 5)
    torch.cuda.get_device_properties = lambda d: NS(multi_processor_count=32, max_threads_per_multi_processor=1536)
    torch.cuda.get_device_name = lambda d: 'fixture'
    graph = NS(definition=NS(is_permutation_group=lambda: True, state_size=4,
        central_state=[0, 1, 2, 3], generator_names=['g', 'h'],
        generators_permutations=[[1, 0, 2, 3], [3, 2, 0, 1]]))
    launches = []
    def build_for_rank(contract, model, options, architectures, directory):
        # SM75 on a different node constrains both SM86 devices.
        assert options.inference_backend == 'libtorch'
        assert architectures == ((86,) if rank < 2 else (75,))
        launches.append(architectures)
        script = root / 'fixture'
        return script, dict(inference_backend=options.inference_backend, shape=build.shape_contract(contract),
                            source_digest='a'*64, binary_sha256=build.file_sha256(script))
    bootstrap.prepare_sources = lambda opts: opts
    build.ensure_runner = build_for_rank
    backend.snapshot_runtime_nccl = lambda runtime, directory: directory/'libnccl.so'
    models.verify_prepared_model = lambda *a: None
    dispatch.prepare_model = lambda *a: NS(backend='mlp', weights_dir=root,
        manifest={'output_dim': 1, 'dtype': 'fp16'}, artifact_hash='b'*64)
    options = NativeOptions(cache_dir=root/'cache', cluster_shared_dir=root/'shared',
                            timeout_seconds=30, build_timeout_seconds=30)
    def search(width, opts=options):
        return dispatch.beam_search(graph, backend="auto", native_options=opts,
            start_state=[1, 0, 2, 3], beam_width=width, max_steps=3, return_path=True)
    try:
        search(17, NativeOptions(cache_dir=root/'unused'))
        raise AssertionError('unscheduled local launch under srun')
    except NativeBackendError as error:
        assert 'independent searches' in str(error)
    fixed = search(17)
    assert fixed.path == [0] and fixed.native_metadata['replay_valid']
    assert fixed.native_metadata['terminal_records'] == 1
    automatic = search('max')
    assert not automatic.path_found and automatic.native_metadata['terminal_records'] == 3
    for result, width in ((fixed, 17), (automatic, 31)):
        data = result.native_metadata
        assert data['state_identity'] == 'affine_injective'
        assert data['effective_beam_width'] == width and data['observed_parent_batch'] == 4
        assert data['inference_backend'] == 'libtorch'
        assert data['profile']['native_plans'] == [{'B_MICRO': 4}]*3
        cluster = data['cluster']
        assert cluster['rank'] == rank and cluster['world_size'] == 3
        assert cluster['supervisor'] == 'rust'
        assert [r['node_rank'] for r in cluster['ranks']] == [0, 0, 1]
        assert [d['sm'] for d in cluster['devices']] == [86, 86, 75]
    try:
        search(17 if rank else 18)
        raise AssertionError('inconsistent K')
    except NativeBackendError as error:
        assert 'disagree' in str(error) or 'rank failed' in str(error)
    assert len(launches) == 2


def test_one_global_beam_per_call(tmp_path):
    (tmp_path/'fixture').write_text(WORKER, encoding='utf-8')
    ranks = [subprocess.Popen([sys.executable, '-I', str(Path(__file__).resolve()), str(tmp_path), str(i)])
             for i in range(3)]
    try:
        codes = [p.wait(timeout=100) for p in ranks]
        for log in tmp_path.rglob("native.log"):
            print(log, log.read_text())
        assert codes == [0, 0, 0]
        assert len(list((tmp_path/'shared').rglob('launch.json'))) == 6
    finally:
        for process in ranks:
            if process.poll() is None:
                process.kill()
                process.wait()


if __name__ == '__main__':
    exercise(Path(sys.argv[1]), int(sys.argv[2]))
