from types import SimpleNamespace
import torch
import pytest
from cayleypy_native.backend import prepare_runtime, runtime_devices
from cayleypy_native.options import NativeOptions
from cayleypy_native.errors import NativeUnavailable


@pytest.mark.parametrize("name,architectures,expected", [
    ("Tesla T4", [(7, 5)], "libtorch"),
    ("NVIDIA GeForce RTX 3060", [(8, 6)], "cutlass"),
    ("virtual GPU", [(7, 5)], "libtorch"),
    ("virtual GPU", [(8, 6), (7, 5)], "libtorch"),
    ("unrelated T4 label", [(8, 6)], "cutlass"),
])
def test_automatic_executor_is_passed_to_build(monkeypatch, tmp_path, name, architectures, expected):
    import cayleypy_native.build as build
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: architectures[d])
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda d: name)
    observed = []
    def ensure(contract, model, options, arch, run_dir):
        observed.append(options.inference_backend)
        return tmp_path / "runner", {"inference_backend":options.inference_backend}
    monkeypatch.setattr(build, "ensure_runner", ensure)
    model = SimpleNamespace(backend="mlp",manifest={"dtype":"fp16","output_dim":1})
    runtime = prepare_runtime(SimpleNamespace(move_count=3), model, NativeOptions(), tmp_path,
                              tuple(range(len(architectures))))
    assert observed == [expected]
    assert runtime.build_metadata["inference_backend"] == expected


def test_requested_gpu_count_never_silently_shrinks(monkeypatch):
    import cayleypy_native.backend as backend
    monkeypatch.setattr(backend.platform,"system",lambda:"Linux")
    monkeypatch.setattr(torch.cuda,"is_available",lambda:True)
    monkeypatch.setattr(torch.cuda,"device_count",lambda:2)
    for name in ("RANK","LOCAL_RANK","WORLD_SIZE","TORCHELASTIC_RUN_ID"):
        monkeypatch.delenv(name,raising=False)
    assert runtime_devices(object(),NativeOptions(num_gpus=2)) == (0,1)
    with pytest.raises(NativeUnavailable,match="exceeds"):
        runtime_devices(object(),NativeOptions(num_gpus=3))


@pytest.mark.parametrize('backend,capability,expected',[
    ('auto',(7,5),'libtorch'),('auto',(8,6),'cutlass'),('libtorch',(8,6),'libtorch'),
    ('cutlass',(8,6),'cutlass')])
def test_ensemble_backend_selection_is_explicit(monkeypatch,tmp_path,backend,capability,expected):
    import cayleypy_native.build as build
    monkeypatch.setattr(torch.cuda,'get_device_capability',lambda d:capability)
    monkeypatch.setattr(torch.cuda,'get_device_name',lambda d:'Test GPU')
    selected=[]
    def ensure(contract,model,options,architectures,run_dir):
        selected.append(options.inference_backend)
        return tmp_path/'runner',{'inference_backend':options.inference_backend}
    monkeypatch.setattr(build,'ensure_runner',ensure)
    model=SimpleNamespace(backend='ensemble',manifest={'dtype':'fp16','output_dim':1})
    prepare_runtime(SimpleNamespace(move_count=3),model,NativeOptions(inference_backend=backend),tmp_path,(0,))
    assert selected==[expected]


def test_explicit_ensemble_cutlass_rejects_t4(monkeypatch,tmp_path):
    monkeypatch.setattr(torch.cuda,'get_device_capability',lambda d:(7,5))
    model=SimpleNamespace(backend='ensemble',manifest={'dtype':'fp16','output_dim':1})
    with pytest.raises(NativeUnavailable,match='SM80'):
        prepare_runtime(SimpleNamespace(move_count=3),model,NativeOptions(inference_backend='cutlass'),tmp_path,(0,))


def test_rust_frontier_request_starts_with_full_per_rank_batch_domain(tmp_path, monkeypatch):
    import json
    from multigpubeamsearch import models, rust_control
    captured = []
    hardware = SimpleNamespace(multi_processor_count=10, total_memory=1 << 30)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda d: hardware)
    monkeypatch.setattr(models, 'verify_prepared_model', lambda *args: None)
    def inference(contract, model, runtime, options, devices, width, *args, capacity_bootstrap=False):
        return dict(beam_width=width, capacity_bootstrap=capacity_bootstrap, options={})
    monkeypatch.setattr(rust_control, '_inference_request', inference)
    def receive(job):
        captured.append(json.loads(job))
        return SimpleNamespace(run=lambda: '{}')
    monkeypatch.setattr(rust_control, 'extension', lambda: SimpleNamespace(FrontierCalibration=receive))
    runtime = SimpleNamespace(build_metadata=dict(binary_sha256='runner', shape=dict(storage_len=16)))
    options = NativeOptions(calibration_max_batch=1792)
    # The action must leave room for the requested initial domain.
    start=tuple(range(10))
    contract=SimpleNamespace(move_count=2, start=start,
        generators=(start[1:] + start[:1], (1,0) + start[2:]))
    model=SimpleNamespace(backend='ensemble',manifest={
        'ensemble_output_dims':[2], 'ensemble':{'models':[{'weights_dir':'member'}]}})
    for width in ('max', 123):
        rust_control.calibrate_frontier(contract, model,
            runtime, options, (1, 0), width, tmp_path, {}, tmp_path / 'runner')
    assert [row['beam_width'] for row in captured] == ['max', 123]
    assert [row['inference'] for row in captured] == [
        dict(beam_width=2 * options.calibration_max_batch, capacity_bootstrap=False,
             options={'maximum_objective':'width'}),
        dict(beam_width=123, capacity_bootstrap=False, options={})]
