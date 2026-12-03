import hashlib
import json
import os
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

from multigpubeamsearch import models
from multigpubeamsearch.errors import NativeBackendError
from multigpubeamsearch.options import NativeOptions


def test_cube_heads_share_one_validated_private_snapshot(tmp_path,monkeypatch):
    calls=[]
    def validate(path,contract,family):
        calls.append((path.resolve(),family))
        return models.PreparedModel(path.resolve(),{'dtype':'fp16'},family,'a'*64,('weights.bin',))
    monkeypatch.setattr(models,'_validate_artifact',validate)
    def snapshot(prepared,contract,directory):
        directory.mkdir(parents=True)
        p=directory/'weights';p.mkdir();(p/'weights.bin').write_bytes(b'validated-test-only')
        return models.PreparedModel(p,prepared.manifest,prepared.backend,prepared.artifact_hash,prepared.artifact_files)
    monkeypatch.setattr(models,'_snapshot_artifact',snapshot)
    graph=SimpleNamespace(graph_hash='graph',state_len=96,move_count=24)
    sources=tuple(models.NativeModel(tmp_path/'original','graph',backend=family)
        for family in ('cube444_transformer','cube444_mlp'))
    model=models.prepare_model(models.NativeEnsemble(sources,(.6,.4)),graph,NativeOptions(),tmp_path/'run')
    # Original bundle validation once; each private ensemble validation once.
    assert len(calls)==2
    assert not (tmp_path/'run/weights/member-1').exists()
    entries=model.manifest['ensemble']['models']
    assert entries[0]['weights_dir']==entries[1]['weights_dir']
    assert [x['family'] for x in entries]==['cube444_transformer','cube444_mlp']
    models.verify_prepared_model(model,graph)
    assert len(calls)==3
    data=json.loads((model.weights_dir/'ensemble.json').read_text())
    data['models'][1]['artifact_hash']='b'*64
    (model.weights_dir/'ensemble.json').write_text(json.dumps(data))
    with pytest.raises(NativeBackendError,match='member changed'):
        models.verify_prepared_model(model,graph)


def test_shared_cube_member_still_checks_its_expected_artifact_hash(tmp_path,monkeypatch):
    graph=SimpleNamespace(graph_hash='graph',state_len=96,move_count=24)
    def validate(path,contract,family):
        return models.PreparedModel(path,{'dtype':'fp16'},family,'a'*64,())
    monkeypatch.setattr(models,'_validate_artifact',validate)
    def snapshot(model,contract,path):
        path.mkdir(parents=True)
        return models.PreparedModel(path,model.manifest,model.backend,model.artifact_hash,())
    monkeypatch.setattr(models,'_snapshot_artifact',snapshot)
    sources=(models.NativeModel(tmp_path,'graph',backend='cube444_transformer'),
        models.NativeModel(tmp_path,'graph',backend='cube444_mlp',expected_artifact_hash='b'*64))
    with pytest.raises(NativeBackendError,match='hash changed'):
        models.prepare_model(models.NativeEnsemble(sources,(.6,.4)),graph,NativeOptions(),tmp_path/'run')

def test_cube_heads_check_real_shared_bundle(tmp_path, monkeypatch):
    from multigpubeamsearch import cube444_artifacts
    from multigpubeamsearch.calibration_session import _rust_probe_runtime

    graph = SimpleNamespace(graph_hash='a'*64, state_len=96, move_count=24, num_classes=6)
    source = tmp_path/'original'
    source.mkdir()
    tensors = (
        ('s3/output_layer_b', 'float32', struct.pack('<3f', 65_504, -65_504, 0.5)),
        ('s3/piece_positions', 'int32', struct.pack('<3i', 0, 21, 95)),
        ('s3/piece_types', 'int32', struct.pack('<2i', 0, 2)),
        ('mlp/position_offsets', 'int32', struct.pack('<96i', *range(0, 96*6, 6))),
    )
    sizes = {}
    names = {}
    rows = []
    for key, dtype, data in tensors:
        sizes[key] = (len(data)//4,)
        names[key] = name = hashlib.sha256(key.encode()).hexdigest()+'.bin'
        (source/name).write_bytes(data)
        rows.append(f'{key}\t{name}\t{dtype}\t{len(data)//4}\n')
    (source/'tensors.tsv').write_text(''.join(rows))
    monkeypatch.setattr(cube444_artifacts, 'tensor_shapes', lambda: sizes)

    def write_manifest():
        bindings = {name: hashlib.sha256((source/name).read_bytes()).hexdigest()
                    for name in (*names.values(), 'tensors.tsv')}
        (source/'blend.json').write_text(json.dumps(dict(
            backend='cube444_q_blend', dtype='fp32', state_len=96, num_classes=6,
            output_dim=24, transformer_weight=.6, mlp_weight=.4, files=bindings)))

    write_manifest()
    members = [models.NativeModel(source, graph.graph_hash, backend=family)
               for family in ('cube444_transformer', 'cube444_mlp')]
    ensemble = models.NativeEnsemble(members, (.6, .4))

    runtime = _rust_probe_runtime()
    admit = getattr(runtime, 'admit_cube444_artifact', None)
    if os.environ.get('REQUIRE_RUST_CUBE444_ARTIFACT') == '1':
        assert callable(admit)
        assert not Path(runtime.__file__).resolve().is_relative_to(Path(os.environ['GITHUB_WORKSPACE']))
    scans = []
    if callable(admit):
        def observe_admission(path, *args):
            scans.append(path)
            return admit(path, *args)
        monkeypatch.setattr(runtime, 'admit_cube444_artifact', observe_admission)

    prepared = models.prepare_model(ensemble, graph, NativeOptions(), tmp_path/'run')
    pins = models.verify_prepared_model(prepared, graph, record_pins=True)
    entries = prepared.manifest['ensemble']['models']
    assert [entry['family'] for entry in entries] == [member.backend for member in members]
    shared = entries[0]['weights_dir']
    assert shared == entries[1]['weights_dir']
    assert len(pins) == 1 + len(tensors) + 2
    assert (prepared.weights_dir/shared/'tensors.tsv').read_bytes() == (source/'tensors.tsv').read_bytes()
    if callable(admit):
        assert scans.count(source.resolve()) == 1
        with monkeypatch.context() as legacy:
            legacy.setattr(runtime, 'admit_cube444_artifact', None)
            expected = models.prepare_model(ensemble, graph, NativeOptions(), tmp_path/'legacy')
            assert prepared.artifact_hash == expected.artifact_hash
            assert prepared.artifact_files == expected.artifact_files
            assert pins == models.verify_prepared_model(expected, graph, record_pins=True)

    for index, (key, corrupt, message) in enumerate((
        ('s3/output_layer_b', struct.pack('<f', 65_536), 'tensor overflows FP16'),
        ('s3/piece_positions', struct.pack('<i', 96), 'invalid Cube444 index tensor'),
        ('s3/piece_types', struct.pack('<i', -1), 'invalid Cube444 index tensor'),
        ('mlp/position_offsets', struct.pack('<i', 1), 'invalid Cube444 index tensor'),
        ('s3/output_layer_b', None, 'tensor size mismatch'),
    )):
        path = source/names[key]
        original = path.read_bytes()
        path.write_bytes(original[:-1] if corrupt is None else corrupt + original[4:])
        write_manifest()
        try:
            with pytest.raises(NativeBackendError, match=message):
                models.prepare_model(ensemble, graph, NativeOptions(), tmp_path/f'bad-{index}')
        finally:
            path.write_bytes(original)
            write_manifest()
