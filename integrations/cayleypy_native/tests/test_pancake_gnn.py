import hashlib
import json
import os
from pathlib import Path
import pytest
import torch
from multigpubeamsearch import PancakeGNN, NeighborConfig, NativeEnsemble, NativeOptions
from multigpubeamsearch.contracts import GraphContract
from multigpubeamsearch.models import NativeModel, prepare_model, verify_prepared_model
from multigpubeamsearch.errors import NativeBackendError, NativeUnavailable

torch.set_num_threads(2)

def contract(n=4):
    identity=tuple(range(n))
    moves=tuple(tuple(reversed(identity[:k]))+identity[k:] for k in range(2,n+1))
    return GraphContract(n,n,moves,tuple(str(k) for k in range(2,n+1)),identity,
                         tuple(reversed(identity)),hashlib.sha256(repr(moves).encode()).hexdigest())

def model():
    return PancakeGNN(4,16,1,0.,NeighborConfig(num_hops=2)).eval()

def test_gnn_export_snapshot_and_tamper_detection(tmp_path, monkeypatch):
    from multigpubeamsearch.calibration_session import _rust_probe_runtime

    runtime = _rust_probe_runtime()
    admit = getattr(runtime, 'admit_gnn_artifact', None)
    if os.environ.get('REQUIRE_RUST_GNN_ARTIFACT') == '1':
        assert callable(admit)
        assert not Path(runtime.__file__).resolve().is_relative_to(Path(os.environ['GITHUB_WORKSPACE']))
    scans = []
    if callable(admit):
        def observe_admission(path, *args):
            scans.append(path)
            return admit(path, *args)
        monkeypatch.setattr(runtime, 'admit_gnn_artifact', observe_admission)

    original=model()
    prepared=prepare_model(original,contract(),NativeOptions(),tmp_path/'run')
    assert prepared.backend=='ensemble'
    member=prepared.manifest['ensemble']['models'][0]
    assert member['family']=='pancake_gnn'
    path=prepared.weights_dir/member['weights_dir']
    with (path/'backbone.pt').open('rb') as artifact:
        saved=torch.jit.load(artifact)
    states=torch.tensor([[3,2,1,0],[1,0,2,3]])
    with torch.inference_mode():
        torch.testing.assert_close(saved(states),original.half()(states),rtol=0,atol=0)
    pins = verify_prepared_model(prepared, contract(), record_pins=True)
    if callable(admit):
        assert path in scans
        with monkeypatch.context() as legacy:
            legacy.setattr(runtime, 'admit_gnn_artifact', None)
            assert pins == verify_prepared_model(prepared, contract(), record_pins=True)
    with (path/'backbone.pt').open('ab') as f:f.write(b'tamper')
    with pytest.raises(NativeBackendError,match='checksum'):
        verify_prepared_model(prepared,contract())

def test_gnn_blend_arbitrary_member_count(tmp_path):
    prepared=prepare_model(NativeEnsemble([model(),model(),model()],[.2,.3,.5]),
                           contract(),NativeOptions(),tmp_path/'run')
    assert len(prepared.manifest['ensemble']['models'])==3
    verify_prepared_model(prepared,contract())


def test_declared_gnn_artifact_reuses_ensemble_execution(tmp_path):
    first=prepare_model(model(),contract(),NativeOptions(),tmp_path/'first')
    entry=first.manifest['ensemble']['models'][0]
    declared=NativeModel(first.weights_dir/entry['weights_dir'],contract().graph_hash,backend='pancake_gnn')
    prepared=prepare_model(declared,contract(),NativeOptions(),tmp_path/'second')
    assert prepared.backend=='ensemble'
    verify_prepared_model(prepared,contract())

def test_gnn_rejects_wrong_graph_and_stochastic_sampling(tmp_path):
    c=contract()
    bad=GraphContract(c.state_len,c.num_classes,c.generators[:1],c.generator_names[:1],
                      c.center,c.start,c.graph_hash)
    with pytest.raises(NativeUnavailable,match='prefix flips'):
        prepare_model(model(),bad,NativeOptions(),tmp_path/'run')
    with pytest.raises(ValueError,match='stratified'):
        PancakeGNN(4,neighbors=NeighborConfig(use_policy_sampling=True))

def test_gnn_cap_fails_without_changing_semantics():
    m=PancakeGNN(4,16,1,0.,NeighborConfig(num_hops=2,max_frontier_states=5)).eval()
    with pytest.raises(RuntimeError,match='stochastic'):
        m(torch.arange(4)[None])

def test_python_cutlass_does_not_silently_fallback():
    m=model()
    m.state_encoder.value_convs[0].lin_l.use_cutlass=True
    with pytest.raises(RuntimeError,match=r'native C\+\+ runtime'):
        m(torch.arange(4)[None])

def test_gnn_script_and_batch_invariance():
    m=model()
    s=torch.tensor([[3,2,1,0],[2,0,3,1],[1,0,2,3]])
    with torch.inference_mode():
        torch.testing.assert_close(m(s),torch.jit.script(m)(s),rtol=0,atol=0)
        torch.testing.assert_close(m(s),torch.cat([m(row[None]) for row in s]),rtol=2e-5,atol=2e-6)


def test_compact_gat_preserves_both_encoder_graphs():
    # CPU oracle checks embedding deduplication and complete-network wiring.
    m=model().half()
    states=torch.tensor([[3,1,0,2],[1,0,3,2],[2,3,0,1]])
    with torch.inference_mode():
        expected=m(states)
        for module in list(m.state_encoder.value_convs)+list(m.state_encoder.pos_convs):
            module.use_cutlass=True
        actual=m(states)
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        torch.testing.assert_close(torch.jit.script(m)(states),expected,rtol=0,atol=0)

def test_fused_normalization_cpu_contract():
    from torch.nn import functional as F
    torch.manual_seed(81)
    for rows,channels in [(1,4),(7,128),(3,132),(5,1024)]:
        a=torch.randn(rows,channels).half()
        r=torch.randn_like(a)
        w=torch.randn(channels).half()
        b=torch.randn(channels).half()
        expected=F.gelu(F.layer_norm(a+r,(channels,),w,b,1e-4))
        actual=torch.ops.multigpubeamsearch_gnn.residual_norm_gelu(a,r,w,b,1e-4)
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)


def test_transformer_encoder_trains_both_levels_and_exports(tmp_path):
    network = PancakeGNN(4, 16, 2, 0., NeighborConfig(num_hops=2), encoder_type='transformer')
    states = torch.tensor([[3, 2, 0, 1], [1, 0, 2, 3], [0, 1, 2, 3]])
    network(states).square().mean().backward()
    for parameter in (network.state_encoder.value_emb.weight, network.neighbor_agg.hop_query):
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0
    network.eval()
    prepared = prepare_model(network, contract(), NativeOptions(), tmp_path/'export')
    member = prepared.manifest['ensemble']['models'][0]
    directory = prepared.weights_dir / member['weights_dir']
    assert json.loads((directory / 'gnn.json').read_text())['encoder_type'] == 'transformer'
    saved = torch.jit.load(str(directory / 'backbone.pt'))
    with torch.inference_mode():
        torch.testing.assert_close(saved(states), network.half()(states), rtol=0, atol=0)


def test_value_graph_attention_dropout_only_during_training():
    network = PancakeGNN(4, 16, 1, 1.0, NeighborConfig(num_hops=1))
    conv = network.state_encoder.value_convs[0]
    nodes = torch.randn(4, 8)
    edges = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]])
    attributes = torch.randn(4, 16)
    torch.testing.assert_close(conv(nodes, edges, attributes), conv.bias.expand_as(nodes))
    assert not torch.equal(conv.eval()(nodes, edges, attributes), conv.bias.expand_as(nodes))
