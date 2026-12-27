"""Read source-pinned GitHub profile candidates, never forge local receipts.

The source checkout supplies profiles/index.json and hash-addressed JSON data.
A match is a proposal requiring fresh target validation, not a local cache hit.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

from .inference_domain import MAX_PROBE_BATCH

SCHEMA = 1
MAX_BYTES = 2 << 20


def compatibility(contract, model, runtime, devices, beam, *, options=None):
    import torch
    from .options import owner_environment
    from .profile_identity import portable_model_key
    hardware=[]
    for device in devices:
        p=torch.cuda.get_device_properties(device)
        hardware.append(dict(name=p.name,compute=[p.major,p.minor],
            sm_count=p.multi_processor_count,total_memory=p.total_memory))
    identity = dict(schema=SCHEMA,graph=contract.graph_hash,models=portable_model_key(model),
        native_source=runtime.build_metadata['source_digest'],
        cutlass_source=runtime.build_metadata.get('cutlass_digest'),
        build_mode=runtime.build_metadata.get('build_mode'),
        cuda_architectures=runtime.build_metadata.get('cuda_architectures'),
        shape=runtime.build_metadata['shape'],backend=runtime.build_metadata['inference_backend'],
        torch=torch.__version__,cuda=torch.version.cuda,precision='fp16/fp32',
        hardware=hardware,world_size=len(devices),beam=beam)
    index_sort = runtime.build_metadata.get('experimental_index_sort', False)
    if type(index_sort) is not bool:
        raise ValueError('invalid index sort build identity')
    if index_sort:
        identity['experimental_index_sort'] = True
    owner = owner_environment(options, len(devices))
    if owner:
        identity['owner_environment'] = owner
    return identity


def _json(path):
    if path.stat().st_size > MAX_BYTES:
        raise ValueError('shared profile exceeds size limit')
    return json.loads(path.read_text(encoding='utf-8'))


def find_profile(source_dir, identity):
    """Fail closed on malformed, mismatched or unhashed registry entries."""
    if source_dir is None:return None
    root=(Path(source_dir)/'profiles').resolve()
    try:
        index=_json(root/'index.json')
        if index.get('schema') != SCHEMA:return None
        entries=index['profiles']
        if not isinstance(entries,list) or len(entries)>1024:return None
        for entry in entries:
            if entry.get('compatibility') != identity:continue
            digest=entry['sha256']
            if not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):continue
            path=root/'records'/(digest+'.json')
            if path.is_symlink() or not path.resolve().is_relative_to(root) or path.stat().st_size>MAX_BYTES:continue
            payload=path.read_bytes()
            if len(payload)>MAX_BYTES or hashlib.sha256(payload).hexdigest()!=digest:continue
            data=json.loads(payload)
            if data.get('schema')!=SCHEMA or data.get('compatibility')!=identity:continue
            if data.get('evidence',{}).get('status')!='verified':continue
            if not isinstance(data['evidence'].get('source_commit'),str):continue
            batch=data.get('inference',{}).get('parent_batch')
            if type(batch) is not int or not 1<=batch<=MAX_PROBE_BATCH:continue
            return dict(data,registry_sha256=digest)
    except (OSError,ValueError,KeyError,TypeError,AttributeError):
        return None
    return None


def lookup(contract, model, runtime, options, devices, beam):
    """An absent/old source bundle cannot disable normal local calibration."""
    source = getattr(options, 'source_dir', None)
    if source is None or not (Path(source)/'profiles/index.json').is_file():
        return None
    try:
        return find_profile(source, compatibility(contract, model, runtime, devices, beam, options=options))
    except (OSError, KeyError, TypeError, AttributeError, ValueError):
        return None


def pipeline_environment(profile, parent_batch):
    from .pipeline_cache import KEYS
    from .pipeline_profiles import preserves_forward_batches
    try:
        if profile['inference']['parent_batch'] != parent_batch:
            return None
        env = profile['pipeline']['environment']
        if not isinstance(env, dict) or not env or set(env) - KEYS:
            return None
        if any(not isinstance(v, str) or not v.isascii() or not v.isdecimal() or int(v) <= 0
               for v in env.values()):
            return None
        if env.get('BEAM_ENSEMBLE_INFERENCE_MICRO') != str(parent_batch):
            return None
        # Optional outer overrides are in rows. A scalar MLP keeps its
        # original row budget. The bound scheduler checks that mapping.
        if 'BEAM_B_MICRO' in env:
            identity = profile.get('compatibility', {})
            width, world = identity.get('beam'), identity.get('world_size')
            local = ((width - 1) // world + 1 if type(width) is int and width > 0
                     and type(world) is int and world > 0 else None)
            if not preserves_forward_batches(int(env['BEAM_B_MICRO']), parent_batch, local):
                return None
        return dict(env)
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
