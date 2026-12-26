"""Hardware-derived proposals for the existing component/full-step tuner.

Bounds are a finite experimental domain, not a global optimum certificate.
Inference microbatch is immutable; outer transactions may contain several forwards.
"""
from dataclasses import replace
from .beam_geometry import geometry, round_up, ceil_div
from .profile_heuristics import POLICY

def context(devices, plans, inference):
    import torch
    hardware=[]
    for device in devices:
        p=torch.cuda.get_device_properties(device)
        hardware.append(dict(name=p.name,sm_count=p.multi_processor_count,
            total_memory=p.total_memory,compute=[p.major,p.minor],
            l2_bytes=getattr(p,'L2_cache_size',getattr(p,'l2_cache_size',0))))
    budget=min(p['gpu_budget_bytes'] for p in plans)
    return dict(policy=POLICY,hardware=hardware,budget_bytes=budget,
        parent_batch=inference['parent_batch'],reserve_bytes=inference['reserve_bytes'],
        signature=inference.get('signature',{}))


def native_bounds(environment):
    # These defaults are the automatic ranges in cuda/runtime_config.cpp.
    # A shard proposal also lowers the lane count to at most its shard count.
    return dict(min_shards=int(environment.get("BEAM_MIN_SHARD_COUNT", 1)),
                max_shards=int(environment.get("BEAM_MAX_SHARD_COUNT", 128)),
                min_slots=int(environment.get("BEAM_MIN_STREAM3_RING_SLOTS", 1)),
                max_slots=int(environment.get("BEAM_MAX_STREAM3_RING_SLOTS", 8)))


def key(env):
    return tuple(sorted(env.items()))


def proposals(shape, baseline, context, *, service=None, fine=False, round_index=0,
              ring_limit=None, seen=()):
    """Generate bounded, memory-pruned neighbors; native admission is mandatory."""
    budget=context['budget_bytes']
    sms=min(p['sm_count'] for p in context['hardware'])
    l2=min(p.get('l2_bytes',0) for p in context['hardware'])
    align=shape.alignment
    outer=int(baseline['BEAM_B_MICRO']);shards=int(baseline['BEAM_SHARD_COUNT'])
    staging=int(baseline['BEAM_STREAM3_RING_SLOTS'])
    lanes=int(baseline['BEAM_STREAM4_ACTIVE_SORT_SLOTS'])
    batch=int(baseline['BEAM_STREAM4_BATCH_CANDIDATES'])
    frozen=int(baseline['BEAM_ENSEMBLE_INFERENCE_MICRO'])
    # Scalar MLP's environment uses child rows; native geometry uses parents.
    row_factor=context.get('outer_rows_per_parent',1)
    local=ceil_div(shape.requested_beam,shape.gpus)
    # These are the native automatic domain defaults. Preserve explicit
    # bounds and include all distinct shard, staging and concurrency choices.
    limits=context.get('native_bounds',{})
    min_shards=limits.get('min_shards',1)
    max_shards=limits.get('max_shards',128)
    min_slots=limits.get('min_slots',1)
    max_slots=limits.get('max_slots',8)
    max_lanes=shards
    pool=[]
    def add(label, **updates):
        pool.append((label,dict(baseline,**{k:str(v) for k,v in updates.items()})))
    quantum=frozen*row_factor
    if fine:
        shard_values=range(max(min_shards,shards-1),min(max_shards,shards+1)+1)
        sort_values=range(max(1,lanes-1),min(max_lanes,lanes+1)+1)
        stages=range(max(min_slots,staging-1),min(max_slots,staging+1)+1)
        batches=(batch-align,batch+align)
        outers=(outer-quantum,outer+quantum)
    else:
        if service:
            if min_slots<=int(service['BEAM_STREAM3_RING_SLOTS'])<=max_slots:
                add('service',**service)
            add('service-batch',BEAM_STREAM4_BATCH_CANDIDATES=service['BEAM_STREAM4_BATCH_CANDIDATES'])
        shard_values=range(min_shards,max_shards+1)
        sort_values=range(1,max_lanes+1)
        stages=range(min_slots,max_slots+1)
        # Cover the scale of legal flushes in aligned powers of two plus
        # the last partial wave, one batch per SM and the L2 metadata fit.
        per_shard=ceil_div(local*shape.moves,shards)
        batches={align<<i for i in range(ceil_div(per_shard,align).bit_length())}
        batches.update((round_up(per_shard,align),round_up(ceil_div(local*shape.moves,sms),align)))
        if l2:batches.add(round_up(max(1,l2//32),align))
        # Use whole frozen forward batches. A partial last outer job is
        # executed by the native runner. Its row budget must fit uint32.
        scale=min(local*row_factor,2**32-1)//quantum
        outers={quantum<<i for i in range(scale.bit_length())}
        outers.add(quantum*scale)
    for value in shard_values:
        add('shards-'+str(value),BEAM_SHARD_COUNT=value,
            BEAM_STREAM4_ACTIVE_SORT_SLOTS=min(lanes,value))
    for value in sort_values:
        add('lanes-'+str(value),BEAM_STREAM4_ACTIVE_SORT_SLOTS=value)
    for value in stages:
        add('staging-'+str(value),BEAM_STREAM3_RING_SLOTS=value)
    for value in sorted(batches):
        if 0<value<2**32:add('batch-'+str(value),BEAM_STREAM4_BATCH_CANDIDATES=value)
    for value in sorted(outers):
        if quantum<=value<=local*row_factor and value<2**32:
            add('outer-'+str(value),BEAM_B_MICRO=value)
    used=set(seen)|{key(baseline)};accepted=[];rejected=[]
    for name,env in pool:
        fingerprint=key(env)
        if fingerprint in used:continue
        used.add(fingerprint)
        try:
            g=geometry(replace(shape,native_b_micro=int(env['BEAM_B_MICRO'])//row_factor),
                int(env['BEAM_SHARD_COUNT']),int(env['BEAM_STREAM3_RING_SLOTS']),
                int(env['BEAM_STREAM4_ACTIVE_SORT_SLOTS']),physical_ring_limit=ring_limit,
                flush_floor=int(env['BEAM_STREAM4_BATCH_CANDIDATES']))
            reason=None
            if g['named_memory_lower_bound_bytes']>budget:reason='named memory lower bound exceeds budget'
            if reason:rejected.append(dict(name=name,reason=reason));continue
        except ValueError as error:
            rejected.append(dict(name=name,reason=str(error)));continue
        assert env['BEAM_ENSEMBLE_INFERENCE_MICRO']==str(frozen)
        accepted.append((name,env))
    return accepted,dict(domain=dict(max_shards=max_shards,max_sort_lanes=max_lanes,
        budget_bytes=budget,local_parents=local,sm_count=sms,l2_bytes=l2),
        generated=len(pool),duplicates=len(pool)-len(accepted)-len(rejected),
        pruned=rejected,truncated=False)


def shortlist(rows, *, baseline=True):
    """Expose every measured and admitted candidate to the pricing policy."""
    valid=[r for r in rows if 'estimate' in r and 'plans' in r]
    if baseline and not any(r['name']=='baseline' for r in valid):
        raise ValueError('missing baseline measurement')
    return valid
