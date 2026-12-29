"""Hardware-derived proposals for the existing component/full-step tuner.

Bounds are a finite experimental domain, not a global optimum certificate.
Inference microbatch is immutable; outer transactions may contain several forwards.
"""
from .beam_geometry import geometry, round_up, ceil_div, owner_receive
from .profile_heuristics import POLICY
from .pipeline_profiles import preserves_forward_batches

def context(devices, plans, inference):
    import torch
    hardware=[]
    for device in devices:
        p=torch.cuda.get_device_properties(device)
        hardware.append(dict(name=p.name,sm_count=p.multi_processor_count,
            total_memory=p.total_memory,compute=[p.major,p.minor],
            l2_bytes=getattr(p,'L2_cache_size',getattr(p,'l2_cache_size',0))))
    budget=min(p['gpu_budget_bytes'] for p in plans)
    # Pressure cuts and terminal top-K consume ties in logical shard order.
    # Native admission picks that order for this search. Physical lanes,
    # staging and flush sizes still belong to the performance selector.
    return dict(policy=POLICY,hardware=hardware,budget_bytes=budget,
        logical_shards=plans[0]['SHARD_COUNT'],
        parent_batch=inference['parent_batch'],reserve_bytes=inference['reserve_bytes'],
        signature=inference.get('signature',{}))


def native_bounds(environment):
    """Keep explicit limits. The native cold-start menu is not an ABI."""
    pairs = (("min_shards", "BEAM_MIN_SHARD_COUNT"),
             ("max_shards", "BEAM_MAX_SHARD_COUNT"),
             ("min_slots", "BEAM_MIN_STREAM3_RING_SLOTS"),
             ("max_slots", "BEAM_MAX_STREAM3_RING_SLOTS"))
    limits = {k:int(environment[v]) for k,v in pairs if v in environment}
    limits["min_slots"] = max(limits.get("min_slots",1),
                              int(environment.get("BEAM_STREAM1_CONCURRENCY",1)))
    if min(limits.values()) < 1:
        raise ValueError("positive native search bounds required")
    return limits


def resource_domain(shape, context, frozen):
    """Necessary storage and integer limits for the cheapest legal transaction.

    Two metadata banks and two uint32 histograms per bank coexist with
    the frontier. Signed CUB counts cover both banks. The next proposals
    still pay the tighter shape-dependent lower bound and native admission.
    """
    limits = context.get("native_bounds", {})
    lo_s, lo_t = limits.get("min_shards",1), limits.get("min_slots",1)
    pinned = context.get('logical_shards')
    if pinned is not None:
        lo_s = max(lo_s, pinned)
    free = max(0,context['budget_bytes']-ceil_div(shape.requested_beam,shape.gpus)*shape.state_bytes)
    q = frozen*shape.moves
    def reserve(rows):
        return rows + owner_receive(shape, rows)[1]
    bins = 300*1024+1  # SCORE_MAX_KEY+1 in src/config.hpp
    hist = 2*2*4*bins
    banks = 2*32
    per_shard = hist + banks * round_up(shape.alignment+reserve(q*lo_t), shape.alignment)
    max_s = min((2**32-1)//2, free//per_shard)
    # One resident score/hash ring and a pending 32-byte record per
    # candidate, plus both bank reserves. Rounding can only add storage.
    # A fixed partition workspace does not scale with the staging slots.
    # Only one local batch and one peer batch are guaranteed for all sizes.
    reserve_per_slot = q + (q if shape.gpus>1 else 0)
    per_slot = (4+16+32)*q + banks*lo_s*reserve_per_slot
    cub = (2**31-1)//2
    max_t = min((2**31-1)//q, max(0,cub-shape.alignment)//reserve_per_slot, free//per_slot)
    if pinned is not None:
        max_s = min(max_s, pinned)
    return (lo_s,min(max_s,limits.get('max_shards',max_s)),
            lo_t,min(max_t,limits.get('max_slots',max_t)))


def staging_transitions(jobs, first, last):
    """Endpoints of every interval with a distinct ceil(jobs / slots).

    These seed a search, not a dominance claim about unmeasured interiors.
    """
    while first <= last:
        n = ceil_div(jobs,first)
        end = min(last,(jobs-1)//(n-1)) if n>1 else last
        yield first
        if end != first:
            yield end
        first = end+1


def coupled_profiles(shape, baseline, ctx, shards, stages, ring_limit):
    """Co-vary lanes and flush with the shard working set at fixed inference."""
    budget = ctx["budget_bytes"]
    for s in shards:
        for t in stages:
            try:
                g = geometry(shape,s,t,1,physical_ring_limit=ring_limit)
            except ValueError:
                continue
            if g['named_memory_lower_bound_bytes']>budget:
                continue
            # For fixed shard/staging geometry all sort slots have the same
            # named scratch size. Other live phases already passed above.
            available = budget-sum(g[k] for k in (
                "current_frontier_bytes","frontier_map_bytes","survivor_bytes",
                "histogram_bytes","local_pending_bytes","ring_network_bytes"))
            lanes = min(s,available//g['sort_named_bytes'])
            if not lanes:
                continue
            # One entire resident slab amortizes a merge with the current
            # survivors. A smaller service-sized trigger is proposed separately.
            flush = g["physical_shard_capacity"]
            yield (f"joint-{s}-{t}-{lanes}",dict(baseline,BEAM_SHARD_COUNT=str(s),
                BEAM_STREAM3_RING_SLOTS=str(t),BEAM_STREAM4_ACTIVE_SORT_SLOTS=str(lanes),
                BEAM_STREAM4_BATCH_CANDIDATES=str(flush)))


def key(env):
    return tuple(sorted(env.items()))


def proposals(shape, baseline, context, *, service=None, fine=False, round_index=0,
              ring_limit=None, seen=(), shared=None):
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
    min_shards,max_shards,min_slots,max_slots=resource_domain(shape,context,frozen)
    logical_shards = context.get("logical_shards")
    if logical_shards is not None and logical_shards != shards:
        raise ValueError("refinement center changes the cutoff tie order")
    max_lanes=shards
    pool=[]
    def add(label, **updates):
        pool.append((label,dict(baseline,**{k:str(v) for k,v in updates.items()})))
    quantum=frozen*row_factor
    # A compatible remote record can add a missing coupled geometry, never
    # change inference or bypass the same feasibility checks and pricing.
    if shared and not fine:
        # A depth transfer needs a live queue forecast and a complete step.
        # The other fields remain useful evidence even from a newer runner.
        candidate=dict(baseline,**{k:v for k,v in shared.items() if k!='BEAM_RING_COUNT'})
        if candidate['BEAM_ENSEMBLE_INFERENCE_MICRO']==str(frozen):
            pool.append(('registry',candidate))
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
        stages=staging_transitions(ceil_div(local,outer//row_factor),min_slots,max_slots)
        # Joint proposals include the measured service demand and the
        # cheapest legal staging. A frozen flush can otherwise prune a
        # feasible change in both shard count and lane count.
        joint_stages={staging,min_slots}
        if service:
            joint_stages.add(int(service['BEAM_STREAM3_RING_SLOTS']))
        joint_stages=sorted(t for t in joint_stages if min_slots<=t<=max_slots)
        pool.extend(coupled_profiles(shape.for_profile(outer//row_factor,baseline),
                                     baseline,context,shard_values,joint_stages,ring_limit))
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
            if not context.get("outer_may_group_forwards",True):
                continue
            add('outer-'+str(value),BEAM_B_MICRO=value)
            grouped=ceil_div(outer*staging,value)
            if min_slots<=grouped<=max_slots:
                add('transaction-'+str(value),BEAM_B_MICRO=value,BEAM_STREAM3_RING_SLOTS=grouped)
    used=set(seen)|{key(baseline)};accepted=[];rejected=[]
    for name,env in pool:
        fingerprint=key(env)
        if fingerprint in used:continue
        used.add(fingerprint)
        try:
            if logical_shards is not None and int(env['BEAM_SHARD_COUNT']) != logical_shards:
                raise ValueError("proposal changes the cutoff tie order")
            parents, remainder = divmod(int(env['BEAM_B_MICRO']), row_factor)
            if remainder or not preserves_forward_batches(parents, frozen, local,
                    may_group=context.get("outer_may_group_forwards", True)):
                raise ValueError("outer slot changes the frozen inference partition")
            g=geometry(shape.for_profile(parents,env),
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
    return accepted,dict(domain=dict(min_shards=min_shards,max_shards=max_shards,
        min_slots=min_slots,max_slots=max_slots,max_sort_lanes=max(shards,max_shards),
        scope='joint seeds and integer job transitions, no global optimality claim',
        budget_bytes=budget,local_parents=local,sm_count=sms,l2_bytes=l2),
        generated=len(pool),duplicates=len(pool)-len(accepted)-len(rejected),
        pruned=rejected,truncated=False)


def shortlist(rows, *, baseline=True):
    """Expose every measured and admitted candidate to the pricing policy."""
    valid=[r for r in rows if 'estimate' in r and 'plans' in r]
    if baseline and not any(r['name']=='baseline' for r in valid):
        raise ValueError('missing baseline measurement')
    return valid
