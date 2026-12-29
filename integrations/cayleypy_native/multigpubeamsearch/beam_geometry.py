"""Cheap geometry pruning, not native memory admission or a timing predictor.

Equations follow runtime_config.cpp and static_memory.cu. Named allocations
give a LOWER bound; CUB, models, activations, partition/finalization scratch,
alignment and driver reserves must still be supplied by the native planner.
native_b_micro is the native outer parent count, NOT the model inference
microbatch or scalar MLP's BEAM_B_MICRO environment child-row budget.
"""
from dataclasses import asdict,dataclass,replace
import math

def ceil_div(a,b):
    return (a+b-1)//b

def round_up(a,b):
    return ceil_div(a,b)*b

@dataclass(frozen=True)
class Shape:
    requested_beam:int
    gpus:int
    native_b_micro:int
    moves:int
    state_bytes:int
    alignment:int=1024
    capacity_ppm:int=1_000_000
    receive_ppm:int | None=None
    stream3_owner_tiled:bool=False
    stream5_shared_slot:bool=False
    trigger_candidates:int | None=None
    single_frontier:bool=False
    spill_capacity:int=0
    ring_depth_tuning:bool=True
    requested_rings:int | None=None

    def __post_init__(self):
        for name,value in asdict(self).items():
            if name in ('stream3_owner_tiled','stream5_shared_slot','single_frontier','ring_depth_tuning'):
                if type(value) is not bool:raise ValueError(name+' must be boolean')
                continue
            if name=='spill_capacity' and type(value) is int and value==0:continue
            if name in ('receive_ppm','trigger_candidates','requested_rings') and value is None:continue
            if type(value) is not int or value<=0:raise ValueError(name+' must be a positive integer')
        if self.requested_beam>=2**64 or self.gpus>=2**31:raise ValueError('native integer range exceeded')

    def for_profile(self, parents, env):
        requested = self.requested_rings
        if 'BEAM_RING_COUNT' in env:
            value = int(env['BEAM_RING_COUNT'])
            if not self.ring_depth_tuning or requested not in (None, value):
                raise ValueError("physical ring depth unavailable or pinned")
            requested = value
        return replace(self, native_b_micro=parents, requested_rings=requested)

    @classmethod
    def from_environment(cls,beam,world,parents,moves,storage,*,alignment,environment,
                         ring_depth_tuning=True):
        receive=environment.get('BEAM_STREAM5_RECV_CAPACITY_SCALE_PPM')
        trigger=environment.get('BEAM_STREAM4_TRIGGER_CANDIDATES')
        rings=environment.get('BEAM_RING_COUNT') if ring_depth_tuning else None
        return cls(beam,world,parents,moves,storage,alignment=alignment,
            ring_depth_tuning=ring_depth_tuning, requested_rings=None if rings is None else int(rings),
            capacity_ppm=int(environment.get('BEAM_SHARD_CAPACITY_SCALE_PPM','1000000')),
            receive_ppm=None if receive is None else int(receive),
            spill_capacity=int(environment.get('BEAM_GLOBAL_SPILL_CAPACITY','0')),
            trigger_candidates=None if trigger is None else int(trigger),
            stream3_owner_tiled=environment.get('BEAM_STREAM3_OWNER_TILED')=='1',
            stream5_shared_slot=environment.get('BEAM_STREAM5_SHARED_SLOT')=='1',
            single_frontier=environment.get('BEAM_SINGLE_FRONTIER')=='1')

def owner_receive(shape, candidates):
    """Return physical storage and the one-wave credit used by the dispatcher."""
    storage = max(candidates, ceil_div(candidates * (shape.receive_ppm or 1_000_000), 1_000_000))
    credit = min(storage, max(candidates, shape.spill_capacity), (shape.gpus - 1) * candidates)
    return storage, credit


def ring_pool_limit(environment):
    """Only the caller can impose a pool ceiling on the adaptive planner."""
    if 'BEAM_RING_COUNT_LIMIT' not in environment:return None
    value=environment['BEAM_RING_COUNT_LIMIT']
    try:limit=int(value)
    except (TypeError,ValueError):raise ValueError('invalid BEAM_RING_COUNT_LIMIT') from None
    if not 1<=limit<2**32:raise ValueError('invalid BEAM_RING_COUNT_LIMIT')
    return limit


def geometry(shape,shards,staging_slots=2,sort_slots=1,*,physical_ring_limit=None,flush_floor=0):
    for value in (shards,staging_slots,sort_slots):
        if type(value) is not int or value<=0:raise ValueError('positive geometry required')
    if type(flush_floor) is not int or flush_floor<0:raise ValueError('invalid Stream4 flush floor')
    effective=shape.requested_beam
    aligned=round_up(effective,shape.gpus*shards*shape.alignment)
    local=ceil_div(effective,shape.gpus)
    if local>=2**32 or 2*shards>=2**32:
        raise ValueError('local index or physical shard count exceeds uint32')
    logical=ceil_div(ceil_div(aligned,shape.gpus),shards)
    q=staging_slots*shape.native_b_micro*shape.moves
    # The storage slab is aligned. Only real parents can consume rings.
    rounds=ceil_div(local,shape.native_b_micro*staging_slots)
    if physical_ring_limit is not None and (
            type(physical_ring_limit) is not int or not 1<=physical_ring_limit<2**32):
        raise ValueError('physical_ring_limit must be a positive uint32')
    if shape.ring_depth_tuning:
        # S1 produces one group while the sole S3 consumer retains another
        # through S5. Extra rings absorb measured jitter, not extra lanes.
        ceiling = physical_ring_limit or (2**32-1)
        if shape.requested_rings is not None and shape.requested_rings > ceiling:
            raise ValueError("BEAM_RING_COUNT exceeds the configured or ABI limit")
        rings=min(shape.requested_rings or 2, rounds, ceiling)
    else:
        # Mirror the historical native ABI only when it owns ring placement.
        rings=min(ceil_div(logical*staging_slots,q),rounds,physical_ring_limit or 16)
    if rings*staging_slots>=2**32:
        raise ValueError("physical ring slot index exceeds uint32")
    shared=shape.gpus>1 and shape.stream5_shared_slot
    tiled=shape.gpus>1 and shape.stream3_owner_tiled
    recv,credit=owner_receive(shape,q)
    reserve=q+credit
    capacity=round_up(max(logical+reserve,flush_floor,shape.trigger_candidates or 0,
        ceil_div(logical*shape.capacity_ppm,1_000_000)),shape.alignment)
    if effective>=2**64 or q>=2**32 or rings>=2**32 or capacity>(2**31-1)//2:
        raise ValueError('native/CUB integer range exceeded')
    # The shared receiver borrows local_pending after local publication only
    # when its entire receive slab fits. A larger explicit scale needs storage.
    network_slots=rings if shape.gpus>1 and not shared else 1
    alias=shared and recv<=q
    prefix_pending=32*q
    prefix_ring_network=20*rings*q+32*network_slots*(q+(0 if alias else recv))
    # Owner tiling borrows existing words. Native CUB queries the extra scan
    # and takes the maximum with its other temporary storage requirements.
    scan_items=0
    if tiled:
        tiles=ceil_div(q,256 if shape.gpus<=128 else 512)
        scan_items=tiles if shape.gpus==2 else tiles*shape.gpus
    # Each live sort slot uses two 16-byte hashes, two 32-byte values
    # and a uint32 flag per row. Histogram keys and counts reuse the hashes.
    sort_bytes=2*16+2*32+4
    prefix_sort=sort_bytes*sort_slots*capacity
    prefix_union=sort_bytes*2*capacity
    current_frontier=local*shape.state_bytes
    survivors=64*shards*capacity # two A/B physical copies, CandidateMeta32
    histograms=16*shards*307201 # two uint32 bins on each A/B physical shard
    # The selected prefix and the final flags are live until filtering ends.
    # Two persistent uint32 arrays (logical map and free slots) and two
    # temporary arrays (grouped children and next map) replace one state slab.
    # The native planner additionally accounts for the snapshot and CUB.
    persistent_map=8*local if shape.single_frontier else 0
    materialize=8*local if shape.single_frontier else current_frontier
    # Survivors outlive union and the exact selection. The phase-3 state or
    # index suffix can share retired records, but never the histogram tail.
    records=survivors//32
    # The caller may allow packed history. Use its smallest legal stride
    # for this K even if a legacy consumer will need the full CandidateMeta.
    # HistoryBackpointerLayout packs a parent index, two ranks and one move.
    history_bits=(local-1).bit_length()+2*(shape.gpus-1).bit_length()+(shape.moves-1).bit_length()
    history_stride=4 if history_bits<=32 else 8
    # The packed donor and the compact receiver overlap in time. On one
    # rank selection instead writes a history link and a FinalRequest per slot.
    selected=(history_stride*min(effective,records) if shape.gpus>1
              else (history_stride+16)*local)
    select_prefix=selected+4*records+8*ceil_div(records,256)
    # Omit the per-rank exchange slots, solve gather, alignment and CUB.
    publish_prefix=selected+(history_stride*local if shape.gpus>1 else 0)
    active=max(prefix_pending+prefix_ring_network+prefix_sort,prefix_union,
               select_prefix,publish_prefix)
    scratch_named=max(active+survivors,publish_prefix+materialize)
    lower=current_frontier+persistent_map+scratch_named+histograms
    return dict(requested_beam=shape.requested_beam,effective_beam=effective,
        padding=aligned-effective,local_parents=local,shards=shards,
        staging_slots=staging_slots,sort_slots=sort_slots,transaction_candidates=q,
        logical_shard=logical,physical_shard_capacity=capacity,ring_count=rings,
        stream3_rounds=rounds,
        physical_stream1_slots=rings*staging_slots,
        owner_batch_reserve=reserve,receive_wave_credit=credit,owner_tiled_scan_items=scan_items,
        stream5_slot_count=network_slots,receive_aliases_local_pending=alias,
        local_pending_bytes=prefix_pending,
        receive_candidates_per_slot=recv,current_frontier_bytes=current_frontier,
        frontier_map_bytes=persistent_map,materialization_state_or_map_bytes=materialize,
        ring_network_bytes=prefix_ring_network,sort_named_bytes=prefix_sort,
        union_named_bytes=prefix_union,survivor_bytes=survivors,
        selection_prefix_bytes=select_prefix,publication_prefix_bytes=publish_prefix,
        history_min_entry_bytes=history_stride,
        histogram_bytes=histograms,named_memory_lower_bound_bytes=lower,
        native_admission_verified=False,performance_verified=False)

def memory_shortlist(shape,*,staging_slots=2,sort_slots=1,limit=None,
                     effective_beam=None,budget_bytes=None,physical_ring_limit=None,flush_floor=0):
    """Return the minimum named-storage seed or the caller's best N seeds.

    For fixed ceil(local / (alignment * shards)), the slab, ring count and
    per-lane scratch are constant. The histogram grows strictly with every
    shard. All other named terms are constant or nondecreasing. Only the first
    N counts in each such interval can enter a top-N list. This argument is
    about the named lower bound, never about actual device time or admission.
    """
    import heapq
    if limit is not None and (type(limit) is not int or limit<1):
        raise ValueError('limit must be positive')
    if effective_beam is not None and effective_beam!=shape.requested_beam:
        return []
    local=ceil_div(shape.requested_beam,shape.gpus)
    if local>=2**32:
        return []
    count=1 if limit is None else limit
    last=(2**32-1)//2  # two physical banks per logical shard
    if budget_bytes is not None:
        # Two uint32 histograms per bank, even for an empty shard.
        last=min(last,budget_bytes//(16*307201))
    units=ceil_div(local,shape.alignment)
    def seeds():
        first=1
        while first<=last:
            slab=ceil_div(units,first)
            end=min(last,(units-1)//(slab-1)) if slab>1 else last
            for shards in range(first,min(end+1,first+count)):
                try:
                    row=geometry(shape,shards,staging_slots,sort_slots,
                                 physical_ring_limit=physical_ring_limit,flush_floor=flush_floor)
                except ValueError:
                    # Invalid slab, transaction and ring limits are constant here.
                    break
                if budget_bytes is not None and row['named_memory_lower_bound_bytes']>budget_bytes:
                    break
                yield row
            first=end+1
    return heapq.nsmallest(count,seeds(),key=lambda r:(
        r['named_memory_lower_bound_bytes'],r['padding'],r['shards']))


def linear_service_batch(arrival_per_second,launch_seconds,seconds_per_item,
                         *,utilization=None,alignment=1024):
    """Smallest aligned Q with stable linear service.

    Without an explicit utilization target require lambda*(alpha/Q+beta)<1.
    A caller-specified target below one uses a non-strict upper bound.
    Work in exact ratios of the supplied values at the equality boundary.
    """
    from fractions import Fraction
    values=(arrival_per_second,launch_seconds,seconds_per_item)
    if not all(math.isfinite(v) for v in values):raise ValueError('finite service inputs required')
    if arrival_per_second<=0 or launch_seconds<0 or seconds_per_item<0:
        raise ValueError('invalid service inputs')
    if utilization is not None and not 0<utilization<1:
        raise ValueError('invalid utilization target')
    if type(alignment) is not int or alignment<=0:raise ValueError('positive alignment required')
    rate,launch,per_item=map(Fraction,values)
    target=Fraction(1 if utilization is None else utilization)
    slack=target-rate*per_item
    if not slack and not launch and utilization is not None:
        return alignment
    if slack<=0:raise ValueError('consumer throughput bottleneck; larger buffer cannot fix it')
    units=rate*launch/(slack*alignment)
    required=math.floor(units)+1 if utilization is None else math.ceil(units)
    return alignment*max(1,required)


def staging_from_release_latency(release_p90_seconds,producer_batch_seconds):
    if not all(math.isfinite(x) and x>0 for x in (release_p90_seconds,producer_batch_seconds)):
        raise ValueError('positive measured durations required')
    return max(2,1+math.ceil(release_p90_seconds/producer_batch_seconds))

