from dataclasses import replace

import pytest
from multigpubeamsearch.beam_geometry import Shape,geometry,memory_shortlist,ring_pool_limit


def test_large_frontier_pool_bound_keeps_logical_capacity():
    shape=Shape(55_050_240,2,64,24,112,single_frontier=True)
    legacy=geometry(replace(shape,ring_depth_tuning=False),3,2,1,physical_ring_limit=2**32-1)
    bounded=geometry(shape,3,2,1,physical_ring_limit=16)
    assert legacy['ring_count']>5000 and bounded['ring_count']==2
    for field in ('effective_beam','local_parents','logical_shard','physical_shard_capacity',
                  'transaction_candidates','survivor_bytes','histogram_bytes'):
        assert bounded[field]==legacy[field]
    assert bounded['ring_network_bytes']<legacy['ring_network_bytes']
    assert bounded['named_memory_lower_bound_bytes']<legacy['named_memory_lower_bound_bytes']
    budget=bounded['named_memory_lower_bound_bytes']
    rows=memory_shortlist(shape,staging_slots=2,sort_slots=1,
        effective_beam=bounded['effective_beam'],budget_bytes=budget,physical_ring_limit=16)
    # Check all counts affordable even if only the histograms were live.
    per_shard = bounded['histogram_bytes'] // bounded['shards']
    expected=min(geometry(shape,s,2,1,physical_ring_limit=16)['named_memory_lower_bound_bytes']
                 for s in range(1,budget//per_shard + 1))
    assert rows and rows[0]['named_memory_lower_bound_bytes']==expected
    assert all(row['ring_count']==2 and row['named_memory_lower_bound_bytes']<=budget
               and row['effective_beam']==shape.requested_beam for row in rows)
    assert not memory_shortlist(shape,staging_slots=2,sort_slots=1,physical_ring_limit=16,
                                effective_beam=bounded['effective_beam'],budget_bytes=expected-1)
    assert legacy['named_memory_lower_bound_bytes']>budget
    assert geometry(replace(shape,requested_rings=33),3,2,1)['ring_count']==33


def test_ring_savings_can_be_hidden_by_publication():
    # With two frontiers the publication peak includes the second state slab.
    # A state slab large enough to cover the unbounded stream prefix
    # makes both variants publication-bound, independent of packing.
    shape=Shape(55_050_240,2,64,24,112)
    probe=geometry(replace(shape,ring_depth_tuning=False),3,2,1,physical_ring_limit=2**32-1)
    live=probe['named_memory_lower_bound_bytes']-probe['current_frontier_bytes']-probe['histogram_bytes']
    slab=live-probe['publication_prefix_bytes']
    shape=replace(shape,state_bytes=16*((slab+16*probe['local_parents']-1)//(16*probe['local_parents'])))
    unbounded=geometry(replace(shape,ring_depth_tuning=False),3,2,1,physical_ring_limit=2**32-1)
    bounded=geometry(shape,3,2,1,physical_ring_limit=16)
    assert unbounded['ring_network_bytes']>bounded['ring_network_bytes']
    for row in (unbounded, bounded):
        publication = (row['current_frontier_bytes'] + row['histogram_bytes'] +
                       row['publication_prefix_bytes'] + row['materialization_state_or_map_bytes'])
        assert row['named_memory_lower_bound_bytes']==publication
    assert unbounded['named_memory_lower_bound_bytes']==bounded['named_memory_lower_bound_bytes']


def test_pool_policy_and_explicit_override():
    assert ring_pool_limit({}) is None
    assert ring_pool_limit({'BEAM_RING_COUNT_LIMIT':'33'})==33
    assert ring_pool_limit({'BEAM_STREAM1_EXECUTOR':'cutlass'}) is None
    assert ring_pool_limit({'BEAM_STREAM1_EXECUTOR':'libtorch_eager'}) is None
    assert ring_pool_limit({'BEAM_BLEND_DIR':'/weights'}) is None
    assert ring_pool_limit({'BEAM_STREAM1_EXECUTOR':'libtorch_eager','BEAM_RING_COUNT_LIMIT':'1'})==1
    for value in ('0','-1','4294967296','oops'):
        with pytest.raises(ValueError):ring_pool_limit({'BEAM_RING_COUNT_LIMIT':value})


def test_only_real_groups_need_buffers_and_legacy_pool_remains_compatible():
    shape=Shape(2*64*3+1,2,64,8,32,alignment=1)
    assert geometry(shape,8,3)['ring_count']==2  # many shards, one partial second group
    assert geometry(replace(shape,requested_rings=30),8,3)['ring_count']==2
    assert geometry(shape,8,3,physical_ring_limit=1)['ring_count']==1
    assert geometry(replace(shape,ring_depth_tuning=False),8,3)['ring_count']==1
    with pytest.raises(ValueError,match="limit"):
        geometry(replace(shape,requested_rings=4),8,3,physical_ring_limit=3)
    with pytest.raises(ValueError,match="slot index"):
        geometry(Shape(2**32-1,1,1,1,32,requested_rings=2**31),16,2)


def test_owner_reserve_and_physical_receive_storage():
    from multigpubeamsearch.options import NativeOptions, owner_environment
    selected=NativeOptions(stream3_owner_tiled=True,stream5_shared_slot=True)
    def plan(options, **overrides):
        env=dict(owner_environment(options,2),BEAM_GLOBAL_SPILL_SCALE_PPM='9999999',**overrides)
        shape=Shape.from_environment(32768,2,128,4,160,alignment=1024,environment=env)
        return geometry(shape,2)
    legacy=plan(NativeOptions())
    shared=plan(selected)
    # B=1024, 8192 logical rows per shard. Local and remote rows can coincide.
    assert legacy['physical_shard_capacity']==8192+1024+1024
    assert shared['physical_shard_capacity']==8192+1024+1024
    assert legacy['stream5_slot_count']==legacy['ring_count']==2
    assert shared['stream5_slot_count']==1 and shared['receive_aliases_local_pending']
    assert shared['ring_network_bytes']==20*shared['ring_count']*1024+32*1024
    assert shared['owner_tiled_scan_items']==4
    larger=plan(selected,BEAM_STREAM5_RECV_CAPACITY_SCALE_PPM='1500000')
    # A larger allocation cannot make the only peer send more.
    assert larger['receive_candidates_per_slot']==1536
    assert larger['owner_batch_reserve']==1024+1024
    assert larger['receive_wave_credit']==1024
    assert not larger['receive_aliases_local_pending']
    assert larger['ring_network_bytes']==shared['ring_network_bytes']+32*1536
    assert owner_environment(selected,1)=={}
    single=Shape(8192,1,128,4,160)
    assert geometry(single,2)['physical_shard_capacity']==4096+1024
    assert geometry(single,2,flush_floor=8192)['physical_shard_capacity']==8192


def test_wire_policy_is_explicit_and_skips_single_rank():
    from multigpubeamsearch.options import NativeOptions, owner_environment

    for enabled in (True, False):
        options = NativeOptions(stream5_compact_wire=enabled)
        assert owner_environment(options, 1) == {}
        assert owner_environment(options, 128)['BEAM_STREAM5_COMPACT_WIRE'] == str(int(enabled))
    with pytest.raises(ValueError, match="stream5_compact_wire"):
        NativeOptions(stream5_compact_wire=1)


def test_single_frontier_placement_and_rust_options_boundary():
    from multigpubeamsearch.options import NativeOptions, owner_environment, _CUDA_FLAGS
    from multigpubeamsearch.rust_control import options_descriptor

    assert owner_environment(NativeOptions(), 2) == {}
    single = NativeOptions(single_frontier=True)
    assert owner_environment(single, 1) == {'BEAM_SINGLE_FRONTIER': '1'}
    env = owner_environment(single, 128)
    assert env == {'BEAM_SINGLE_FRONTIER': '1', 'BEAM_FINAL_BIRTH_PLACEMENT': '1'}
    assert owner_environment(NativeOptions(final_birth_placement=True), 2) == {
        'BEAM_FINAL_BIRTH_PLACEMENT': '1'}
    ordinal = NativeOptions(single_frontier=True, final_birth_placement=False)
    assert owner_environment(ordinal, 2) == {
        'BEAM_SINGLE_FRONTIER': '1', 'BEAM_FINAL_BIRTH_PLACEMENT': '0'}
    for world in (1, 2):
        assert owner_environment(NativeOptions(single_frontier=False), world) == {
            'BEAM_SINGLE_FRONTIER': '0'}
    opts = NativeOptions(single_frontier=True, stream5_compact_wire=True)
    assert not set(options_descriptor(opts)).intersection(_CUDA_FLAGS)
    for name in ('single_frontier', 'final_birth_placement'):
        with pytest.raises(ValueError, match=name):
            NativeOptions(**{name: 1})
    shape = Shape.from_environment(3_000_000_000, 128, 128, 24, 160,
                                   alignment=1024, environment=env)
    info = geometry(shape, 8, physical_ring_limit=16)
    assert info['frontier_map_bytes'] == info['materialization_state_or_map_bytes'] == 8 * info['local_parents']
    assert info['effective_beam'] == 3_000_000_000
    selected_records = min(info['survivor_bytes'] // 32, info['effective_beam'])
    assert info['selection_prefix_bytes'] >= selected_records * 8 + info['survivor_bytes'] // 8
    # Parent index, two 7-bit ranks and 5 move bits need a 64-bit record.
    assert info['history_min_entry_bytes'] == 8
    assert info['publication_prefix_bytes'] == 8 * (selected_records + info['local_parents'])
    assert info['named_memory_lower_bound_bytes'] >= (
        info['current_frontier_bytes'] + info['frontier_map_bytes'] + info['histogram_bytes']
        + info['survivor_bytes'] + max(info['selection_prefix_bytes'], info['publication_prefix_bytes']))


@pytest.mark.parametrize("world,beam,stride", [(1, 10**6, 4), (2, 10**6, 4), (2, 3*10**9, 8)])
def test_final_storage_floor_tracks_legal_history_stride(world, beam, stride):
    row = geometry(Shape(beam, world, 256, 3, 128), 4, 1, 1)
    local = row["local_parents"]
    donors = min(beam, row["survivor_bytes"] // 32)
    selected = (stride + 16) * local if world == 1 else stride * donors
    assert row["publication_prefix_bytes"] == selected + (stride * local if world > 1 else 0)
