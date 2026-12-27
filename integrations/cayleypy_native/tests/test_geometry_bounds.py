"""Bounds for ordinary admission and the independent storage estimator."""
from multigpubeamsearch.beam_geometry import Shape, geometry, linear_service_batch, memory_shortlist


def test_storage_alignment_does_not_generate_dispatch_work():
    small = Shape(60, 2, 30, 3, 128)
    row = geometry(small, 4, 1, 4, physical_ring_limit=16)
    assert row['logical_shard'] == 1024 and row['local_parents'] == 30
    assert row['ring_count'] == row['stream3_rounds'] == 1
    partial = geometry(Shape(61, 2, 30, 3, 128), 4, 1, 4, physical_ring_limit=16)
    assert partial['ring_count'] == partial['stream3_rounds'] == 2


def test_interval_shortlist_matches_every_distinct_slab_plus_caller_tail():
    shape = Shape(1031, 3, 2, 2, 96, alignment=1)
    # Beyond ceil(K/world) the slab never shrinks again. Only consecutive
    # counts up to the caller's requested number can enter its result.
    count = 6
    rows = [geometry(shape, s, 2, 1, physical_ring_limit=7)
            for s in range(1, (shape.requested_beam+shape.gpus-1)//shape.gpus + count)]
    rows.sort(key=lambda r:(r['named_memory_lower_bound_bytes'], r['padding'], r['shards']))
    assert memory_shortlist(shape, physical_ring_limit=7, limit=count) == rows[:count]
    assert memory_shortlist(shape, physical_ring_limit=7) == rows[:1]
    assert not memory_shortlist(shape, physical_ring_limit=7,
                                budget_bytes=rows[0]['named_memory_lower_bound_bytes']-1)


def test_unbounded_by_old_shard_count_and_queue_margin():
    # Ask for more distinct choices than the entire former domain.
    shape = Shape(3_000_000_000, 128, 8192, 30, 160)
    seeds = memory_shortlist(shape, sort_slots=4, physical_ring_limit=16, limit=129)
    assert len({row['shards'] for row in seeds}) == 129
    assert max(row['shards'] for row in seeds) > 128
    # At Q=4 service exactly matches arrivals. Strict stability needs Q=5.
    assert linear_service_batch(1, 2, .5, alignment=1) == 5
    assert linear_service_batch(1, 2, .5, utilization=.75, alignment=1) == 8
