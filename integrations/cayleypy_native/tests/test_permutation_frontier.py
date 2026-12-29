from types import SimpleNamespace

from multigpubeamsearch.permutation_frontier import layer_domain


def test_alignment_and_action_order_jointly_bound_large_words():
    n=120
    values=tuple(range(n))
    right=values[1:]+values[:1]
    left=values[-1:]+values[:-1]
    contract=SimpleNamespace(generators=(right,left,right),start=values)
    # Rotations by +/-1 agree modulo parity. There are exactly n/2
    # distinct rotations per sufficiently long layer, not (n/2)! squared.
    domain=layer_domain(contract,ceiling=10**9)
    assert domain['block_sizes']==[n//2,n//2]
    assert domain['block_arrangements']>10**100
    assert domain['upper_bound']==domain['relative_action_order']==n//2
    assert domain['distinct_operations']==2 and domain['closure_complete']
    assert not domain['reachable_orbit_verified']
    limited=layer_domain(contract,ceiling=10**9,depth=2)
    assert limited['upper_bound']==3 and not limited['closure_complete']
    assert limited['relative_action_order'] is None
    monochrome=SimpleNamespace(generators=contract.generators,start=(0,1)*(n//2))
    assert layer_domain(monochrome,ceiling=10**9)['upper_bound']==1


def test_sifting_requires_conjugates_and_noncommuting_products():
    # The first differences alone generate a group of order 3. Conjugation
    # and closure yield all 12 even relative actions. Independent oracle:
    # exhaust the finite sequence of exact layers, retaining no paths.
    start=(0,1,2,3)
    ops=((1,2,3,0),(1,0,2,3))
    contract=SimpleNamespace(generators=ops,start=start)
    domain=layer_domain(contract,ceiling=24)
    frontier=frozenset([start])
    layers=set()
    while frontier not in layers:
        layers.add(frontier)
        frontier=frozenset(tuple(x[i] for i in g) for x in frontier for g in ops)
    assert max(map(len,layers))==domain['relative_action_order']==12
    assert domain['upper_bound']==12
    # Interrupting the chain is safe only if the external ceiling survives.
    assert layer_domain(contract,ceiling=5)['upper_bound']==5


def test_depth_limit_counts_reduced_spellings_without_quotienting_states():
    n=120
    x=tuple(range(n))
    left=x[1:]+x[:1]
    right=x[-1:]+x[:-1]
    swap=(1,0)+x[2:]
    # Every nonempty reduced word has three choices then two per step.
    # Only lengths with the same parity contribute to a layer.
    domain=layer_domain(SimpleNamespace(start=x,generators=(left,right,swap)),
                        ceiling=10**10,depth=20)
    assert domain['word_ceiling']==domain['upper_bound']==2**21-1
    assert layer_domain(SimpleNamespace(start=x,generators=(left,right)),
                        ceiling=10**10,depth=10**12)['upper_bound']==60


def test_exact_layers_respect_reduced_count_with_partial_inverses_and_idle():
    from itertools import combinations
    x=tuple(range(6))
    a,b=x[1:]+x[:1],x[-1:]+x[:-1]
    ops=(x,a,b,(1,0)+x[2:],a[1:]+a[:1])
    for length in range(1,len(ops)+1):
        for alphabet in combinations(ops,length):
            c=SimpleNamespace(start=x,generators=alphabet)
            layer={x}
            peak=1
            for depth in range(7):
                result=layer_domain(c,ceiling=10**6,depth=depth)
                peak=max(peak,len(layer))
                assert peak<=result['upper_bound']<=len(alphabet)**depth
                layer={tuple(v[i] for i in g) for v in layer for g in alphabet}
    # These two distinct commuting generators have no inverses in the list.
    cc=SimpleNamespace(start=x,generators=(a,a[1:]+a[:1]))
    assert layer_domain(cc,ceiling=100,depth=3)['word_ceiling']==4


def test_synchronized_strips_and_one_independent_move():
    m, copies = 15, 8
    start = ((1,) + (0,) * (m - 1)) * copies

    def swap(column, strips):
        move = list(range(len(start)))
        for strip in range(strips):
            i = strip * m + column
            move[i], move[i + 1] = move[i + 1], move[i]
        return tuple(move)

    moves = tuple(swap(i, copies) for i in range(m - 1))
    graph = SimpleNamespace(start=start, generators=moves)
    # One marker per strip, all moved together. Swapping two zeros
    # pads any shorter path to the requested depth.
    depth = 2 * (m - 1)
    domain = layer_domain(graph, ceiling=2**32 - 1, depth=depth)
    assert domain['block_arrangements'] == m**copies
    assert domain['upper_bound'] == domain['relative_action_positions'] == m

    # The isolated swap separates the first marker from all the others.
    # After separating, diagonal adjacent swaps can send the two markers
    # to any ordered pair of distinct columns in at most 2*m-3 steps.
    graph.generators = moves + (swap(0, 1),)
    split = layer_domain(graph, ceiling=2**32 - 1, depth=depth)
    assert split['relative_action_positions'] == 2*m
    assert split['upper_bound'] == m*m


def test_reversed_orbits_with_many_to_one_labels_and_a_changed_root():
    from multigpubeamsearch.inference_domain import expansion_domain
    from multigpubeamsearch.resident_geometry import ResidentGeometry

    # All strips follow the same adjacent swaps. The outside strips
    # use reversed coordinates. Six steps including idle realize all S4.
    def swap(column):
        move = list(range(12))
        for i in (2 - column, 4 + column, 10 - column):
            move[i], move[i + 1] = move[i + 1], move[i]
        return tuple(move)

    moves = (tuple(range(12)),) + tuple(swap(i) for i in range(3))
    fine = (0, 0, 1, 2)
    root = (4, 3, 3, 3) + fine + fine[::-1]
    graph = SimpleNamespace(start=root, generators=moves)
    # Exact equality removes the last strip. The first is a function
    # of the middle with 0 and 1 both mapped to 3, and 2 mapped to 4.
    published = layer_domain(graph, ceiling=100, depth=6)
    assert published["upper_bound"] == 12  # 4! / 2!
    assert published["relative_action_positions"] == 4
    limits = dict(legal=100, probe_cap=100, bounds={})
    direct = expansion_domain(limits, graph, 2, 6)
    assert direct == expansion_domain(limits, graph, 2, 6, published=published)
    assert direct["probe_cap"] == 6
    assert graph.start == root and graph.generators == moves

    # Mark just one of the two zeros. Both orders become distinguishable,
    # even though every strip retains the same color counts as before.
    changed = SimpleNamespace(start=(3, 3, 3, 4) + root[4:], generators=moves)
    split = layer_domain(changed, ceiling=100, depth=6)
    assert split["upper_bound"] == 24 and split["relative_action_positions"] == 8
    prepared = ResidentGeometry(root, 2, 6, False, (100, 100, 12, 12), None)
    assert not prepared.accepts(changed)


def test_projected_parent_words_when_reusing_the_publication_bound():
    from multigpubeamsearch.inference_domain import expansion_domain

    # The +8 and +1 shifts differ only on copies of the same labels.
    # On the seven classes there are two opposite shifts. At depth four
    # they have five distinct products, but only four enter the last expansion.
    graph = SimpleNamespace(start=tuple(range(7))*2,
        generators=tuple(tuple((i+s) % 14 for i in range(14)) for s in (1, -1, 8)))
    published = layer_domain(graph, ceiling=100, depth=4)
    assert published['distinct_operations'] == 3
    assert published['position_quotient']['distinct_operations'] == 2
    assert published['upper_bound'] == 5
    limits = dict(legal=100, probe_cap=100, bounds={})
    direct = expansion_domain(limits, graph, 2, 4)
    reused = expansion_domain(limits, graph, 2, 4, published=published)
    assert reused == direct and reused['probe_cap'] == 2
