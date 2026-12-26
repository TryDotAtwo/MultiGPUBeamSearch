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
    assert limited['upper_bound']==4 and not limited['closure_complete']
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
