"""Necessary solution lengths on the exact input permutations.

All tests are one-sided. A nonempty progression cannot certify a path.
"""
from __future__ import annotations

from math import gcd

from .permutation_frontier import _blocks


def _cycles(permutation):
    unseen = set(range(len(permutation)))
    for start in range(len(permutation)):
        if start not in unseen:
            continue
        orbit = []
        j = start
        while j in unseen:
            unseen.remove(j)
            orbit.append(j)
            j = permutation[j]
        yield orbit


def _combine(left, right):
    """Intersect two residue classes, including noncoprime periods."""
    a, m = left
    b, n = right
    g = gcd(m, n)
    if (b - a) % g:
        return None
    q = n // g
    if q == 1:
        return left
    k = ((b - a) // g * pow(m // g, -1, q)) % q
    return a + m * k, m * q


def _alignment(start, center):
    # All rotations carrying start to center form one coset of the
    # stabilizer of start. The first positive period generates it.
    twice = start + start
    n = len(start)
    offset = next((i for i in range(n) if twice[i:i+n] == center), None)
    if offset is None:
        return None
    period = next(i for i in range(1, n+1) if twice[i:i+n] == start)
    return offset, period


def _sign_vector(action, signed):
    """Bit per orbit, with one parity flip per non-leading cycle member."""
    seen = set()
    result = 0
    for bit, orbit in enumerate(signed):
        for v in orbit:
            if v in seen:
                continue
            seen.add(v)
            w = action[v]
            while w not in seen:
                result ^= 1 << bit
                seen.add(w)
                w = action[w]
    return result


def _parities(start, center, generators, signed):
    # The required gather is unique on every distinct-label orbit.
    # A repeated label would allow two signs for the same final colors.
    source = {}
    for orbit in signed:
        positions = {start[i]: i for i in orbit}
        source.update((i, positions[center[i]]) for i in orbit)
    goal = _sign_vector(source, signed)
    reference = _sign_vector(generators[0], signed)
    basis = {}

    def reduce_vector(value):
        while value:
            pivot = value.bit_length() - 1
            if pivot not in basis:
                break
            value ^= basis[pivot]
        return value

    # Signs compose by XOR. A word of length d has vector in
    # (d mod 2)*reference + span{move XOR reference}.
    for move in generators[1:]:
        v = reduce_vector(_sign_vector(move, signed) ^ reference)
        if v:
            basis[v.bit_length() - 1] = v
    return tuple(p for p in (0, 1) if not reduce_vector(goal ^ (p * reference)))


def goal_depths(contract, max_steps):
    """Return constraints on strictly positive lengths, including a suffix.

    GraphContract has checked complete gathers, equal global multisets
    and dimensions. No graph state enumeration or model evaluation.
    """
    start, center = contract.start, contract.center
    moves = tuple(dict.fromkeys(bytes(g) for g in contract.generators))
    blocks = _blocks(moves[0], moves)
    labels = {i: k for k, block in enumerate(blocks) for i in block}
    rotation = [labels[moves[0][block[0]]] for block in blocks]
    cycles = list(_cycles(rotation))
    out = dict(max_steps=max_steps, blocks=len(blocks), orbits=len(cycles))
    progression = (0, 1)
    signed = []

    def colors(state, cycle):
        return tuple(tuple(sorted(state[i] for i in blocks[b])) for b in cycle)

    for k, cycle in enumerate(cycles):
        # Every move reads the same successor block on this cycle, so
        # d gathers rotate its word of multisets by exactly d places.
        constraint = _alignment(colors(start, cycle), colors(center, cycle))
        if constraint is None:
            return dict(out, excluded=True, reason='different_block_colors', cycle=k)
        combined = _combine(progression, constraint)
        if combined is None:
            return dict(out, excluded=True, reason='incompatible_block_shifts',
                        cycle=k, previous=progression, required=constraint)
        progression = combined
        orbit = tuple(i for b in cycle for i in blocks[b])
        if len(orbit) > 1 and len({start[i] for i in orbit}) == len(orbit):
            signed.append(orbit)

    out['signed_orbits'] = len(signed)
    if signed:
        parity = _parities(start, center, moves, signed)
        if not parity:
            return dict(out, excluded=True, reason='incompatible_orbit_signs')
        if len(parity) == 1:
            combined = _combine(progression, (parity[0], 2))
            if combined is None:
                return dict(out, excluded=True, reason='incompatible_sign_and_shift',
                            previous=progression, required_parity=parity[0])
            progression = combined
    offset, period = progression
    first = offset or period
    count = 0 if first > max_steps else 1 + (max_steps - first) // period
    return dict(out, excluded=not count, reason='necessary_only' if count else 'outside_depth_budget',
                first=first, period=period, count=count)
