#include "../src/state_identity.hpp"
#include <algorithm>
#include <cassert>
#include <iostream>
#include <numeric>

using namespace beam;

namespace {
using Moves = std::vector<std::uint8_t>;
void append(Moves& moves, Generator g) {
    moves.insert(moves.end(), g.begin(), g.end());
}
Generator identity() {
    Generator g{};
    std::iota(g.begin(), g.begin() + STATE_LEN, 0);
    return g;
}
}

int main() {
    static_assert(STATE_LEN >= 12);
    State128 root{};
    for (std::size_t i = 0; i < STATE_LEN; ++i) root.v[i] = i;
    const auto table = make_deterministic_zobrist(0xC0DEC0DEULL);
    // Rotation and an adjacent transposition generate every permutation
    // of the first eleven positions. Their differences span the 10 x 10
    // zero-row/zero-column parity space. No enumeration of 11! states.
    Moves moves;
    auto g = identity();
    std::rotate(g.begin(), g.begin() + 1, g.begin() + 11);
    append(moves, g);
    g = identity();
    std::swap(g[0], g[1]);
    append(moves, g);
    const auto orbit = state_identity::certify(root, moves, table);
    assert(orbit.injective && orbit.rank == 100 && orbit.images == 202);
    std::cout << "permutations 11! affine_rank=" << orbit.rank << " images=" << orbit.images << "\n";
    static const ZobristTable zero{};
    assert(!state_identity::certify(root, moves, zero).injective);
    assert(state_identity::certify(State128{}, moves, zero).injective);

    // Four distinct rotations have distinct keys here. The affine hull
    // nevertheless contains a dependency that byte-wise XOR would miss.
    // A declined proof must never be reported as an observed collision.
    Moves small;
    g = identity();
    std::rotate(g.begin(), g.begin() + 1, g.begin() + 4);
    append(small, g);
    ZobristTable first{};
    for (unsigned v = 0; v < 4; ++v) first[0][v].lo = v;
    assert(!state_identity::certify(root, small, first).injective);

    Moves full;
    g = identity();
    std::rotate(g.begin(), g.begin() + 1, g.begin() + STATE_LEN);
    append(full, g);
    g = identity();
    std::swap(g[0], g[1]);
    append(full, g);
    const auto large = state_identity::certify(root, full, table);
    static_assert(STATE_LEN > state_identity::key_bits);
    assert(!large.injective && large.images <= 2 * (state_identity::key_bits + 1));
    std::cout << "overcomplete alphabet rank=" << large.rank << " images=" << large.images << "\n";
}
