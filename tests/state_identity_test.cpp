#include "../src/state_identity.hpp"
#include "../tools/goal_suffix.hpp"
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

// Three disjoint swaps a,b,c. The child ab and the ball member c share
// a key, although the four states of the radius-one ball are distinct.
void provisional_goal(const State128& goal) {
    struct Word { std::uint64_t moves; std::uint8_t len; };
    const auto word = [](std::uint32_t id) -> Word {
        if (!id) return {};
        if (id <= 3) return {id - 1U, 1};
        const auto pair = id - 4U;
        return {pair / 3 + ((pair % 3) << 5), 2};
    };
    const auto apply = [](State128 state, Word path) {
        for (unsigned i = 0; i < path.len; ++i) {
            const auto p = 2 * ((path.moves >> (5 * i)) & 31U);
            std::swap(state.v[p], state.v[p + 1]);
        }
        return state;
    };
    static ZobristTable keys{};
    keys[0][1].lo = 1;
    keys[2][3].lo = 2;
    keys[4][5].lo = 3;
    const auto child = apply(goal, word(5));  // ab
    const auto reported = hash_state(child, keys);
    assert(reported == hash_state(apply(goal, word(3)), keys));
    const auto ball = [&](Hash128 key) { return std::optional<Word>(word(static_cast<std::uint32_t>(key.lo))); };
    const auto probe = [&](unsigned count, bool canonical) {
        return goal_suffix::confirm(child, goal, keys, reported, 0, count, canonical,
                                    word, ball, apply);
    };
    assert(!probe(1, false)); // False K1 hit alone cannot finish the depth.
    const auto original = probe(4, false);
    const auto split = probe(4, true);
    assert(original && original->id == 1 && original->endpoint.lo == 2); // a,b
    assert(split && split->id == 2 && split->endpoint.lo == 1);          // b,a
    // With K1=0 the direct kernel would first report ab. Under the same
    // total radius the canonical completion must still be ba.
    const auto direct = goal_suffix::confirm(
        child, goal, keys, hash_state(goal, keys), 5, 13, true, word,
        [](Hash128) { return std::optional<Word>(Word{}); }, apply);
    assert(direct && direct->id == 7 && direct->distance == split->distance);
}
}

int main() {
    static_assert(STATE_LEN >= 12);
    State128 root{};
    for (std::size_t i = 0; i < STATE_LEN; ++i) root.v[i] = i;
    provisional_goal(root);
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
