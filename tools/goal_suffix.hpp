#pragma once

#include "../src/hash.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <utility>

namespace beam::goal_suffix {

struct Match {
    Hash128 endpoint;
    std::uint32_t id;
    std::uint32_t distance;
};

// The caller validates the GPU hit against the parent of this depth. The
// inverse BFS retained one shortest packed path per key and has ruled out
// collisions *inside* the ball. Other states can still share a ball key.
// Replaying its suffix proves equality because every move is a permutation.
template<class WordAt, class Backward, class Apply>
std::optional<Match> confirm(
    const State128& child, const State128& goal, const ZobristTable& table,
    Hash128 reported, std::uint32_t first, std::uint64_t count, bool canonical,
    WordAt word_at, Backward backward, Apply apply) {
    if (first >= count || count > UINT32_MAX)
        throw std::logic_error("invalid Stream2 goal suffix extent");
    std::optional<Match> best;
    std::pair<std::uint64_t, std::uint64_t> order{};
    std::uint32_t length = 0;
    // Any real hit would have passed the GPU lookup. A false hit can
    // conceal a later one, but no earlier word needs to be retried.
    for (std::uint64_t i = first; i < count; ++i) {
        const auto id = static_cast<std::uint32_t>(i);
        const auto front = word_at(id);
        if (best && front.len != length) break;
        const State128 middle = apply(child, front);
        const auto key = hash_state(middle, table);
        if (i == first && !(key == reported))
            throw std::logic_error("Stream2 goal hit differs from its parent and moves");
        const auto back = backward(key);
        if (!back) {
            if (i == first) throw std::logic_error("Stream2 hit missing from inverse BFS");
            continue;
        }
        const State128 final = apply(middle, *back);
        if (!std::equal(goal.v, goal.v + STATE_LEN, final.v)) continue;
        const auto distance = static_cast<std::uint32_t>(front.len) + back->len;
        // For a first exact hit with nonempty front, the middle is on
        // the outer sphere. Otherwise its predecessor was already in the
        // ball. So tied completions have equal front and back lengths.
        // Low bits store the first move. Comparing back, then front, as
        // integers gives the inverse BFS order, even across K1/K2 splits.
        const auto candidate = std::make_pair(back->moves, front.moves);
        if (!best || candidate < order) {
            best = Match{key, id, distance};
            order = candidate;
            length = front.len;
        }
        if (!canonical || !length) break;
    }
    return best;
}

} // namespace beam::goal_suffix
