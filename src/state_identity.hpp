#pragma once

#include "hash.hpp"

#include <array>
#include <bitset>
#include <cstdint>
#include <limits>
#include <vector>

namespace beam::state_identity {

// Encode a state as one bit per (position, label). A gather is linear
// on that representation and the runner's Zobrist sum is its linear
// projection to the two words of Hash128. Keep actual reachable states
// as witnesses for a basis of differences from the task's root.
constexpr std::size_t word_bits = std::numeric_limits<std::uint64_t>::digits;
constexpr std::size_t key_bits = 2 * word_bits;
using Combination = std::bitset<key_bits>;
struct Pivot {
    Hash128 key{};
    Combination terms{};
};
struct Certificate {
    bool injective;
    std::size_t rank;
    std::size_t images;
};

inline Hash128 difference(Hash128 a, Hash128 b) {
    return {a.lo ^ b.lo, a.hi ^ b.hi};
}

inline bool exact_relation(const State128& value, const std::vector<State128>& witnesses,
                           const Combination& terms) {
    // Check the entire one-hot difference, not an XOR of label bytes.
    // At most one key-width's worth of selected witnesses is needed.
    const bool root_term = terms.count() % 2 == 0;
    for (std::size_t p = 0; p < STATE_LEN; ++p) {
        std::bitset<STATE_VALUE_PAD> labels;
        labels.flip(value.v[p]);
        if (root_term) labels.flip(witnesses.front().v[p]);
        for (std::size_t j = 1; j < witnesses.size(); ++j)
            if (terms.test(j - 1)) labels.flip(witnesses[j].v[p]);
        if (labels.any()) return false;
    }
    return true;
}

// Every generator takes the root and each retained witness into the
// affine hull under construction. Once the queue drains, the entire hull
// is invariant, including every future layer. Independent projected
// differences then certify injectivity on it. A failed relation only
// declines this sufficient proof. It is not evidence of an actual collision.
inline Certificate certify(const State128& root, const std::vector<std::uint8_t>& generators,
                           const ZobristTable& table) {
    if (generators.empty() || generators.size() % STATE_STORAGE_LEN)
        return {false, 0, 0};
    for (std::size_t p = 0; p < STATE_LEN; ++p) {
        const std::size_t value = root.v[p];
        if (value >= STATE_VALUE_PAD) return {false, 0, 0};
    }
    for (std::size_t p = STATE_LEN; p < STATE_STORAGE_LEN; ++p)
        if (root.v[p] != 0) return {false, 0, 0};
    std::array<Pivot, key_bits> pivots{};
    std::vector<State128> witnesses{root};
    const auto initial = hash_state(root, table);
    std::size_t images = 0;
    for (std::size_t q = 0; q < witnesses.size(); ++q) {
        for (std::size_t move = 0; move < generators.size(); move += STATE_STORAGE_LEN) {
            State128 child{};
            for (std::size_t p = 0; p < STATE_LEN; ++p) {
                const std::size_t source = generators[move + p];
                if (source >= STATE_LEN) return {false, witnesses.size() - 1, images};
                child.v[p] = witnesses[q].v[source];
            }
            ++images;
            auto residual = difference(hash_state(child, table), initial);
            Combination terms;
            bool added = false;
            for (std::size_t bit = 0; bit < key_bits; ++bit) {
                const auto mask = std::uint64_t{1} << (bit % word_bits);
                if (!((bit < word_bits ? residual.lo : residual.hi) & mask)) continue;
                auto& pivot = pivots[bit];
                if (!pivot.key.lo && !pivot.key.hi) {
                    terms.set(witnesses.size() - 1);
                    pivot = {residual, terms};
                    witnesses.push_back(child);
                    added = true;
                    break;
                }
                residual = difference(residual, pivot.key);
                terms ^= pivot.terms;
            }
            if (!added && !exact_relation(child, witnesses, terms))
                return {false, witnesses.size() - 1, images};
        }
    }
    return {true, witnesses.size() - 1, images};
}

} // namespace beam::state_identity
