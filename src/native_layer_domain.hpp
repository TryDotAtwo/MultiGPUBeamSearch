#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace beam::native_domain {
namespace detail {
using Byte = std::uint8_t;
using Count = std::uint64_t;
using Perm = std::vector<Byte>;
using Moves = std::set<Perm>;
inline constexpr std::size_t alphabet = std::numeric_limits<Byte>::max() + 1U;

inline Count times(Count a, Count b, Count cap) {
    return a && b > cap / a ? cap : a * b;
}

inline Count plus(Count a, Count b, Count cap) {
    return a >= cap || b >= cap - a ? cap : a + b;
}

// Each prefix is an integer multinomial. Cancel the denominator before
// multiplying: saturating the numerator before division could lose states.
inline Count extend(Count product, Count numerator, Count denominator, Count cap) {
    const Count common = std::gcd(numerator, denominator);
    return times(product / (denominator / common), numerator / common, cap);
}

inline Perm inverse(const Perm& p) {
    Perm result(p.size());
    for (std::size_t i = 0; i < p.size(); ++i) result[p[i]] = static_cast<Byte>(i);
    return result;
}

inline Perm compose(const Perm& a, const Perm& b) {
    Perm result(b.size());
    for (std::size_t i = 0; i < b.size(); ++i) result[i] = a[b[i]];
    return result;
}

// Refine equal initial labels by their images under every gather. A
// fixed partition is forward-invariant. Each gather is onto, so the
// induced map on finitely many classes is itself a permutation. Thus
// projecting a reachable state and expanding it again is the identity.
// Only analysis sees the quotient. GPU rows and move ordinals are intact.
struct Quotient {
    Perm labels;
    Moves actions;
};

inline Quotient synchronized_positions(const Byte* start, const Moves& moves) {
    const auto n = moves.begin()->size();
    Perm classes(start, start + n);
    std::size_t count = std::set<Byte>(classes.begin(), classes.end()).size();
    while (count < n) {
        std::map<Perm, Byte> keys;
        Perm next(n);
        Perm signature(moves.size() + 1);
        std::vector<std::size_t> representatives;
        for (std::size_t i = 0; i < n; ++i) {
            signature[0] = classes[i];
            std::size_t j = 1;
            for (const auto& g : moves) signature[j++] = classes[g[i]];
            const auto result = keys.emplace(signature, static_cast<Byte>(keys.size()));
            if (result.second) representatives.push_back(i);
            next[i] = result.first->second;
        }
        classes.swap(next);
        if (keys.size() != count) {
            count = keys.size();
            continue;
        }
        Quotient out;
        for (const auto i : representatives) out.labels.push_back(start[i]);
        for (const auto& g : moves) {
            Perm induced;
            for (const auto i : representatives) induced.push_back(classes[g[i]]);
            out.actions.insert(std::move(induced));
        }
        return out;
    }
    return {}; // discrete partition
}

struct PositionOrbit {
    Perm positions;
    std::size_t colors;
};

// The first position of U fixes q on U once its image in V is chosen.
// Positions are in traversal order, so each image has already been
// assigned when we visit its source. A valid q commutes with every move,
// hence is onto V, with all fibers of equal size. The map on labels can
// be many-to-one. Neither position nor label names need to agree.
inline bool determines(const PositionOrbit& u, const PositionOrbit& v,
                        const Byte* start, const Moves& moves) {
    if (u.positions.size() % v.positions.size() || u.colors < v.colors) return false;
    auto extends = [&](Byte image) {
        std::array<std::size_t, alphabet> q, f;
        q.fill(alphabet);
        f.fill(alphabet);
        q[u.positions.front()] = image;
        for (const auto i : u.positions) {
            auto& color = f[start[i]];
            const auto j = q[i];
            if (color != alphabet && color != start[j]) return false;
            color = start[j];
            for (const auto& g : moves) {
                auto& to = q[g[i]];
                if (to != alphabet && to != g[j]) return false;
                to = g[j];
            }
        }
        return true;
    };
    return std::any_of(v.positions.begin(), v.positions.end(), extends);
}

// Given start[q(i)] = f(start[i]), every reachable x satisfies
// x[q(i)] = f(x[i]). The restriction to retained orbits is injective on
// states and intertwines each named operation. Dependencies compose, so
// a discarded orbit is never needed as a later source of information.
// Use this AFTER equal-position refinement. Then even a functional
// dependence seen on pairs of positions must induce such a map q:
// two images of one source agree after all continuations and were merged.
inline Quotient independent_orbits(const Byte* start, const Moves& moves) {
    const auto n = moves.begin()->size();
    std::array<bool, alphabet> seen{};
    std::vector<PositionOrbit> orbits;
    for (std::size_t i = 0; i < n; ++i) {
        if (seen[i]) continue;
        PositionOrbit orbit{{static_cast<Byte>(i)}, 0};
        seen[i] = true;
        std::array<bool, alphabet> colors{};
        for (std::size_t k = 0; k < orbit.positions.size(); ++k) {
            const auto j = orbit.positions[k];
            if (!colors[start[j]]) {
                colors[start[j]] = true;
                ++orbit.colors;
            }
            for (const auto& g : moves) {
                const auto next = g[j];
                if (!seen[next]) {
                    seen[next] = true;
                    orbit.positions.push_back(next);
                }
            }
        }
        orbits.push_back(std::move(orbit));
    }
    if (orbits.size() < 2) return {};
    std::stable_sort(orbits.begin(), orbits.end(), [](const auto& u, const auto& v) {
        if (u.positions.size() != v.positions.size()) return u.positions.size() > v.positions.size();
        return u.colors > v.colors;
    });
    std::vector<const PositionOrbit*> kept;
    std::array<bool, alphabet> project{};
    for (const auto& v : orbits) {
        if (std::any_of(kept.begin(), kept.end(), [&](const auto* u) {
                return determines(*u, v, start, moves);
            })) continue;
        kept.push_back(&v);
        for (const auto i : v.positions) project[i] = true;
    }
    if (kept.size() == orbits.size()) return {};
    Quotient result;
    std::array<Byte, alphabet> index{};
    for (std::size_t i = 0; i < n; ++i) {
        if (!project[i]) continue;
        index[i] = static_cast<Byte>(result.labels.size());
        result.labels.push_back(start[i]);
    }
    for (const auto& g : moves) {
        Perm induced;
        for (std::size_t i = 0; i < n; ++i)
            if (project[i]) induced.push_back(index[g[i]]);
        result.actions.insert(std::move(induced));
    }
    return result;
}

inline Count arrangements(const Byte* start, const Moves& moves, Count cap) {
    // Join g(i) to a(i) and propagate joins under a. This makes a, and
    // hence every g, induce the same permutation of the resulting blocks.
    // At each fixed depth the transported label multisets are determined.
    const auto& a = *moves.begin();
    std::vector<std::size_t> roots(a.size());
    std::iota(roots.begin(), roots.end(), std::size_t{0});
    auto root = [&](std::size_t x) {
        while (x != roots[x]) {
            roots[x] = roots[roots[x]];
            x = roots[x];
        }
        return x;
    };
    std::vector<std::pair<Byte, Byte>> pending;
    auto join = [&](std::size_t x, std::size_t y) {
        x = root(x);
        y = root(y);
        if (x != y) {
            roots[y] = x;
            pending.emplace_back(a[x], a[y]);
        }
    };
    for (const auto& g : moves)
        for (std::size_t i = 0; i < a.size(); ++i) join(a[i], g[i]);
    for (std::size_t i = 0; i < pending.size(); ++i) join(pending[i].first, pending[i].second);

    std::vector<std::vector<Byte>> blocks(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) blocks[root(i)].push_back(start[i]);
    Count product = 1;
    for (const auto& block : blocks) {
        if (block.size() < 2) continue;
        std::array<Count, alphabet> copies{};
        Count size = 0;
        for (Byte label : block) {
            product = extend(product, ++size, ++copies[label], cap);
            if (product == cap) return cap;
        }
    }
    return product;
}

inline Count reduced_words(Count degree, Count paired, bool idle, std::uint32_t requested, Count cap) {
    const Count depth = requested;  // 2*depth+1 fits even for the longest native request.
    // Remove identities and adjacent inverses. Without an identity, a
    // reduced spelling must have the parity of the requested depth.
    if (!degree) return 1;
    if (degree == 1) return !idle ? 1 : std::min(cap, paired ? Count{2} : depth + 1);
    if (degree == 2 && paired == 2) {
        // Exactly two reduced spellings at each positive length.
        return std::min(cap, idle ? 2 * depth + 1 : depth + 1);
    }
    // All remaining cases grow at least as fast as Fibonacci. Every word
    // extends, so once total reaches cap even a parity mismatch is harmless.
    Count sum = 0, total = 1, ending = 0;
    for (Count length = 0; ; ++length) {
        if (total >= cap) return cap;
        if (idle || (depth - length) % 2 == 0) sum = plus(sum, total, cap);
        if (sum == cap || length == depth) return sum;
        // Before saturation both counts are exact. For any paired letter
        // only the words ending in its inverse forbid appending it.
        ending = total - ending;
        total = plus(times(paired, ending, cap), times(degree - paired, total, cap), cap);
    }
}

inline Count words(const Moves& moves, std::uint32_t depth, Count cap) {
    Perm id(moves.begin()->size());
    std::iota(id.begin(), id.end(), 0U);
    const bool idle = moves.count(id) != 0;
    Count paired = 0;
    for (const auto& g : moves)
        if (g != id && moves.count(inverse(g))) ++paired;
    cap = reduced_words(moves.size() - idle, paired, idle, depth, cap);

    // Commuting permutations only need a multiplicity vector. First check
    // whether C(depth + m - 1, m - 1) could tighten the current bound.
    Count multisets = 1;
    for (Count i = 1; i < moves.size(); ++i) {
        if (depth > std::numeric_limits<Count>::max() - i) return cap;
        multisets = extend(multisets, depth + i, i, cap);
        if (multisets == cap) return cap;
    }
    for (auto i = moves.begin(); i != moves.end(); ++i)
        for (auto j = moves.begin(); j != i; ++j)
            for (std::size_t k = 0; k < id.size(); ++k)
                if ((*i)[(*j)[k]] != (*j)[(*i)[k]]) return cap;
    return multisets;
}

inline Count relative_order(const Moves& moves, Count cap) {
    // Every product of d moves belongs to H a^d, where H is generated
    // by the conjugates of g a^-1 under a. Sift representatives that fix
    // the prefix before their row. A row indexes the first changed image.
    const auto& a = *moves.begin();
    const Perm back = inverse(a);
    std::vector<std::map<Byte, Perm>> rows(a.size());
    std::deque<std::pair<std::size_t, Perm>> basis;
    Count order = 1;
    auto insert = [&](Perm p) {
        for (std::size_t i = 0; i < p.size(); ++i) {
            if (p[i] == i) continue;
            auto& row = rows[i];
            const auto entry = row.find(p[i]);
            if (entry != row.end()) {
                for (auto& image : p) image = entry->second[image];
                continue;
            }
            // Including identity, the product of row sizes counts distinct
            // ordered forms. Until closure it is ONLY a lower bound on |H|.
            const Count size = row.size() + 1;
            order = times(order / size, size + 1, cap);
            if (order == cap) return true;
            row.emplace(p[i], inverse(p));
            basis.emplace_back(i, std::move(p));
            return false;
        }
        return false;
    };
    for (const auto& g : moves)
        if (insert(compose(g, back))) return cap;

    // At closure an equal-row or reversed pair sifts to ordered form.
    // Inductively the later rows form a subgroup and pass a representative
    // of the current row to the left. Thus every product has an ordered
    // form. Conjugating each representative ensures closure under a too.
    for (std::size_t i = 0; i < basis.size(); ++i) {
        const auto& p = basis[i];
        if (insert(compose(a, compose(p.second, back)))) return cap;
        for (std::size_t j = 0; j <= i; ++j) {
            const auto& q = basis[j];
            if (p.first >= q.first && insert(compose(p.second, q.second))) return cap;
            if (i != j && q.first >= p.first && insert(compose(q.second, p.second))) return cap;
        }
    }
    return order;
}
}  // namespace detail

// One starting state, one exact-depth frontier. Appending a fixed bijection
// embeds the unrestricted layer at d in the next one, so this bounds every
// earlier layer too. Beam pruning cannot enlarge an unrestricted layer.
// Only auto sizing uses this bound. A different root needs its own analysis.
inline std::uint64_t layer_ceiling(const std::uint8_t* start, std::size_t n,
                                   const std::vector<std::uint8_t>& generators,
                                   std::uint32_t depth, std::uint64_t ceiling,
                                   std::size_t stride) {
    if (!start || !n || n > detail::alphabet || !ceiling || stride < n ||
        generators.empty() || generators.size() % stride != 0)
        throw std::invalid_argument("invalid permutation layer dimensions");

    // Match loaded_permutation_graph_sha256: each physical row includes
    // padding, but only its first n gather indices participate.
    detail::Moves moves;
    for (std::size_t base = 0; base < generators.size(); base += stride) {
        const auto* row = generators.data() + base;
        std::array<bool, detail::alphabet> seen{};
        for (std::size_t i = 0; i < n; ++i) {
            if (row[i] >= n || seen[row[i]])
                throw std::invalid_argument("expected a bijective gather permutation");
            seen[row[i]] = true;
        }
        moves.emplace(row, row + n);
    }
    if (!depth || ceiling == 1 || moves.size() == 1) return 1;
    ceiling = detail::arrangements(start, moves, ceiling);
    if (ceiling == 1) return 1;
    ceiling = detail::words(moves, depth, ceiling);
    if (ceiling == 1) return 1;
    auto quotient = detail::synchronized_positions(start, moves);
    auto projected = quotient.labels.empty()
        ? detail::independent_orbits(start, moves)
        : detail::independent_orbits(quotient.labels.data(), quotient.actions);
    if (!projected.labels.empty()) quotient = std::move(projected);
    if (quotient.labels.empty()) return detail::relative_order(moves, ceiling);
    if (quotient.actions.size() == 1) return 1;
    ceiling = detail::arrangements(quotient.labels.data(), quotient.actions, ceiling);
    ceiling = detail::words(quotient.actions, depth, ceiling);
    // Relative differences g h^-1 and conjugation commute with this
    // homomorphism. The image group cannot exceed the original group.
    return ceiling == 1 ? 1 : detail::relative_order(quotient.actions, ceiling);
}
}  // namespace beam::native_domain
