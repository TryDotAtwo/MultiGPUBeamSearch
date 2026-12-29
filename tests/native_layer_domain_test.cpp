#include "../src/native_layer_domain.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using Row = std::vector<std::uint8_t>;
using beam::native_domain::layer_ceiling;
constexpr auto deepest = std::numeric_limits<std::uint32_t>::max();
constexpr auto widest = std::numeric_limits<std::uint64_t>::max();

Row shift(std::size_t n, std::size_t by) {
    Row p(n);
    for (std::size_t i = 0; i < n; ++i) p[i] = static_cast<std::uint8_t>((i + by) % n);
    return p;
}

void check(const Row& start, const std::vector<Row>& moves, std::uint32_t depth,
           std::uint64_t expected, std::uint64_t ceiling = widest) {
    Row loaded;
    const auto stride = start.size() + sizeof(std::uint32_t);
    for (const auto& move : moves) {
        loaded.insert(loaded.end(), move.begin(), move.end());
        // Different nonlogical bytes must not distinguish identical moves.
        loaded.resize(loaded.size() + stride - start.size(), static_cast<std::uint8_t>(loaded.size()));
    }
    if (layer_ceiling(start.data(), start.size(), loaded, depth, ceiling, stride) != expected)
        throw std::runtime_error("incorrect single-root layer bound");
}
}  // namespace

int main() {
    const auto labels = shift(7, 0);
    const auto a = shift(7, 1), back = shift(7, 6);
    check(labels, {a, back}, 0, 1);
    check(labels, {a, a}, deepest, 1);
    check(labels, {a, back, a}, 2, 3);          // exponents -2, 0, 2
    check(labels, {a, back, labels}, 2, 5);     // idle also permits -1, 1
    check(labels, {a, shift(7, 2)}, 3, 4);     // commuting multiplicities
    check(labels, {a, back}, deepest, 7);       // cyclic relative group
    check(labels, {a, back}, deepest, 5, 5);    // incomplete sifting cannot lower the cap

    auto flip = labels;
    std::reverse(flip.begin(), flip.end());
    check(labels, {labels, a, flip}, deepest, 14);  // noncommutative dihedral group
    const auto left = shift(6, 1), right = shift(6, 5);
    check({0, 1, 0, 1, 0, 1}, {left, right}, deepest, 1);  // parity blocks travel
    check(shift(6, 0), {left, right}, deepest, 3);
    // The two rows initially differ only at the first two positions.
    // Propagating the join around the cycle connects all four positions.
    check({0, 0, 0, 1}, {{1, 2, 3, 0}, {2, 1, 3, 0}}, 6, 4);

    // Synchronized copies have one independent marker, not one per copy.
    // Adjacency needs many refinement rounds to distinguish distant columns.
    const std::size_t columns = 15, copies = 8, n_sync = columns * copies;
    Row markers(n_sync, 0);
    for (std::size_t j = 0; j < copies; ++j) markers[j * columns] = 1;
    std::vector<Row> synchronized;
    for (std::size_t i = 1; i < columns; ++i) {
        auto g = shift(n_sync, 0);
        for (std::size_t j = 0; j < copies; ++j)
            std::swap(g[j * columns + i - 1], g[j * columns + i]);
        synchronized.push_back(g);
    }
    check(markers, synchronized, columns - 1, columns);
    // One extra unsynchronized generator permits the marker in the
    // first copy to separate. It has its own columns, making 15^2 pairs.
    auto extra = shift(n_sync, 0);
    std::swap(extra[0], extra[1]);
    synchronized.push_back(extra);
    check(markers, synchronized, deepest, columns * columns);
    // The second row is a non-injective recoloring of the first. Even
    // with identical permutations, a conflicting label map cannot be used.
    std::vector<Row> together{shift(8, 0)};
    for (std::size_t i = 1; i < 4; ++i) {
        auto g = shift(8, 0);
        std::swap(g[i - 1], g[i]);
        std::swap(g[i + 3], g[i + 4]);
        together.push_back(g);
    }
    check({0, 0, 1, 2, 7, 7, 7, 6}, together, deepest, 12);
    check({0, 0, 1, 2, 3, 4, 5, 5}, together, deepest, 24);
    // Distinct operations can induce one quotient action.
    check({2, 9, 2, 9}, {shift(4, 1), shift(4, 3)}, deepest, 1);

    // Identity, cycle and adjacent transposition generate all arrangements.
    // C(67,33) fits after cancellation, whereas C(68,34) exceeds uint64.
    for (const std::size_t n : {67U, 68U}) {
        const auto id = shift(n, 0);
        auto swap = id;
        std::swap(swap[0], swap[1]);
        Row binary(n, 255);
        std::fill_n(binary.begin(), n / 2, 0);
        check(binary, {id, shift(n, 1), swap}, deepest,
              n == 67 ? 14226520737620288370ULL : widest);
    }
    try {
        layer_ceiling(labels.data(), labels.size(), Row(labels.size(), 0), 1, widest, labels.size());
    } catch (const std::invalid_argument&) {
        return 0;
    }
    throw std::runtime_error("invalid permutation accepted");
}
