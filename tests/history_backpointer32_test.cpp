#include "history_backpointer.hpp"

#include <array>
#include <cstdlib>
#include <iostream>

using beam::HistoryBackpointer32;

constexpr std::uint32_t route(std::uint32_t source, std::uint32_t owner, std::uint32_t move) {
    return (source << 16U) | (owner << 8U) | move;
}

static_assert(HistoryBackpointer32::supports(262144, 4, 30));
static_assert(!HistoryBackpointer32::supports(262145, 4, 30));
static_assert(!HistoryBackpointer32::supports(262144, 17, 30));
static_assert(!HistoryBackpointer32::supports(262144, 4, 65));
static_assert(!HistoryBackpointer32::supports(0, 4, 30));

int main() {
    constexpr std::array<std::uint32_t, 4> parents{0, 1, 123456, 262143};
    for (const auto parent : parents) {
        for (std::uint32_t source = 0; source < 16; ++source) {
            for (std::uint32_t owner = 0; owner < 16; ++owner) {
                for (std::uint32_t move = 0; move < 64; ++move) {
                    const auto expected = route(source, owner, move);
                    const auto word = HistoryBackpointer32::encode(parent, expected);
                    if (HistoryBackpointer32::parent_index(word) != parent ||
                        HistoryBackpointer32::route(word) != expected) {
                        return EXIT_FAILURE;
                    }
                }
            }
        }
    }

    // Follow two history layers whose child slots were assigned independently
    // of their owners. Each hop must use the previous parent's actual rank.
    std::array<std::array<std::array<std::uint32_t, 8>, 4>, 2> depth{};
    depth[1][3][4] = HistoryBackpointer32::encode(2, route(1, 0, 29));
    depth[0][1][2] = HistoryBackpointer32::encode(7, route(2, 3, 5));
    const auto child = depth[1][3][4];
    const auto child_route = HistoryBackpointer32::route(child);
    if (HistoryBackpointer32::parent_index(child) != 2 || (child_route & 0xffU) != 29)
        return EXIT_FAILURE;
    const auto parent = depth[0][child_route >> 16U][HistoryBackpointer32::parent_index(child)];
    const auto parent_route = HistoryBackpointer32::route(parent);
    if (HistoryBackpointer32::parent_index(parent) != 7 || parent_route != route(2, 3, 5))
        return EXIT_FAILURE;
    std::cout << "HistoryBackpointer32 boundaries and two cross-rank hops passed\n";
}
