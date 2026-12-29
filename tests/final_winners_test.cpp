#include "final_winners.hpp"
#include <array>
#include <cassert>
#include <iostream>

using namespace beam;

template <class Word>
void stripe(std::uint32_t ranks, std::uint32_t moves, std::uint32_t capacity) {
    const auto layout = HistoryBackpointerLayout::select(capacity, ranks, moves);
    assert(layout.entry_bytes() == sizeof(Word));
    const auto route = ((ranks - 1U) << 16U) | ((ranks - 2U) << 8U) | (moves - 1U);
    const CandidateMeta winner{{421U, 513U}, capacity - 1U, 1207U, route};
    alignas(FinalHistoryRecord) std::array<Word, 6> words{};
    // A nonzero equal-phase base, then another nonzero stripe offset.
    layout.store(words.data(), 4U, winner);
    const auto view = FinalWinners(words.data(), layout).from(1U).from(2U);
    assert(!view.supports_export({}));
    assert(view.supports_export(layout));
    const auto link = view.link(1U);
    assert(link.parent_idx == winner.parent_idx && link.route_packed == route);
    alignas(FinalHistoryRecord) std::array<Word, 3> destination{};
    auto* wire = reinterpret_cast<FinalHistoryRecord*>(destination.data());
    view.export_history(1U, wire, 1U, 0U, layout);
    FinalWinners(&winner).export_history(0U, wire, 2U, 0U, layout);
    assert(destination[0] == 0 && destination[1] == words[4] && destination[2] == words[4]);
    FinalHistoryRecord wide{};
    FinalWinners(&winner).export_history(0U, &wide, 0U, 39U, {});
    assert(wide.meta.hash == winner.hash && wide.meta.score_key == winner.score_key);
    assert(wide.meta.parent_idx == winner.parent_idx && wide.meta.route_packed == route);
    assert(wide.target_local_idx == 39U);
}

int main() {
    constexpr auto ranks = distributed::max_world_size;
    constexpr auto moves = 255U;
    constexpr auto limit = 1U << (32U - 2U * 7U - 8U);
    stripe<std::uint32_t>(ranks, moves, limit);
    stripe<std::uint64_t>(ranks, moves, limit + 1U);
    stripe<std::uint64_t>(2U, 3U, 1'500'000'000U);
    std::cout << "Final winner stripes preserve packed and full history\n";
}
