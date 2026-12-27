#include "../src/history_routes.hpp"

// Standalone builds need a state shape for the production backpointer codec.
// Three moves on four positions fit the smallest aligned response buffer.
#if !defined(BEAM_STATE_LOGICAL_BYTES) && !defined(BEAM_STATE_PHYSICAL_BYTES) && \
    !defined(BEAM_STATE_ALIGNMENT) && !defined(BEAM_MOVE_COUNT)
#define BEAM_STATE_LOGICAL_BYTES 4
#define BEAM_STATE_PHYSICAL_BYTES 16
#define BEAM_STATE_ALIGNMENT 16
#define BEAM_MOVE_COUNT 3
#endif
#include "../src/history_backpointer.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {

namespace routes = beam::history_routes;
using U32 = std::uint32_t;
using U64 = std::uint64_t;
using Counts = std::vector<U32>;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template <typename F>
void invalid(F f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid route accepted");
}

void segment(routes::Segment s, U32 offset, U32 count) {
    require(s.offset == offset && s.count == count, "wrong history segment");
}

// Independent item-wise oracle from final_build_materialize_chunk_kernel.
// Label each item by its donor and position before chunking.
void check_ordinal(const Counts& less, const Counts& equal, U32 capacity) {
    const auto world = static_cast<U32>(less.size());
    const U64 keep = std::accumulate(less.begin(), less.end(), U64{0}) +
                     std::accumulate(equal.begin(), equal.end(), U64{0});
    const auto label = [](U32 donor, U32 pos) { return (U64{donor} << 32) + pos + 1; };
    std::vector<std::vector<U64>> expected(world), actual(world);
    U64 ordinal = 0;
    for (unsigned part = 0; part < 2; ++part) {
        for (U32 donor = 0; donor < world; ++donor) {
            for (U32 i = 0; i < (part ? equal : less)[donor]; ++i) {
                expected[ordinal * world / keep].push_back(label(donor, (part ? less[donor] : 0) + i));
                ++ordinal;
            }
        }
    }
    U32 largest = 0;
    for (U32 r = 0; r < world; ++r) {
        actual[r].resize(expected[r].size());
        largest = std::max(largest, less[r] + equal[r]);
    }
    std::vector<routes::Plan> plans(world);
    for (U32 begin = 0; begin < std::max(largest, 1U); begin += capacity) {
        for (U32 r = 0; r < world; ++r) {
            plans[r] = routes::ordinal(world, r, less.data(), equal.data(), keep, begin, capacity);
        }
        for (U32 d = 0; d < world; ++d) {
            for (U32 t = 0; t < world; ++t) {
                for (unsigned part = 0; part < 2; ++part) {
                    const auto send = plans[d].send[part][t], recv = plans[t].recv[part][d];
                    require(send.count == recv.count, "ordinal peers disagree");
                    if (!send.count) require(!send.offset && !recv.offset, "stale empty segment");
                    for (U32 i = 0; i < send.count; ++i) {
                        const U32 pos = begin + send.offset + i;
                        require(send.offset + i < capacity && pos < less[d] + equal[d] &&
                                part == unsigned(pos >= less[d]), "wrong chunk or score phase");
                        auto& slot = actual[t].at(recv.offset + i);
                        require(!slot, "two ordinals share a slot");
                        slot = label(d, pos);
                    }
                }
            }
        }
    }
    require(actual == expected, "ordinal history differs from per-item placement");
}

void boundaries() {
    constexpr U32 m = std::numeric_limits<U32>::max();
    const U32 less[] = {0, m - 2}, equal[] = {m, 1};
    // Unequal quotas M and M-1. The last chunk end exceeds uint32.
    const auto a = routes::ordinal(2, 0, less, equal, 2ULL * m - 1, m - 3, 11);
    const auto b = routes::ordinal(2, 1, less, equal, 2ULL * m - 1, m - 3, 11);
    segment(a.send[1][1], 0, 3);
    segment(b.recv[1][0], m - 5, 3);
    segment(b.send[0][0], 0, 1);
    segment(a.recv[0][1], m - 3, 1);
    segment(b.send[1][1], 1, 1);
    segment(b.recv[1][1], m - 2, 1);
    invalid([&] { routes::ordinal(2, 0, less, equal, 2ULL * m, 0, 1); });
    invalid([&] { routes::ordinal(1, 0, equal, equal, 2ULL * m, 0, 1); });
    invalid([&] { routes::ordinal(0, 0, less, equal, 0, 0, 1); });

    beam::final_placement::RoundSchedule schedule(2);
    const Counts rows{1, 0, 1, 0, 0, 1, 1, 0};
    schedule.prepare(rows, {2, 2});
    Counts bases{m - 1, m}, limits{m, m};
    invalid([&] { routes::placed(2, 0, rows.data(), &schedule, 0, bases.data(), limits.data()); });
    require(bases == Counts{m - 1, m}, "rejected round advanced a cursor");
    bases = {0, 1};  // next cursor moved, donor zero is still empty
    limits = {0, 2};
    invalid([&] { routes::placed(2, 0, rows.data(), nullptr, 0, bases.data(), limits.data()); });
}

// Stable target order within each stripe. IDs 3 and 4 were reversed by
// target sorting. ID 4 has donor 2, parent source 1 and target 0.
template <typename Word>
void check_placed(bool history_only) {
    constexpr U32 world = 3, width = 2;
    constexpr auto layout = sizeof(Word) == sizeof(U32)
        ? beam::HistoryBackpointerLayout::select(9, world, 3)
        : beam::HistoryBackpointerLayout::word64();
    static_assert(layout.entry_bytes() == sizeof(Word));
    const Counts quotas{3, 3, 2};
    const std::array<Counts, 2 * world> stripes{{{1, 2}, {}, {4, 3, 5}, {7, 6}, {8}, {}}};
    const U32 birth[] = {0, 1, 1, 1, 1, 1, 2, 0, 1};
    const std::array<Counts, world> expected{{{4, 5, 7}, {1, 2, 3}, {6, 8}}};
    Counts winners(2 * world * world);
    std::array<beam::CandidateMeta, 9> edges{};
    for (U32 row = 0; row < stripes.size(); ++row) {
        for (auto id : stripes[row]) {
            ++winners[row * world + birth[id]];
            edges[id].parent_idx = id;
            edges[id].route_packed = (birth[id] << 16) | ((row % world) << 8) | (id % 3);
        }
    }
    auto placement = beam::final_placement::plan(winners, quotas, {});
    beam::final_placement::RoundSchedule schedule(world);
    std::array<std::array<Word, 3>, world> history{};
    std::array<std::array<Word, width>, world> staged{};
    std::array<routes::Plan, world> plans;
    bool split = false;
    for (U32 phase = 0; phase < 2; ++phase) {
        std::array<std::array<U32, world>, world> bases{}, limits{};
        std::vector<std::vector<std::size_t>> cursors(world, std::vector<std::size_t>(world));
        for (U32 t = 0; t < world; ++t) {
            for (U32 d = 0; d < world; ++d) {
                const auto i = (phase * world + d) * world + t;
                bases[t][d] = placement.target_bases[i];
                limits[t][d] = i + world < placement.target_bases.size()
                    ? placement.target_bases[i + world] : quotas[t];
            }
        }
        for (U32 begin = 0; begin < 3; begin += width) {
            Counts rows(2 * world * world);
            for (U32 d = 0; d < world; ++d) {
                const U32 row = phase * world + d;
                auto* counts = rows.data() + 2 * world * d;
                for (U32 i = 0; i < width && begin + i < stripes[row].size(); ++i) {
                    const auto id = stripes[row][begin + i];
                    ++counts[birth[id]];
                    layout.store(staged[d].data(), i, edges[id]);
                }
                std::vector<beam::final_placement::Span> spans;
                beam::final_placement::consume_stripe(
                    placement, row * world, counts, cursors[d], spans, counts + world);
            }
            schedule.prepare(rows, Counts(world, width));
            split |= schedule.size() > 1;
            for (std::size_t round = 0; round < (history_only ? 1 : schedule.size()); ++round) {
                for (U32 t = 0; t < world; ++t) {
                    const auto before = bases[t];
                    plans[t] = routes::placed(world, t, rows.data(), history_only ? nullptr : &schedule,
                                              round, bases[t].data(), limits[t].data());
                    for (U32 d = 0; d < world; ++d) {
                        const auto n = (history_only || schedule.sends(round, d)) ? rows[(2 * d + 1) * world + t] : 0;
                        segment(plans[t].recv[0][d], n ? before[d] : 0, n);
                        require(bases[t][d] == before[d] + n, "wrong placement cursor");
                        segment(plans[t].recv[1][d], 0, 0);
                        segment(plans[t].send[1][d], 0, 0);
                    }
                }
                for (U32 d = 0; d < world; ++d) {
                    for (U32 t = 0; t < world; ++t) {
                        const auto send = plans[d].send[0][t], recv = plans[t].recv[0][d];
                        require(send.count == recv.count, "placed peers disagree");
                        if (!send.count) segment(send, 0, 0);
                        for (U32 i = 0; i < send.count; ++i) {
                            auto& slot = history[t].at(recv.offset + i);
                            require(!slot && recv.offset + i < quotas[t], "overlapping placed writes");
                            slot = staged[d].at(send.offset + i);
                        }
                    }
                }
            }
        }
    }
    require(split, "fixture did not split senders");
    for (U32 t = 0; t < world; ++t) {
        for (U32 i = 0; i < quotas[t]; ++i) {
            const auto edge = layout.load(history[t].data(), i);
            const auto& ref = edges[expected[t][i]];
            require(edge.parent_idx == ref.parent_idx && edge.route_packed == ref.route_packed,
                    "misrouted packed history");
        }
    }
}

}  // namespace

int main() {
    try {
        check_ordinal({0}, {0}, 1);
        check_ordinal({2}, {3}, 3);
        check_ordinal({1, 1}, {2, 2}, 3);  // donor 0 contributes twice to target 0
        check_ordinal({0, 4, 0, 2, 1}, {3, 2, 0, 1, 4}, 3);
        Counts less(beam::distributed::max_world_size), equal(less.size());
        less.back() = 2;
        equal.front() = 1;
        check_ordinal(less, equal, 1);  // K < world, including empty target quotas
        boundaries();
        for (bool only : {true, false}) {
            check_placed<U32>(only);
            check_placed<U64>(only);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
