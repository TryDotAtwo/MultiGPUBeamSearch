#include "history_backpointer.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>

using beam::CandidateMeta;
using beam::HistoryBackpointerLayout;
using Format = HistoryBackpointerLayout::Format;

namespace {

constexpr auto route(std::uint32_t source, std::uint32_t owner, std::uint32_t move) {
    return (source << 16U) | (owner << 8U) | move;
}

static_assert(HistoryBackpointerLayout::select(1ULL << 27U, 1, 30).format == Format::Word32);
static_assert(HistoryBackpointerLayout::select((1ULL << 27U) + 1U, 1, 30).format == Format::Word64);
static_assert(HistoryBackpointerLayout::select(1ULL << 21U, 8, 30).format == Format::Word32);
static_assert(HistoryBackpointerLayout::select((1ULL << 21U) + 1U, 8, 30).format == Format::Word64);
static_assert(HistoryBackpointerLayout::select(8192, 128, 30).format == Format::Word32);
static_assert(HistoryBackpointerLayout::select(8193, 128, 30).format == Format::Word64);
static_assert(HistoryBackpointerLayout::select(1024, 128, 256).format == Format::Word32);
static_assert(HistoryBackpointerLayout::select(3'000'000'000ULL, 1, 30).format == Format::Word64);
static_assert(HistoryBackpointerLayout::select(23'437'500, 128, 30).format == Format::Word64);
static_assert(HistoryBackpointerLayout::select(0, 1, 30).format == Format::Candidate);
static_assert(HistoryBackpointerLayout::select(1, 0, 30).format == Format::Candidate);
static_assert(HistoryBackpointerLayout::select(1, 129, 30).format == Format::Candidate);
static_assert(HistoryBackpointerLayout::select(1, 128, 0).format == Format::Candidate);
static_assert(HistoryBackpointerLayout::select(1, 128, 257).format == Format::Candidate);
static_assert(HistoryBackpointerLayout::select(1ULL << 32U, 128, 30).format == Format::Candidate);

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void round_trip(HistoryBackpointerLayout layout, std::uint64_t parent, std::uint32_t packed_route) {
    std::array<std::uint32_t, 3> word32{};
    std::array<std::uint64_t, 3> word64{};
    std::array<CandidateMeta, 3> wide{};
    void* records = wide.data();
    if (layout.format == Format::Word32) records = word32.data();
    if (layout.format == Format::Word64) records = word64.data();
    const CandidateMeta meta{{0x1234, 0x5678}, parent, 17, packed_route};
    layout.store(records, 1, meta);
    const auto decoded = layout.load(records, 1);
    require(decoded.parent_idx == parent && decoded.route_packed == packed_route,
            "history backpointer lost the parent or route");
    const auto untouched = layout.load(records, 2);
    require(untouched.parent_idx == 0 && untouched.route_packed == 0,
            "history backpointer wrote to the next record");
    if (layout.format == Format::Candidate) {
        require(wide[1].hash == meta.hash && wide[1].score_key == 17, "wide history lost candidate metadata");
    }
}

} // namespace

int main() {
    for (std::uint32_t world = 1; world <= 128; ++world) {
        for (const std::uint32_t moves : {1U, 18U, 30U, 64U, 65U, 100U, 256U}) {
            const auto compact = HistoryBackpointerLayout::select(1024, world, moves);
            require(compact.entry_bytes() == 4 && compact.supports(1024, world, moves),
                    "small frontier did not select four bytes");
            round_trip(compact, 1023, route(world - 1U, 0, moves - 1U));
            round_trip(compact, 0, route(0, world - 1U, moves - 1U));

            const std::uint64_t capacity = (3'000'000'000ULL + world - 1U) / world;
            const auto large = HistoryBackpointerLayout::select(capacity, world, moves);
            require(large.supports(capacity, world, moves), "three billion states did not fit");
            if (moves >= 18U) require(large.entry_bytes() == 8, "large routed frontier did not select eight bytes");
            round_trip(large, capacity - 1U, route(world - 1U, world / 2U, moves - 1U));
        }
    }

    round_trip(HistoryBackpointerLayout::select(0xffffffffULL, 1, 1), 0xfffffffeU, 0);
    round_trip(HistoryBackpointerLayout::word64(), 0xfffffffeU, route(127, 126, 255));
    round_trip({}, 1ULL << 40U, route(127, 126, 255));
    require(!HistoryBackpointerLayout::select(8192, 128, 30).supports(8193, 128, 30),
            "four-byte layout accepted a parent that requires eight bytes");

    const auto child_layout = HistoryBackpointerLayout::select(8192, 128, 30);
    const auto parent_layout = HistoryBackpointerLayout::word64();
    std::array<std::uint32_t, 2> child_history{};
    std::array<std::uint64_t, 8> parent_history{};
    child_layout.store(child_history.data(), 1, {{}, 7, 0, route(127, 10, 29)});
    parent_layout.store(parent_history.data(), 7, {{}, 23'437'499, 0, route(126, 3, 5)});
    const auto child = child_layout.load(child_history.data(), 1);
    const auto parent = parent_layout.load(parent_history.data(), child.parent_idx);
    require((child.route_packed >> 16U) == 127 && child.parent_idx == 7 &&
            parent.route_packed == route(126, 3, 5) && parent.parent_idx == 23'437'499,
            "cross-rank path replay changed a parent or move");
    std::cout << "History layout and exact replay passed for worlds 1..128\n";
}
