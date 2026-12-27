#pragma once

#include "final_placement.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace beam::history_routes {

struct Segment {
    std::uint32_t offset = 0;
    std::uint32_t count = 0;
};

// All units are history entries. A send starts in the current donor chunk.
// A receive starts in the target's complete local history for this depth.
struct Plan {
    std::array<Segment, distributed::max_world_size> send[2]{}, recv[2]{};
};

inline Plan ordinal(
    std::uint32_t world, std::uint32_t rank,
    const std::uint32_t* less, const std::uint32_t* selected_equal,
    std::uint64_t global_keep, std::uint32_t chunk_begin, std::uint32_t chunk_capacity) {
    if (world == 0 || world > distributed::max_world_size || rank >= world ||
        !less || !selected_equal || chunk_capacity == 0) {
        throw std::invalid_argument("invalid ordinal history geometry");
    }

    std::uint64_t total_less = 0, total_equal = 0;
    std::uint64_t local_base[2]{};
    for (std::uint32_t donor = 0; donor < world; ++donor) {
        if (selected_equal[donor] > std::numeric_limits<std::uint32_t>::max() - less[donor]) {
            throw std::invalid_argument("history donor exceeds the local index range");
        }
        if (donor == rank) {
            local_base[0] = total_less;
            local_base[1] = total_equal;
        }
        total_less += less[donor];
        total_equal += selected_equal[donor];
    }
    if (total_less + total_equal != global_keep) {
        throw std::invalid_argument("history counts differ from the exact selection");
    }
    local_base[1] += total_less;

    // The validated K is at most world * UINT32_MAX, and world <= 128.
    const auto boundary = [&](std::uint32_t r) {
        return (global_keep * r + world - 1) / world;
    };
    const std::uint64_t chunk_end = std::uint64_t{chunk_begin} + chunk_capacity;
    const std::uint32_t* counts[2] = {less, selected_equal};
    struct Pair { Segment send, recv; };
    const auto intersect = [&](std::uint32_t part, std::uint32_t donor, std::uint64_t base,
                               std::uint64_t target_begin, std::uint64_t target_end) -> Pair {
        // Clip the donor's local phase to this round before mapping it to
        // global ordinals. A chunk crossing the cutoff can hit one peer twice.
        const std::uint64_t phase = part == 0 ? 0 : less[donor];
        const auto first = std::max<std::uint64_t>(phase, chunk_begin);
        const auto last = std::min(phase + counts[part][donor], chunk_end);
        if (first >= last) return {};
        const auto begin = std::max(target_begin, base + (first - phase));
        const auto end = std::min(target_end, base + (last - phase));
        if (begin >= end) return {};
        const auto count = static_cast<std::uint32_t>(end - begin);
        return {{static_cast<std::uint32_t>(phase + (begin - base) - chunk_begin), count},
                {static_cast<std::uint32_t>(begin - target_begin), count}};
    };

    Plan result;
    std::uint64_t peer_base[2] = {0, total_less};
    const auto local_begin = boundary(rank), local_end = boundary(rank + 1);
    std::uint64_t peer_begin = 0;
    for (std::uint32_t peer = 0; peer < world; ++peer) {
        const auto peer_end = boundary(peer + 1);
        for (unsigned part = 0; part < 2; ++part) {
            result.send[part][peer] = intersect(part, rank, local_base[part], peer_begin, peer_end).send;
            result.recv[part][peer] = intersect(part, peer, peer_base[part], local_begin, local_end).recv;
            peer_base[part] += counts[part][peer];
        }
        peer_begin = peer_end;
    }
    return result;
}

// Only request/response scratch needs staged rounds. When publishing
// history alone, all donors write directly to disjoint output slices.
// receive_limits is immutable. The next donor's live cursor can advance
// into a later stripe before the current donor has finished.
inline Plan placed(
    std::uint32_t world, std::uint32_t rank, const std::uint32_t* rows,
    const final_placement::RoundSchedule* schedule, std::size_t round,
    std::uint32_t* receive_bases, const std::uint32_t* receive_limits) {
    if (world == 0 || world > distributed::max_world_size || rank >= world ||
        !rows || !receive_bases || !receive_limits || round >= (schedule ? schedule->size() : 1U)) {
        throw std::invalid_argument("invalid placed history geometry");
    }
    // The first half of each row counts requests by parent source. Only
    // the second half describes the stable target-sorted history buffer.
    const auto targets = [&](std::uint32_t donor) { return rows + (2 * donor + 1) * world; };
    Plan result;
    const bool sends = !schedule || schedule->sends(round, rank);
    std::uint32_t offset = 0;
    for (std::uint32_t peer = 0; peer < world; ++peer) {
        const auto outgoing = sends ? targets(rank)[peer] : 0U;
        if (outgoing > std::numeric_limits<std::uint32_t>::max() - offset) {
            throw std::invalid_argument("history send range exceeds the local index range");
        }
        if (outgoing) result.send[0][peer] = {offset, outgoing};
        offset += outgoing;

        const auto incoming = (!schedule || schedule->sends(round, peer)) ? targets(peer)[rank] : 0U;
        const auto base = receive_bases[peer];
        const auto limit = receive_limits[peer];
        if (base > limit || incoming > limit - base) {
            throw std::invalid_argument("history receive crosses a donor or target boundary");
        }
        if (incoming) result.recv[0][peer] = {base, incoming};
    }
    // Validate the entire round before advancing any cursor.
    for (std::uint32_t donor = 0; donor < world; ++donor) {
        if (const auto n = result.recv[0][donor].count) receive_bases[donor] += n;
    }
    return result;
}

}  // namespace beam::history_routes
