#pragma once

#include "types.hpp"

namespace beam {

// The rank and slot of the child are implicit in the destination history array.
struct HistoryBackpointer32 {
    static constexpr unsigned parent_bits = 18;
    static constexpr unsigned rank_bits = 4;
    static constexpr unsigned move_bits = 6;
    static constexpr std::uint32_t parent_capacity = 1U << parent_bits;
    static constexpr std::uint32_t rank_capacity = 1U << rank_bits;
    static constexpr std::uint32_t move_capacity = 1U << move_bits;

    static constexpr bool supports(std::uint64_t local_frontier, std::uint32_t ranks,
                                   std::uint32_t moves) {
        return local_frontier != 0 && local_frontier <= parent_capacity &&
               ranks != 0 && ranks <= rank_capacity && moves != 0 && moves <= move_capacity;
    }

    BEAM_HOST_DEVICE static constexpr std::uint32_t encode(std::uint64_t parent, std::uint32_t route) {
        const auto source = route >> 16U;
        const auto owner = (route >> 8U) & 0xffU;
        const auto move = route & 0xffU;
        return static_cast<std::uint32_t>(parent) |
               (source << parent_bits) |
               (owner << (parent_bits + rank_bits)) |
               (move << (parent_bits + 2U * rank_bits));
    }

    BEAM_HOST_DEVICE static constexpr std::uint32_t parent_index(std::uint32_t record) {
        return record & (parent_capacity - 1U);
    }

    BEAM_HOST_DEVICE static constexpr std::uint32_t route(std::uint32_t record) {
        const auto source = (record >> parent_bits) & (rank_capacity - 1U);
        const auto owner = (record >> (parent_bits + rank_bits)) & (rank_capacity - 1U);
        const auto move = record >> (parent_bits + 2U * rank_bits);
        return (source << 16U) | (owner << 8U) | move;
    }
};

static_assert(HistoryBackpointer32::parent_bits + 2U * HistoryBackpointer32::rank_bits +
              HistoryBackpointer32::move_bits == 32);

} // namespace beam
