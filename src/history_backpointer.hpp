#pragma once

#include "distributed_rank.hpp"
#include "types.hpp"

#include <cstddef>
#include <limits>

namespace beam {

struct HistoryBackpointer {
    std::uint64_t parent_idx;
    std::uint32_t route_packed;
};

// The child's rank and slot are implicit in the destination history array.
// Every rank uses the same layout, selected from the common parent capacity.
struct HistoryBackpointerLayout {
    enum class Format : std::uint8_t { Candidate, Word32, Word64 };

    Format format = Format::Candidate;
    std::uint32_t rank_bits = 0;
    std::uint32_t move_bits = 0;

    static constexpr HistoryBackpointerLayout word64() {
        return {Format::Word64, 0, 0};
    }

    static constexpr HistoryBackpointerLayout select(
        std::uint64_t parent_capacity, std::uint32_t ranks, std::uint32_t moves) {
        if (parent_capacity == 0 || parent_capacity > std::numeric_limits<std::uint32_t>::max() ||
            ranks == 0 || ranks > distributed::max_world_size || moves == 0 || moves > 256U) {
            return {};
        }
        const auto rank_width = bits_for(ranks);
        const auto move_width = bits_for(moves);
        const auto parent_width = 32U - 2U * rank_width - move_width;
        if (parent_capacity <= (std::uint64_t{1} << parent_width)) {
            return {Format::Word32, rank_width, move_width};
        }
        return word64();
    }

    constexpr bool supports(
        std::uint64_t parent_capacity, std::uint32_t ranks, std::uint32_t moves) const {
        const auto selected = select(parent_capacity, ranks, moves);
        switch (format) {
            case Format::Candidate:
                return true;
            case Format::Word32:
                return selected.format == format &&
                       selected.rank_bits == rank_bits && selected.move_bits == move_bits;
            case Format::Word64:
                return selected.is_compact();
        }
        return false;
    }

    BEAM_HOST_DEVICE constexpr bool is_compact() const {
        return format != Format::Candidate;
    }

    constexpr std::size_t entry_bytes() const {
        switch (format) {
            case Format::Word32:
                return sizeof(std::uint32_t);
            case Format::Word64:
                return sizeof(std::uint64_t);
            default:
                return sizeof(CandidateMeta);
        }
    }

    BEAM_HOST_DEVICE void store(void* records, std::uint32_t index, const CandidateMeta& meta) const {
        switch (format) {
            case Format::Word32: {
                const auto source = meta.route_packed >> 16U;
                const auto owner = (meta.route_packed >> 8U) & 0xffU;
                const auto move = meta.route_packed & 0xffU;
                const auto route = (((source << rank_bits) | owner) << move_bits) | move;
                static_cast<std::uint32_t*>(records)[index] =
                    (static_cast<std::uint32_t>(meta.parent_idx) << (2U * rank_bits + move_bits)) | route;
                break;
            }
            case Format::Word64:
                static_cast<std::uint64_t*>(records)[index] =
                    (static_cast<std::uint64_t>(meta.route_packed) << 32U) |
                    static_cast<std::uint32_t>(meta.parent_idx);
                break;
            default:
                static_cast<CandidateMeta*>(records)[index] = meta;
                break;
        }
    }

    BEAM_HOST_DEVICE HistoryBackpointer load(const void* records, std::uint64_t index) const {
        switch (format) {
            case Format::Word32: {
                const auto word = static_cast<const std::uint32_t*>(records)[index];
                const auto rank_mask = (1U << rank_bits) - 1U;
                const auto move_mask = (1U << move_bits) - 1U;
                const auto source = (word >> (rank_bits + move_bits)) & rank_mask;
                const auto owner = (word >> move_bits) & rank_mask;
                return {word >> (2U * rank_bits + move_bits), (source << 16U) | (owner << 8U) | (word & move_mask)};
            }
            case Format::Word64: {
                const auto word = static_cast<const std::uint64_t*>(records)[index];
                return {static_cast<std::uint32_t>(word), static_cast<std::uint32_t>(word >> 32U)};
            }
            default: {
                const auto& meta = static_cast<const CandidateMeta*>(records)[index];
                return {meta.parent_idx, meta.route_packed};
            }
        }
    }

private:
    static constexpr std::uint32_t bits_for(std::uint32_t count) {
        std::uint32_t bits = 0;
        for (auto last = count - 1U; last != 0U; last >>= 1U) {
            ++bits;
        }
        return bits;
    }
};

} // namespace beam
