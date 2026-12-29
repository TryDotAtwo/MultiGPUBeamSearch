#pragma once

#include "history_backpointer.hpp"

namespace beam {

// The two exact scatters fix the complete order of the winners. From this
// point on the donor needs the parent and route. Only a wide history export
// additionally consumes the original hash and score. Keep stripe offsets in
// records, so a compact stripe can never use sizeof(CandidateMeta) as stride.
struct FinalWinners {
    const void* data;
    HistoryBackpointerLayout layout;
    std::uint64_t first;

    // Existing low-level callers pass a full CandidateMeta array.
    constexpr FinalWinners(const CandidateMeta* records)
        : data(records), layout{}, first(0) {}
    constexpr FinalWinners(const void* records, HistoryBackpointerLayout format, std::uint64_t begin = 0)
        : data(records), layout(format), first(begin) {}

    constexpr FinalWinners from(std::uint64_t begin) const {
        return {data, layout, first + begin};
    }

    constexpr bool supports_export(HistoryBackpointerLayout out) const {
        return !layout.is_compact() || (layout.format == out.format &&
            layout.rank_bits == out.rank_bits && layout.move_bits == out.move_bits);
    }

    BEAM_HOST_DEVICE HistoryBackpointer link(std::uint64_t i) const {
        return layout.load(data, first + i);
    }

    // Compact donors and their wire records have the same negotiated format.
    // Forward the original word including owner bits even for nonlocal parents.
    BEAM_HOST_DEVICE void export_history(std::uint64_t src, FinalHistoryRecord* records,
        std::uint32_t dst, std::uint32_t target, HistoryBackpointerLayout out) const {
        const auto i = first + src;
        if (layout.format == HistoryBackpointerLayout::Format::Word32) {
            reinterpret_cast<std::uint32_t*>(records)[dst] = static_cast<const std::uint32_t*>(data)[i];
        } else if (layout.format == HistoryBackpointerLayout::Format::Word64) {
            reinterpret_cast<std::uint64_t*>(records)[dst] = static_cast<const std::uint64_t*>(data)[i];
        } else {
            const auto& meta = static_cast<const CandidateMeta*>(data)[i];
            if (out.is_compact()) out.store(records, dst, meta);
            else records[dst] = FinalHistoryRecord{meta, target, 0U, {0ULL, 0ULL, 0ULL}};
        }
    }
};

} // namespace beam
