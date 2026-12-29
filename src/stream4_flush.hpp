#pragma once

#include "config.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace beam {

// A variable trigger has ceil(n / b) jobs, equivalently 1 + (n-1) / b.
// After alignment, visit the first batch in each constant quotient interval.
// Increasing the batch within one interval cannot improve the cold work
// score unless the covering slot count changes. The optional minimum job
// filter also admits a batch covering the entire estimated input.
inline std::vector<std::uint32_t> flush_transitions(
    std::uint64_t minimum, std::uint32_t maximum, std::uint32_t unit,
    std::uint64_t rows_per_shard, std::uint64_t total_rows,
    std::uint64_t concurrent_blocks, bool fixed_trigger) {
    if (!unit || !minimum) throw std::invalid_argument("invalid flush bounds");
    std::vector<std::uint32_t> result;
    const auto last = maximum / unit;
    const auto first = (minimum - 1) / unit + 1;
    if (first > last) return result;
    for (auto k = first; k <= last;) {
        const auto batch = k * unit;
        result.push_back(static_cast<std::uint32_t>(batch));
        auto end = static_cast<std::uint64_t>(last);
        if (!fixed_trigger && rows_per_shard > batch) {
            const auto n = rows_per_shard - 1;
            end = std::min(end, (n / (n / batch)) / unit);
        }
        if (total_rows > batch)
            end = std::min(end, (total_rows - 1) / unit);
        // A batch beyond the other slab floors can change grid size. Counting
        // transitions hidden by a larger fixed floor is safe and cheap.
        const auto grid = 1 + (batch - 1) / stream4_mark_threads;
        if (concurrent_blocks > grid) {
            const auto n = concurrent_blocks - 1;
            const auto end_grid = n / (n / grid);
            if (end_grid <= maximum / stream4_mark_threads)
                end = std::min(end, (end_grid * stream4_mark_threads) / unit);
        }
        k = end + 1;
    }
    return result;
}

} // namespace beam
