#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <tuple>

namespace beam {

// The reference CTA has 128 lanes, each maintaining four independent sums.
// Subdivide it into complete row groups only when several rows fit.
// Rounds up the lane group to a divisor of the original block size.
inline constexpr std::uint32_t folded_input_threads = 128U;
inline constexpr std::uint32_t folded_values_per_lane = 4U;
inline constexpr std::uint32_t folded_rows_per_block(std::uint32_t hidden, bool pack) {
    if (!pack || !hidden) return 1U;
    std::uint32_t rows = 1U;
    while (rows < folded_input_threads &&
           hidden <= (folded_input_threads / (2U * rows)) * folded_values_per_lane) {
        rows *= 2U;
    }
    return rows;
}

// Active blocks per SM, queried from the actual compiled functions.
// The number of legal row groups divides the CTA. No tuning range.
struct FoldedResidency {
    std::uint32_t sms = 0;
    std::uint32_t warp = 0;
    std::array<std::uint32_t, folded_input_threads + 1U> active{};
};

struct FoldedSchedule {
    std::uint32_t rows = 1;
    std::uint64_t waves = 0, hot_warps = 0, parent_loads = 0, blocks = 0;
};

// A resource forecast for a cold call. No layer-time guarantee. Each
// accumulator visits the same labels, in the same order, in every layout.
// Neither graph dimensions nor scores nor the batch partition change.
inline FoldedSchedule folded_schedule(const FoldedResidency& device, std::uint32_t hidden,
                                       std::uint32_t batch, std::uint32_t moves_per_parent) {
    const std::uint64_t n = static_cast<std::uint64_t>(batch) * moves_per_parent;
    const auto warp = device.warp;
    if (!n || !hidden || !device.sms || !warp || folded_input_threads % warp ||
        !device.active[1]) return {};
    const auto ceil_div = [](std::uint64_t x, std::uint64_t y) { return x/y + (x%y != 0); };
    const auto limit = folded_rows_per_block(hidden, true);
    if (limit == 1) return {};
    const auto lanes = ceil_div(hidden, folded_values_per_lane);
    const auto measure = [&](std::uint32_t rows) {
        const auto group = folded_input_threads / rows;
        const auto blocks = ceil_div(n, rows);
        const auto resident = std::uint64_t{device.sms} * device.active[rows];
        // Groups spanning warps start on warp boundaries. Narrower groups
        // share a warp. Count live groups only, including the final CTA.
        const auto hot = group >= warp ? n * ceil_div(lanes, warp) : ceil_div(n, warp/group);
        // A CTA boundary splits a parent precisely when its first row
        // isn't a multiple of the number of rows per parent.
        const auto period = std::lcm<std::uint64_t>(rows, moves_per_parent);
        const auto loads = batch + (n - 1) / rows - (n - 1) / period;
        return FoldedSchedule{rows, ceil_div(blocks, resident), hot, loads, blocks};
    };
    const auto reference = measure(1);
    auto best = reference;
    const auto work = [](const FoldedSchedule& a) {
        return std::make_tuple(a.waves, a.hot_warps, a.parent_loads, a.blocks);
    };
    for (std::uint32_t r = 2; r <= limit; r *= 2) {
        // Without warp alignment the count above would not apply.
        const auto group = folded_input_threads / r;
        if (!device.active[r] || (group % warp && warp % group)) continue;
        const auto proposal = measure(r);
        // Keep the SM coverage of the ungrouped launch. Capacity in
        // independent row groups may not drop, even on a partial replay.
        if (proposal.blocks < std::min<std::uint64_t>(n, device.sms) ||
            std::uint64_t{r} * device.active[r] < device.active[1]) continue;
        if (proposal.waves >= reference.waves && proposal.hot_warps >= reference.hot_warps)
            continue;
        if (work(proposal) < work(best)) best = proposal;
    }
    return best;
}

} // namespace beam
