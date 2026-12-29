#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <string>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace beam::native_capacity {

template<class... Fields>
auto fields(Fields... values) {
    return std::array<std::uint64_t, sizeof...(values)>{static_cast<std::uint64_t>(values)...};
}

// Each planner can see a different CUB scratch size even after agreeing
// on the free-memory floor and residency. A vote precedes graph upload.
// Fields are status, shared, logical shards, staging, rings, flush, sort.
enum class PlanState : std::uint64_t { admitted, capacity, failure };
using PlanVote = std::array<std::uint64_t, 7>;
enum class LayoutAction { accept, share, reject, fail };
struct LayoutVote {
    LayoutAction action;
    std::uint32_t shards;
};

inline LayoutVote agree_layout(const std::vector<PlanVote>& votes, bool may_share) {
    if (votes.empty()) throw std::invalid_argument("empty native layout vote");
    bool shared = false, separate = false, same = true, rejected = false;
    const auto& first = votes.front();
    auto shards = static_cast<std::uint32_t>(first[2]);
    for (const auto& row : votes) {
        if (row[0] == static_cast<std::uint64_t>(PlanState::failure))
            return {LayoutAction::fail, 0};
        rejected |= row[0] != static_cast<std::uint64_t>(PlanState::admitted);
        shared |= row[1] == 1;
        separate |= row[1] == 0;
        same &= row == first;
        if (row[2] != first[2]) shards = 0;
    }
    if (rejected) return {LayoutAction::reject, 0};
    if (same) return {LayoutAction::accept, shards};
    // Before a common partition exists, replan jointly with the shared
    // layout. Once S is common it must survive the second admission.
    if (may_share && shared && separate) return {LayoutAction::share, shards};
    return {LayoutAction::reject, 0};
}

// A shape-compatible graph need not have the same legal moves or root.
// Send the graph digest and exact logical root/target, excluding padding.
template<std::size_t N>
auto problem(const std::string& graph, const std::uint8_t* initial, const std::uint8_t* target) {
    constexpr std::size_t digits = 2 * 256 / 8; // SHA-256 in hex
    if (graph.size() != digits) throw std::invalid_argument("invalid graph digest");
    std::array<std::uint64_t, (digits + 2 * N + 7) / 8> row{};
    auto* bytes = reinterpret_cast<unsigned char*>(row.data());
    std::memcpy(bytes, graph.data(), digits);
    std::memcpy(bytes + digits, initial, N);
    std::memcpy(bytes + digits + N, target, N);
    return row;
}

// A cold probe starts from one potential thread per inference row across
// the cohort's largest resident thread pool. This is a scale, not a bound
// on throughput. Dispatch and packed indexing impose separate hard limits.
inline std::uint32_t cold_batch(std::uint64_t thread_rows, std::uint32_t factor,
                                std::uint32_t moves, std::size_t stride,
                                std::uint32_t indexed_columns) {
    constexpr auto u32 = std::numeric_limits<std::uint32_t>::max();
    constexpr auto i32 = std::numeric_limits<std::int32_t>::max();
    if (!thread_rows || !factor || !moves || !stride)
        throw std::invalid_argument("empty native inference domain");
    // Two signed CUB union inputs, uint32 host offsets and row budgets.
    auto parents = std::min<std::uint64_t>({thread_rows / factor + (thread_rows % factor != 0),
        u32 / factor, u32 / stride, static_cast<std::uint64_t>(i32) / 2 / moves});
    // The native MLP epilogue rounds its uint32 element count to 256 lanes.
    if (indexed_columns)
        parents = std::min<std::uint64_t>(parents, (u32 - 255U) / indexed_columns / factor);
    if (!parents) throw std::invalid_argument("one native parent exceeds the index range");
    return static_cast<std::uint32_t>(parents);
}

struct Admission {
    bool fits;
    std::uint64_t setup_bytes;
};

struct Selection {
    std::uint64_t width = 0;
    std::uint32_t batch = 0;
    std::uint64_t headroom = 0;
    std::uint64_t tests = 0;
    std::uint64_t starts = 0;
    std::uint64_t rejected_above = 0;
};

// Match maximum_beam.parallel_plan. A physically smaller implementation
// of a schedule cannot win width merely by serializing ready jobs.
template<class Build>
bool parallel(const Build& plan) {
    const auto& c = plan.config;
    return c.stream4_active_sort_slots >= plan.preferred_sort_slots &&
           c.ring_count >= plan.preferred_ring_count &&
           plan.stream3_ring_slots >= std::max(c.inference_parallelism, plan.resident_staging_slots);
}

inline std::uint64_t local_quota(std::uint64_t width, std::uint32_t world) {
    return width / world + (width % world != 0);
}

// Select the same integer K on every participant. The callback must return
// the all-rank verdict even when only one rank rejects its allocation.
// Automatic layout changes may make fit nonmonotone. This finds an admitted
// boundary, not a certificate of global optimality.
template<class Probe>
Selection choose(std::uint64_t upper, std::uint32_t world, std::uint32_t initial_batch,
                 bool automatic_width, bool automatic_batch, bool graph_limited,
                 std::uint64_t reserved, Probe&& probe) {
    if (!world || !upper || !initial_batch ||
        local_quota(upper, world) > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("invalid native search capacity domain");
    Selection out{};
    out.headroom = reserved;
    auto scale = initial_batch;
    while (true) {
        const auto batch_for = [&](std::uint64_t k) -> std::uint32_t {
            return automatic_batch ? static_cast<std::uint32_t>(
                std::min<std::uint64_t>(scale, local_quota(k, world))) : scale;
        };
        const auto fits = [&](std::uint64_t k, bool physical) {
            for (;;) {
                ++out.tests;
                if (physical) ++out.starts;
                const auto status = probe(k, batch_for(k), out.headroom, physical);
                if (!status.fits) return false;
                if (status.setup_bytes <= out.headroom) return true;
                // A new high-water mark changes the budget on every rank.
                // Check the plan computed with that charge before publication.
                out.headroom = status.setup_bytes;
            }
        };
        if (!automatic_width) {
            if (fits(upper, true)) {
                out.width = upper;
                out.batch = batch_for(upper);
                return out;
            }
        } else {
            std::uint64_t lo = 0, hi = upper + 1;
            bool ceiling_first = graph_limited, physical = false;
            std::uint64_t confirmed_floor = 0;
            while (hi - lo > 1) {
                const auto k = ceiling_first ? upper : lo + (hi - lo) / 2;
                ceiling_first = false;
                if (fits(k, physical)) {
                    lo = k;
                    if (physical) confirmed_floor = out.headroom;
                } else hi = k;
                // A later rejection can raise the common setup charge and
                // change the geometry even at a previously confirmed K.
                if (hi - lo == 1 && lo && (!physical || confirmed_floor != out.headroom)
                    && !fits(lo, true)) {
                    // Discard the entire arithmetic-only bracket. A failure
                    // at startup need not have been part of the byte model.
                    // When the new measured floor alone explains the
                    // failure, arithmetic can locate the next boundary.
                    physical = fits(lo, false);
                    hi = lo;
                    lo = 0;
                }
            }
            if (lo) {
                out.width = lo;
                out.batch = batch_for(lo);
                out.rejected_above = hi <= upper ? hi : 0;
                return out;
            }
        }
        if (!automatic_batch || scale == 1)
            throw std::runtime_error("no native control admitted on every rank");
        // Feasibility recovery only. Keep a numerical width fixed and
        // cover the larger half of an odd dispatch down to one parent.
        scale = scale / 2 + scale % 2;
    }
}

} // namespace beam::native_capacity
