#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace beam::history_host {

// Per rank. Use the actual copy layout (including any provider fallback), not
// the size of a GPU finalization buffer. CopySlots is the startup-only probe.
enum class Mode { CopySlots, Ram, Disk, StaticHybrid };
enum class Pruning { None, Cpp, Rust };

struct Layout {
    std::uint64_t frontier;
    std::uint64_t slots;
    std::uint64_t gpu_entry_bytes;
    Mode mode;
    bool chunked_pin = false;
    std::uint64_t rank_ram_budget_bytes = 0;
    // CpuCandidateHistory::kWriteChunkEntries and sizeof(HistoryEntry).
    // HistoryStore::with_input uses the same chunk and storage format.
    std::uint64_t chunk_entries = 1ULL << 20;
    std::uint64_t stored_entry_bytes = 16;
};

// Bytes requested for history payloads, excluding allocator, driver, file
// cache and control metadata (e.g. Rust's per-depth Option<Depth> table).
struct Demand {
    std::uint64_t logical_pinned_bytes = 0;
    std::uint64_t pinned_bytes = 0;
    std::uint64_t staging_bytes = 0;
    std::uint64_t arena_bytes = 0;
    std::uint64_t required_bytes = 0;
    bool hybrid_fits = true;
};

namespace detail {
inline std::uint64_t add(std::uint64_t a, std::uint64_t b) {
    if (a > std::numeric_limits<std::uint64_t>::max() - b)
        throw std::overflow_error("history host bytes overflow");
    return a + b;
}

inline std::uint64_t mul(std::uint64_t a, std::uint64_t b) {
    if (b && a > std::numeric_limits<std::uint64_t>::max() / b)
        throw std::overflow_error("history host bytes overflow");
    return a * b;
}
} // namespace detail

inline Demand demand(const Layout& layout) {
    if (!layout.frontier || !layout.slots || !layout.gpu_entry_bytes)
        throw std::invalid_argument("invalid history copy layout");
    Demand out;
    const auto raw = detail::mul(layout.frontier, layout.gpu_entry_bytes);
    out.logical_pinned_bytes = detail::mul(raw, layout.slots);
    // initialize_copy_slots rounds each contiguous registration to a page.
    // Its final registration chunk can be shorter than the chunk limit.
    constexpr std::uint64_t page = 4096;
    const auto padding = layout.chunked_pin ? (page - raw % page) % page : 0;
    out.pinned_bytes = detail::mul(detail::add(raw, padding), layout.slots);
    out.required_bytes = out.pinned_bytes;
    if (layout.mode == Mode::CopySlots) return out;

    if (!layout.chunk_entries || !layout.stored_entry_bytes)
        throw std::invalid_argument("invalid history storage layout");
    // Either the C++ slots own staging or Rust owns a single equal-sized buffer.
    const auto chunk = std::min(layout.frontier, layout.chunk_entries);
    out.staging_bytes = detail::mul(detail::mul(chunk, layout.slots), layout.stored_entry_bytes);
    out.required_bytes = detail::add(out.pinned_bytes, out.staging_bytes);
    if (layout.mode == Mode::StaticHybrid) {
        // Both providers require a strictly positive remainder after deducting
        // logical slots and staging. Only complete entries occupy the arena.
        // Whole-depth placement in RAM/disk is checked by the storage planner.
        const auto used = detail::add(out.logical_pinned_bytes, out.staging_bytes);
        out.hybrid_fits = layout.rank_ram_budget_bytes > used;
        if (out.hybrid_fits) {
            const auto available = layout.rank_ram_budget_bytes - used;
            out.arena_bytes = available - available % layout.stored_entry_bytes;
            out.required_bytes = detail::add(out.required_bytes, out.arena_bytes);
        }
    }
    return out;
}

// Conditional payload bounds only. RAM stores actual published layers, not
// the depth limit at startup. A smaller pruned length need not free capacity.
struct Growth {
    std::uint64_t retained_upper_bytes = 0;
    std::uint64_t prune_scratch_upper_bytes = 0;
    bool saturated = false;
};

// initial_frontier bounds the number of roots feeding this rank (globally
// for distributed expansion). Use frontier for an arbitrary full input.
inline Growth growth(const Layout& layout, std::uint32_t depth, std::uint32_t moves,
                     std::uint64_t initial_frontier, Pruning pruning, std::uint32_t workers) {
    Growth out;
    if (layout.mode != Mode::Ram || !depth || !initial_frontier) return out;
    if (!moves || !layout.frontier || !layout.stored_entry_bytes ||
        (pruning == Pruning::Cpp && !workers))
        throw std::invalid_argument("invalid RAM history growth inputs");

    // The serial Rust implementation remaps in place. C++ jobs use disjoint
    // adjacent pairs and each also reserves a copy of the previous layer.
    const std::uint32_t jobs = pruning == Pruning::Cpp ? workers :
                               pruning == Pruning::Rust ? 1U : 0U;
    auto count = std::min(initial_frontier, layout.frontier);
    auto remaining = depth;
    while (remaining) {
        count = count > layout.frontier / moves ? layout.frontier : count * moves;
        // Aggregate the constant tail, including the one-move case.
        const auto layers = count == layout.frontier || moves == 1 ? remaining : 1U;
        const auto accumulate = [&](std::uint64_t& bytes, std::uint32_t times, std::uint64_t width) {
            if (!times) return;
            constexpr auto limit = std::numeric_limits<std::uint64_t>::max();
            if (count > (limit - bytes) / times / width) {
                bytes = limit;
                out.saturated = true;
            } else {
                bytes += count * times * width;
            }
        };
        accumulate(out.retained_upper_bytes, layers, layout.stored_entry_bytes);
        // Bounds are nondecreasing. The largest possible previous layers
        // are D-1, D-3, ... . Count those pairs starting inside this run.
        const auto pairs = std::min(jobs, remaining / 2U) -
                           std::min(jobs, (remaining - layers) / 2U);
        if (pruning == Pruning::Cpp) {
            accumulate(out.prune_scratch_upper_bytes, pairs, sizeof(std::uint32_t));
            accumulate(out.prune_scratch_upper_bytes, pairs, layout.stored_entry_bytes);
        } else if (pruning == Pruning::Rust) {
            accumulate(out.prune_scratch_upper_bytes, pairs, sizeof(std::size_t));
        }
        remaining -= layers;
    }
    return out;
}

} // namespace beam::history_host
