#include "../src/history_host_demand.hpp"

#include <iostream>

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
} // namespace

int main() {
    using namespace beam::history_host;
    try {
        // Two unaligned slots. Logical bytes determine the hybrid split,
        // registered bytes determine the actual host payload.
        Layout layout{3, 2, 4, Mode::CopySlots, true, 157};
        const auto copy = demand(layout);
        require(copy.logical_pinned_bytes == 24 && copy.pinned_bytes == 8192 &&
                copy.required_bytes == 8192 && !copy.staging_bytes, "startup copy layout");
        layout.mode = Mode::StaticHybrid;
        const auto hybrid = demand(layout);
        require(hybrid.hybrid_fits && hybrid.staging_bytes == 96 &&
                hybrid.arena_bytes == 32 && hybrid.required_bytes == 8192 + 96 + 32,
                "hybrid charged slots or staging twice");
        layout.rank_ram_budget_bytes = 120;
        require(!demand(layout).hybrid_fits, "hybrid needs a positive remainder");
        layout.rank_ram_budget_bytes++;
        require(demand(layout).hybrid_fits && !demand(layout).arena_bytes,
                "incomplete entry was reserved");
        require(!growth(layout, 4, 2, 1, Pruning::None, 1).retained_upper_bytes,
                "hybrid already owns its arena");

        const auto disk = demand({(1U << 20) + 1, 2, 32, Mode::Disk});
        require(disk.required_bytes == 2ULL * (((1U << 20) + 1) * 32 + (1U << 20) * 16),
                "wide pinned slots and bounded staging");
        const Layout ram{10, 3, 8, Mode::Ram};
        require(demand(ram).required_bytes == 3 * 10 * (8 + 16),
                "RAM startup must not reserve future layers");
        // Expansion counts are 2, 4, 8, 10. Two disjoint pruning jobs can
        // remap 2 + 8 entries, one can remap 8, Rust is always serial.
        const auto cpp = growth(ram, 4, 2, 1, Pruning::Cpp, 3);
        require(!cpp.saturated && cpp.retained_upper_bytes == 24 * 16 &&
                cpp.prune_scratch_upper_bytes == (2 + 8) * (4 + 16), "C++ disjoint jobs");
        require(growth(ram, 4, 2, 1, Pruning::Cpp, 1).prune_scratch_upper_bytes == 8 * 20,
                "C++ worker limit");
        require(growth(ram, 4, 2, 1, Pruning::Rust, 3).prune_scratch_upper_bytes ==
                8 * sizeof(std::size_t), "Rust in-place remap");
        const auto full = growth(ram, 5, 2, ram.frontier, Pruning::None, 1);
        require(full.retained_upper_bytes == 5 * 10 * 16 && !full.prune_scratch_upper_bytes,
                "full input without pruning");

        constexpr auto max_depth = std::numeric_limits<std::uint32_t>::max();
        const auto chain = growth(ram, max_depth, 1, 1, Pruning::Cpp, 2);
        require(chain.retained_upper_bytes == 16ULL * max_depth &&
                chain.prune_scratch_upper_bytes == 2 * 20, "one-move history");
        const Layout large{max_depth, 1, 8, Mode::Ram};
        require(growth(large, max_depth, 2, 1, Pruning::None, 1).saturated &&
                demand(large).required_bytes == 8ULL * max_depth + (16ULL << 20),
                "conditional growth overflow must not block startup");
        bool rejected = false;
        try { (void)demand({max_depth, max_depth, 8, Mode::Ram}); }
        catch (const std::overflow_error&) { rejected = true; }
        require(rejected, "mandatory payload overflow was accepted");
        std::cout << "history_host_demand_test=pass\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
