#include "config.hpp"
#include "stream4_flush.hpp"
#include <cstdint>
#include <iostream>
#include <stdexcept>

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
template <class F> void rejects(F fn, const char* message) {
    bool threw = false;
    try { fn(); } catch (const std::overflow_error&) { threw = true; }
    require(threw, message);
}
}

int main() {
    using namespace beam;
    // One local send, one packet per rank and the reconstruction RPC.
    static_assert(solution_scratch_bytes(1) == 0);
    static_assert(solution_sync_bytes(2) == 3 * 8 * sizeof(std::uint64_t));
    static_assert(solution_scratch_bytes(2) == (3 * 8 + 4 + 2) * sizeof(std::uint64_t));
    static_assert(solution_scratch_bytes(128) == (129 * 8 + 4 + 2) * sizeof(std::uint64_t));
    try {
        rejects([] { round_up(UINT64_MAX, 1024); }, "round_up must reject overflow, not wrap to zero");
        require(round_up(UINT64_MAX - 1023, 1024) == UINT64_MAX - 1023, "aligned maximum stays unchanged");
        require(round_up(256000000, 8 * 64 * 1024) == 256376832, "measured 256M alignment unchanged");
        require(round_up(7, 0) == 7, "legacy zero-alignment bypass preserved");
        RuntimeConfig config{};
        config.b_micro = static_cast<std::uint32_t>(UINT32_MAX / MOVE_COUNT + 1);
        config.stream3_batch_candidates = static_cast<std::uint32_t>(
            static_cast<std::uint64_t>(config.b_micro) * MOVE_COUNT);
        config.inference_parallelism = 1;
        if constexpr (MOVE_COUNT > 1)
            rejects([&] { derive_config(config); }, "candidate-count multiplication must not wrap");
        config.b_micro = 1;
        config.stream3_batch_candidates = static_cast<std::uint32_t>(MOVE_COUNT);
        config.world_size = UINT32_MAX;
        config.shard_count = UINT32_MAX;
        config.stream4_batch_alignment = UINT32_MAX;
        rejects([&] { derive_config(config); }, "beam alignment multiplication must not wrap");
        RuntimeConfig scheduled;
        scheduled.world_size = 128;
        scheduled.b_micro = 7;
        constexpr std::uint32_t group = 2;
        scheduled.user_global_beam_width = scheduled.world_size * scheduled.b_micro * group;
        require(useful_ring_count(scheduled, group) == 1, "one transaction per GPU");
        ++scheduled.user_global_beam_width;
        require(useful_ring_count(scheduled, group) == 2, "partial last transaction");
        scheduled.local_rank = scheduled.world_size - 1;
        require(useful_ring_count(scheduled, group) == 2, "all ranks need the same plan");
        scheduled.user_global_beam_width = 3'000'000'000ULL;
        require(useful_ring_count(scheduled, group) == 2, "expose the two pipeline stages");
        require(useful_ring_count(scheduled, group, 37) == 37, "use measured queue above old limit");
        require(useful_ring_count(scheduled, group, 1) == 1, "preserve caller limit");

        // Same job, different resident grids. A partial last block occupies a slot.
        const auto block = stream4_mark_threads;
        require(covering_sort_slots(7, 2 * block, {5, 5}) == 3, "one wave needs three jobs");
        require(covering_sort_slots(7, 2 * block + 1, {5, 5}) == 2, "partial block transition");
        require(covering_sort_slots(2, block, {5, 5}) == 2, "only independent shards may overlap");
        require(covering_sort_slots(7, block, {5, 0}) == 1, "no concurrent kernels");
        require(covering_sort_slots(7, block, {3, 6}) == 6, "protect wider peer before VRAM admission");
        // Small exhaustive oracle includes non-aligned endpoints, pinned
        // triggers, full-input admission and changing mark-grid residency.
        for (auto unit : {1U, 7U, 256U, 384U}) {
            for (auto fixed : {false, true}) {
                const auto choices = flush_transitions(3, 4095, unit, 1249, 3747, 19, fixed);
                std::uint32_t prev = 0;
                for (auto b : choices) {
                    require(b > prev && b >= 3 && b <= 4095 && b % unit == 0,
                            "invalid aligned flush");
                    prev = b;
                }
                for (auto b = unit; b <= 4095; b += unit) {
                    if (b < 3) continue;
                    auto next = std::upper_bound(choices.begin(), choices.end(), b);
                    require(next != choices.begin(), "missing first feasible flush");
                    const auto a = *--next;
                    require((fixed || 1248 / b == 1248 / a) && (a >= 3747) == (b >= 3747) &&
                            covering_sort_slots(100, a, {19, 19}) == covering_sort_slots(100, b, {19, 19}),
                            "omitted a job, whole-input or residency transition");
                }
            }
        }
        std::cout << "config_limits_tests=pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "config_limits_tests=fail reason=" << error.what() << '\n';
        return 1;
    }
}
