#include "../src/native_capacity.hpp"
#include "../src/startup_footprint.hpp"
#include "../src/folded_residency.hpp"
#include "../src/transport_probe_plan.hpp"

#include <cassert>
#include <tuple>
#include <vector>

using namespace beam::native_capacity;
using Count = std::uint64_t;

int main() {
    {
        beam::FoldedResidency gpu{};
        gpu.warp = 32;
        gpu.sms = 24;
        gpu.active.fill(12);
        // Three child rows per parent. A split boundary reads the
        // same parent twice unless the boundary is divisible by 3.
        auto p = beam::folded_schedule(gpu, 8, 1024, 3);
        assert(p.rows == 64 && p.blocks == 48 && p.hot_warps == 192);
        assert(p.parent_loads == 1056 && p.waves == 1);
        // The widest grouping would leave half the SMs empty.
        assert(beam::folded_schedule(gpu, 8, 256, 3).rows == 32);
        assert(beam::folded_schedule(gpu, 8, 3, 3).rows == 1);
        assert(beam::folded_schedule(gpu, 512, 1024, 3).rows == 1);
        gpu.active[64] = 0;
        auto q = beam::folded_schedule(gpu, 8, 1025, 1);
        assert(q.rows == 32 && q.parent_loads == 1025 && q.hot_warps == 129);
        gpu.active.fill(0);
        gpu.active[1] = 12;
        assert(beam::folded_schedule(gpu, 8, 1024, 3).rows == 1);
    }
    {
        const auto p = fields(PlanState::admitted, 0, 7, 3, 2, 400, 6, 0, 6, 2, 3, 1, 32);
        auto s = p, other = p, single = p;
        s[1] = other[1] = 1;
        other[2] = 8;
        single[7] = 1;
        PlanVote oom{}, fatal{};
        oom[0] = static_cast<Count>(PlanState::capacity);
        fatal[0] = static_cast<Count>(PlanState::failure);
        assert(agree_layout({p, single}, true).action == LayoutAction::reject);
        const auto partial = agree_layout({oom, p}, false);
        assert(partial.action == LayoutAction::reject && partial.floor.shards == 7 &&
               partial.floor.sort == 6 && partial.floor.rings == 2 && partial.floor.staging == 3);
        assert(agree_layout({p, p}, true).action == LayoutAction::accept);
        const auto mixed = agree_layout({p, s, p}, true);
        assert(mixed.action == LayoutAction::share && mixed.floor.shards == 7);
        assert(agree_layout({p, other}, true).floor.shards == 0);
        assert(agree_layout({s, s}, false).action == LayoutAction::accept);
        assert(agree_layout({s, other}, false).action == LayoutAction::reject);
        assert(agree_layout({s, p}, false).action == LayoutAction::reject);
        assert(agree_layout({s, oom}, true).action == LayoutAction::reject);
        assert(agree_layout({oom, fatal}, true).action == LayoutAction::fail);
    }
    // Exercise both a non-divisible packet and empty remote destinations.
    for (const unsigned q : {1U, 11U}) {
        std::vector<beam::component_probe::PeerPlan> plans;
        constexpr unsigned world = 3;
        for (unsigned r = 0; r < world; ++r) plans.emplace_back(q, r, world);
        for (unsigned r = 0; r < world; ++r) {
            assert(!plans[r].send[r] && !plans[r].recv[r]);
            assert(plans[r].send_offsets.back() == q - q / world);
            assert(plans[r].recv_offsets.back() == q - q / world);
            for (unsigned d = 0; d < world; ++d)
                assert(plans[r].send[d] == plans[d].recv[r]);
        }
    }
    // Same logical states, different padding. A changed target is observable.
    std::uint8_t a[]{0, 1, 2}, b[]{0, 1, 3}, c[]{1, 0, 2};
    const std::string digest(64, '0');
    assert(problem<2>(digest, a, b) == problem<2>(digest, b, a));
    assert(problem<2>(digest, a, b) != problem<2>(digest, a, c));
    assert(cold_batch(19, 3, 3, 8, 0) == 7);
    assert(cold_batch(19, 1, 3, 8, 0) == 19);
    struct Build {
        struct Config {
            unsigned stream4_active_sort_slots, ring_count, inference_parallelism;
            bool single_frontier = false, stream5_shared_slot = false;
            unsigned shard_count = 7, stream4_batch_candidates = 400, b_micro = 32;
            Count user_global_beam_width = 91;
        } config;
        unsigned preferred_sort_slots, preferred_ring_count, stream3_ring_slots, resident_staging_slots;
        Count gpu_headroom_bytes = 0, gpu_budget_bytes = 0;
    };
    Build plan{{2, 3, 1}, 2, 3, 4, 4};
    assert(parallel(plan));
    {
        const auto control = plan;
        auto limited = control;
        --limited.config.stream4_active_sort_slots;
        auto weaker = limited;
        --weaker.preferred_sort_slots;
        assert(parallel(weaker) && !parallel(weaker, control));
        unsigned attempts = 0;
        auto make = [&](bool share, unsigned shards, const FrontierFloor* floor) {
            ++attempts;
            assert(!share);  // Explicit private S5 cannot disable frontier rescue.
            if (!floor) return limited;
            assert(shards == control.config.shard_count && floor->sort == control.preferred_sort_slots);
            auto single = control;
            single.config.single_frontier = true;
            return single;
        };
        const auto fixed = admit_layout<Build>(false, false, make, {});
        assert(attempts == 1 && !fixed.config.single_frontier && !parallel(fixed));
        const auto rescued = admit_layout<Build>(false, true, make, {});
        assert(attempts == 3 && rescued.config.single_frontier && parallel(rescued, control));
        const auto healthy = [&](bool, unsigned, const FrontierFloor* floor) {
            auto result = control;
            result.config.single_frontier = floor != nullptr;
            return result;
        };
        assert(!admit_layout<Build>(true, true, healthy, {}).config.single_frontier);
        auto pinned = limited;
        pinned.config.single_frontier = true;
        assert(admit_layout<Build>(true, false,
            [&](bool, unsigned, const FrontierFloor* floor) {
                assert(!floor);
                return pinned;
            }, {}).config.single_frontier);
        // One rank missed arithmetic admission, even though our own
        // schedule is complete. Both must make the same second decision.
        const auto peer = [](PlanVote local) {
            auto remote = local;
            if (!local[7]) remote[0] = static_cast<Count>(PlanState::capacity);
            return std::vector<PlanVote>{remote, local};
        };
        assert(admit_layout<Build>(false, true, healthy, peer).config.single_frontier);
        const auto no_room = [&](bool, unsigned, const FrontierFloor* floor) {
            if (!floor) return limited;
            throw std::runtime_error("no runtime config fits GPU/final-layout budget: test");
        };
        const auto fallback = admit_layout<Build>(false, true, no_room, {});
        assert(!fallback.config.single_frontier && !parallel(fallback));
        bool fatal = false;
        try {
            admit_layout<Build>(false, true,
                [&](bool, unsigned, const FrontierFloor* floor) {
                    if (!floor) return limited;
                    throw std::runtime_error("invalid graph");
                }, {});
        } catch (const std::runtime_error& error) {
            fatal = std::string(error.what()) == "invalid graph";
        }
        assert(fatal);
        // A physical OOM uses the failed schedule as its reference.
        // Repricing must retain the executable and respect the joint bound.
        const auto physical = admit_layout<Build>(false, true, make, {}, &control);
        assert(attempts == 4 && physical.config.single_frontier);
        Startup<Build> measured{physical, 4, 8, 92, true};
        assert(!measured.reprice(91, 32, 4, 100));
        assert(!measured.reprice(91, 32, 9, 100));
        assert(!measured.reprice(90, 32, 8, 100));
        assert(!measured.reprice(91, 31, 8, 100));
        assert(measured.reprice(91, 32, 8, 100));
        assert(measured.build.gpu_budget_bytes == 92 && measured.build.config.single_frontier);
    }
    {
        // Common plan bytes M=92, free floor F=100. Rank 1 needs a larger
        // setup but also has more free memory and a smaller CUB allocation.
        // Neither credit alone suffices. At 16 bytes it fits exactly.
        std::vector<StartupVote> ranks{
            fields(false, false, false, 4, 92, 100),
            fields(false, false, false, 16, 89, 105)};
        Startup<Build> loaded{plan};
        unsigned uploads = 0;
        const auto selected = choose(91, 2, 32, true, false, true, 6,
            [&](Count k, unsigned batch, Count charge, bool physical) {
                if (!physical) return Admission{true, 0};
                if (!uploads || !loaded.reprice(k, batch, charge, 100)) {
                    ++uploads;
                    loaded.price(ranks, 100, 1);
                }
                return Admission{true, loaded.peak};
            });
        assert(selected.width == 91 && selected.headroom == 8 && uploads == 1);
        assert(loaded.build.gpu_headroom_bytes == 16 && loaded.build.gpu_budget_bytes == 89);
        // The other rank makes the same decision and retains the explicit
        // floor even when both measured residuals are below that floor.
        ranks[1][3] = 10;
        loaded.price(ranks, 100, 0);
        assert(loaded.peak == 4 && loaded.reprice(91, 32, 6, 100));
        assert(loaded.build.gpu_headroom_bytes == 6 && loaded.build.gpu_budget_bytes == 94);
        assert(!loaded.reprice(91, 32, 9, 100));
        ranks[1][3] = 17;
        loaded.price(ranks, 100, 0);
        assert(!loaded.reprice(91, 32, 8, 100));
        assert(!loaded.reprice(91, 32, loaded.peak, 100));
    }
    plan.config.ring_count--;
    assert(!parallel(plan));
    plan.config.ring_count++;
    plan.stream3_ring_slots--;
    assert(!parallel(plan));

    // A single constrained rank can veto setup. Neither that failure nor
    // a smaller, feasible packet changes a numerically requested width.
    const auto fixed = choose(91, 3, 11, false, true, false, 0,
        [](Count k, unsigned batch, Count, bool physical) {
            assert(k == 91 && physical);
            return Admission{batch <= 6, 4};
        });
    assert(fixed.width == 91 && fixed.batch == 6 && fixed.headroom == 4);
    bool rejected = false;
    try {
        choose(91, 3, 11, false, false, false, 0,
            [](Count, unsigned, Count, bool) { return Admission{false, 0}; });
    } catch (const std::runtime_error&) { rejected = true; }
    assert(rejected);

    // The arithmetic boundary (16) fails physically. 8 fits at zero.
    // At 12 a new setup charge invalidates 12 AND the old lower bound 8.
    // The only publishable answer is a fresh physical admission at 7.
    std::vector<std::tuple<Count, Count>> observed;
    const auto recovered = choose(16, 1, 5, true, true, true, 0,
        [&](Count k, unsigned, Count reserve, bool physical) {
            if (!physical) return Admission{true, 0};
            observed.emplace_back(k, reserve);
            return Admission{k != 16 && k + reserve <= 16, k >= 12 ? 9U : 0U};
        });
    assert(recovered.width == 7 && recovered.headroom == 9);
    assert(recovered.rejected_above == 8);
    assert(observed.back() == std::make_tuple(Count{7}, Count{9}));

    // Conversely, if re-pricing alone excludes a previously admitted K,
    // no interior width needs to allocate the arena for this decision.
    observed.clear();
    const auto repriced = choose(16, 1, 1, true, true, true, 0,
        [&](Count k, unsigned, Count reserve, bool physical) {
            if (physical && k + reserve <= 16) observed.emplace_back(k, reserve);
            return Admission{k + reserve <= 16, physical ? 3U : 0U};
        });
    assert(repriced.width == 13 && repriced.headroom == 3);
    assert(observed.size() == 2 && std::get<0>(observed[0]) == 16 && std::get<0>(observed[1]) == 13);

    // OOM at 16 reports no size. At 8 we learn a charge of 3, which
    // explains the refusal. Widths 12, 14 and 15 now need no upload.
    observed.clear();
    const auto delayed = choose(16, 1, 1, true, true, true, 0,
        [&](Count k, unsigned, Count reserve, bool physical) {
            if (physical) observed.emplace_back(k, reserve);
            return Admission{k + reserve <= 16 && (!physical || k <= 13), physical ? 3U : 0U};
        });
    assert(delayed.width == 13 && delayed.headroom == 3 && delayed.rejected_above == 14);
    assert((observed == std::vector<std::tuple<Count, Count>>{{16, 0}, {8, 0}, {8, 3}, {13, 3}}));

    // A cold eager model can be infeasible at its first wave even on an
    // empty arena. Reprice a smaller batch before inferring a K boundary.
    observed.clear();
    const auto cold = choose(1000, 3, 11, true, true, false, 0,
        [&](Count k, unsigned batch, Count reserve, bool physical) {
            if (physical) observed.emplace_back(k, batch);
            if (batch > 6) return Admission{false, 0};
            return Admission{k + reserve <= 1000, physical ? 150U : 0U};
        }, true);
    assert(cold.width == 850 && cold.batch == 6 && cold.headroom == 150);
    assert(observed.front() == std::make_tuple(Count{33}, Count{11}));
    assert(observed.back() == std::make_tuple(Count{850}, Count{6}));
    const auto bounded = choose(17, 2, 9, true, true, true, 0,
        [](Count, unsigned batch, Count, bool) { return Admission{batch <= 5, 0}; }, true);
    assert(bounded.width == 17 && bounded.batch == 5);
    // 500 native, 80 loader, 50 still resident after the forward, 20
    // returned by the allocator, 70 unrelated. Credit only observed Torch.
    static_assert(beam::startup_footprint(1000, 300, 500, 150, 500, 420, 50, 20) == 70);
    static_assert(beam::startup_footprint(1000, 300, 500, 250, 500, 420, 50, 20) == 70);
    static_assert(beam::startup_footprint(1000, 300, 500, 0, 500, 420, 50, 20) == 220);
    // No automatic repricing of a caller's numeric K.
    const auto fixed_torch = choose(17, 2, 9, false, true, true, 2,
        [](Count k, unsigned batch, Count reserve, bool physical) {
            assert(k == 17 && physical && reserve == 2);
            return Admission{batch <= 5, 0};
        }, true);
    assert(fixed_torch.width == 17 && fixed_torch.batch == 5);

    // A mathematical ceiling can settle both choices in one setup.
    const auto tiny = choose(23, 5, 200, true, true, true, 0,
        [](Count k, unsigned batch, Count, bool) {
            assert(k == 23 && batch == 5);
            return Admission{true, 0};
        });
    assert(tiny.width == 23 && tiny.starts == 1 && !tiny.rejected_above);
}
