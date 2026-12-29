#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <exception>
#include <functional>
#include <optional>
#include <utility>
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
// Status, shared slot, S, staging, rings, flush, sort, single frontier,
// pre-admission sort/ring/staging targets, inference lanes, parent batch.
enum class PlanState : std::uint64_t { admitted, capacity, failure };
using PlanVote = std::array<std::uint64_t, 13>;
using PlanGather = std::function<std::vector<PlanVote>(const PlanVote&)>;
enum class LayoutAction { accept, share, reject, fail };
struct FrontierFloor {
    std::uint32_t shards = 0, sort = 0, rings = 0, staging = 0;
};
struct LayoutVote {
    LayoutAction action;
    FrontierFloor floor{};
    bool shortfall = false;
};

template<class Build>
PlanVote proposal(const Build& b) {
    const auto& c = b.config;
    return fields(PlanState::admitted, c.stream5_shared_slot, c.shard_count, b.stream3_ring_slots,
                  c.ring_count, c.stream4_batch_candidates, c.stream4_active_sort_slots,
                  c.single_frontier, b.preferred_sort_slots, b.preferred_ring_count,
                  b.resident_staging_slots, c.inference_parallelism, c.b_micro);
}

inline LayoutVote agree_layout(const std::vector<PlanVote>& votes, bool may_share) {
    if (votes.empty()) throw std::invalid_argument("empty native layout vote");
    bool shared = false, separate = false, same = true, same_frontier = true, rejected = false;
    LayoutVote result{LayoutAction::reject};
    auto& floor = result.floor;
    const PlanVote* first = nullptr;
    for (const auto& row : votes) {
        if (row[0] == static_cast<std::uint64_t>(PlanState::failure))
            return {LayoutAction::fail};
        if (row[0] != static_cast<std::uint64_t>(PlanState::admitted)) {
            rejected = true;
            continue;
        }
        if (!first) {
            first = &row;
            floor.shards = static_cast<std::uint32_t>(row[2]);
        }
        shared |= row[1] == 1;
        separate |= row[1] == 0;
        same &= row == *first;
        same_frontier &= row[7] == (*first)[7];
        if (row[2] != (*first)[2]) floor.shards = 0;
        // A rejected rank has no geometry. Keep the reference from the
        // ranks which did admit one, even when the first rank rejected.
        floor.sort = std::max(floor.sort, static_cast<std::uint32_t>(std::max(row[6], row[8])));
        floor.rings = std::max(floor.rings, static_cast<std::uint32_t>(std::max(row[4], row[9])));
        floor.staging = std::max(floor.staging, static_cast<std::uint32_t>(row[10]));
        result.shortfall |= row[6] < row[8] || row[4] < row[9] || row[3] < std::max(row[10], row[11]);
    }
    if (rejected) return result;
    if (same) result.action = LayoutAction::accept;
    // Only retry the exchange when the ordinary ranks chose different
    // slot layouts. Once S is common it must survive the second admission.
    else if (may_share && shared && separate && same_frontier) result.action = LayoutAction::share;
    return result;
}

inline bool capacity_error(const std::runtime_error& error) {
    return std::string(error.what()).rfind("no runtime config fits GPU/final-layout budget:", 0) == 0;
}

// A disagreement between local winners is not a capacity failure. Seek
// the first common member of finite, rank-local ordered schedule sets.
// Reuse the existing layout packet for the ordered keys. No candidate
// list or per-candidate collective is needed on the consensus path.
struct ScheduleCursor {
    PlanVote lower{};
    PlanVote selected{};
};

template<class Build>
using ScheduleSearch = std::function<Build(bool, std::uint32_t, const FrontierFloor*, ScheduleCursor&)>;

template<class Build, class Next>
std::optional<Build> common_schedule(const PlanGather& gather, Next&& next) {
    ScheduleCursor cursor;
    std::optional<Build> local;
    for (;;) {
        std::exception_ptr failure;
        if (!local || cursor.selected < cursor.lower) {
            local.reset();
            try {
                local = next(cursor);
                if (cursor.selected[0] != static_cast<std::uint64_t>(PlanState::admitted)
                    || cursor.selected < cursor.lower)
                    throw std::logic_error("invalid ordered schedule response");
            } catch (const std::runtime_error& error) {
                if (!capacity_error(error)) failure = std::current_exception();
            } catch (...) {
                failure = std::current_exception();
            }
            if (!local || failure)
                cursor.selected[0] = static_cast<std::uint64_t>(failure ? PlanState::failure : PlanState::capacity);
        }
        const auto rows = gather(cursor.selected);
        if (rows.empty()) throw std::logic_error("empty ordered schedule cohort");
        const auto ends = std::minmax_element(rows.begin(), rows.end());
        const auto& high = *ends.second;
        if (failure) std::rethrow_exception(failure);
        if (high[0] == static_cast<std::uint64_t>(PlanState::failure))
            throw std::runtime_error("peer failed common schedule planning");
        if (high[0] == static_cast<std::uint64_t>(PlanState::capacity)) return {};
        if (*ends.first == high) return local;
        // No common key can be below the largest local successor. At
        // least one rank must advance, including on disjoint sets.
        if (high <= cursor.lower) throw std::logic_error("ordered schedule did not advance");
        cursor.lower = high;
    }
}

// The same state machine runs for a standalone arithmetic query, a planner
// session and direct execution. An unpinned slot gets its usual rescue first.
// The second arena policy is only tried under actual pressure. No process
// environment is changed, so the next width starts from the original policy.
template<class Build, class Make>
Build admit_layout(bool may_share, bool may_reuse, Make&& make, const PlanGather& gather,
                   const Build* failed = nullptr, const ScheduleSearch<Build>& search = {}) {
    if (failed && (!may_reuse || failed->config.single_frontier))
        throw std::invalid_argument("cannot retry a pinned or already single frontier");
    bool single = failed != nullptr;
    bool shared = failed && failed->config.stream5_shared_slot;
    FrontierFloor floor{};
    if (failed) floor = agree_layout({proposal(*failed)}, false).floor;
    std::uint32_t shards = floor.shards;
    std::optional<Build> ordinary;
    for (;;) {
        PlanVote local{};
        std::optional<Build> candidate;
        std::exception_ptr failure;
        try {
            candidate = make(shared, shards, single ? &floor : nullptr);
            local = proposal(*candidate);
        } catch (const std::runtime_error& error) {
            if (!capacity_error(error)) failure = std::current_exception();
        } catch (...) {
            failure = std::current_exception();
        }
        if (!candidate)
            local[0] = static_cast<std::uint64_t>(failure ? PlanState::failure : PlanState::capacity);
        const auto rows = gather ? gather(local) : std::vector<PlanVote>{local};
        auto vote = agree_layout(rows, may_share && !shared && !failed);
        if (vote.action == LayoutAction::fail) {
            if (failure) std::rethrow_exception(failure);
            throw std::runtime_error("peer failed native layout planning");
        }
        if (vote.action == LayoutAction::share) {
            shared = true;
            if (!single && vote.floor.shards) floor = vote.floor;
            if (vote.floor.shards) shards = vote.floor.shards;
            continue;
        }
        // A capacity miss on any rank has no local set to intersect.
        // Resolve only genuine disagreements within the same arena pass.
        if (vote.action == LayoutAction::reject && gather && search &&
            std::all_of(rows.begin(), rows.end(), [&](const auto& row) {
                return row[0] == static_cast<std::uint64_t>(PlanState::admitted)
                    && row[7] == rows.front()[7] && row[11] == rows.front()[11]
                    && row[12] == rows.front()[12];
            })) {
            const auto fixed = shards ? shards : vote.floor.shards;
            auto common = common_schedule<Build>(gather, [&](ScheduleCursor& cursor) {
                return search(shared, fixed, single ? &floor : nullptr, cursor);
            });
            if (common) {
                // Confirm the actual rank ABI including the original targets.
                vote = agree_layout(gather(proposal(*common)), false);
                if (vote.action != LayoutAction::accept)
                    throw std::runtime_error("ordered schedules disagree on the native protocol");
                candidate = std::move(common);
            }
        }
        if (vote.action == LayoutAction::accept) {
            if (single || !may_reuse || !vote.shortfall) return std::move(*candidate);
            ordinary = std::move(candidate);
        }
        if (single || !may_reuse) {
            if (ordinary) return std::move(*ordinary);
            throw std::runtime_error("no runtime config fits GPU/final-layout budget: no common rank layout");
        }
        single = true;
        shared = false;
        if (vote.floor.shards) {
            shards = floor.shards = vote.floor.shards;
            floor.sort = std::max(floor.sort, vote.floor.sort);
            floor.rings = std::max(floor.rings, vote.floor.rings);
            floor.staging = std::max(floor.staging, vote.floor.staging);
        }
    }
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

// Host refusal, device refusal, failure, observed setup, plan bytes,
// available bytes after this rank's separate model reservation.
using StartupVote = std::array<std::uint64_t, 6>;

// Reprice only this confirmed executable. A changed shape needs upload.
template<class Build>
struct Startup {
    Build build;
    std::uint64_t local_setup = 0, peak = 0, required = 0;
    bool recovered = false;
    std::optional<std::uint64_t> rank_available = std::nullopt;

    void price(const std::vector<StartupVote>& ranks, std::uint64_t available,
               std::uint32_t rank) {
        // The common planner charged M = max(plan_i) against F = min(free_i).
        // A rank can cover part of its setup with (free_i - F) + (M - plan_i).
        // Then M + peak <= F iff every plan_i + setup_i <= free_i. Subtract
        // credits separately so even a failed allocation cannot wrap the sum.
        const auto& local = ranks.at(rank);
        local_setup = local[3];
        rank_available = local[5];
        required = peak = 0;
        for (const auto& row : ranks) required = std::max(required, row[4]);
        for (const auto& row : ranks) {
            if (row[5] < available) throw std::logic_error("inconsistent startup memory floor");
            const auto free_credit = row[5] - available;
            const auto plan_credit = required - row[4];
            if (row[3] <= free_credit) continue;
            const auto remaining = row[3] - free_credit;
            if (remaining > plan_credit) peak = std::max(peak, remaining - plan_credit);
        }
    }

    bool reprice(std::uint64_t k, std::uint32_t batch, std::uint64_t charge,
                 std::uint64_t available) {
        if (build.config.user_global_beam_width != k || build.config.b_micro != batch ||
            charge < peak || charge > available || required > available - charge) return false;
        // All ranks decide from the same bound above. Publish the actual
        // local budget, retaining the caller's floor even on a roomier GPU.
        build.gpu_headroom_bytes = std::max(charge, local_setup);
        build.gpu_budget_bytes = rank_available.value_or(available) - build.gpu_headroom_bytes;
        return true;
    }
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
bool parallel(const Build& plan, const Build& control) {
    const auto& c = plan.config;
    return control.preferred_sort_slots && control.preferred_ring_count &&
           control.resident_staging_slots && c.inference_parallelism &&
           c.stream4_active_sort_slots >= control.preferred_sort_slots &&
           c.ring_count >= control.preferred_ring_count &&
           plan.stream3_ring_slots >= std::max(c.inference_parallelism, control.resident_staging_slots);
}

template<class Build>
bool parallel(const Build& plan) {
    return parallel(plan, plan);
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
                 std::uint64_t reserved, Probe&& probe, bool unpriced_inference = false) {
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
        // For a cold eager scorer, pricing at the arithmetic VRAM edge can
        // leave no space even to observe the forward peak. Try the smallest
        // equal quota carrying one full batch first. If infeasible, recover
        // batch before trading away K. The width still needs its own vote.
        const auto wave = std::min(upper, static_cast<std::uint64_t>(world) * scale);
        const bool cold_wave = unpriced_inference && automatic_width && automatic_batch && scale > 1;
        if (cold_wave && !fits(wave, true)) {
            // The measured charge belonged to the discarded batch.
            out.headroom = reserved;
            scale = scale / 2 + scale % 2;
            continue;
        }
        if (!automatic_width) {
            if (fits(upper, true)) {
                out.width = upper;
                out.batch = batch_for(upper);
                return out;
            }
        } else {
            std::uint64_t lo = cold_wave ? wave : 0, hi = upper + 1;
            bool ceiling_first = graph_limited, physical = false;
            std::uint64_t confirmed_floor = 0;
            while (hi - lo > 1) {
                const auto k = ceiling_first ? upper : lo + (hi - lo) / 2;
                ceiling_first = false;
                const auto charge = out.headroom;
                if (fits(k, physical)) {
                    lo = k;
                    if (physical) {
                        confirmed_floor = out.headroom;
                        // An OOM without a price can be explained by the
                        // next successful upload. Resume arithmetic only
                        // if the current refusal now follows from its cost.
                        if (hi - lo > 1 && out.headroom > charge)
                            physical = fits(hi, false);
                    }
                } else hi = k;
                // A later rejection can raise the common setup charge and
                // change the geometry even at a previously confirmed K.
                if (hi - lo == 1 && lo && (!physical || confirmed_floor != out.headroom)
                    && !fits(lo, true)) {
                    // Discard the entire arithmetic-only bracket. A failure
                    // at startup need not have been part of the byte model.
                    // When the new measured floor alone explains the
                    // failure, arithmetic can locate the next boundary.
                    hi = lo;
                    if (cold_wave && lo == wave) {
                        lo = 0;
                        break;
                    }
                    physical = fits(lo, false);
                    lo = cold_wave && fits(wave, true) ? wave : 0;
                    if (cold_wave && !lo) break;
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
        if (unpriced_inference) out.headroom = reserved;
        scale = scale / 2 + scale % 2;
    }
}

} // namespace beam::native_capacity
