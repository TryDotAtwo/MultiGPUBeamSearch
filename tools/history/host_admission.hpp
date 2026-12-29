#pragma once

#include "../host_memory_budget.hpp"
#include "../../src/distributed_rank.hpp"
#include "../../src/history_host_demand.hpp"
#include "../../src/history_backpointer.hpp"

#include <array>
#if defined(__linux__)
#include <sys/stat.h>
#endif

namespace beam::host_memory {

using Identity = std::array<std::uint64_t, 2>;

// Scope cgroup inodes to one kernel. Neither the kernel identity nor
// the controller IDs are evidence of physical topology or public telemetry.
inline Identity kernel_identity() {
    Identity kernel{};
#if defined(__linux__)
    std::string text;
    if (!(std::ifstream("/proc/sys/kernel/random/boot_id") >> text)) return {};
    text.erase(std::remove(text.begin(), text.end(), '-'), text.end());
    if (text.size() != 2 * sizeof(kernel)) return {};
    auto* first = text.data();
    for (auto& word : kernel) {
        auto* end = first + 2 * sizeof(word);
        const auto parsed = std::from_chars(first, end, word, 16);
        if (parsed.ec != std::errc{} || parsed.ptr != end) return {};
        first = end;
    }
#endif
    return kernel;
}

inline Identity controller(const Limit& limit) {
#if defined(__linux__)
    struct stat attrs{};
    if (!limit.file.empty() && ::stat(limit.file.c_str(), &attrs) == 0)
        return {static_cast<std::uint64_t>(attrs.st_dev), static_cast<std::uint64_t>(attrs.st_ino)};
#endif
    return {};
}

struct Inputs {
    std::filesystem::path meminfo, root, membership;
    std::uint64_t cap;
    std::vector<Limit> snapshot() const {
        auto limits = active_limits(meminfo, root, membership);
        limits.front().remaining = std::min(limits.front().remaining, cap);
        return limits;
    }
};

struct RankHistory {
    history_host::Mode mode;
    std::uint32_t slots;
    bool compact;
    bool chunked;
    std::uint64_t ram;
    std::uint64_t headroom;
};

struct Member {
    Identity kernel;
    std::vector<Identity> controllers;
    RankHistory history;
};

struct HistoryCheck {
    bool fits = true;
    std::uint64_t rank_required = 0;
    std::uint64_t rank_pinned = 0;
    std::uint64_t rank_staging = 0;
    std::uint64_t smallest_slack = UINT64_MAX;
    std::uint64_t required = 0;
    std::uint64_t available = 0;
    std::uint64_t headroom = 0;

    std::string reason() const {
        return "insufficient host RAM for planned history (bytes) required=" +
               std::to_string(required) + " headroom=" + std::to_string(headroom) +
               " available=" + std::to_string(available);
    }
};

struct HistoryCohort {
    distributed::Rank rank;
    std::vector<Member> members;

    // No collective in a plan-dependent branch. Another GPU may already
    // have rejected the request. Identify sharing before any search probe.
    template<class Gather>
    static HistoryCohort agree(const distributed::Rank& rank, const RankHistory& local,
                               const std::vector<Limit>& limits, Gather&& gather) {
        auto kernel = kernel_identity();
        std::vector<Identity> paths;
        for (const auto& limit : limits) {
            if (limit.file.empty()) continue;
            const auto key = controller(limit);
            if (key == Identity{}) kernel = {};
            paths.push_back(key);
        }
        const std::array<std::uint64_t, 9> mine{kernel[0], kernel[1], paths.size(),
            static_cast<std::uint64_t>(local.mode), local.slots, local.compact, local.chunked,
            local.ram, local.headroom};
        HistoryCohort cohort{rank, {}};
        std::size_t count = 0;
        for (const auto& row : gather(mine)) {
            cohort.members.push_back({{row[0], row[1]}, {}, {static_cast<history_host::Mode>(row[3]),
                static_cast<std::uint32_t>(row[4]), row[5] != 0, row[6] != 0, row[7], row[8]}});
            count = std::max(count, static_cast<std::size_t>(row[2]));
        }
        for (std::size_t i = 0; i < count; ++i) {
            const auto ids = gather(i < paths.size() ? paths[i] : Identity{});
            for (std::size_t j = 0; j < ids.size(); ++j)
                if (ids[j] != Identity{}) cohort.members.at(j).controllers.push_back(ids[j]);
        }
        return cohort;
    }

    history_host::Layout layout(std::size_t i, std::uint64_t frontier,
                                std::uint32_t moves) const {
        const auto& h = members.at(i).history;
        const auto layout = h.compact
            ? HistoryBackpointerLayout::select(frontier, rank.world_size, moves)
            : HistoryBackpointerLayout{};
        return {frontier, h.slots, layout.entry_bytes(), h.mode, h.chunked, h.ram};
    }

    HistoryCheck check(std::uint64_t frontier, std::uint32_t moves,
                       const std::vector<Limit>& limits) const {
        const auto& me = members.at(rank.global_rank);
        const auto local = std::count_if(members.begin(), members.end(),
            [&](const auto& m) { return m.kernel == me.kernel; });
        const bool identified = static_cast<std::size_t>(local) >= rank.local_world_size &&
            std::none_of(members.begin(), members.end(), [](const auto& m) { return m.kernel == Identity{}; });

        HistoryCheck out;
        std::vector<std::uint64_t> sizes;
        std::uint64_t max_headroom = 0;
        for (std::size_t i = 0; i < members.size(); ++i) {
            const auto demand = history_host::demand(layout(i, frontier, moves));
            if (i == rank.global_rank) {
                out.rank_required = demand.required_bytes;
                out.rank_pinned = demand.pinned_bytes;
                out.rank_staging = demand.staging_bytes;
                if (!demand.hybrid_fits) {
                    out.fits = false;
                    out.available = me.history.ram;
                    // The storage contract requires a positive remainder
                    // even if the disk arena can hold every layer.
                    out.required = history_host::detail::add(
                        demand.logical_pinned_bytes + demand.staging_bytes, 1);
                    return out;
                }
            }
            sizes.push_back(demand.required_bytes);
            max_headroom = std::max(max_headroom, members[i].history.headroom);
        }
        for (const auto& limit : limits) {
            auto scope = controller(limit);
            if (std::find(me.controllers.begin(), me.controllers.end(), scope) == me.controllers.end())
                scope = {}; // new or unidentifiable limit, assume shared
            std::uint64_t needed = 0;
            std::uint64_t reserve = 0;
            if (identified) {
                for (std::size_t i = 0; i < members.size(); ++i) {
                    const auto& m = members[i];
                    if (m.kernel != me.kernel) continue;
                    if (scope != Identity{} &&
                        std::find(m.controllers.begin(), m.controllers.end(), scope) == m.controllers.end())
                        continue;
                    needed = history_host::detail::add(needed, sizes[i]);
                    reserve = std::max(reserve, m.history.headroom);
                }
            } else {
                // No attribution available. Budget for this rank and the
                // largest other requests that could share its local limits.
                auto peers = sizes;
                peers.erase(peers.begin() + rank.global_rank);
                std::sort(peers.rbegin(), peers.rend());
                needed = out.rank_required;
                for (std::size_t i = 1; i < rank.local_world_size; ++i)
                    needed = history_host::detail::add(needed, peers.at(i - 1));
                reserve = max_headroom;
            }
            const bool ok = needed <= limit.remaining && reserve <= limit.remaining - needed;
            if (!ok || limit.remaining - needed - reserve <= out.smallest_slack) {
                out.fits = ok;
                out.required = needed;
                out.headroom = reserve;
                out.available = limit.remaining;
                out.smallest_slack = ok ? limit.remaining - needed - reserve : 0;
                if (!ok) break;
            }
        }
        return out;
    }
};

struct HistoryCapacityError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

} // namespace beam::host_memory
