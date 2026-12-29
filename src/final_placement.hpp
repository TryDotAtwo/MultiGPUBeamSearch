#pragma once

#include "distributed_rank.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <vector>

namespace beam::final_placement {

struct Route {
    std::uint32_t target;
    std::uint32_t count;
};

struct Plan {
    // Cells use [score phase][dedup rank][birth rank]. Each list divides
    // that cell's winners in their existing order.
    std::vector<std::vector<Route>> cells;
    // Slot bases use [score phase][dedup rank][target rank]. This preserves
    // the old logical order restricted to the winners assigned to each target.
    std::vector<std::uint32_t> target_bases;
    std::uint64_t moved = 0;
    std::optional<std::uint64_t> inter_node;
};

inline Plan plan(
    const std::vector<std::uint32_t>& winners,
    const std::vector<std::uint32_t>& quotas,
    const std::vector<std::uint32_t>& nodes) {
    const std::size_t world = quotas.size();
    if (world == 0 || world > distributed::max_world_size ||
        winners.size() != 2 * world * world ||
        (!nodes.empty() && nodes.size() != world)) {
        throw std::invalid_argument("invalid final placement count or topology shape");
    }
    const auto total_winners = std::accumulate(winners.begin(), winners.end(), std::uint64_t{0});
    const auto total_quota = std::accumulate(quotas.begin(), quotas.end(), std::uint64_t{0});
    if (total_winners != total_quota) {
        throw std::invalid_argument("final placement winner count differs from quota");
    }

    const std::size_t row_count = 2 * world;
    std::vector<std::uint64_t> surplus(world);
    std::vector<std::uint32_t> room = quotas;
    std::vector<std::vector<Route>> birth_routes(world);
    for (std::size_t row = 0; row < row_count; ++row) {
        for (std::size_t birth = 0; birth < world; ++birth) {
            surplus[birth] += winners[row * world + birth];
        }
    }
    const auto assign = [&](std::size_t birth, std::size_t target) {
        const auto count = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(surplus[birth], room[target]));
        if (count != 0) {
            birth_routes[birth].push_back({static_cast<std::uint32_t>(target), count});
            surplus[birth] -= count;
            room[target] -= count;
        }
    };

    for (std::size_t rank = 0; rank < world; ++rank) {
        assign(rank, rank);
    }
    Plan result;
    result.moved = std::accumulate(surplus.begin(), surplus.end(), std::uint64_t{0});
    if (!nodes.empty()) {
        // After keeping every possible local winner, cancel surplus and
        // deficit inside each physical node before exporting its remainder.
        for (std::size_t birth = 0; birth < world; ++birth) {
            for (std::size_t target = 0; target < world && surplus[birth] != 0; ++target) {
                if (nodes[birth] == nodes[target]) {
                    assign(birth, target);
                }
            }
        }
        result.inter_node = std::accumulate(surplus.begin(), surplus.end(), std::uint64_t{0});
    }
    for (std::size_t birth = 0; birth < world; ++birth) {
        for (std::size_t target = 0; target < world && surplus[birth] != 0; ++target) {
            assign(birth, target);
        }
        if (surplus[birth] != 0) {
            throw std::logic_error("final placement left winners without a target");
        }
    }

    result.cells.resize(winners.size());
    result.target_bases.resize(winners.size());
    for (std::size_t birth = 0; birth < world; ++birth) {
        // Each birth's ranges are consumed by less-score owners first, then
        // equal-score owners. Splitting ordered ranges across cell boundaries
        // creates at most one extra descriptor per nonempty cell.
        const auto& routes = birth_routes[birth];
        std::size_t route = 0;
        std::uint32_t used = 0;
        for (std::size_t row = 0; row < row_count; ++row) {
            const std::size_t index = row * world + birth;
            auto remaining = winners[index];
            while (remaining != 0) {
                if (route == routes.size()) {
                    throw std::logic_error("final placement source range exhausted");
                }
                const auto [target, capacity] = routes[route];
                const auto count = std::min(remaining, capacity - used);
                result.cells[index].push_back({target, count});
                // Contributions to one target never exceed that target's
                // uint32 quota, even when the global layer is much larger.
                result.target_bases[row * world + target] += count;
                remaining -= count;
                used += count;
                if (used == capacity) {
                    used = 0;
                    ++route;
                }
            }
        }
    }
    for (std::size_t target = 0; target < world; ++target) {
        std::uint32_t next = 0;
        for (std::size_t row = 0; row < row_count; ++row) {
            auto& value = result.target_bases[row * world + target];
            const auto count = value;
            value = next;
            next += count;
        }
        if (next != quotas[target]) {
            throw std::logic_error("final placement did not fill target quota");
        }
    }
    return result;
}

// The first pass already validated the complete (phase, donor) histogram.
// For each prefix removed, retain exactly the histogram of the suffix. A
// final stripe, or any stripe with a single remaining birth, needs no recount.
class StripeBirths {
public:
    StripeBirths(const std::uint32_t* counts, std::size_t world)
        : remaining_(counts, counts + world),
          left_(std::accumulate(remaining_.begin(), remaining_.end(), std::uint64_t{0})),
          active_(std::count_if(remaining_.begin(), remaining_.end(), [](auto v) { return v != 0; })) {}

    bool needs_histogram(std::uint32_t count) const {
        return count != 0 && count < left_ && active_ > 1;
    }

    // row is [births | targets]. When needed the caller supplies a fresh
    // world+1 histogram of the selected records, including its invalid-rank
    // sentinel. Otherwise the contents are ignored, also on an idle donor.
    // Return whether stable grouping by birth is the identity.
    bool consume(std::uint32_t count, std::uint32_t* row) {
        const auto world = remaining_.size();
        if (count > left_) throw std::invalid_argument("final placement stripe exceeds donor suffix");
        if (needs_histogram(count)) {
            if (row[world] || std::accumulate(row, row + world, std::uint64_t{0}) != count)
                throw std::invalid_argument("final placement stripe birth histogram is incomplete");
            for (std::size_t i = 0; i < world; ++i)
                if (row[i] > remaining_[i])
                    throw std::invalid_argument("final placement stripe exceeds a birth interval");
        } else {
            for (std::size_t i = 0; i < world; ++i) row[i] = std::min(count, remaining_[i]);
        }
        std::fill_n(row + world, world, 0U);
        std::size_t groups = 0;
        for (std::size_t i = 0; i < world; ++i) {
            if (!row[i]) continue;
            ++groups;
            remaining_[i] -= row[i];
            if (!remaining_[i]) --active_;
        }
        left_ -= count;
        return groups <= 1;
    }

private:
    std::vector<std::uint32_t> remaining_;
    std::uint64_t left_;
    std::size_t active_;
};

// Exclusive span ends address the birth-sorted stripe.
struct Span {
    std::uint32_t end;
    std::uint32_t target;
};

inline void consume_stripe(
    Plan& placement,
    std::size_t row_offset,
    const std::uint32_t* birth_counts,
    std::vector<std::size_t>& route_cursor,
    std::vector<Span>& spans,
    std::uint32_t* target_counts) {
    spans.clear();
    std::uint32_t position = 0;
    for (std::size_t birth = 0; birth < route_cursor.size(); ++birth) {
        auto& routes = placement.cells[row_offset + birth];
        auto& cursor = route_cursor[birth];
        auto left = birth_counts[birth];
        while (left != 0) {
            if (cursor == routes.size()) {
                throw std::logic_error("final placement exhausted the birth routes");
            }
            auto& route = routes[cursor];
            const auto take = std::min(left, route.count);
            position += take;
            spans.push_back({position, route.target});
            target_counts[route.target] += take;
            route.count -= take;
            left -= take;
            if (route.count == 0) ++cursor;
        }
    }
}

class RoundSchedule {
public:
    explicit RoundSchedule(std::size_t world)
        : world_(world), admitted_(world * world), load_(2 * world * world) {}

    std::size_t size() const { return rounds_; }

    bool sends(std::size_t round, std::size_t donor) const {
        return admitted_[round * world_ + donor] != 0;
    }

    void prepare(
        const std::vector<std::uint32_t>& chunk_rows,
        const std::vector<std::uint32_t>& exchange_caps) {
        const auto world = world_;
        if (world == 0 || world > distributed::max_world_size || exchange_caps.size() != world ||
            chunk_rows.size() != 2 * world * world) {
            throw std::invalid_argument("invalid final placement chunk shape");
        }
        rounds_ = 0;
        // Bind birth work, including local requests, and destination history
        // and response receives independently. Every rank uses the same rows.
        for (std::size_t donor = 0; donor < world; ++donor) {
            const auto* row = chunk_rows.data() + donor * 2 * world;
            const auto source_count = std::accumulate(row, row + world, std::uint64_t{0});
            const auto target_count = std::accumulate(row + world, row + 2 * world, std::uint64_t{0});
            if (source_count != target_count || source_count > exchange_caps[donor]) {
                throw std::invalid_argument("final placement donor chunk has inconsistent or oversized totals");
            }
            if (source_count == 0) continue;
            const auto fits = [&](std::size_t round) {
                const auto* running = load_.data() + round * 2 * world;
                for (std::size_t rank = 0; rank < world; ++rank) {
                    if (row[rank] > exchange_caps[rank] - running[rank] ||
                        row[world + rank] > exchange_caps[rank] - running[world + rank]) {
                        return false;
                    }
                }
                return true;
            };
            std::size_t slot = 0;
            while (slot < rounds_ && !fits(slot)) ++slot;
            auto* running = load_.data() + slot * 2 * world;
            if (slot == rounds_) {
                std::fill_n(running, 2 * world, 0);
                std::fill_n(admitted_.data() + slot * world, world, 0);
                if (!fits(slot)) {
                    throw std::invalid_argument("one final placement donor chunk exceeds receiver capacity");
                }
                ++rounds_;
            }
            admitted_[slot * world + donor] = 1;
            for (std::size_t column = 0; column < 2 * world; ++column) {
                running[column] += row[column];
            }
        }
    }

private:
    std::size_t world_;
    std::vector<std::uint8_t> admitted_;
    std::vector<std::uint32_t> load_;
    std::size_t rounds_ = 0;
};

}  // namespace beam::final_placement
