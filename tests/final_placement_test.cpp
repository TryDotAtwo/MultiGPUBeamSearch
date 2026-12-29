#include "../src/final_placement.hpp"
#include "../src/cuda_locality.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using beam::final_placement::Plan;
using beam::final_placement::plan;
using beam::final_placement::RoundSchedule;
using beam::final_placement::StripeBirths;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template <typename Function>
void require_invalid(Function&& function, const char* message) {
    try {
        function();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(message);
}

std::size_t index(std::size_t world, std::size_t phase, std::size_t donor, std::size_t rank) {
    return (phase * world + donor) * world + rank;
}

void verify_routes(
    const Plan& placement,
    const std::vector<std::uint32_t>& winners,
    const std::vector<std::uint32_t>& quotas,
    const std::vector<std::uint32_t>& nodes) {
    const auto world = quotas.size();
    std::vector<std::uint64_t> target_totals(world);
    std::uint64_t moved = 0;
    std::uint64_t inter_node = 0;
    for (std::size_t phase = 0; phase < 2; ++phase) {
        for (std::size_t donor = 0; donor < world; ++donor) {
            for (std::size_t target = 0; target < world; ++target) {
                require(placement.target_bases[index(world, phase, donor, target)] == target_totals[target],
                        "target slots do not follow the old phase and dedup order");
            }
            for (std::size_t birth = 0; birth < world; ++birth) {
                const auto cell = index(world, phase, donor, birth);
                std::uint64_t cell_count = 0;
                for (const auto& route : placement.cells[cell]) {
                    require(route.target < world && route.count != 0, "invalid route");
                    cell_count += route.count;
                    target_totals[route.target] += route.count;
                    if (route.target != birth) moved += route.count;
                    if (!nodes.empty() && nodes[route.target] != nodes[birth]) inter_node += route.count;
                }
                require(cell_count == winners[cell], "cell winners lost or duplicated");
            }
        }
    }
    require(std::equal(target_totals.begin(), target_totals.end(), quotas.begin()), "old quota changed");
    require(placement.moved == moved, "movement count does not match routes");
    if (nodes.empty()) {
        require(!placement.inter_node, "unknown node identities reported as known");
    } else {
        require(placement.inter_node == inter_node, "cross-node count does not match routes");
    }
}

void mixed_placement() {
    constexpr std::size_t world = 5;
    // The old ceil-prefix split of a width-17 frontier.
    const std::vector<std::uint32_t> quotas{4, 3, 4, 3, 3};
    const std::vector<std::uint32_t> nodes{7, 7, 9, 9, 4};
    std::vector<std::uint32_t> winners(2 * world * world);
    winners[index(world, 0, 0, 0)] = 3;
    winners[index(world, 1, 0, 0)] = 2;
    winners[index(world, 1, 1, 0)] = 3;
    winners[index(world, 0, 1, 1)] = 1;
    winners[index(world, 0, 0, 2)] = 1;
    winners[index(world, 0, 3, 3)] = 1;
    winners[index(world, 0, 2, 4)] = 2;
    winners[index(world, 1, 3, 4)] = 4;

    const auto placement = plan(winners, quotas, nodes);
    verify_routes(placement, winners, quotas, nodes);
    // Birth counts are [8, 1, 1, 1, 6]. The two surplus GPUs contribute
    // 4 + 3 moves and the two surplus nodes contribute 2 + 3 cross-node moves.
    require(placement.moved == 7 && placement.inter_node == 5, "movement is not minimal");
    const auto& tie = placement.cells[index(world, 1, 0, 0)];
    require(tie.size() == 2 && tie[0].target == 0 && tie[0].count == 1 &&
                tie[1].target == 1 && tie[1].count == 1,
            "equal-score range did not consume birth GPU then same-node room in order");
    require(placement.target_bases[index(world, 1, 0, 1)] == 1 &&
                placement.target_bases[index(world, 1, 1, 1)] == 2,
            "equal-score donors do not follow the less-than-score phase");

    const std::vector<std::uint32_t> one_node(world, 0);
    const auto local = plan(winners, quotas, one_node);
    verify_routes(local, winners, quotas, one_node);
    require(local.moved == 7 && local.inter_node == 0, "single-node placement");
    const auto unknown = plan(winners, quotas, {});
    verify_routes(unknown, winners, quotas, {});
    require(unknown.moved == 7, "unknown topology did not minimize GPU transfers");
    // Same local indices in distinct cohorts, reversed CUDA orders, and
    // collisions on one half of the device ID must not alias.
    using namespace beam::distributed::locality;
    std::vector<Peer> peers{{{1, 7}, 2, 0}, {{1, 9}, 2, 1}, {{2, 7}, 2, 1},
                            {{2, 9}, 2, 0}, {{4, 9}, 1, 0}};
    std::vector<Visibility> masks;
    for (std::size_t i = 0; i < world; ++i) {
        std::vector<Device> visible{peers[i].device};
        if (i < 4) visible.push_back(peers[(i + 2) % 4].device);
        masks.push_back(visible_peers(peers, visible));
    }
    const auto interleaved_nodes = groups(peers, masks);
    require(interleaved_nodes == std::vector<std::uint32_t>{0, 1, 0, 1, 4}, "wrong CUDA groups");
    auto hidden = masks;
    hidden[2] = visible_peers(peers, {peers[2].device});
    require(groups(peers, hidden).empty(), "asymmetric visibility accepted");
    hidden[0] = visible_peers(peers, {peers[0].device});
    require(groups(peers, hidden).empty(), "incomplete local cohort accepted");
    peers[1].local_rank = 0;
    require(groups(peers, masks).empty(), "duplicate local rank accepted");
    peers[1].local_rank = 1;
    peers[1].device = peers[2].device;
    require(groups(peers, masks).empty(), "duplicate active UUID accepted");
    const auto interleaved = plan(winners, quotas, interleaved_nodes);
    verify_routes(interleaved, winners, quotas, interleaved_nodes);
    require(interleaved.moved == 7 && interleaved.inter_node == 4, "assumed contiguous ranks per node");

    const std::vector<std::uint32_t> empty_winners(2 * world * world);
    const std::vector<std::uint32_t> empty_quotas(world);
    verify_routes(plan(empty_winners, empty_quotas, nodes), empty_winners, empty_quotas, nodes);
    require_invalid([&] { plan(winners, empty_quotas, nodes); }, "accepted mismatched winner totals");
}

void bounded_rounds() {
    const std::vector<std::uint32_t> capacities{4, 4, 3, 4};
    const std::vector<std::uint32_t> rows{
        3, 0, 0, 0,   0, 0, 3, 0,
        0, 2, 0, 0,   0, 0, 2, 0,
        2, 0, 0, 0,   0, 0, 0, 2,
        0, 0, 0, 0,   0, 0, 0, 0,
    };
    const std::vector<std::vector<std::uint8_t>> expected{{1, 0, 0, 0}, {0, 1, 1, 0}};
    RoundSchedule schedule(capacities.size());
    schedule.prepare(rows, capacities);
    require(schedule.size() == expected.size(), "incorrect number of rounds");
    for (std::size_t round = 0; round < schedule.size(); ++round) {
        for (std::size_t donor = 0; donor < capacities.size(); ++donor) {
            require(schedule.sends(round, donor) == (expected[round][donor] != 0),
                    "did not separately bound source and target fan-in");
        }
    }
    schedule.prepare(std::vector<std::uint32_t>(rows.size()), capacities);
    require(schedule.size() == 0, "empty round admitted");

    auto oversize_target = rows;
    oversize_target[0] = 4;
    oversize_target[6] = 4;
    require_invalid([&] { schedule.prepare(oversize_target, capacities); }, "accepted oversize target fan-in");
    auto oversize_birth = rows;
    oversize_birth[0] = 0;
    oversize_birth[2] = 4;
    oversize_birth[6] = 0;
    oversize_birth[7] = 4;
    require_invalid([&] { schedule.prepare(oversize_birth, capacities); }, "accepted oversize source fan-in");
    auto mismatch = rows;
    mismatch[0] = 2;
    require_invalid([&] { schedule.prepare(mismatch, capacities); }, "accepted inconsistent per-donor counts");
}

void stripe_birth_counts() {
    // A single source can fill multiple target quotas. Its stripe counts
    // cannot depend on old sort scratch, even if a peer keeps sending.
    const std::uint32_t single[] = {0, 7};
    StripeBirths suffix(single, 2);
    std::array<std::uint32_t, 4> row{};
    for (auto count : {3U, 3U, 1U, 0U}) {
        row.fill(99);
        require(!suffix.needs_histogram(count) && suffix.consume(count, row.data()),
                "a one-birth stripe required a recount or sort");
        require(row == std::array<std::uint32_t, 4>{0, count, 0, 0},
                "one-birth stripe inherited stale peer counts");
    }

    const std::uint32_t mixed[] = {1, 4};
    StripeBirths source(mixed, 2);
    require(source.needs_histogram(2), "mixed prefix was inferred from totals");
    row = {2, 0, 0, 0};
    require_invalid([&] { source.consume(2, row.data()); }, "accepted impossible birth counts");
    row = {1, 1, 0, 0};
    require(!source.consume(2, row.data()), "mixed prefix skipped stable sorting");
    require(!source.needs_histogram(3) && source.consume(3, row.data()) &&
            row == std::array<std::uint32_t, 4>{0, 3, 0, 0}, "incorrect final birth suffix");
}

void staged_stripes() {
    constexpr std::size_t world = 4;
    // IDs 1..6 beat the cutoff. IDs 7..12 are the accepted equal-score
    // prefix. Dedup rank 2 has no winners in either phase. IDs 11 and 9
    // share a target but originate on different GPUs, in reverse birth order.
    const std::vector<std::vector<std::uint32_t>> donors{
        {1, 2, 3}, {4, 5}, {}, {6},
        {7, 8}, {10}, {}, {11, 9, 12},
    };
    const std::array<std::uint32_t, 13> births{0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 2, 2, 2};
    const std::vector<std::uint32_t> quotas(world, 3);
    std::vector<std::uint32_t> winners(2 * world * world);
    for (std::size_t row = 0; row < donors.size(); ++row) {
        for (auto id : donors[row]) ++winners[row * world + births[id]];
    }

    using State = std::array<int, 4>;
    struct Edge {
        std::uint32_t birth;
        std::size_t parent;
        std::size_t move;
    };
    std::array<std::vector<State>, world> frontier;
    std::array<State, 13> expected_states{};
    std::array<Edge, 13> edges{};
    State child{0, 1, 2, 3};
    for (std::size_t id = 1; id < edges.size(); ++id) {
        const auto birth = births[id];
        const auto move = (id - 1) % 3;
        auto parent = child;
        std::swap(parent[move], parent[move + 1]);
        edges[id] = {birth, frontier[birth].size(), move};
        frontier[birth].push_back(parent);
        expected_states[id] = child;
        std::next_permutation(child.begin(), child.end());
    }

    const std::vector<std::vector<std::uint32_t>> expected{{1, 2, 3}, {4, 5, 8}, {6, 7, 10}, {11, 9, 12}};
    for (std::size_t stripe_width : {1, 2}) {
        auto placement = plan(winners, quotas, {0, 0, 1, 1});
        require(placement.moved == 6 && placement.inter_node == 1, "fixture movement differs");
        std::vector<std::vector<std::uint32_t>> placed(world, std::vector<std::uint32_t>(3));
        const std::vector<std::uint32_t> capacities(world, stripe_width);
        RoundSchedule schedule(world);
        bool split_round = false;
        for (std::size_t phase = 0; phase < 2; ++phase) {
            std::array<std::vector<std::size_t>, world> cursors;
            std::vector<std::uint32_t> bases(
                placement.target_bases.begin() + phase * world * world,
                placement.target_bases.begin() + (phase + 1) * world * world);
            std::vector<StripeBirths> sources;
            for (std::size_t donor = 0; donor < world; ++donor) {
                cursors[donor].resize(world);
                sources.emplace_back(winners.data() + (phase * world + donor) * world, world);
            }
            for (std::size_t begin = 0; begin < 3; begin += stripe_width) {
                std::vector<std::uint32_t> rows(2 * world * world);
                std::array<std::vector<std::uint32_t>, world> stripes, targets;
                for (std::size_t donor = 0; donor < world; ++donor) {
                    const auto row = phase * world + donor;
                    const auto& input = donors[row];
                    auto& stripe = stripes[donor];
                    stripe.assign(input.begin() + std::min(begin, input.size()),
                                  input.begin() + std::min(begin + stripe_width, input.size()));
                    auto* counts = rows.data() + 2 * world * donor;
                    const auto count = static_cast<std::uint32_t>(stripe.size());
                    if (sources[donor].needs_histogram(count)) {
                        for (auto id : stripe) ++counts[births[id]];
                    }
                    const bool birth_ordered = sources[donor].consume(count, counts);
                    std::vector<beam::final_placement::Span> spans;
                    beam::final_placement::consume_stripe(
                        placement, row * world, counts, cursors[donor], spans, counts + world);
                    // Simulate the two stable CUDA groupings. Recover each
                    // target in original stripe order before assigning slots.
                    std::vector<std::size_t> order(stripe.size());
                    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
                    if (!birth_ordered) {
                        std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
                            return births[stripe[a]] < births[stripe[b]];
                        });
                    }
                    auto& target = targets[donor];
                    target.resize(order.size());
                    std::size_t pos = 0;
                    for (const auto span : spans) {
                        while (pos < span.end) target[order[pos++]] = span.target;
                    }
                    require(pos == stripe.size(), "route spans did not cover a stripe");
                }
                schedule.prepare(rows, capacities);
                split_round |= schedule.size() > 1;
                for (std::size_t round = 0; round < schedule.size(); ++round) {
                    for (std::size_t donor = 0; donor < world; ++donor) {
                        if (!schedule.sends(round, donor)) continue;
                        for (std::size_t i = 0; i < stripes[donor].size(); ++i) {
                            const auto id = stripes[donor][i];
                            const auto target = targets[donor][i];
                            auto& slot = placed[target].at(bases[donor * world + target]++);
                            require(slot == 0, "two winners share one final slot");
                            slot = id;
                            const auto [birth, parent, move] = edges[id];
                            auto replay = frontier[birth][parent];
                            std::swap(replay[move], replay[move + 1]);
                            require(replay == expected_states[id], "winner edge no longer replays");
                        }
                    }
                }
            }
        }
        require(split_round && placed == expected, "stripes changed final slot order or lost winners");
    }
}

void large_frontier() {
    const std::vector<std::uint32_t> nodes{0, 0, 1};
    for (const std::uint32_t quota : {1'000'000'000u, 2'200'000'000u}) {
        const std::vector<std::uint32_t> quotas(3, quota);
        std::vector<std::uint32_t> winners(18);
        winners[index(3, 0, 0, 0)] = quota;
        winners[index(3, 1, 1, 0)] = quota;
        winners[index(3, 1, 2, 0)] = quota;
        const auto placement = plan(winners, quotas, nodes);
        verify_routes(placement, winners, quotas, nodes);
        require(placement.moved == 2 * static_cast<std::uint64_t>(quota) && placement.inter_node == quota,
                "large-frontier movement counter overflow");
        std::size_t route_count = 0;
        for (const auto& routes : placement.cells) route_count += routes.size();
        require(route_count == 3, "route count depends on beam width");
    }
}

}  // namespace

int main() {
    try {
        mixed_placement();
        {
            using namespace beam::distributed::locality;
            std::vector<Peer> peers;
            std::vector<Device> all;
            for (std::uint32_t i = 0; i < beam::distributed::max_world_size; ++i) {
                all.push_back({i + 1, 0});
                peers.push_back({all.back(), beam::distributed::max_world_size, i});
            }
            const auto found = groups(peers, std::vector<Visibility>(peers.size(), visible_peers(peers, all)));
            require(found == std::vector<std::uint32_t>(peers.size(), 0), "visibility mask lost high ranks");
        }
        bounded_rounds();
        stripe_birth_counts();
        staged_stripes();
        large_frontier();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
