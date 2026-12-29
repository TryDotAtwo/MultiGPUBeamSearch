#include "../src/ordinal_exchange.hpp"

#include <cassert>
#include <iostream>

using namespace beam::ordinal;

struct Observation {
    unsigned credits = 0;
    unsigned tail = 0;
    unsigned spill = 0;
};

// Put every nonfinal use before any last use. This gives a worst-case
// release sequence for the same number of distinct parents on each rank.
Observation simulate(const Counts& matrix, const Counts& live, unsigned capacity,
                     unsigned limit, unsigned snapshot) {
    const auto world = static_cast<unsigned>(live.size());
    Schedule plan(world, limit, matrix);
    Counts left = matrix, free(world), parked(world), duplicates(world), demand(world);
    for (unsigned r = 0; r < world; ++r) {
        free[r] = capacity - live[r];
        for (unsigned s = 0; s < world; ++s) {
            duplicates[r] += matrix[s * world + r];
            demand[r] += matrix[r * world + s];
        }
        assert(live[r] <= duplicates[r] && live[r] <= capacity && demand[r] <= capacity);
        duplicates[r] -= live[r];
    }
    Observation seen;
    const auto run = [&](const Packet& p, bool credits) {
        bool progress = false;
        for (unsigned r = 0; r < world; ++r) {
            unsigned sent = 0, arrived = 0;
            for (unsigned s = 0; s < world; ++s) {
                const auto i = r * world + s;
                assert(p.counts[i] <= left[i]);
                left[i] -= p.counts[i];
                sent += p.counts[s * world + r];
                arrived += p.counts[i];
            }
            assert(sent == p.sources[r] && sent <= limit);
            assert(arrived == p.targets[r] && arrived <= limit);
            if (credits) assert(arrived <= free[r]);
            progress |= arrived != 0;
            const auto reused = std::min(duplicates[r], sent);
            duplicates[r] -= reused;
            free[r] += sent - reused;
            const auto direct = std::min(free[r], arrived);
            free[r] -= direct;
            parked[r] += arrived - direct;
            seen.spill = std::max(seen.spill, parked[r]);
            assert(parked[r] <= snapshot);
        }
        assert(progress);
    };
    while (plan.credits(free, snapshot)) {
        run(plan.packet(), true);
        assert(left == plan.remaining());
        ++seen.credits;
    }
    plan.proportional([&](const Packet& p) {
        run(p, false);
        ++seen.tail;
    });
    for (auto count : left) assert(count == 0);
    for (unsigned r = 0; r < world; ++r) {
        assert(!duplicates[r] && free[r] >= parked[r]);
        assert(free[r] - parked[r] == capacity - demand[r]);
    }
    return seen;
}

int main() {
    const auto cycle = simulate({0, 37, 37, 0}, {37, 37}, 37, 5, 3);
    assert(!cycle.credits && cycle.tail && !cycle.spill);
    const auto uneven = simulate({7, 5, 7, 5}, {12, 10}, 12, 2, 3);
    assert(!uneven.credits && uneven.spill);
    const auto skew = simulate({15, 6, 0, 7, 14, 0, 0, 0, 0}, {8, 18, 0}, 21, 1, 7);
    assert(skew.credits);
    const auto n = beam::distributed::max_world_size;
    Counts edges(n * n);
    for (unsigned r = 0; r < n; ++r) {
        edges[r * n + (r + 1) % n] = n;
        edges[r * n + (r + 2) % n] = n;
    }
    const auto ring = simulate(edges, Counts(n, 2 * n), 2 * n, n - 1, 2 * n - 1);
    assert(!ring.credits && ring.tail);
    Schedule wide(2, UINT32_MAX, {UINT32_MAX, 0, UINT32_MAX, 0});
    std::uint64_t requests = 0;
    wide.proportional([&](const Packet& p) {
        assert(std::uint64_t{p.counts[0]} + p.counts[2] == p.sources[0]);
        requests += p.sources[0];
    });
    assert(requests == 2ULL * UINT32_MAX);
    std::cout << "ordinal exchange: cycle=" << cycle.tail << " spill=" << uneven.spill
              << " skew_credits=" << skew.credits << " ranks=" << n
              << " concentrated_reads=" << requests << '\n';
}
