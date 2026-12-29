// Two independent planners use the production candidate generator and
// admission paths. Only local scratch demand and the vote transport are fixtures.
#include "../cuda/runtime_config.hpp"

#include <cassert>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {
enum class Case { identical, crossing, disjoint, lanes, peer_error };
Case example = Case::identical;
constexpr std::uint64_t budget = 8ULL << 30;
constexpr std::uint64_t width = 1ULL << 20;
}

namespace beam {
StaticMemoryPlan make_static_memory_plan(const RuntimeConfig& c) {
    const auto staging = c.stream3_batch_candidates / (c.b_micro * MOVE_COUNT);
    bool fits = true;
    switch (example) {
    case Case::identical: break;
    case Case::crossing:
    case Case::disjoint:
    case Case::peer_error:
        // The first choice of each rank fails at the peer.
        fits = staging == (c.local_rank ? 2U : 4U) ||
               (example != Case::disjoint && staging == 1);
        break;
    case Case::lanes:
        fits = c.stream4_active_sort_slots <= (c.local_rank ? 2U : 3U);
        break;
    }
    StaticMemoryPlan plan{};
    plan.config = c;
    plan.total_device_bytes = fits ? 1 : budget;
    return plan;
}
}

static void exercise(int fd, unsigned rank, Case test) {
    using namespace beam;
    using namespace native_capacity;
    example = test;
    const bool lanes = test == Case::lanes;
    if (lanes) setenv("BEAM_STREAM3_RING_SLOTS", "1", 1);
    unsigned exchanges = 0;
    const auto gather = [&](const PlanVote& local) {
        ++exchanges;
        PlanVote peer{};
        if (send(fd, &local, sizeof local, MSG_NOSIGNAL) != sizeof local ||
            recv(fd, &peer, sizeof peer, MSG_WAITALL) != sizeof peer)
            throw std::runtime_error("planner lost its peer");
        if (exchanges == 1 && test == Case::crossing)
            assert(local[3] == (rank ? 2U : 4U));
        return rank ? std::vector<PlanVote>{peer, local} : std::vector<PlanVote>{local, peer};
    };
    // Inject an exception inside the ordered pass. The surviving rank
    // must observe a planning error even if its own set is exhausted.
    const auto votes = [&](const PlanVote& local) {
        auto result = gather(local);
        if (test == Case::peer_error && exchanges == 1 && rank)
            setenv("BEAM_STREAM4_BATCH_CANDIDATES", "0", 1);
        return result;
    };
    try {
        const auto plan = build_runtime_config_from_budget(width, 2, rank, Stream1ModelConfig{},
            budget, 0, true, Stream4Residency{0, lanes ? 65536U : 0U}, 0, 0, false, 0, true, votes);
        assert(test != Case::disjoint && test != Case::peer_error);
        assert(plan.config.user_global_beam_width == width && plan.config.shard_count == 4);
        assert(!plan.config.stream5_shared_slot && plan.config.single_frontier);
        assert(plan.config.b_micro == 1024 && plan.config.ring_count == 2);
        if (test == Case::identical) assert(exchanges == 1);
        if (test == Case::crossing) assert(plan.stream3_ring_slots == 1 && parallel(plan));
        if (lanes) {
            assert(plan.config.stream4_active_sort_slots == 2 && plan.preferred_sort_slots == 4);
            assert(!parallel(plan)); // feasible for fixed K, never a max certificate
        }
    } catch (const std::invalid_argument&) {
        assert(test == Case::peer_error && rank);
    } catch (const std::runtime_error& error) {
        if (test == Case::peer_error)
            assert(!rank && std::string(error.what()) == "peer failed common schedule planning");
        else
            assert(test == Case::disjoint && capacity_error(error));
    }
    if (lanes) unsetenv("BEAM_STREAM3_RING_SLOTS");
    setenv("BEAM_STREAM4_BATCH_CANDIDATES", "1024", 1);
}

int main() {
    setenv("BEAM_B_MICRO", "1024", 1);
    setenv("BEAM_SHARD_COUNT", "4", 1);
    setenv("BEAM_RING_COUNT", "2", 1);
    setenv("BEAM_MAX_STREAM3_RING_SLOTS", "4", 1);
    setenv("BEAM_STREAM4_BATCH_CANDIDATES", "1024", 1);
    setenv("BEAM_STREAM5_SHARED_SLOT", "0", 1);
    setenv("BEAM_SINGLE_FRONTIER", "1", 1);
    int pair[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, pair)) return 1;
    auto pid = fork();
    if (pid < 0) return 1;
    const unsigned rank = pid == 0;
    close(pair[1-rank]);
    for (auto test : {Case::identical, Case::crossing, Case::disjoint, Case::lanes, Case::peer_error})
        exercise(pair[rank], rank, test);
    close(pair[rank]);
    if (!pid) return 0;
    int status;
    if (waitpid(pid, &status, 0) != pid || !WIFEXITED(status) || WEXITSTATUS(status)) return 1;
    std::cout << "native schedule intersection passed on both planner processes\n";
}
