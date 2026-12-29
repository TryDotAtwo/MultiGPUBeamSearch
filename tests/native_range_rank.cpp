// Stand-in for two rank processes. Use the production vote, token and
// bound parser, with the same MAX as the frontier-live reduction.
#include "calibration_range.hpp"
#include <algorithm>
#include <iostream>

int main() {
    using namespace beam::calibration;
    const int rank = std::atoi(std::getenv("RANK"));
    const auto requested = std::atoi(std::getenv("BEAM_BENCHMARK_GROW_STEPS"));
    const auto control = beat_seconds(std::getenv("BEAM_BENCHMARK_BEAT_SECONDS"), true);
    const bool challenger = std::getenv("BEAM_STREAM3_OWNER_TILED") != nullptr;
    if (challenger != (control > 0.)) return 2;
    int step = 0;
    while (step < requested) {
        std::uint32_t vote = 0;
        for (int r = 0; r < 2; ++r) {
            // Only rank one reaches the control. It ties at receipt precision.
            const double t = !step ? 4. : !r ? .25 : !challenger ? 1. :
                std::getenv("FAST") ? .75 : .99999999;
            const auto token = depth_token(t);
            vote = std::max(vote, frontier_vote(64, excludes_gain(control, step, token)));
            if (r == rank) std::cout << "calibration_depth=" << step << " rank=" << rank
                                     << " parents=64 depth_sec=" << token << '\n';
        }
        if (++step < requested && vote == range_excluded) {
            if (!rank || !std::getenv("BROKEN")) std::cout << "calibration_range_excluded=1\n";
            break;
        }
    }
    std::cout << "calibration_saturated_steps=" << step << "\nlast_final_frontier_size=64\n";
}
