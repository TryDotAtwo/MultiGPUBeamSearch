#pragma once

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <string>

namespace beam::calibration {

// The existing frontier-live reduction is MAX. A timed loss dominates
// either value of the liveness bit and terminates only an isolated pilot.
constexpr std::uint32_t range_excluded = 2;
inline std::uint32_t frontier_vote(std::uint64_t parents, bool excluded) {
    return excluded ? range_excluded : static_cast<std::uint32_t>(parents != 0);
}

inline double beat_seconds(const char* value, bool isolated) {
    if (!value) return 0.;
    char* end = nullptr;
    const double bound = std::strtod(value, &end);
    if (!isolated || value == end || *end || !std::isfinite(bound) || bound <= 0.)
        throw std::invalid_argument("BEAM_BENCHMARK_BEAT_SECONDS requires an isolated natural pilot and a positive finite control");
    return bound;
}

// Compare exactly the decimal token consumed by the existing receipt. In
// particular, do not compare unrounded CUDA times to rounded control times.
inline std::string depth_token(double seconds) {
    std::ostringstream token;
    token << seconds;
    return token.str();
}

inline bool excludes_gain(double bound, std::uint32_t step, const std::string& token) {
    if (bound == 0. || step == 0) return false; // no control, or warmup
    const double seconds = std::stod(token);
    return std::isfinite(seconds) && seconds >= bound;
}

} // namespace beam::calibration
