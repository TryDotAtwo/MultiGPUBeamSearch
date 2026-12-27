#pragma once

#include <algorithm>
#include <cstdint>

namespace beam {

// Each measurement is rank-local. A reserve for the future Torch peak is
// not free space to spend on graphs. Subtract at most the part that the
// launcher has already occupied when we sample the loaded graph pool.
constexpr std::uint64_t startup_footprint(
    std::uint64_t available, std::uint64_t after_upload, std::uint64_t planned_native,
    std::uint64_t planned_torch, std::uint64_t before_launcher, std::uint64_t after_launcher) {
    const auto growth = available > after_upload ? available - after_upload : 0;
    const auto launcher = before_launcher > after_launcher ? before_launcher - after_launcher : 0;
    const auto extra = growth > planned_native ? growth - planned_native : 0;
    return extra - std::min(extra, std::min(launcher, planned_torch));
}

} // namespace beam
