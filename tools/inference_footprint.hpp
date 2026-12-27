#pragma once

#include "cuda_check.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace beam::calibration {

// Sample after binding the CUDA device, before model and library startup.
// Only observed growth *outside* the Torch allocator is additional to its
// high-water mark. This endpoint observation can include concurrent users.
inline std::size_t free_device_bytes() {
    std::size_t available = 0, total = 0;
    BEAM_CUDA_CHECK(cudaMemGetInfo(&available, &total));
    return available;
}

inline std::uint64_t outside_allocator(
    std::size_t before, std::size_t after, std::int64_t reserved_now) {
    if (reserved_now < 0) throw std::runtime_error("negative allocator footprint");
    const auto growth = before > after ? before - after : 0;
    const auto accounted = static_cast<std::uint64_t>(reserved_now);
    return growth > accounted ? growth - accounted : 0;
}

} // namespace beam::calibration
