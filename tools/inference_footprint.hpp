#pragma once

#include "cuda_check.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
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

// Add back the pool size at each endpoint, including any blocks already
// reserved before loading the model. The pool high-water mark is separate.
inline std::uint64_t free_plus_reserved(std::size_t available, std::int64_t reserved) {
    if (reserved < 0) throw std::runtime_error("negative allocator footprint");
    const auto pool = static_cast<std::uint64_t>(reserved);
    if (available > std::numeric_limits<std::uint64_t>::max() - pool)
        throw std::overflow_error("allocator footprint overflow");
    return available + pool;
}

template<class Allocator>
inline std::uint64_t before_model(Allocator* allocator, int device) {
    // getDeviceStats rejects a device before the first lazy allocator init.
    const auto reserved = allocator->initialized()
        ? allocator->getDeviceStats(device).reserved_bytes[0].current : 0;
    return free_plus_reserved(free_device_bytes(), reserved);
}

inline std::uint64_t outside_allocator(
    std::uint64_t baseline, std::size_t after, std::int64_t reserved_now) {
    const auto adjusted = free_plus_reserved(after, reserved_now);
    return baseline > adjusted ? baseline - adjusted : 0;
}

} // namespace beam::calibration
