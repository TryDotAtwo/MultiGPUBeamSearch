#pragma once

#include "types.hpp"

namespace beam {

// Candidate metadata uses logical slots regardless of the storage layout.
struct FrontierStateView {
    const State128* states;
    const std::uint32_t* logical_to_physical;

    __device__ __forceinline__ const State128& operator[](std::uint64_t logical) const {
        return states[logical_to_physical ? logical_to_physical[logical] : logical];
    }
};

} // namespace beam
