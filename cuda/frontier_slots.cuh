#pragma once

#include "cuda_check.hpp"

#include <cstdint>
#include <stdexcept>

namespace beam {

// The device array stores the free physical slots in its [0, free_count)
// prefix. A layer can transfer ownership to one device stream for a complete
// retirement pass and read back its count. Enqueue releases and all
// consumers of slices returned by take on the same stream, or order them
// with events, since later releases can reuse the popped portion of the array.
struct FrontierFreeSlots {
    std::uint32_t* slots;
    std::uint32_t capacity;
    std::uint32_t free_count = 0;
};

namespace frontier_slots_detail {

constexpr std::uint32_t threads_per_block = 256;

inline std::uint32_t blocks_for(std::uint32_t count) {
    return count / threads_per_block + (count % threads_per_block != 0);
}

static __global__ void append_slots(
    std::uint32_t* output,
    const std::uint32_t* logical_to_physical,
    std::uint32_t first_logical,
    std::uint32_t count) {
    const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) {
        const std::uint32_t logical = first_logical + index;
        output[index] = logical_to_physical ? logical_to_physical[logical] : logical;
    }
}

} // namespace frontier_slots_detail

// The initial frontier is dense. Once logical maps are in use, carry the
// stack across depths: its live prefix is already the complement of the next
// logical map after every old parent has been released.
static inline void frontier_slots_init_dense(
    FrontierFreeSlots& stack,
    std::uint32_t old_count,
    cudaStream_t stream) {
    if (old_count > stack.capacity || (stack.capacity != 0 && stack.slots == nullptr)) {
        throw std::invalid_argument("invalid dense frontier slot capacity or storage");
    }
    const std::uint32_t count = stack.capacity - old_count;
    if (count != 0) {
        frontier_slots_detail::append_slots<<<
            frontier_slots_detail::blocks_for(count), frontier_slots_detail::threads_per_block, 0, stream>>>(
            stack.slots, nullptr, old_count, count);
        BEAM_CUDA_CHECK(cudaGetLastError());
    }
    stack.free_count = count;
}

// Call after all state reads for this range of old logical parents. Each old
// logical slot may be released only once. A null map describes dense identity.
static inline void frontier_slots_release(
    FrontierFreeSlots& stack,
    const std::uint32_t* old_logical_to_physical,
    std::uint32_t first_logical,
    std::uint32_t count,
    cudaStream_t stream) {
    if (first_logical > stack.capacity || count > stack.capacity - first_logical ||
        count > stack.capacity - stack.free_count) {
        throw std::out_of_range("invalid frontier slot release range");
    }
    if (count != 0) {
        frontier_slots_detail::append_slots<<<
            frontier_slots_detail::blocks_for(count), frontier_slots_detail::threads_per_block, 0, stream>>>(
            stack.slots + stack.free_count, old_logical_to_physical, first_logical, count);
        BEAM_CUDA_CHECK(cudaGetLastError());
        stack.free_count += count;
    }
}

// The returned pointer addresses count contiguous entries containing physical
// IDs, which need not themselves be consecutive.
inline const std::uint32_t* frontier_slots_take(FrontierFreeSlots& stack, std::uint32_t count) {
    if (count > stack.free_count) {
        throw std::out_of_range("insufficient free frontier slots");
    }
    if (count == 0) {
        return nullptr;
    }
    stack.free_count -= count;
    return stack.slots + stack.free_count;
}

} // namespace beam
