#pragma once

#include "cuda_check.hpp"
#include "final_state_ops.cuh"
#include "history_backpointer.hpp"

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace beam {

struct FrontierReuseBuckets {
    std::uint32_t world_size;
    std::uint32_t local_rank;
    std::uint32_t chunks_per_rank;
    std::uint32_t parents_per_chunk;
    std::uint32_t parent_capacity;
};

// A mapped frontier uses a full logical-to-physical map; a dense snapshot has
// a null map and starts at logical_begin. count bounds either source view.
struct FrontierReuseParents {
    const State128* states;
    const std::uint32_t* logical_to_physical;
    std::uint32_t logical_begin;
    std::uint32_t count;
};

namespace frontier_reuse_detail {

constexpr std::uint32_t block_size = 128;

inline std::uint32_t blocks_for(std::uint32_t count) {
    return count / block_size + (count % block_size != 0U);
}

inline void validate_buckets(FrontierReuseBuckets buckets) {
    const auto bucket_count = static_cast<std::uint64_t>(buckets.world_size) * buckets.chunks_per_rank;
    const auto parent_coverage = static_cast<std::uint64_t>(buckets.chunks_per_rank) * buckets.parents_per_chunk;
    if (buckets.world_size == 0 || buckets.world_size > distributed::max_world_size ||
        buckets.local_rank >= buckets.world_size || buckets.chunks_per_rank == 0 ||
        buckets.parents_per_chunk == 0 || parent_coverage < buckets.parent_capacity ||
        bucket_count >= std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("invalid single-frontier bucket geometry");
    }
}

__device__ inline std::uint32_t history_bucket(HistoryBackpointer entry, FrontierReuseBuckets buckets) {
    const auto source_rank = entry.route_packed >> 16U;
    if (source_rank >= buckets.world_size || entry.parent_idx >= buckets.parent_capacity ||
        (entry.route_packed & 0xffU) >= MOVE_COUNT) {
        return buckets.world_size * buckets.chunks_per_rank;
    }
    return source_rank * buckets.chunks_per_rank +
           static_cast<std::uint32_t>(entry.parent_idx) / buckets.parents_per_chunk;
}

static __global__ void count_buckets(
    const void* history, HistoryBackpointerLayout layout, std::uint32_t target_count,
    FrontierReuseBuckets buckets, std::uint32_t* total_counts, std::uint32_t* same_rank_counts) {
    const auto target = blockIdx.x * blockDim.x + threadIdx.x;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const auto active = __ballot_sync(0xffffffffU, target < target_count);
#endif
    if (target >= target_count) return;
    const auto bucket = history_bucket(layout.load(history, target), buckets);
    const auto local_begin = buckets.local_rank * buckets.chunks_per_rank;
    const bool is_local = same_rank_counts != nullptr && bucket >= local_begin &&
                          bucket - local_begin < buckets.chunks_per_rank;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const auto peers = __match_any_sync(active, bucket);
    const auto leader = static_cast<std::uint32_t>(__ffs(peers) - 1);
    if ((threadIdx.x & 31U) != leader) return;
    const auto count = static_cast<std::uint32_t>(__popc(peers));
#else
    const auto count = 1U;
#endif
    atomicAdd(total_counts + bucket, count);
    if (is_local) atomicAdd(same_rank_counts + bucket, count);
}

static __global__ void bucket_targets(
    const void* history, HistoryBackpointerLayout layout, std::uint32_t target_count,
    FrontierReuseBuckets buckets, std::uint32_t* cursors, std::uint32_t* target_indices) {
    const auto target = blockIdx.x * blockDim.x + threadIdx.x;
    auto bucket = buckets.world_size * buckets.chunks_per_rank;
    if (target < target_count) bucket = history_bucket(layout.load(history, target), buckets);
    const bool valid = bucket < buckets.world_size * buckets.chunks_per_rank;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const auto active = __ballot_sync(0xffffffffU, valid);
#endif
    if (!valid) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    // Ordering inside a bucket can vary. The original logical target travels
    // with each request and is the only index used for history and next_map.
    const auto peers = __match_any_sync(active, bucket);
    const auto lane = threadIdx.x & 31U;
    const int leader = __ffs(peers) - 1;
    const auto base = lane == static_cast<std::uint32_t>(leader)
                          ? atomicAdd(cursors + bucket, static_cast<std::uint32_t>(__popc(peers)))
                          : 0U;
    const auto offset = __shfl_sync(peers, base, leader) + __popc(peers & ((1U << lane) - 1U));
#else
    const auto offset = atomicAdd(cursors + bucket, 1U);
#endif
    target_indices[offset] = target;
}

static __global__ void build_requests(
    const void* history, HistoryBackpointerLayout layout, const std::uint32_t* target_indices,
    std::uint32_t count, std::uint16_t return_rank, FinalRequest* output) {
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto target = target_indices[i];
    const auto entry = layout.load(history, target);
    output[i] = {entry.parent_idx, target, return_rank, static_cast<std::uint8_t>(entry.route_packed), 0U};
}

static __global__ void snapshot_parents(
    const State128* states, const std::uint32_t* old_map, std::uint32_t parent_begin,
    std::uint32_t parent_count, State128* snapshot) {
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= parent_count) return;
    const auto logical = parent_begin + i;
    snapshot[i] = states[old_map != nullptr ? old_map[logical] : logical];
}

template <bool WriteFrontier>
static __global__ void materialize(
    FrontierReuseParents parents, const FinalRequest* requests, const std::uint8_t* generators,
    std::uint32_t count, FinalResponse* responses, const std::uint32_t* physical_slots,
    State128* states, std::uint32_t* next_map) {
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto request = requests[i];
    if (request.parent_idx < parents.logical_begin ||
        request.parent_idx - parents.logical_begin >= parents.count || request.move >= MOVE_COUNT) {
        __trap();
        return;
    }
    const auto physical_parent = parents.logical_to_physical != nullptr
                                     ? parents.logical_to_physical[request.parent_idx]
                                     : request.parent_idx - parents.logical_begin;
    const auto parent = parents.states[physical_parent];
    auto child = apply_final_move_device(parent, request.move, generators);
    if constexpr (WriteFrontier) {
        clear_state_padding_device(child);
        const auto physical_child = physical_slots[i];
        states[physical_child] = child;
        next_map[request.target_local_idx] = physical_child;
    } else {
        final_response_set_target_local_idx_device(child, request.target_local_idx);
        responses[i] = child;
    }
}

static __global__ void scatter_responses(
    const FinalResponse* responses, std::uint32_t count, const std::uint32_t* physical_slots,
    State128* states, std::uint32_t* next_map) {
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    auto child = responses[i];
    const auto target = final_response_get_target_local_idx_device(child);
    const auto physical = physical_slots[i];
    clear_state_padding_device(child);
    states[physical] = child;
    next_map[target] = physical;
}

} // namespace frontier_reuse_detail

// Arrays must be zeroed before counting. The last total_counts entry is an
// invalid-backpointer sentinel. Check it before building bucket offsets.
static inline void frontier_reuse_count_cuda(
    const void* history, HistoryBackpointerLayout layout, std::uint32_t target_count,
    FrontierReuseBuckets buckets, std::uint32_t* total_counts, std::uint32_t* same_rank_counts,
    cudaStream_t stream) {
    using namespace frontier_reuse_detail;
    validate_buckets(buckets);
    if (target_count == 0) return;
    count_buckets<<<blocks_for(target_count), block_size, 0, stream>>>(
        history, layout, target_count, buckets, total_counts, same_rank_counts);
    BEAM_CUDA_CHECK(cudaGetLastError());
}

// cursors is a mutable device copy of the exclusive prefix over valid
// buckets. target_indices has one entry per selected child on this rank.
static inline void frontier_reuse_bucket_cuda(
    const void* history, HistoryBackpointerLayout layout, std::uint32_t target_count,
    FrontierReuseBuckets buckets, std::uint32_t* cursors, std::uint32_t* target_indices,
    cudaStream_t stream) {
    using namespace frontier_reuse_detail;
    validate_buckets(buckets);
    if (target_count == 0) return;
    bucket_targets<<<blocks_for(target_count), block_size, 0, stream>>>(
        history, layout, target_count, buckets, cursors, target_indices);
    BEAM_CUDA_CHECK(cudaGetLastError());
}

static inline void frontier_reuse_requests_cuda(
    const void* history, HistoryBackpointerLayout layout, const std::uint32_t* target_indices,
    std::uint32_t count, std::uint16_t return_rank, FinalRequest* output, cudaStream_t stream) {
    using namespace frontier_reuse_detail;
    if (count == 0) return;
    build_requests<<<blocks_for(count), block_size, 0, stream>>>(
        history, layout, target_indices, count, return_rank, output);
    BEAM_CUDA_CHECK(cudaGetLastError());
}

static inline void frontier_reuse_snapshot_cuda(
    const State128* states, const std::uint32_t* old_map, std::uint32_t parent_begin,
    std::uint32_t parent_count, State128* snapshot, cudaStream_t stream) {
    using namespace frontier_reuse_detail;
    if (parent_count == 0) return;
    snapshot_parents<<<blocks_for(parent_count), block_size, 0, stream>>>(
        states, old_map, parent_begin, parent_count, snapshot);
    BEAM_CUDA_CHECK(cudaGetLastError());
}

static inline void frontier_reuse_responses_cuda(
    FrontierReuseParents parents, const FinalRequest* requests, const std::uint8_t* generators,
    std::uint32_t count, FinalResponse* output, cudaStream_t stream) {
    using namespace frontier_reuse_detail;
    if (count == 0) return;
    materialize<false><<<blocks_for(count), block_size, 0, stream>>>(
        parents, requests, generators, count, output, nullptr, nullptr, nullptr);
    BEAM_CUDA_CHECK(cudaGetLastError());
}

static inline void frontier_reuse_local_cuda(
    FrontierReuseParents parents, const FinalRequest* requests, const std::uint8_t* generators,
    std::uint32_t count, const std::uint32_t* physical_slots, State128* states,
    std::uint32_t* next_map, cudaStream_t stream) {
    using namespace frontier_reuse_detail;
    if (count == 0) return;
    materialize<true><<<blocks_for(count), block_size, 0, stream>>>(
        parents, requests, generators, count, nullptr, physical_slots, states, next_map);
    BEAM_CUDA_CHECK(cudaGetLastError());
}

static inline void frontier_reuse_scatter_cuda(
    const FinalResponse* responses, std::uint32_t count, const std::uint32_t* physical_slots,
    State128* states, std::uint32_t* next_map, cudaStream_t stream) {
    using namespace frontier_reuse_detail;
    if (count == 0) return;
    scatter_responses<<<blocks_for(count), block_size, 0, stream>>>(
        responses, count, physical_slots, states, next_map);
    BEAM_CUDA_CHECK(cudaGetLastError());
}

} // namespace beam
