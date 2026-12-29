#pragma once

#include "frontier_reuse.cuh"
#include "frontier_slots.cuh"
#include "static_memory.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace beam {

struct FrontierParentChunk {
    std::uint32_t group;
    std::uint32_t begin;
    std::uint32_t count;
    std::uint32_t kept;
    std::uint32_t children;
};

struct FrontierReuseGroups {
    // Destination-local recipe offsets and globally reduced source counts.
    std::vector<std::uint32_t> offsets;
    std::vector<std::uint32_t> source_counts;
    std::uint32_t size;
    std::uint32_t chunk_size;

    std::uint32_t children(std::uint32_t group) const { return source_counts[group]; }
    std::uint32_t kept(std::uint32_t group) const { return source_counts[size + 1U + group]; }
};

template <class Reduce>
FrontierReuseGroups prepare_frontier_reuse_groups(
    const StaticMemoryPlan& plan, StaticDeviceMemory& memory, HistoryBackpointerLayout layout,
    std::uint32_t target_count, cudaStream_t stream, Reduce&& reduce,
    std::uint32_t common_chunk = 0) {
    const auto chunk = common_chunk ? common_chunk : plan.frontier_parent_chunk;
    if (!chunk || chunk > plan.frontier_parent_chunk)
        throw std::invalid_argument("invalid parent snapshot length");
    const auto required = ((plan.frontier_states + chunk - 1U) / chunk) * plan.config.world_size;
    if (required > plan.frontier_group_count)
        throw std::logic_error("common parent groups exceed the planned count storage");
    const auto groups = static_cast<std::uint32_t>(required);
    const auto rank = plan.config.local_rank;
    const auto world = plan.config.world_size;
    const FrontierReuseBuckets buckets{
        world, rank, groups / world, chunk,
        static_cast<std::uint32_t>(plan.frontier_states)};
    auto* counts = memory.final.frontier_group_counts;
    const auto words = 2ULL * groups + 1U;
    FrontierReuseGroups result{
        std::vector<std::uint32_t>(static_cast<std::size_t>(groups) + 1U),
        std::vector<std::uint32_t>(words),
        groups, chunk};
    BEAM_CUDA_CHECK(cudaMemsetAsync(counts, 0, words * sizeof(*counts), stream));
    frontier_reuse_count_cuda(memory.final.final_candidate_buffer, layout, target_count, buckets,
        counts, counts + groups + 1U, stream);
    BEAM_CUDA_CHECK(cudaMemcpyAsync(result.offsets.data(), counts, groups * sizeof(*counts),
        cudaMemcpyDeviceToHost, stream));
    reduce(counts, words);
    BEAM_CUDA_CHECK(cudaMemcpyAsync(result.source_counts.data(), counts, words * sizeof(*counts),
        cudaMemcpyDeviceToHost, stream));
    BEAM_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (result.source_counts[groups] != 0U) {
        throw std::runtime_error("single frontier history contains an invalid parent or move");
    }
    std::uint64_t prefix = 0;
    for (std::uint32_t group = 0; group < groups; ++group) {
        const auto count = result.offsets[group];
        result.offsets[group] = static_cast<std::uint32_t>(prefix);
        prefix += count;
    }
    if (prefix != target_count) {
        throw std::runtime_error("single frontier grouping did not cover all destination history");
    }
    result.offsets[groups] = target_count;
    BEAM_CUDA_CHECK(cudaMemcpyAsync(counts, result.offsets.data(), groups * sizeof(*counts),
        cudaMemcpyHostToDevice, stream));
    BEAM_CUDA_CHECK(cudaStreamSynchronize(stream));
    frontier_reuse_bucket_cuda(memory.final.final_candidate_buffer, layout, target_count, buckets,
        counts, memory.final.frontier_group_indices, stream);
    return result;
}

inline std::vector<FrontierParentChunk> frontier_parent_order(
    const StaticMemoryPlan& plan, const FrontierReuseGroups& groups, std::uint32_t rank,
    std::uint32_t old_count) {
    const auto chunk_size = groups.chunk_size;
    const auto group_base = rank * (groups.size / plan.config.world_size);
    std::vector<FrontierParentChunk> result;
    result.reserve(old_count / chunk_size + (old_count % chunk_size != 0U));
    // Emit releasing chunks first. The remaining chunks consume space
    // monotonically and stop at capacity minus this rank's local winners.
    for (bool growing : {false, true}) {
        for (std::uint64_t begin = 0; begin < old_count; begin += chunk_size) {
            const auto group = group_base + static_cast<std::uint32_t>(begin / chunk_size);
            const auto count = static_cast<std::uint32_t>(
                std::min<std::uint64_t>(chunk_size, old_count - begin));
            const auto kept = groups.kept(group);
            if ((kept > count) == growing) {
                result.push_back({group, static_cast<std::uint32_t>(begin), count, kept,
                    groups.children(group)});
            }
        }
    }
    return result;
}

class FrontierReuseLayer {
public:
    FrontierReuseLayer(const StaticMemoryPlan& plan, StaticDeviceMemory& memory,
                       std::uint32_t old_count, cudaStream_t stream)
        : memory_(memory), stream_(stream),
          free_{memory.frontier_free_slots, static_cast<std::uint32_t>(plan.frontier_states),
                memory.frontier_free_count},
          active_{memory.current_frontier_states, memory.frontier_logical_to_physical, 0U, old_count} {
        if (!memory_.frontier_slots_initialized) {
            frontier_slots_init_dense(free_, old_count, stream_);
        }
        if (free_.free_count != free_.capacity - old_count) {
            throw std::runtime_error("single frontier free-slot count differs from previous layer");
        }
    }

    void begin(const FrontierParentChunk& chunk) {
        snapshotted_ = chunk.kept > free_.free_count;
        if (snapshotted_) {
            frontier_reuse_snapshot_cuda(memory_.current_frontier_states,
                memory_.frontier_logical_to_physical, chunk.begin, chunk.count,
                memory_.final.frontier_parent_snapshot, stream_);
            release(chunk);
        }
    }

    FrontierReuseParents parents(const FrontierParentChunk& chunk) const {
        return snapshotted_ ? FrontierReuseParents{memory_.final.frontier_parent_snapshot,
            nullptr, chunk.begin, chunk.count} : active_;
    }

    const std::uint32_t* take(std::uint32_t count) { return frontier_slots_take(free_, count); }

    // Ordinal retirement updates the same stack on the layer stream and
    // returns ownership before end()/publish() or a subsequent host take().
    FrontierFreeSlots& slots() { return free_; }

    void end(const FrontierParentChunk& chunk) {
        if (!snapshotted_) release(chunk);
    }

    void publish(std::uint32_t target_count) {
        if (free_.free_count != free_.capacity - target_count) {
            throw std::runtime_error("single frontier output count differs from its physical occupancy");
        }
        if (target_count != 0U) {
            BEAM_CUDA_CHECK(cudaMemcpyAsync(memory_.frontier_logical_to_physical,
                memory_.frontier_next_logical_to_physical,
                static_cast<std::uint64_t>(target_count) * sizeof(std::uint32_t),
                cudaMemcpyDeviceToDevice, stream_));
        }
        memory_.frontier_free_count = free_.free_count;
        memory_.frontier_slots_initialized = true;
    }

private:
    void release(const FrontierParentChunk& chunk) {
        frontier_slots_release(free_, memory_.frontier_logical_to_physical,
            chunk.begin, chunk.count, stream_);
    }

    StaticDeviceMemory& memory_;
    cudaStream_t stream_;
    FrontierFreeSlots free_;
    FrontierReuseParents active_;
    bool snapshotted_ = false;
};

inline void materialize_local_frontier_chunk(
    FrontierReuseLayer& reuse, const FrontierParentChunk& chunk, const FrontierReuseGroups& groups,
    StaticDeviceMemory& memory, HistoryBackpointerLayout history, const std::uint8_t* generators,
    std::uint16_t rank, FinalRequest* requests, std::uint32_t request_capacity, cudaStream_t stream) {
    auto cursor = groups.offsets[chunk.group];
    const auto end = groups.offsets[chunk.group + 1U];
    if (end - cursor != chunk.children || chunk.children != chunk.kept || request_capacity == 0U) {
        throw std::runtime_error("single frontier local chunk contains nonlocal requests");
    }
    reuse.begin(chunk);
    const auto parents = reuse.parents(chunk);
    while (cursor < end) {
        const auto count = std::min(end - cursor, request_capacity);
        frontier_reuse_requests_cuda(memory.final.final_candidate_buffer, history,
            memory.final.frontier_group_indices + cursor, count, rank, requests, stream);
        frontier_reuse_local_cuda(parents, requests, generators, count, reuse.take(count),
            memory.current_frontier_states, memory.frontier_next_logical_to_physical, stream);
        cursor += count;
    }
    reuse.end(chunk);
}

} // namespace beam
