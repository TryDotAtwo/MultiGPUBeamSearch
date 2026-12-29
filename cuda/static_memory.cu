#include "static_memory.hpp"
#include "cuda_check.hpp"
#include "history_backpointer.hpp"
#include "cub_compat.hpp"
#include "hash_sort.cuh"
#include "score_sort_bits.cuh"
#include "stream4_index.cuh"
#include "stream4_scan.cuh"
#include "stream3.hpp"

#include <cub/device/device_merge_sort.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace beam {

namespace {

std::size_t align_up_size(std::size_t value, std::size_t alignment) {
    const std::size_t remainder = value % alignment;
    return remainder == 0 ? value : value + alignment - remainder;
}

// Phase layouts overlap. Initialize only the union of CUB scratch ranges,
// before any of the views contain live data. Later writes to an overlapping
// phase keep those bytes initialized; no per-step memset is necessary.
void initialize_cub_scratch(const StaticMemoryPlan& plan, const StaticDeviceMemory& memory) {
    struct Range { std::size_t first, last; };
    std::array<Range, 4> ranges{};
    std::size_t count = 0;
    const auto base = reinterpret_cast<std::uintptr_t>(memory.scratch_pool);
    const auto add = [&](const void* ptr, std::size_t bytes, const char* name) {
        if (bytes == 0) return;
        const auto address = reinterpret_cast<std::uintptr_t>(ptr);
        if (ptr == nullptr || address < base) {
            throw std::logic_error(std::string(name) + " CUB scratch is outside its arena");
        }
        const auto offset = address - base;
        if (offset > memory.scratch_pool_bytes || bytes > memory.scratch_pool_bytes - offset) {
            throw std::logic_error(std::string(name) + " CUB scratch exceeds its arena");
        }
        ranges[count++] = Range{offset, offset + bytes};
    };
    if (plan.config.stream4_active_sort_slots != 0 &&
        plan.stream4_cub_temp_bytes > std::numeric_limits<std::size_t>::max() /
            plan.config.stream4_active_sort_slots) {
        throw std::overflow_error("Stream 4 CUB scratch slot bytes overflow size_t");
    }
    add(memory.streams.stream3_cub_temp, memory.streams.stream3_cub_temp_bytes, "Stream 3");
    add(memory.streams.stream4_cub_temp,
        memory.streams.stream4_cub_temp_bytes * plan.config.stream4_active_sort_slots, "Stream 4");
    add(memory.final_union.cub_temp, plan.layout_union_bytes ? plan.union_cub_temp_bytes : 0, "final union");
    add(memory.final.final_mat_cub_temp, memory.final.final_mat_cub_temp_bytes, "final materialization");
    if (count == 0) return;
    std::sort(ranges.begin(), ranges.begin() + count,
              [](const Range& a, const Range& b) { return a.first < b.first; });
    std::size_t merged = 0;
    for (std::size_t i = 0; i < count; ++i) {
        if (merged && ranges[i].first <= ranges[merged - 1].last) {
            ranges[merged - 1].last = std::max(ranges[merged - 1].last, ranges[i].last);
        } else {
            ranges[merged++] = ranges[i];
        }
    }

    const auto check = [](cudaError_t status, const char* action) {
        if (status != cudaSuccess) {
            throw std::runtime_error(std::string("CUB scratch ") + action + ": " + cudaGetErrorString(status));
        }
    };
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "initialization stream creation failed");
    try {
        for (std::size_t i = 0; i < merged; ++i) {
            auto* start = reinterpret_cast<std::byte*>(memory.scratch_pool) + ranges[i].first;
            check(cudaMemsetAsync(start, 0, ranges[i].last - ranges[i].first, stream), "initialization failed");
        }
        // The stream is nonblocking, so explicit completion is required before
        // handing the arena to any dispatcher streams or CUDA graph.
        check(cudaStreamSynchronize(stream), "initialization synchronization failed");
    } catch (...) {
        cudaStreamDestroy(stream);
        throw;
    }
    check(cudaStreamDestroy(stream), "initialization stream destruction failed");
}

struct Stream3HashLessForCubTemp {
    __host__ __device__ bool operator()(Hash128 a, Hash128 b) const {
        if (a.hi != b.hi) {
            return a.hi < b.hi;
        }
        return a.lo < b.lo;
    }
};

struct Stream3MinValueForCubTemp {
    __host__ __device__ std::uint64_t operator()(std::uint64_t a, std::uint64_t b) const {
        return a < b ? a : b;
    }
};

struct Stream4HashLessForCubTemp {
    __host__ __device__ bool operator()(Hash128 a, Hash128 b) const {
        if (a.hi != b.hi) {
            return a.hi < b.hi;
        }
        return a.lo < b.lo;
    }
};

struct Stream4BestCandidateForCubTemp {
    __host__ __device__ CandidateMeta operator()(CandidateMeta a, CandidateMeta b) const {
        if (a.score_key != b.score_key) {
            return a.score_key < b.score_key ? a : b;
        }
        if (a.parent_idx != b.parent_idx) {
            return a.parent_idx < b.parent_idx ? a : b;
        }
        return a.route_packed <= b.route_packed ? a : b;
    }
};

struct ScoreCountSumForCubTemp {
    __host__ __device__ std::uint64_t operator()(std::uint64_t a, std::uint64_t b) const {
        return a + b;
    }
};

constexpr std::uint32_t FINAL_MATERIALIZE_SLOT_COUNT = 3;

std::uint32_t shard_key_bits_for_count(std::uint32_t shard_count) {
    std::uint32_t values = shard_count + 1U;
    std::uint32_t bits = 0;
    --values;
    while (values != 0U) {
        ++bits;
        values >>= 1U;
    }
    return bits == 0U ? 1U : bits;
}

std::size_t stream3_cub_temp_bytes(std::uint32_t stream3_batch_candidates) {
    if (stream3_batch_candidates > static_cast<std::uint32_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("stream3 batch candidates exceed CUB int count range");
    }
    Hash128* keys = nullptr;
    Hash128* unique_keys = nullptr;
    std::uint64_t* values = nullptr;
    std::uint64_t* unique_values = nullptr;
    std::uint32_t* unique_count = nullptr;
    std::uint32_t* block_counts = nullptr;
    std::uint32_t* block_offsets = nullptr;
    std::uint32_t* score_key_in = nullptr;
    std::uint32_t* score_key_out = nullptr;
    std::uint64_t* score_count_in = nullptr;
    std::uint64_t* score_count_out = nullptr;
    std::uint32_t* score_unique_count = nullptr;
    std::size_t sort_bytes = 0;
    std::size_t reduce_bytes = 0;
    std::size_t scan_bytes = 0;
    std::size_t score_sort_bytes = 0;
    std::size_t score_reduce_bytes = 0;
    const int item_count = static_cast<int>(stream3_batch_candidates);
    const int block_count = static_cast<int>((stream3_batch_candidates + 255U) / 256U);
    cudaError_t status = hash_sort_pairs(
        nullptr,
        sort_bytes,
        HashSortBuffers<std::uint64_t>{keys, unique_keys, values, unique_values},
        item_count,
        Stream3HashLessForCubTemp{},
        0);
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
    status = cub::DeviceReduce::ReduceByKey(
        nullptr,
        reduce_bytes,
        keys,
        unique_keys,
        values,
        unique_values,
        unique_count,
        Stream3MinValueForCubTemp{},
        item_count,
        0);
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
    status = cub::DeviceScan::ExclusiveSum(
        nullptr,
        scan_bytes,
        block_counts,
        block_offsets,
        block_count,
        0);
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
    status = cub::DeviceRadixSort::SortPairs(
        nullptr,
        score_sort_bytes,
        score_key_in,
        score_key_out,
        score_count_in,
        score_count_out,
        item_count,
        0,
        detail::SCORE_HISTOGRAM_SORT_END_BIT,
        0);
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
    status = cub::DeviceReduce::ReduceByKey(
        nullptr,
        score_reduce_bytes,
        score_key_out,
        score_key_in,
        score_count_out,
        score_count_in,
        score_unique_count,
        ScoreCountSumForCubTemp{},
        item_count,
        0);
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
    return align_up_size(
        std::max(
            std::max(std::max(sort_bytes, reduce_bytes), scan_bytes),
            std::max(score_sort_bytes, score_reduce_bytes)),
        256);
}

std::size_t stream3_partition_cub_temp_bytes(std::uint32_t max_candidates, std::uint32_t shard_count) {
    if (max_candidates > static_cast<std::uint32_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("stream3 partition candidates exceed CUB int count range");
    }
    std::uint32_t* keys_in = nullptr;
    std::uint32_t* keys_out = nullptr;
    CandidateMeta* values_in = nullptr;
    CandidateMeta* values_out = nullptr;
    std::uint32_t* unique_keys = nullptr;
    std::uint32_t* unique_counts = nullptr;
    std::uint32_t* unique_count = nullptr;
    CubConstantInputIterator<std::uint32_t> ones(1U);
    std::size_t sort_bytes = 0;
    std::size_t reduce_bytes = 0;
    const int item_count = static_cast<int>(max_candidates);
    cudaError_t status = cub::DeviceRadixSort::SortPairs(
        nullptr,
        sort_bytes,
        keys_in,
        keys_out,
        values_in,
        values_out,
        item_count,
        0,
        static_cast<int>(shard_key_bits_for_count(shard_count)),
        0);
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
    status = cub::DeviceReduce::ReduceByKey(
        nullptr,
        reduce_bytes,
        keys_out,
        unique_keys,
        ones,
        unique_counts,
        unique_count,
        CubSum{},
        item_count,
        0);
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
    return align_up_size(std::max(sort_bytes, reduce_bytes), 256);
}

std::size_t stream3_total_cub_temp_bytes(const RuntimeConfig& config, std::uint32_t partition_capacity) {
    auto bytes = std::max(stream3_cub_temp_bytes(config.stream3_batch_candidates),
                          stream3_partition_cub_temp_bytes(partition_capacity, config.shard_count));
    if (config.stream3_owner_tiled && config.world_size > 1U) {
        const auto n = stream3_owner_tiled_scan_items(config.stream3_batch_candidates, config.world_size);
        if (n) {
            std::size_t scan = 0;
            std::uint32_t* ptr = nullptr;
            const auto status = cub::DeviceScan::ExclusiveSum(nullptr, scan, ptr, ptr, static_cast<int>(n));
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
            bytes = std::max(bytes, align_up_size(scan, 256));
        }
    }
#if BEAM_EXPERIMENTAL_OWNER_RADIX
    if (config.world_size > 1U) {
        // This query uses the owner count including its sentinel and the same
        // CandidateMeta value type and item count as the routing sort.
        bytes = std::max(bytes, stream3_partition_cub_temp_bytes(
            config.stream3_batch_candidates, config.world_size));
    }
#endif
    return bytes;
}

std::uint32_t storage_shard_count_for(const RuntimeConfig& config) {
    const std::uint64_t storage =
        static_cast<std::uint64_t>(config.shard_count) *
        static_cast<std::uint64_t>(config.shard_buffer_count);
    if (storage == 0ULL || storage > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())) {
        throw std::invalid_argument("storage shard count exceeds uint32 range");
    }
    return static_cast<std::uint32_t>(storage);
}

std::size_t stream4_cub_temp_bytes(std::uint32_t stream4_capacity) {
    if (stream4_capacity > static_cast<std::uint32_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("stream4 capacity exceeds CUB int count range");
    }
    Hash128* keys = nullptr;
    Hash128* unique_keys = nullptr;
    CandidateMeta* values = nullptr;
    CandidateMeta* unique_values = nullptr;
    std::uint32_t* unique_count = nullptr;
    std::size_t sort_bytes = 0;
    std::size_t reduce_bytes = 0;
    const int item_count = static_cast<int>(stream4_capacity);
#if BEAM_EXPERIMENTAL_INDEX_SORT
    std::uint32_t* indices = nullptr;
    std::uint32_t* unique_indices = nullptr;
    cudaError_t status = radix128_sort_pairs(
        nullptr, sort_bytes, keys, unique_keys, indices, unique_indices, item_count, 0);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    status = cub::DeviceReduce::ReduceByKey(
        nullptr, reduce_bytes, unique_keys, keys, unique_indices, indices,
        unique_count, Stream4BestIndex{values, unique_count, stream4_capacity}, item_count, 0);
#else
    cudaError_t status = hash_sort_pairs(
        nullptr,
        sort_bytes,
        HashSortBuffers<CandidateMeta>{keys, unique_keys, values, unique_values},
        item_count,
        Stream4HashLessForCubTemp{},
        0);
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
    status = cub::DeviceReduce::ReduceByKey(
        nullptr,
        reduce_bytes,
        keys,
        unique_keys,
        values,
        unique_values,
        unique_count,
        Stream4BestCandidateForCubTemp{},
        item_count,
        0);
#endif
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }

#if BEAM_EXPERIMENTAL_DIRTY_MERGE
    // The experimental shard path sorts only a bounded dirty run, while the
    // final union can still use the ordinary metadata sort. Query both sets of
    // actual CUB requirements and keep the largest in the shared scratch slot.
    std::uint32_t* dirty_in = nullptr;
    std::uint32_t* dirty_out = nullptr;
    for (const auto items : {stream4_capacity, stream4_capacity / 2U + (stream4_capacity % 2U != 0U),
                             stream4_capacity / 4U + (stream4_capacity % 4U != 0U)}) {
        std::size_t required = 0;
        status = radix128_sort_pairs(nullptr, required, keys, unique_keys,
                                     dirty_in, dirty_out, static_cast<int>(items), 0);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        sort_bytes = std::max(sort_bytes, required);
    }
    std::size_t index_reduce_bytes = 0;
    status = cub::DeviceReduce::ReduceByKey(nullptr, index_reduce_bytes, keys, unique_keys,
        dirty_in, dirty_out, unique_count, Stream4BestIndex{values, unique_count, stream4_capacity},
        item_count, 0);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    reduce_bytes = std::max(reduce_bytes, index_reduce_bytes);
#endif

    std::uint32_t* score_keys_in = nullptr;
    std::uint32_t* score_keys_out = nullptr;
    std::uint64_t* score_counts_in = nullptr;
    std::uint64_t* score_counts_out = nullptr;
    std::uint32_t* score_unique_count = nullptr;
    std::size_t score_sort_bytes = 0;
    std::size_t score_reduce_bytes = 0;
    status = cub::DeviceRadixSort::SortPairs(
        nullptr,
        score_sort_bytes,
        score_keys_in,
        score_keys_out,
        score_counts_in,
        score_counts_out,
        item_count,
        0,
        detail::SCORE_HISTOGRAM_SORT_END_BIT,
        0);
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
    status = cub::DeviceReduce::ReduceByKey(
        nullptr,
        score_reduce_bytes,
        score_keys_out,
        score_keys_in,
        score_counts_out,
        score_counts_in,
        score_unique_count,
        ScoreCountSumForCubTemp{},
        item_count,
        0);
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
    std::size_t scan_bytes = 0;
#if BEAM_EXPERIMENTAL_STREAM4_SCAN
    // Include the full capacity and both bounded-graph body sizes. The scan
    // uses this slot's scratch only after preceding readers in its stream.
    for (const auto items : {stream4_capacity, stream4_capacity / 2U + (stream4_capacity % 2U != 0U),
                             stream4_capacity / 4U + (stream4_capacity % 4U != 0U)}) {
        const auto blocks = items / 256U + (items % 256U != 0U);
        std::size_t required = 0;
        status = detail::stream4_scan_temp_bytes(blocks, required);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        scan_bytes = std::max(scan_bytes, required);
    }
#endif
    return align_up_size(std::max(scan_bytes, std::max(std::max(sort_bytes, reduce_bytes),
                                                      std::max(score_sort_bytes, score_reduce_bytes))), 256);
}

std::size_t final_materialize_cub_temp_bytes(std::uint32_t max_requests) {
    if (max_requests > static_cast<std::uint32_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("final materialize request count exceeds CUB int count range");
    }
    std::uint32_t* key_in = nullptr;
    std::uint32_t* key_out = nullptr;
    FinalRequest* value_in = nullptr;
    FinalRequest* value_out = nullptr;
    std::size_t sort_bytes = 0;
    const int item_count = static_cast<int>(max_requests);
    cudaError_t status = cub::DeviceRadixSort::SortPairs(
        nullptr,
        sort_bytes,
        key_in,
        key_out,
        value_in,
        value_out,
        item_count,
        0,
        32,
        0);
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
    return align_up_size(sort_bytes, 256);
}

struct Cursor {
    std::byte* base = nullptr;
    std::size_t offset = 0;

    template <typename T>
    T* take(std::uint64_t count, std::size_t alignment = alignof(T)) {
        offset = align_up_size(offset, alignment);
        T* ptr = reinterpret_cast<T*>(base + offset);
        offset += static_cast<std::size_t>(count) * sizeof(T);
        return ptr;
    }
};

struct LayoutSizeCursor {
    std::size_t offset = 0;

    template <typename T>
    void take(std::uint64_t count, std::size_t alignment = alignof(T)) {
        offset = align_up_size(offset, alignment);
        offset += static_cast<std::size_t>(count) * sizeof(T);
    }

    void take_bytes(std::size_t bytes, std::size_t alignment) {
        offset = align_up_size(offset, alignment);
        offset += bytes;
    }
};

std::uint32_t union_capacity(const RuntimeConfig& config) {
    if (config.shard_buffer_count == 1U) return 0;
    if (config.shard_buffer_count != 2U || config.shard_capacity_candidates == 0U ||
        config.shard_capacity_candidates > static_cast<std::uint32_t>(std::numeric_limits<int>::max() / 2))
        throw std::invalid_argument("logical union requires two buffers and 2*capacity in CUB int range");
    return 2U * config.shard_capacity_candidates;
}

std::size_t bytes_union(const RuntimeConfig& config) {
    const auto capacity = union_capacity(config);
    if (!capacity) return 0;
    LayoutSizeCursor c;
    c.take<Hash128>(capacity); c.take<Hash128>(capacity);
    c.take<CandidateMeta>(capacity); c.take<CandidateMeta>(capacity);
    // The sequential logical union reuses its two hash arrays for scores.
    c.take<std::uint32_t>(capacity);
    c.take<std::uint32_t>((capacity + 255ULL) / 256ULL);
    c.take<std::uint32_t>((capacity + 255ULL) / 256ULL);
    c.take<std::uint32_t>(1); c.take<std::uint32_t>(2); c.take<std::uint32_t>(2);
    c.take_bytes(stream4_cub_temp_bytes(capacity), 256);
    return align_up_size(c.offset, 256);
}

std::size_t bytes_streams(const RuntimeConfig& config, const DerivedConfig& derived,
                          std::size_t survivor_floor, std::size_t& survivor_offset) {
    const std::uint32_t storage_shard_count = storage_shard_count_for(config);
    const std::uint64_t ring_slots = static_cast<std::uint64_t>(config.ring_count) * derived.ring_slot_count;
    const std::uint64_t ring_candidates = ring_slots * config.b_micro * MOVE_COUNT;
    const std::uint64_t stream3 = config.stream3_batch_candidates;
    const std::uint64_t stream5_slots = config.world_size > 1U && !config.stream5_shared_slot ? config.ring_count : 1U;
    const std::uint64_t stream5_send = stream3 * stream5_slots;
    const std::uint64_t stream5_recv_slot = std::max<std::uint64_t>(
        stream3,
        (stream3 * static_cast<std::uint64_t>(config.stream5_recv_capacity_scale_ppm) + 999'999ULL) / 1'000'000ULL);
    const std::uint64_t stream5_recv = stream5_recv_slot * stream5_slots;
    const std::uint64_t stream3_partition = std::max<std::uint64_t>(stream3, config.global_spill_capacity);
    const std::uint64_t survivors =
        static_cast<std::uint64_t>(storage_shard_count) * config.shard_capacity_candidates;
    const std::uint64_t stream4_capacity = config.shard_capacity_candidates;
    const std::uint64_t stream4_slots = config.stream4_active_sort_slots;
    const std::uint64_t spill = config.global_spill_capacity;
    LayoutSizeCursor cursor;
    cursor.take<std::uint32_t>(ring_candidates);
    cursor.take<Hash128>(ring_candidates);
    cursor.take<std::uint64_t>(ring_slots);
    cursor.take<std::uint32_t>(ring_slots);
    cursor.take<Hash128>(stream3);
    cursor.take<Hash128>(stream3);
    cursor.take<std::uint64_t>(stream3);
    cursor.take<std::uint64_t>(stream3);
    const std::uint64_t stream3_blocks = (stream3 + 255ULL) / 256ULL;
    cursor.take<std::uint32_t>(stream3);
    cursor.take<std::uint32_t>(stream3_blocks);
    cursor.take<std::uint32_t>(stream3_blocks);
    cursor.take<std::uint32_t>(stream3);
    cursor.take<std::uint32_t>(config.shard_count);
    cursor.take<std::uint32_t>(config.shard_count);
    cursor.take<std::uint32_t>(config.shard_count);
    cursor.take<std::uint32_t>(config.shard_count);
    cursor.take<std::uint32_t>(storage_shard_count);
    cursor.take<std::uint32_t>(storage_shard_count);
    cursor.take<std::uint32_t>(1);
    cursor.take<std::uint32_t>(config.shard_count);
    cursor.take<std::uint32_t>(stream3_partition);
    cursor.take<std::uint32_t>(stream3_partition);
    cursor.take<CandidateMeta>(stream3_partition);
    cursor.take<CandidateMeta>(stream3_partition);
    cursor.take<std::uint32_t>(static_cast<std::uint64_t>(config.shard_count) + 1ULL);
    cursor.take<std::uint32_t>(static_cast<std::uint64_t>(config.shard_count) + 1ULL);
    cursor.take<std::uint32_t>(1);
    cursor.take<std::uint32_t>(stream3);
    cursor.take<std::uint32_t>(stream3);
    cursor.take<std::uint64_t>(stream3);
    cursor.take<std::uint64_t>(stream3);
    cursor.take<std::uint32_t>(1);
    cursor.take<std::uint64_t>(SCORE_BIN_COUNT);
    cursor.take_bytes(stream3_total_cub_temp_bytes(config, static_cast<std::uint32_t>(stream3_partition)), 256);
    cursor.take<Hash128>(stream3);
    cursor.take<std::uint64_t>(stream3);
    cursor.take<std::uint32_t>(1);
#if BEAM_DEBUG_DEPTH_FLOW_TRACE
    cursor.take<std::uint32_t>(config.ring_count);
    cursor.take<std::uint32_t>(config.ring_count);
#endif
    cursor.take<CandidateMeta>(stream3);
    cursor.take<std::uint32_t>(1);
    cursor.take<CandidateMeta>(stream5_send);
    if (!config.stream5_shared_slot || stream5_recv_slot > stream3)
        cursor.take<CandidateMeta>(stream5_recv);
    cursor.take<std::uint32_t>(config.world_size);
    cursor.take<std::uint32_t>(static_cast<std::uint64_t>(config.world_size) + 1ULL);
    cursor.take<std::uint32_t>(static_cast<std::uint64_t>(config.world_size) * config.world_size);
    cursor.take<std::uint32_t>(static_cast<std::uint64_t>(config.world_size) + 1ULL);
    cursor.take<std::uint64_t>(1);
    cursor.take<std::uint64_t>(1);
    const std::uint64_t stream4_slot_items = stream4_slots * stream4_capacity;
    cursor.take<Hash128>(stream4_slot_items);
    cursor.take<Hash128>(stream4_slot_items);
    cursor.take<CandidateMeta>(stream4_slot_items);
    cursor.take<CandidateMeta>(stream4_slot_items);
    // Each lane's histogram scratch overlays only that lane's hash keys.
    const std::uint64_t stream4_blocks = (stream4_capacity + 255ULL) / 256ULL;
    cursor.take<std::uint32_t>(stream4_slot_items);
    cursor.take<std::uint32_t>(stream4_slots * stream4_blocks);
    cursor.take<std::uint32_t>(stream4_slots * stream4_blocks);
    cursor.take<std::uint32_t>(stream4_slots);
    cursor.take_bytes(stream4_slots * stream4_cub_temp_bytes(static_cast<std::uint32_t>(stream4_capacity)), 256);
    cursor.take<std::uint32_t>(storage_shard_count);
    cursor.take<std::uint32_t>(storage_shard_count);
    cursor.take<CandidateMeta>(spill);
    cursor.take<CandidateMeta>(spill);
    cursor.take<std::uint32_t>(2);
    cursor.take<std::uint32_t>(1);
    cursor.take<std::uint32_t>(1);
    cursor.take<std::uint64_t>(STREAM_FATAL_TRACE_WORDS);
    survivor_offset = align_up_size(std::max(cursor.offset, survivor_floor), alignof(CandidateMeta));
    cursor.offset = survivor_offset;
    cursor.take<CandidateMeta>(survivors);
    cursor.take<std::uint32_t>(storage_shard_count);
    const std::uint64_t shard_hist_items =
        static_cast<std::uint64_t>(storage_shard_count) * SCORE_BIN_COUNT;
    cursor.take<std::uint32_t>(shard_hist_items);
    cursor.take<std::uint32_t>(shard_hist_items);
    cursor.take<std::uint32_t>(storage_shard_count);
    cursor.take<std::uint32_t>(storage_shard_count);
    cursor.take<std::uint64_t>(SCORE_BIN_COUNT);
    cursor.take<std::uint64_t>(SCORE_BIN_COUNT);
    cursor.take<std::uint32_t>(2);
    cursor.take<std::uint32_t>(2);
    cursor.take<std::uint32_t>(1);
    cursor.take<std::uint32_t>(1);
    cursor.take<std::uint32_t>(1);
    return align_up_size(cursor.offset, 256);
}

struct FinalLayoutShape {
    std::uint64_t frontier = 0;
    std::uint64_t requests = 0;
    std::uint64_t final_chunk = 0;
    std::uint64_t final_exchange = 0;
    std::uint64_t final_slots = 0;
    std::uint64_t survivors = 0;
    std::uint64_t selected_capacity = 0;
    std::size_t history_stride = sizeof(CandidateMeta);
    std::size_t donor_stride = sizeof(CandidateMeta);
    std::uint64_t survivor_blocks = 0;
    std::uint32_t parent_chunk = 0;
    std::uint32_t parent_groups = 0;
};

// ceil(sqrt(n / d)). The products here contain one uint32 capacity,
// at most 128 ranks and the state stride. Correct for square boundaries
// using integers and never rely on the floating approximation to fit.
std::uint64_t root_ceiling(std::uint64_t n, std::uint64_t d) {
    const auto value = n / d + (n % d != 0);
    auto root = static_cast<std::uint64_t>(std::sqrt(static_cast<double>(value)));
    while (root * root < value) ++root;
    while (root && (root - 1) * (root - 1) >= value) --root;
    return root;
}

constexpr std::size_t single_frontier_post_depth_bytes = 128U * 1024U;

FinalLayoutShape make_final_layout_shape(const RuntimeConfig& config, const DerivedConfig& derived) {
    const std::uint32_t storage_shard_count = storage_shard_count_for(config);
    FinalLayoutShape shape;
    // The first rank's quota is ceil(K/W), also for uneven logical widths.
    shape.frontier = logical_rank_frontier(derived.global_beam_width_effective, config.world_size, 0);
    if (shape.frontier > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("local frontier capacity exceeds uint32 final target index range");
    }
    if (config.compact_history_storage)
        shape.history_stride = HistoryBackpointerLayout::select(
            shape.frontier, config.world_size, MOVE_COUNT).entry_bytes();
    if (config.compact_final_selection) {
        if (!config.compact_history_storage || config.world_size == 1U)
            throw std::invalid_argument("compact selection requires direct multi-rank history");
        shape.donor_stride = shape.history_stride;
    }
    shape.requests = shape.frontier;
    const std::uint64_t requested_final_chunk =
        config.final_materialize_chunk_candidates == 0U
            ? static_cast<std::uint64_t>(config.stream3_batch_candidates)
            : static_cast<std::uint64_t>(config.final_materialize_chunk_candidates);
    shape.final_chunk = std::max<std::uint64_t>(1ULL, std::min<std::uint64_t>(shape.frontier, requested_final_chunk));
    shape.final_exchange = std::max<std::uint64_t>(
        shape.final_chunk,
        (shape.final_chunk * static_cast<std::uint64_t>(config.final_materialize_exchange_scale_ppm) +
         999'999ULL) /
            1'000'000ULL);
    shape.final_slots = FINAL_MATERIALIZE_SLOT_COUNT;
    shape.survivors =
        static_cast<std::uint64_t>(storage_shard_count) * config.shard_capacity_candidates;
    shape.selected_capacity = std::min<std::uint64_t>(derived.global_beam_width_effective, shape.survivors);
    shape.survivor_blocks = (shape.survivors + 255ULL) / 256ULL;
    if (config.single_frontier) {
        // For C parents the continuous snapshot + bucket footprint is
        // sizeof(State)*C + scale*frontier/C. Start at its minimum and
        // allow a whole donor strip per credit round, even after rounding
        // on narrow rank matchings. A group must count all generated moves.
        const std::uint64_t scale = 2ULL * sizeof(std::uint32_t) * config.world_size;
        const auto balanced = root_ceiling(scale * shape.frontier, sizeof(State128));
        const auto strip = shape.final_chunk + 2ULL * (config.world_size - 1U);
        const std::uint64_t max_group = UINT32_MAX / MOVE_COUNT;
        shape.parent_chunk = static_cast<std::uint32_t>(std::min<std::uint64_t>(
            {shape.frontier, max_group, std::max<std::uint64_t>(strip, balanced)}));
        // Birth placement agrees on the smallest C across ranks. The
        // reciprocal square root is a monotone upper bound on the number
        // of chunks at that size, even across different exchange batches.
        const auto chunks = std::min(shape.frontier, std::max(
            root_ceiling(shape.frontier * sizeof(State128), scale),
            (shape.frontier + max_group - 1U) / max_group));
        const auto groups = chunks * config.world_size;
        if (groups > std::numeric_limits<std::uint32_t>::max() / 2U) {
            throw std::invalid_argument("single frontier has too many parent chunks");
        }
        shape.parent_groups = static_cast<std::uint32_t>(groups);
    }
    return shape;
}

// All ordinals have reached the history array before the first reference
// count is written. The two interpretations never overlap in time.
std::uint64_t donor_storage(bool reuse, std::uint64_t selected, std::size_t stride,
                            std::uint64_t capacity) {
    return std::max<std::uint64_t>(selected * stride, reuse ? capacity * sizeof(std::uint32_t) : 0);
}

template <typename CursorT>
void take_final_common(CursorT& cursor, const RuntimeConfig& config, const FinalLayoutShape& shape) {
    if (config.world_size > 1U) {
        cursor.template take<std::byte>(
            donor_storage(config.single_frontier, shape.selected_capacity, shape.donor_stride, shape.frontier),
            alignof(CandidateMeta));
    } else {
        cursor.template take<std::byte>(shape.frontier * shape.history_stride, alignof(CandidateMeta));
        cursor.template take<FinalRequest>(shape.requests);
    }
    cursor.template take<std::uint32_t>(1);
    cursor.template take<std::uint32_t>(1);
    cursor.template take<FinalRequestValidationError>(1, alignof(FinalRequestValidationError));
    cursor.template take<std::uint32_t>(config.world_size, 256);
    cursor.template take<std::uint32_t>(static_cast<std::uint64_t>(config.world_size) + 1ULL, 256);
    cursor.template take<std::uint32_t>(config.world_size, 256);
    cursor.template take<std::uint32_t>(static_cast<std::uint64_t>(config.world_size) + 1ULL, 256);
}

std::size_t bytes_final_select(const RuntimeConfig& config, const FinalLayoutShape& shape) {
    LayoutSizeCursor cursor;
    take_final_common(cursor, config, shape);
    cursor.offset = align_up_size(cursor.offset, 256);
    cursor.take<std::uint32_t>(shape.survivors);
    cursor.take<std::uint32_t>(shape.survivor_blocks);
    cursor.take<std::uint32_t>(shape.survivor_blocks);
    return align_up_size(cursor.offset, 256);
}

std::size_t bytes_final_materialize(const StaticMemoryPlan& plan, const FinalLayoutShape& shape) {
    const auto& config = plan.config;
    LayoutSizeCursor cursor;
    take_final_common(cursor, config, shape);
    cursor.offset = align_up_size(cursor.offset, 256);
    if (config.world_size > 1U) {
        cursor.take_bytes(plan.final_history_buffer_bytes(), alignof(CandidateMeta));
    }
    if (config.single_frontier) {
        cursor.take<State128>(shape.parent_chunk, alignof(State128));
        cursor.take<std::uint32_t>(2ULL * shape.parent_groups + 1U, 256);
        // Pre-selection collectives may use this area before the banks retire.
        cursor.take<std::uint64_t>(plan.post_depth_scratch_bytes / sizeof(std::uint64_t), 256);
        cursor.take<std::uint32_t>(shape.frontier, 256); // grouped child indices
        cursor.take<std::uint32_t>(shape.frontier, 256); // next logical map
    } else {
        cursor.take_bytes(plan.frontier_workspace_bytes(), alignof(State128));
    }
    if (config.direct_ordinal) {
        cursor.take<std::uint32_t>(plan.ordinal_packet_capacity, 256);
        cursor.take<FinalResponse>(plan.ordinal_packet_capacity);
        cursor.take<FinalResponse>(plan.ordinal_packet_capacity);
    } else if (config.world_size > 1U) {
        cursor.take<std::uint32_t>(shape.final_slots * shape.final_exchange, 256);
        cursor.take<std::uint32_t>(shape.final_slots * shape.final_exchange, 256);
        cursor.take<FinalRequest>(shape.final_slots * shape.final_exchange, alignof(FinalRequest));
        cursor.take<FinalRequest>(shape.final_slots * shape.final_exchange, alignof(FinalRequest));
        cursor.take<FinalRequest>(shape.final_slots * shape.final_exchange, alignof(FinalRequest));
        cursor.take<FinalResponse>(shape.final_slots * shape.final_exchange, alignof(FinalResponse));
        cursor.take<FinalResponse>(shape.final_slots * shape.final_exchange, alignof(FinalResponse));
        cursor.take<FinalHistoryRecord>(shape.final_slots * shape.final_chunk, alignof(FinalHistoryRecord));
        cursor.take<FinalHistoryRecord>(shape.final_slots * shape.final_exchange, alignof(FinalHistoryRecord));
        cursor.take_bytes(final_materialize_cub_temp_bytes(static_cast<std::uint32_t>(shape.final_exchange)), 256);
    }
    return align_up_size(cursor.offset, 256);
}

std::size_t bytes_solved(const RuntimeConfig& config) {
    LayoutSizeCursor cursor;
    cursor.take<std::uint32_t>(1);
    cursor.take<std::uint32_t>(1);
    cursor.take<std::uint32_t>(1);
    cursor.take<std::uint32_t>(1);
    cursor.take<std::uint32_t>(1);
    cursor.take<CandidateMeta>(config.solved_result_capacity);
    cursor.take<std::uint32_t>(config.solved_result_capacity);
    cursor.take<std::uint32_t>(config.solved_result_capacity);
    cursor.take<std::uint32_t>(1);
    return cursor.offset;
}

} // namespace

StaticMemoryPlan make_static_memory_plan(const RuntimeConfig& config) {
    const DerivedConfig derived = derive_config(config);
    if (config.b_micro == 0 || config.ring_count == 0 || derived.ring_slot_count == 0 ||
        config.world_size == 0 || config.shard_count == 0 || config.stream4_active_sort_slots == 0 ||
        config.shard_capacity_candidates == 0 || derived.global_beam_width_effective == 0) {
        throw std::invalid_argument("static memory config contains zero-sized architecture dimension");
    }
    StaticMemoryPlan plan;
    plan.config = config;
    plan.derived = derived;
    const auto final_shape = make_final_layout_shape(config, derived);
    plan.frontier_states = final_shape.frontier;
    plan.final_history_entry_bytes = final_shape.history_stride;
    plan.final_selected_entry_bytes = final_shape.donor_stride;
    plan.score_ring_count =
        static_cast<std::uint64_t>(config.ring_count) * derived.ring_slot_count * config.b_micro * MOVE_COUNT;
    plan.hash_ring_count = plan.score_ring_count;
    plan.parent_base_count = static_cast<std::uint64_t>(config.ring_count) * derived.ring_slot_count;
    plan.ring_count_count = plan.parent_base_count;
    plan.stream3_count = config.stream3_batch_candidates;
    plan.stream5_slot_count = config.world_size > 1U && !config.stream5_shared_slot ? config.ring_count : 1U;
    plan.stream5_send_slot_capacity = plan.stream3_count;
    plan.stream5_recv_slot_capacity = std::max<std::uint64_t>(
        plan.stream3_count,
        (plan.stream3_count * static_cast<std::uint64_t>(config.stream5_recv_capacity_scale_ppm) + 999'999ULL) /
            1'000'000ULL);
    plan.final_materialize_slot_count = FINAL_MATERIALIZE_SLOT_COUNT;
    plan.final_materialize_chunk_capacity = final_shape.final_chunk;
    plan.final_materialize_exchange_capacity = final_shape.final_exchange;
    // One source can have at most MOVE_COUNT uses per parent, and no
    // more requests than there are winners. This bound covers targets too.
    const auto packet_ceiling = std::min<std::uint64_t>(
        {UINT32_MAX, derived.global_beam_width_effective, plan.frontier_states * MOVE_COUNT});
    if (config.direct_ordinal) {
        if (!config.single_frontier || !config.compact_final_selection || config.world_size <= 1U)
            throw std::invalid_argument("direct ordinal storage requires packed distributed donors");
        plan.ordinal_packet_capacity = static_cast<std::uint32_t>(std::min<std::uint64_t>(
            packet_ceiling, final_shape.final_slots * final_shape.final_exchange));
    }
    plan.storage_shard_count = storage_shard_count_for(config);
    plan.survivor_count =
        static_cast<std::uint64_t>(plan.storage_shard_count) * config.shard_capacity_candidates;
    plan.final_selected_candidate_capacity =
        std::min<std::uint64_t>(plan.derived.global_beam_width_effective, plan.survivor_count);
    plan.final_state_count = plan.frontier_states;
    const std::uint32_t stream3_partition_count = static_cast<std::uint32_t>(
        std::max<std::uint64_t>(plan.stream3_count, config.global_spill_capacity));
    plan.stream3_cub_temp_bytes = stream3_total_cub_temp_bytes(config, stream3_partition_count);
    plan.stream4_cub_temp_bytes = stream4_cub_temp_bytes(config.shard_capacity_candidates);
    plan.layout_union_bytes = bytes_union(config);
    plan.union_cub_temp_bytes = union_capacity(config) ? stream4_cub_temp_bytes(union_capacity(config)) : 0;
    plan.final_materialize_cub_temp_bytes = config.direct_ordinal ? 0 :
        final_materialize_cub_temp_bytes(static_cast<std::uint32_t>(plan.final_materialize_exchange_capacity));
    plan.current_frontier_bytes = static_cast<std::size_t>(plan.frontier_states) * sizeof(State128);
    plan.frontier_parent_chunk = final_shape.parent_chunk;
    plan.frontier_group_count = final_shape.parent_groups;
    plan.post_depth_scratch_bytes = std::max(solution_scratch_bytes(config.world_size),
        config.single_frontier ? single_frontier_post_depth_bytes : plan.current_frontier_bytes);
    plan.solved_bytes = bytes_solved(config);
    plan.layout_phase2_select_bytes = bytes_final_select(config, final_shape);
    plan.layout_phase3_materialize_bytes = bytes_final_materialize(plan, final_shape);
    plan.layout_final_budget_bytes = std::max({plan.layout_phase2_select_bytes,
                                             plan.layout_phase3_materialize_bytes, plan.layout_union_bytes});
    plan.layout_final_bytes = plan.layout_final_budget_bytes;

    // Both exact filters finish their last survivor read before phase 3.
    // Restrict the shared suffix to records, never the counts or histograms
    // that the reset writes. All dimensions are rank-independent for gather.
    std::size_t reusable = 0;
    if (config.reuse_retired_survivors) {
        if (config.single_frontier) {
            reusable = 2 * sizeof(std::uint32_t) * plan.frontier_states;
        } else {
            // The beginning of next_frontier also carries pre-filter messages.
            // Preserve every gather chunk that fit the old per-rank frontier.
            const std::size_t packets = static_cast<std::size_t>(config.world_size) + 1;
            const std::size_t gather = packets * SOLVE_GATHER_MAX_RECORDS *
                                       SOLVE_GATHER_WORDS_PER_RECORD * sizeof(std::uint64_t);
            const auto workspace = plan.frontier_workspace_bytes();
            plan.post_depth_scratch_bytes = std::max(solution_scratch_bytes(config.world_size),
                                                    std::min(workspace, gather));
            reusable = workspace - plan.post_depth_scratch_bytes;
        }
    }
    const std::size_t bank_bytes = plan.survivor_count * sizeof(CandidateMeta);
    const std::size_t share = std::min(reusable, bank_bytes);
    if (share > plan.layout_phase3_materialize_bytes) throw std::logic_error("invalid materialization suffix");
    const auto survivor_floor = std::max({plan.layout_union_bytes, plan.layout_phase2_select_bytes,
                                         plan.layout_phase3_materialize_bytes - share});
    plan.layout_phase1_streams_bytes = bytes_streams(config, derived, survivor_floor, plan.survivor_offset_bytes);
    plan.layout_streams_bytes = plan.layout_phase1_streams_bytes;
    if (config.automatic_ordinal_packets && config.direct_ordinal) {
        // Use the largest joint packet that fits in the already allocated
        // phase budget. This does not shrink any ring, slot or shard. The
        // exchange uses no CUB sort, so the exact cursor is monotone in n.
        const auto end = plan.survivor_offset_bytes + share;
        auto lo = plan.ordinal_packet_capacity;
        auto hi = static_cast<std::uint32_t>(packet_ceiling);
        while (lo < hi) {
            const auto probe = hi - (hi - lo) / 2U;
            plan.ordinal_packet_capacity = probe;
            if (bytes_final_materialize(plan, final_shape) <= end) lo = probe;
            else hi = probe - 1U;
        }
        plan.ordinal_packet_capacity = lo;
        plan.layout_phase3_materialize_bytes = bytes_final_materialize(plan, final_shape);
        plan.layout_final_bytes = plan.layout_final_budget_bytes =
            std::max(plan.layout_final_budget_bytes, plan.layout_phase3_materialize_bytes);
    }
    if (plan.layout_phase3_materialize_bytes > plan.survivor_offset_bytes)
        plan.survivor_overlap_bytes = plan.layout_phase3_materialize_bytes - plan.survivor_offset_bytes;
    plan.scratch_pool_bytes = std::max({
        plan.layout_phase1_streams_bytes,
        plan.layout_phase2_select_bytes,
        plan.layout_phase3_materialize_bytes,
        static_cast<std::size_t>(config.solve_bucket_gather_scratch_bytes),
    });
    plan.total_device_bytes =
        align_up_size(plan.current_frontier_bytes, 256) +
        (config.single_frontier
            ? 2U * align_up_size(static_cast<std::size_t>(plan.frontier_states) * sizeof(std::uint32_t), 256)
            : 0U) +
        align_up_size(plan.solved_bytes, 256) +
        align_up_size(plan.scratch_pool_bytes, 256);
    return plan;
}

void allocate_static_device_memory(const StaticMemoryPlan& plan, StaticDeviceMemory& memory) {
    if (memory.allocation != nullptr) {
        throw std::invalid_argument("static device memory must be freed before reallocation");
    }
    void* allocation = nullptr;
    BEAM_CUDA_CHECK(cudaMalloc(&allocation, plan.total_device_bytes));
    memory.allocation = allocation;
    // All layout construction and scratch initialization below can throw.
    // Keep the allocation owned until the complete arena has been published.
    struct AllocationRollback {
        StaticDeviceMemory& memory;
        bool committed = false;
        ~AllocationRollback() {
            if (!committed) free_static_device_memory(memory);
        }
    } rollback{memory};
    memory.allocation_bytes = plan.total_device_bytes;
    Cursor root{reinterpret_cast<std::byte*>(memory.allocation), 0};
    memory.current_frontier_states = root.take<State128>(plan.frontier_states, 256);
    if (plan.config.single_frontier) {
        memory.frontier_logical_to_physical = root.take<std::uint32_t>(plan.frontier_states, 256);
        memory.frontier_free_slots = root.take<std::uint32_t>(plan.frontier_states, 256);
    }
    root.offset = align_up_size(root.offset, 256);
    memory.solved_flag = root.take<std::uint32_t>(1);
    memory.stop_flag = root.take<std::uint32_t>(1);
    memory.solved_count = root.take<std::uint32_t>(1);
    memory.solved_overflow = root.take<std::uint32_t>(1);
    memory.global_stop_flag = root.take<std::uint32_t>(1);
    memory.solved_meta_list = root.take<CandidateMeta>(plan.config.solved_result_capacity);
    memory.solved_depth_list = root.take<std::uint32_t>(plan.config.solved_result_capacity);
    memory.solved_suffix_list = root.take<std::uint32_t>(plan.config.solved_result_capacity);
    memory.current_depth = root.take<std::uint32_t>(1);
    root.offset = align_up_size(root.offset, 256);
    memory.scratch_pool = root.base + root.offset;
    memory.scratch_pool_bytes = plan.scratch_pool_bytes;

    if (plan.layout_union_bytes) {
        Cursor u{reinterpret_cast<std::byte*>(memory.scratch_pool), 0};
        const auto capacity = union_capacity(plan.config);
        auto& v = memory.final_union;
        v.key_a = u.take<Hash128>(capacity); v.key_b = u.take<Hash128>(capacity);
        v.value_a = u.take<CandidateMeta>(capacity); v.value_b = u.take<CandidateMeta>(capacity);
        // Both physical histograms are published in order after the final
        // unique gather, including when the shard jobs use dirty merge.
        const HistogramAfterHash a(v.key_a, capacity), b(v.key_b, capacity);
        v.score_a = a.keys; v.score_count_a = a.counts;
        v.score_b = b.keys; v.score_count_b = b.counts;
        v.keep = u.take<std::uint32_t>(capacity);
        v.blocks = u.take<std::uint32_t>((capacity + 255ULL) / 256ULL);
        v.offsets = u.take<std::uint32_t>((capacity + 255ULL) / 256ULL);
        v.count = u.take<std::uint32_t>(1); v.dirty = u.take<std::uint32_t>(2);
        v.processing = u.take<std::uint32_t>(2);
        v.cub_temp = u.take<std::byte>(plan.union_cub_temp_bytes, 256);
        if (u.offset > plan.layout_union_bytes) throw std::logic_error("union layout exceeds planned extent");
    }

    Cursor streams{reinterpret_cast<std::byte*>(memory.scratch_pool), 0};
    memory.streams.score_ring = streams.take<std::uint32_t>(plan.score_ring_count);
    memory.streams.hash_ring = streams.take<Hash128>(plan.hash_ring_count);
    memory.streams.parent_base = streams.take<std::uint64_t>(plan.parent_base_count);
    memory.streams.count = streams.take<std::uint32_t>(plan.ring_count_count);
    memory.streams.stream3_key_a = streams.take<Hash128>(plan.stream3_count);
    memory.streams.stream3_key_b = streams.take<Hash128>(plan.stream3_count);
    memory.streams.stream3_val_a = streams.take<std::uint64_t>(plan.stream3_count);
    memory.streams.stream3_val_b = streams.take<std::uint64_t>(plan.stream3_count);
    const std::uint64_t stream3_blocks = (plan.stream3_count + 255ULL) / 256ULL;
    memory.streams.stream3_keep_flags = streams.take<std::uint32_t>(plan.stream3_count);
    memory.streams.stream3_block_counts = streams.take<std::uint32_t>(stream3_blocks);
    memory.streams.stream3_block_offsets = streams.take<std::uint32_t>(stream3_blocks);
    memory.streams.stream3_owner = streams.take<std::uint32_t>(plan.stream3_count);
    memory.streams.stream3_shard_counts = streams.take<std::uint32_t>(plan.config.shard_count);
    memory.streams.stream3_shard_offsets = streams.take<std::uint32_t>(plan.config.shard_count);
    memory.streams.stream3_spill_counts = streams.take<std::uint32_t>(plan.config.shard_count);
    memory.streams.stream3_spill_offsets = streams.take<std::uint32_t>(plan.config.shard_count);
    memory.streams.stream3_ready_flag = streams.take<std::uint32_t>(plan.storage_shard_count);
    memory.streams.stream3_ready_shard_list = streams.take<std::uint32_t>(plan.storage_shard_count);
    memory.streams.stream3_ready_count = streams.take<std::uint32_t>(1);
    memory.streams.stream3_write_buffer_index = streams.take<std::uint32_t>(plan.config.shard_count);
    const std::uint64_t stream3_partition_count =
        std::max<std::uint64_t>(plan.stream3_count, plan.config.global_spill_capacity);
    memory.streams.stream3_partition_key_a = streams.take<std::uint32_t>(stream3_partition_count);
    memory.streams.stream3_partition_key_b = streams.take<std::uint32_t>(stream3_partition_count);
    memory.streams.stream3_partition_val_a = streams.take<CandidateMeta>(stream3_partition_count);
    memory.streams.stream3_partition_val_b = streams.take<CandidateMeta>(stream3_partition_count);
    memory.streams.stream3_partition_unique_shard =
        streams.take<std::uint32_t>(static_cast<std::uint64_t>(plan.config.shard_count) + 1ULL);
    memory.streams.stream3_partition_unique_counts =
        streams.take<std::uint32_t>(static_cast<std::uint64_t>(plan.config.shard_count) + 1ULL);
    memory.streams.stream3_partition_unique_count = streams.take<std::uint32_t>(1);
    memory.streams.stream3_score_key_a = streams.take<std::uint32_t>(plan.stream3_count);
    memory.streams.stream3_score_key_b = streams.take<std::uint32_t>(plan.stream3_count);
    memory.streams.stream3_score_count_a = streams.take<std::uint64_t>(plan.stream3_count);
    memory.streams.stream3_score_count_b = streams.take<std::uint64_t>(plan.stream3_count);
    memory.streams.stream3_score_unique_count = streams.take<std::uint32_t>(1);
    memory.streams.stream3_score_hist = streams.take<std::uint64_t>(SCORE_BIN_COUNT);
    memory.streams.stream3_cub_temp = streams.take<std::byte>(plan.stream3_cub_temp_bytes, 256);
    memory.streams.stream3_cub_temp_bytes = plan.stream3_cub_temp_bytes;
    memory.streams.unique_key = streams.take<Hash128>(plan.stream3_count);
    memory.streams.unique_val = streams.take<std::uint64_t>(plan.stream3_count);
    memory.streams.unique_count = streams.take<std::uint32_t>(1);
#if BEAM_DEBUG_DEPTH_FLOW_TRACE
    memory.streams.stream3_threshold_pass_count_by_ring =
        streams.take<std::uint32_t>(plan.config.ring_count);
    memory.streams.stream3_unique_count_by_ring =
        streams.take<std::uint32_t>(plan.config.ring_count);
#endif
    memory.streams.local_pending_buffer = streams.take<CandidateMeta>(plan.stream3_count);
    memory.streams.local_pending_count = streams.take<std::uint32_t>(1);
    memory.streams.remote_send_buffer =
        streams.take<CandidateMeta>(plan.stream5_slot_count * plan.stream5_send_slot_capacity);
    // Stream3 has consumed local_pending before receives start. No new
    // Stream3 graph may write it until the last receive wave drains.
    memory.streams.remote_recv_buffer = plan.config.stream5_shared_slot &&
        plan.stream5_recv_slot_capacity <= plan.stream3_count ? memory.streams.local_pending_buffer :
        streams.take<CandidateMeta>(plan.stream5_slot_count * plan.stream5_recv_slot_capacity);
    memory.streams.send_count = streams.take<std::uint32_t>(plan.config.world_size);
    memory.streams.send_offset = streams.take<std::uint32_t>(static_cast<std::uint64_t>(plan.config.world_size) + 1ULL);
    memory.streams.recv_count = streams.take<std::uint32_t>(
        static_cast<std::uint64_t>(plan.config.world_size) * plan.config.world_size);
    memory.streams.recv_offset = streams.take<std::uint32_t>(static_cast<std::uint64_t>(plan.config.world_size) + 1ULL);
    memory.streams.stream5_local_round_count = streams.take<std::uint64_t>(1);
    memory.streams.stream5_global_round_count = streams.take<std::uint64_t>(1);
    const std::uint64_t stream4_capacity = plan.config.shard_capacity_candidates;
    const std::uint64_t stream4_slots = plan.config.stream4_active_sort_slots;
    const std::uint64_t stream4_slot_items = stream4_slots * stream4_capacity;
    const std::uint64_t stream4_blocks_per_slot = (stream4_capacity + 255ULL) / 256ULL;
    memory.streams.stream4_key_a = streams.take<Hash128>(stream4_slot_items);
    memory.streams.stream4_key_b = streams.take<Hash128>(stream4_slot_items);
    memory.streams.stream4_val_a = streams.take<CandidateMeta>(stream4_slot_items);
    memory.streams.stream4_val_b = streams.take<CandidateMeta>(stream4_slot_items);
    // Pressure union borrows the counts in slot zero after sorting drains.
    const HistogramAfterHash a(memory.streams.stream4_key_a, stream4_capacity);
    const HistogramAfterHash b(memory.streams.stream4_key_b, stream4_capacity);
    memory.streams.stream4_score_key_a = a.keys;
    memory.streams.stream4_score_count_a = a.counts;
    memory.streams.stream4_score_key_b = b.keys;
    memory.streams.stream4_score_count_b = b.counts;
    memory.streams.stream4_keep_flags = streams.take<std::uint32_t>(stream4_slot_items);
    memory.streams.stream4_block_counts = streams.take<std::uint32_t>(stream4_slots * stream4_blocks_per_slot);
    memory.streams.stream4_block_offsets = streams.take<std::uint32_t>(stream4_slots * stream4_blocks_per_slot);
    memory.streams.stream4_count = streams.take<std::uint32_t>(stream4_slots);
    memory.streams.stream4_cub_temp =
        streams.take<std::byte>(stream4_slots * plan.stream4_cub_temp_bytes, 256);
    memory.streams.stream4_cub_temp_bytes = plan.stream4_cub_temp_bytes;
    memory.streams.dirty_count = streams.take<std::uint32_t>(plan.storage_shard_count);
    memory.streams.processing_flag = streams.take<std::uint32_t>(plan.storage_shard_count);
    memory.streams.global_spill_buffer_a = streams.take<CandidateMeta>(plan.config.global_spill_capacity);
    memory.streams.global_spill_buffer_b = streams.take<CandidateMeta>(plan.config.global_spill_capacity);
    memory.streams.global_spill_count = streams.take<std::uint32_t>(2);
    memory.streams.global_spill_active_index = streams.take<std::uint32_t>(1);
    memory.streams.fatal_error_flag = streams.take<std::uint32_t>(1);
    memory.streams.fatal_error_trace = streams.take<std::uint64_t>(STREAM_FATAL_TRACE_WORDS);
    if (streams.offset > plan.survivor_offset_bytes ||
        plan.survivor_offset_bytes < std::max(plan.layout_phase2_select_bytes, plan.layout_union_bytes))
        throw std::logic_error("live survivor storage overlaps expansion, union or selection");
    streams.offset = plan.survivor_offset_bytes;
    memory.streams.survivor_shard = streams.take<CandidateMeta>(plan.survivor_count);
    memory.streams.clean_count = streams.take<std::uint32_t>(plan.storage_shard_count);
    const std::uint64_t shard_hist_items =
        static_cast<std::uint64_t>(plan.storage_shard_count) * SCORE_BIN_COUNT;
    memory.streams.shard_score_hist_a = streams.take<std::uint32_t>(shard_hist_items);
    memory.streams.shard_score_hist_b = streams.take<std::uint32_t>(shard_hist_items);
    memory.streams.shard_score_hist_active_index = streams.take<std::uint32_t>(plan.storage_shard_count);
    memory.streams.threshold_hist_active_snapshot = streams.take<std::uint32_t>(plan.storage_shard_count);
    memory.streams.local_score_hist = streams.take<std::uint64_t>(SCORE_BIN_COUNT);
    memory.streams.global_score_hist = streams.take<std::uint64_t>(SCORE_BIN_COUNT);
    memory.streams.current_threshold = streams.take<std::uint32_t>(2);
    memory.streams.threshold_initialized = streams.take<std::uint32_t>(2);
    memory.streams.current_threshold_active_index = streams.take<std::uint32_t>(1);
    memory.streams.threshold_request_local = streams.take<std::uint32_t>(1);
    memory.streams.threshold_request_global = streams.take<std::uint32_t>(1);

    if (streams.offset > plan.layout_phase1_streams_bytes ||
        streams.offset > memory.scratch_pool_bytes) {
        throw std::runtime_error("streams layout exceeds its planned scratch extent");
    }

    Cursor final_common{reinterpret_cast<std::byte*>(memory.scratch_pool), 0};
    if (plan.config.world_size > 1U) {
        memory.final.final_selected_buffer = final_common.take<std::byte>(
            donor_storage(plan.config.single_frontier, plan.final_selected_candidate_capacity,
                          plan.final_selected_entry_bytes, plan.frontier_states), alignof(CandidateMeta));
    } else {
        memory.final.final_candidate_buffer = reinterpret_cast<CandidateMeta*>(
            final_common.take<std::byte>(plan.final_history_buffer_bytes(), alignof(CandidateMeta)));
        memory.final.final_request_buffer = final_common.take<FinalRequest>(plan.frontier_states);
    }
    memory.final.final_candidate_count = final_common.take<std::uint32_t>(1);
    memory.final.final_request_count = final_common.take<std::uint32_t>(1);
    memory.final.final_validation_error =
        final_common.take<FinalRequestValidationError>(1, alignof(FinalRequestValidationError));
    memory.final.final_send_count = final_common.take<std::uint32_t>(plan.config.world_size, 256);
    memory.final.final_send_offset =
        final_common.take<std::uint32_t>(static_cast<std::uint64_t>(plan.config.world_size) + 1ULL, 256);
    memory.final.final_recv_count = final_common.take<std::uint32_t>(plan.config.world_size, 256);
    memory.final.final_recv_offset =
        final_common.take<std::uint32_t>(static_cast<std::uint64_t>(plan.config.world_size) + 1ULL, 256);

    const std::size_t final_common_bytes = align_up_size(final_common.offset, 256);
    Cursor final_select{reinterpret_cast<std::byte*>(memory.scratch_pool), final_common_bytes};
    const std::uint64_t final_survivor_blocks = (plan.survivor_count + 255ULL) / 256ULL;
    memory.final.final_keep_flags = final_select.take<std::uint32_t>(plan.survivor_count);
    memory.final.final_block_counts = final_select.take<std::uint32_t>(final_survivor_blocks);
    memory.final.final_block_offsets = final_select.take<std::uint32_t>(final_survivor_blocks);

    Cursor final_materialize{reinterpret_cast<std::byte*>(memory.scratch_pool), final_common_bytes};
    if (plan.config.world_size > 1U) {
        // Same base as final_keep_flags, after the last exact filter has read them.
        memory.final.final_candidate_buffer = reinterpret_cast<CandidateMeta*>(
            final_materialize.take<std::byte>(plan.final_history_buffer_bytes(), alignof(CandidateMeta)));
    }
    if (plan.config.single_frontier) {
        memory.final.frontier_parent_snapshot =
            final_materialize.take<State128>(plan.frontier_parent_chunk, alignof(State128));
        memory.final.frontier_group_counts =
            final_materialize.take<std::uint32_t>(2ULL * plan.frontier_group_count + 1U, 256);
        memory.final.post_depth_scratch = final_materialize.take<std::uint64_t>(
            plan.post_depth_scratch_bytes / sizeof(std::uint64_t), 256);
        memory.final.frontier_group_indices =
            final_materialize.take<std::uint32_t>(plan.frontier_states, 256);
        memory.frontier_next_logical_to_physical =
            final_materialize.take<std::uint32_t>(plan.frontier_states, 256);
    } else {
        memory.final.next_frontier_states_tmp = reinterpret_cast<State128*>(
            final_materialize.take<std::byte>(plan.frontier_workspace_bytes(), alignof(State128)));
        memory.final.post_depth_scratch =
            reinterpret_cast<std::uint64_t*>(memory.final.next_frontier_states_tmp);
    }
    if (plan.config.direct_ordinal) {
        // Request sends complete before this rank builds any child into
        // the send area. Request reads and retirement finish before the
        // reverse exchange can overwrite the receive area. Both aliases
        // belong to the same stream. Only the ordinal vector spans both.
        static_assert(sizeof(FinalResponse) >= sizeof(FinalRequest));
        static_assert(alignof(FinalResponse) >= alignof(FinalRequest));
        const auto n = plan.ordinal_packet_capacity;
        auto& arena = memory.final;
        arena.final_mat_key_a = final_materialize.take<std::uint32_t>(n, 256);
        arena.final_mat_response_send = final_materialize.take<FinalResponse>(n);
        arena.final_mat_response_recv = final_materialize.take<FinalResponse>(n);
        arena.final_mat_request_a = reinterpret_cast<FinalRequest*>(arena.final_mat_response_send);
        arena.final_mat_request_recv = reinterpret_cast<FinalRequest*>(arena.final_mat_response_recv);
    } else if (plan.config.world_size > 1U) {
        const std::uint64_t final_slot_items =
            static_cast<std::uint64_t>(plan.final_materialize_slot_count) *
            plan.final_materialize_exchange_capacity;
        const std::uint64_t final_history_send_items =
            static_cast<std::uint64_t>(plan.final_materialize_slot_count) *
            plan.final_materialize_chunk_capacity;
        memory.final.final_mat_key_a = final_materialize.take<std::uint32_t>(final_slot_items, 256);
        memory.final.final_mat_key_b = final_materialize.take<std::uint32_t>(final_slot_items, 256);
        memory.final.final_mat_request_a =
            final_materialize.take<FinalRequest>(final_slot_items, alignof(FinalRequest));
        memory.final.final_mat_request_b =
            final_materialize.take<FinalRequest>(final_slot_items, alignof(FinalRequest));
        memory.final.final_mat_request_recv =
            final_materialize.take<FinalRequest>(final_slot_items, alignof(FinalRequest));
        memory.final.final_mat_response_send =
            final_materialize.take<FinalResponse>(final_slot_items, alignof(FinalResponse));
        memory.final.final_mat_response_recv =
            final_materialize.take<FinalResponse>(final_slot_items, alignof(FinalResponse));
        memory.final.final_mat_history_send =
            final_materialize.take<FinalHistoryRecord>(final_history_send_items, alignof(FinalHistoryRecord));
        memory.final.final_mat_history_recv =
            final_materialize.take<FinalHistoryRecord>(final_slot_items, alignof(FinalHistoryRecord));
        memory.final.final_mat_cub_temp =
            final_materialize.take<std::byte>(plan.final_materialize_cub_temp_bytes, 256);
        memory.final.final_mat_cub_temp_bytes = plan.final_materialize_cub_temp_bytes;
    }
    const auto control_end = reinterpret_cast<std::uintptr_t>(memory.final.post_depth_scratch)
                             + plan.post_depth_scratch_bytes;
    if (control_end > reinterpret_cast<std::uintptr_t>(memory.streams.survivor_shard) ||
        final_materialize.offset > plan.layout_phase3_materialize_bytes ||
        reinterpret_cast<std::uintptr_t>(memory.scratch_pool) + plan.layout_final_budget_bytes >
            reinterpret_cast<std::uintptr_t>(memory.streams.clean_count))
        throw std::logic_error("final scratch would overwrite live survivor control data");
    initialize_cub_scratch(plan, memory);
    rollback.committed = true;
}

void free_static_device_memory(StaticDeviceMemory& memory) {
    if (memory.allocation != nullptr) {
        cudaFree(memory.allocation);
    }
    memory = StaticDeviceMemory{};
}

} // namespace beam
