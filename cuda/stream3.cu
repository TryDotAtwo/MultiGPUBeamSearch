#include "stream3.hpp"

#include "config.hpp"
#include "cub_compat.hpp"
#include "hash.hpp"
#include "hash_sort.cuh"
#include "nvtx_ranges.hpp"
#include "owner_wire.hpp"
#include "score_sort_bits.cuh"

#include <cub/block/block_scan.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_merge_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>
#include <cuda/atomic>

#include <stdexcept>
#include <string>
#include <climits>

namespace beam {

namespace {

__device__ std::uint8_t owner_from_hash128_stream3_device(Hash128 hash, std::uint32_t world_size) {
    return static_cast<std::uint8_t>(hash128_owner_distribution_key(hash) % world_size);
}

__device__ std::uint32_t pack_route_stream3_device(
    std::uint16_t source_rank,
    std::uint8_t owner,
    std::uint8_t move) {
    return (static_cast<std::uint32_t>(source_rank) << 16) |
           (static_cast<std::uint32_t>(owner) << 8) |
           static_cast<std::uint32_t>(move);
}

__device__ std::uint32_t shard_from_hash128_stream3_device(Hash128 hash, std::uint32_t shard_count) {
    return static_cast<std::uint32_t>(hash128_shard_distribution_key(hash) % shard_count);
}

struct Stream3HashLess {
    __host__ __device__ bool operator()(Hash128 a, Hash128 b) const {
        if (a.hi != b.hi) {
            return a.hi < b.hi;
        }
        return a.lo < b.lo;
    }
};

struct Stream3MinValue {
    __host__ __device__ std::uint64_t operator()(std::uint64_t a, std::uint64_t b) const {
        return a < b ? a : b;
    }
};

struct Stream3ScoreCountSum {
    __host__ __device__ std::uint64_t operator()(std::uint64_t a, std::uint64_t b) const {
        return a + b;
    }
};

std::uint32_t stream3_shard_key_bits(std::uint32_t shard_count) {
    std::uint32_t values = shard_count + 1U;
    std::uint32_t bits = 0;
    --values;
    while (values != 0U) {
        ++bits;
        values >>= 1U;
    }
    return bits == 0U ? 1U : bits;
}

void check_cub(cudaError_t status, const char* op) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(status));
    }
}

constexpr unsigned stream3_mark_threads = 256;  // shared reduction tree, both launch sites

__global__ void stream3_mark_counts_kernel(
    const std::uint32_t* score_ring,
    const std::uint32_t* count,
    std::uint32_t* keep_flags,
    std::uint32_t* block_counts,
    const std::uint32_t* current_threshold_device,
    const std::uint32_t* current_threshold_active_index,
    std::uint32_t current_threshold_value,
    std::uint32_t b_micro,
    std::uint32_t stream3_batch_candidates) {
    __shared__ std::uint32_t flags[stream3_mark_threads];
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t i = blockIdx.x * blockDim.x + tid;
    const std::uint32_t candidates_per_slot = b_micro * static_cast<std::uint32_t>(MOVE_COUNT);
    std::uint32_t keep = 0;
    const std::uint32_t current_threshold =
        current_threshold_device == nullptr
            ? current_threshold_value
            : current_threshold_device[current_threshold_active_index == nullptr ? 0U : (*current_threshold_active_index & 1U)];
    if (i < stream3_batch_candidates) {
        const std::uint32_t ring_slot = i / candidates_per_slot;
        const std::uint32_t local_i = i % candidates_per_slot;
        const std::uint32_t parent_local = local_i / static_cast<std::uint32_t>(MOVE_COUNT);
        const std::uint32_t parent_count = count == nullptr ? b_micro : count[ring_slot];
        const std::uint32_t score_key = score_ring[i];
        keep = parent_local < parent_count && score_key <= current_threshold ? 1U : 0U;
        keep_flags[i] = keep;
    }
    flags[tid] = keep;
    __syncthreads();
    for (std::uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            flags[tid] += flags[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        block_counts[blockIdx.x] = flags[0];
    }
}

__global__ void stream3_finalize_block_scan_kernel(
    const std::uint32_t* block_counts,
    std::uint32_t* block_offsets,
    std::uint32_t* compact_count,
    std::uint32_t block_count) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    const std::uint32_t last = block_count - 1U;
    *compact_count = block_offsets[last] + block_counts[last];
}

__global__ void stream3_debug_store_count_kernel(
    const std::uint32_t* source,
    std::uint32_t* destination_by_ring,
    std::uint32_t ring) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && destination_by_ring != nullptr) {
        destination_by_ring[ring] = *source;
    }
}

__global__ void stream3_score_hist_fill_input_kernel(
    const std::uint32_t* score_ring,
    const std::uint32_t* count,
    std::uint32_t* score_key,
    std::uint64_t* score_count,
    std::uint32_t b_micro,
    std::uint32_t stream3_batch_candidates) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= stream3_batch_candidates) {
        return;
    }
    const std::uint32_t candidates_per_slot = b_micro * static_cast<std::uint32_t>(MOVE_COUNT);
    const std::uint32_t ring_slot = i / candidates_per_slot;
    const std::uint32_t local_i = i % candidates_per_slot;
    const std::uint32_t parent_local = local_i / static_cast<std::uint32_t>(MOVE_COUNT);
    const std::uint32_t parent_count = count == nullptr ? b_micro : count[ring_slot];
    const std::uint32_t score = score_ring[i];
    const bool valid = parent_local < parent_count && score < SCORE_BIN_COUNT;
    score_key[i] = valid ? score : SCORE_BIN_COUNT;
    score_count[i] = valid ? 1ULL : 0ULL;
}

__global__ void stream3_score_hist_accumulate_kernel(
    const std::uint32_t* score_key,
    const std::uint64_t* score_count,
    const std::uint32_t* unique_count,
    std::uint64_t* score_hist,
    std::uint32_t max_items) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t count = *unique_count;
    if (i >= count || i >= max_items) {
        return;
    }
    const std::uint32_t key = score_key[i];
    if (key < SCORE_BIN_COUNT) {
        score_hist[key] += score_count[i];
    }
}

void stream3_scan_block_counts(
    const std::uint32_t* block_counts,
    std::uint32_t* block_offsets,
    std::uint32_t* compact_count,
    std::uint32_t block_count,
    void* cub_temp_storage,
    std::size_t cub_temp_storage_bytes,
    cudaStream_t stream) {
    std::size_t scan_temp_bytes = cub_temp_storage_bytes;
    check_cub(
        cub::DeviceScan::ExclusiveSum(
            cub_temp_storage,
            scan_temp_bytes,
            block_counts,
            block_offsets,
            static_cast<int>(block_count),
            stream),
        "cub::DeviceScan::ExclusiveSum stream3 block counts");
    stream3_finalize_block_scan_kernel<<<1, 1, 0, stream>>>(
        block_counts,
        block_offsets,
        compact_count,
        block_count);
}

__global__ void stream3_compact_kernel(
    const std::uint32_t* score_ring,
    const Hash128* hash_ring,
    const std::uint32_t* keep_flags,
    const std::uint32_t* block_offsets,
    Hash128* compact_key,
    std::uint64_t* compact_val,
    std::uint32_t stream3_batch_candidates) {
    __shared__ std::uint32_t scan[256];
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t i = blockIdx.x * blockDim.x + tid;
    const std::uint32_t keep = i < stream3_batch_candidates ? keep_flags[i] : 0U;
    scan[tid] = keep;
    __syncthreads();
    for (std::uint32_t offset = 1; offset < blockDim.x; offset <<= 1) {
        const std::uint32_t add = tid >= offset ? scan[tid - offset] : 0U;
        __syncthreads();
        scan[tid] += add;
        __syncthreads();
    }
    if (keep != 0U) {
        const std::uint32_t out = block_offsets[blockIdx.x] + scan[tid] - 1U;
        const std::uint32_t score_key = score_ring[i];
        compact_key[out] = hash_ring[i];
        compact_val[out] = (static_cast<std::uint64_t>(score_key) << 32) | static_cast<std::uint64_t>(i);
    }
}

__global__ void stream3_fill_sort_tail_kernel(
    Hash128* key,
    std::uint64_t* val,
    const std::uint32_t* compact_count,
    std::uint32_t stream3_batch_candidates) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t count = *compact_count;
    if (i >= count && i < stream3_batch_candidates) {
        key[i] = Hash128{UINT64_MAX, UINT64_MAX};
        val[i] = UINT64_MAX;
    }
}

__global__ void stream3_mark_valid_unique_counts_kernel(
    const std::uint64_t* reduced_val,
    std::uint32_t* head_flags,
    std::uint32_t* block_counts,
    const std::uint32_t* reduced_count,
    std::uint32_t stream3_batch_candidates) {
    __shared__ std::uint32_t flags[256];
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t i = blockIdx.x * blockDim.x + tid;
    const std::uint32_t count = *reduced_count;
    std::uint32_t flag = 0;
    if (i < count) {
        flag = reduced_val[i] != UINT64_MAX ? 1U : 0U;
        head_flags[i] = flag;
    } else if (i < stream3_batch_candidates) {
        head_flags[i] = 0;
    }
    flags[tid] = flag;
    __syncthreads();
    for (std::uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            flags[tid] += flags[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        block_counts[blockIdx.x] = flags[0];
    }
}

__global__ void stream3_compact_valid_unique_kernel(
    const Hash128* reduced_key,
    const std::uint64_t* reduced_val,
    const std::uint32_t* head_flags,
    const std::uint32_t* block_offsets,
    Hash128* unique_key,
    std::uint64_t* unique_val,
    std::uint32_t stream3_batch_candidates) {
    __shared__ std::uint32_t scan[256];
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t i = blockIdx.x * blockDim.x + tid;
    const std::uint32_t keep = i < stream3_batch_candidates ? head_flags[i] : 0U;
    scan[tid] = keep;
    __syncthreads();
    for (std::uint32_t offset = 1; offset < blockDim.x; offset <<= 1) {
        const std::uint32_t add = tid >= offset ? scan[tid - offset] : 0U;
        __syncthreads();
        scan[tid] += add;
        __syncthreads();
    }
    if (keep != 0U) {
        const std::uint32_t out = block_offsets[blockIdx.x] + scan[tid] - 1U;
        unique_key[out] = reduced_key[i];
        unique_val[out] = reduced_val[i];
    }
}

__global__ void stream3_restore_owner_split_kernel(
    const Hash128* unique_key,
    const std::uint64_t* unique_val,
    const std::uint32_t* unique_count,
    const std::uint64_t* parent_base,
    CandidateMeta* meta_scratch,
    std::uint32_t* owner_scratch,
    std::uint16_t local_rank,
    std::uint32_t world_size,
    std::uint32_t b_micro) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t count = *unique_count;
    if (i >= count) {
        return;
    }
    const std::uint32_t candidates_per_slot = b_micro * static_cast<std::uint32_t>(MOVE_COUNT);
    const Hash128 hash = unique_key[i];
    const std::uint64_t value = unique_val[i];
    const std::uint32_t score_key = static_cast<std::uint32_t>(value >> 32);
    const std::uint32_t payload_id = static_cast<std::uint32_t>(value & 0xffffffffULL);
    const std::uint32_t ring_slot = payload_id / candidates_per_slot;
    const std::uint32_t local_i = payload_id % candidates_per_slot;
    const std::uint32_t parent_local = local_i / static_cast<std::uint32_t>(MOVE_COUNT);
    const std::uint8_t move = static_cast<std::uint8_t>(local_i % static_cast<std::uint32_t>(MOVE_COUNT));
    const std::uint64_t parent_idx = (parent_base == nullptr ? 0ULL : parent_base[ring_slot]) + parent_local;
    const std::uint32_t owner = owner_from_hash128_stream3_device(hash, world_size);
    owner_scratch[i] = owner;
    meta_scratch[i] = CandidateMeta{hash, parent_idx, score_key, pack_route_stream3_device(local_rank, owner, move)};
}

__global__ void stream3_restore_single_owner_kernel(
    const Hash128* unique_key,
    const std::uint64_t* unique_val,
    const std::uint32_t* unique_count,
    const std::uint64_t* parent_base,
    CandidateMeta* local_pending_buffer,
    std::uint32_t* local_pending_count,
    std::uint32_t* send_count,
    std::uint32_t* send_offset,
    std::uint16_t local_rank,
    std::uint32_t b_micro,
    const std::uint32_t* fatal_error_flag) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool failed = fatal_error_flag != nullptr && *fatal_error_flag != 0U;
    const std::uint32_t count = failed ? 0U : *unique_count;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *local_pending_count = count;
        send_count[0] = 0;
        send_offset[0] = 0;
        send_offset[1] = 0;
    }
    if (i >= count) {
        return;
    }
    const std::uint32_t candidates_per_slot = b_micro * static_cast<std::uint32_t>(MOVE_COUNT);
    const Hash128 hash = unique_key[i];
    const std::uint64_t value = unique_val[i];
    const std::uint32_t score_key = static_cast<std::uint32_t>(value >> 32);
    const std::uint32_t payload_id = static_cast<std::uint32_t>(value & 0xffffffffULL);
    const std::uint32_t ring_slot = payload_id / candidates_per_slot;
    const std::uint32_t local_i = payload_id % candidates_per_slot;
    const std::uint32_t parent_local = local_i / static_cast<std::uint32_t>(MOVE_COUNT);
    const std::uint8_t move = static_cast<std::uint8_t>(local_i % static_cast<std::uint32_t>(MOVE_COUNT));
    const std::uint64_t parent_idx = (parent_base == nullptr ? 0ULL : parent_base[ring_slot]) + parent_local;
    local_pending_buffer[i] = CandidateMeta{
        hash,
        parent_idx,
        score_key,
        pack_route_stream3_device(local_rank, static_cast<std::uint8_t>(local_rank), move)};
}

__global__ void stream3_restore_single_owner_partition_kernel(
    const Hash128* unique_key,
    const std::uint64_t* unique_val,
    const std::uint32_t* unique_count,
    const std::uint64_t* parent_base,
    std::uint32_t* local_pending_count,
    std::uint32_t* send_count,
    std::uint32_t* send_offset,
    std::uint32_t* partition_key,
    CandidateMeta* partition_val,
    std::uint16_t local_rank,
    std::uint32_t b_micro,
    std::uint32_t max_candidates,
    std::uint32_t shard_count) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t count = *unique_count;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *local_pending_count = count;
        send_count[0] = 0;
        send_offset[0] = 0;
        send_offset[1] = 0;
    }
    if (i >= max_candidates) {
        return;
    }
    if (i >= count) {
        partition_key[i] = shard_count;
        partition_val[i] = CandidateMeta{};
        return;
    }
    const std::uint32_t candidates_per_slot = b_micro * static_cast<std::uint32_t>(MOVE_COUNT);
    const Hash128 hash = unique_key[i];
    const std::uint64_t value = unique_val[i];
    const std::uint32_t score_key = static_cast<std::uint32_t>(value >> 32);
    const std::uint32_t payload_id = static_cast<std::uint32_t>(value & 0xffffffffULL);
    const std::uint32_t ring_slot = payload_id / candidates_per_slot;
    const std::uint32_t local_i = payload_id % candidates_per_slot;
    const std::uint32_t parent_local = local_i / static_cast<std::uint32_t>(MOVE_COUNT);
    const std::uint8_t move = static_cast<std::uint8_t>(local_i % static_cast<std::uint32_t>(MOVE_COUNT));
    const std::uint64_t parent_idx = (parent_base == nullptr ? 0ULL : parent_base[ring_slot]) + parent_local;
    const CandidateMeta candidate{
        hash,
        parent_idx,
        score_key,
        pack_route_stream3_device(local_rank, static_cast<std::uint8_t>(local_rank), move)};
    partition_key[i] = shard_from_hash128_stream3_device(hash, shard_count);
    partition_val[i] = candidate;
}

__global__ void stream3_count_owner_kernel(
    const std::uint32_t* owner_scratch,
    const std::uint32_t* unique_count,
    std::uint32_t* local_pending_count,
    std::uint32_t* send_count,
    std::uint16_t local_rank,
    std::uint32_t world_size) {
    __shared__ std::uint32_t sums[256];
    const std::uint32_t peer = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t count = *unique_count;
    std::uint32_t thread_sum = 0;
    for (std::uint32_t i = tid; i < count; i += blockDim.x) {
        thread_sum += owner_scratch[i] == peer ? 1U : 0U;
    }
    sums[tid] = thread_sum;
    __syncthreads();
    for (std::uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sums[tid] += sums[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        if (peer == static_cast<std::uint32_t>(local_rank)) {
            *local_pending_count = sums[0];
            send_count[peer] = 0;
        } else if (peer < world_size) {
            send_count[peer] = sums[0];
        }
    }
}

__global__ void stream3_scan_send_counts_kernel(
    const std::uint32_t* send_count,
    std::uint32_t* send_offset,
    std::uint32_t world_size) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    std::uint32_t running = 0;
    send_offset[0] = 0;
    for (std::uint32_t peer = 0; peer < world_size; ++peer) {
        running += send_count[peer];
        send_offset[peer + 1U] = running;
    }
}

__device__ __forceinline__ void stream3_store_remote(
    CandidateMeta* remote, unsigned index, const CandidateMeta& value, bool compact_wire) {
    if (!compact_wire) {
        remote[index] = value;
        return;
    }
    // An invalid direct CUDA caller must never silently truncate a key.
    if (!owner_wire::fits(value)) { asm("trap;"); return; }
    reinterpret_cast<owner_wire::Record*>(remote)[index] = owner_wire::pack(value);
}

__global__ void stream3_scatter_owner_kernel(
    CandidateMeta* meta_scratch,
    const std::uint32_t* owner_scratch,
    const std::uint32_t* unique_count,
    CandidateMeta* remote_send_buffer,
    const std::uint32_t* send_offset,
    std::uint16_t local_rank,
    bool local_only,
    bool compact_wire) {
    __shared__ std::uint32_t scan[256];
    __shared__ std::uint32_t tile_total;
    const std::uint32_t peer = local_only ? static_cast<std::uint32_t>(local_rank) : blockIdx.x;
    if (!local_only && peer == static_cast<std::uint32_t>(local_rank)) {
        return;
    }
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t count = *unique_count;
    std::uint32_t running = 0;
    for (std::uint32_t base = 0; base < count; base += blockDim.x) {
        const std::uint32_t i = base + tid;
        const bool match = i < count && owner_scratch[i] == peer;
        const CandidateMeta candidate = i < count ? meta_scratch[i] : CandidateMeta{};
        scan[tid] = match ? 1U : 0U;
        __syncthreads();
        for (std::uint32_t offset = 1; offset < blockDim.x; offset <<= 1) {
            const std::uint32_t add = tid >= offset ? scan[tid - offset] : 0U;
            __syncthreads();
            scan[tid] += add;
            __syncthreads();
        }
        if (tid == blockDim.x - 1U) {
            tile_total = scan[tid];
        }
        __syncthreads();
        if (match) {
            const std::uint32_t out = running + scan[tid] - 1U;
            if (peer == static_cast<std::uint32_t>(local_rank)) {
                meta_scratch[out] = candidate;
            } else {
                stream3_store_remote(remote_send_buffer, send_offset[peer] + out, candidate, compact_wire);
            }
        }
        running += tile_total;
        __syncthreads();
    }
}

__device__ void stream3_owner_overflow(
    std::uint32_t required, std::uint32_t capacity,
    std::uint32_t* fatal_error_flag, std::uint64_t* fatal_error_trace) {
    if (blockIdx.x != 0 || threadIdx.x != 0 || *fatal_error_flag != 0U) return;
    for (std::uint32_t i = 0; i < STREAM_FATAL_TRACE_WORDS; ++i) fatal_error_trace[i] = 0;
    fatal_error_trace[FatalTraceCode] = STREAM_FATAL_STREAM3_OWNER_COUNT_OVERFLOW;
    fatal_error_trace[FatalTraceRawCount] = required;
    fatal_error_trace[FatalTraceAvailable] = capacity;
    *fatal_error_flag = STREAM_FATAL_STREAM3_OWNER_COUNT_OVERFLOW;
}

__global__ void stream3_owner_check_capacity_kernel(
    const std::uint32_t* count, std::uint32_t capacity,
    std::uint32_t* fatal_error_flag, std::uint64_t* fatal_error_trace) {
    if (*count > capacity)
        stream3_owner_overflow(*count, capacity, fatal_error_flag, fatal_error_trace);
}

struct OwnerTiles {
    const Hash128* keys;
    const std::uint32_t* count;
    std::uint32_t* routes;
    std::uint32_t* offsets;
    std::uint32_t capacity;
    std::uint32_t world;
    std::uint16_t rank;
    std::uint32_t* fatal;
    std::uint64_t* trace;
};

// No separate validation launch. On overflow only the reporting lane touches
// fatal; all CTAs write zero counts, including tiles beyond the valid prefix.
__device__ std::uint32_t stream3_owner_valid_count(const OwnerTiles& t) {
    const auto count = *t.count;
    if (count > t.capacity) {
        stream3_owner_overflow(count, t.capacity, t.fatal, t.trace);
        return 0;
    }
    return *t.fatal == 0U ? count : 0U;
}

// Two ranks need one bit per candidate and only one count per tile. A local
// position is its input index minus the number of preceding remote candidates.
__global__ void stream3_owner_binary_tiles_kernel(OwnerTiles t) {
    using Scan = cub::BlockScan<std::uint32_t, 256, cub::BLOCK_SCAN_WARP_SCANS>;
    __shared__ typename Scan::TempStorage storage;
    const auto count = stream3_owner_valid_count(t);
    const auto base = blockIdx.x * blockDim.x;
    if (base >= count) {
        if (threadIdx.x == 0) t.offsets[blockIdx.x] = 0;
        return;
    }
    const auto i = base + threadIdx.x;
    const std::uint32_t remote = i < count && owner_from_hash128_stream3_device(t.keys[i], 2U) != t.rank;
    std::uint32_t preceding, total;
    Scan(storage).ExclusiveSum(remote, preceding, total);
    if (threadIdx.x == 0) t.offsets[blockIdx.x] = total;
    if (i < count) t.routes[i] = (preceding << 1U) | remote;
}

// Each warp writes exactly one population per present owner. A peer lane
// converts its column into exclusive warp offsets in input order. The result
// is independent of CTA scheduling and never needs an atomic reservation.
template<unsigned Threads>
__global__ void stream3_owner_tiles_kernel(OwnerTiles t) {
    constexpr unsigned warps = Threads / 32U;
    extern __shared__ std::uint32_t warp_counts[];
    const auto count = stream3_owner_valid_count(t);
    const auto tid = threadIdx.x;
    const auto base = blockIdx.x * Threads;
    const auto cell = tid * gridDim.x + blockIdx.x;
    if (base >= count) {
        if (tid < t.world) t.offsets[cell] = 0;
        return;
    }
    const auto i = base + tid;
    const auto lane = tid & 31U;
    const bool valid = i < count;
    const unsigned owner = valid ? owner_from_hash128_stream3_device(t.keys[i], t.world) : 0U;
    const unsigned live = __ballot_sync(0xffffffffU, valid);
    unsigned group = live;
#if __CUDA_ARCH__ >= 700
    if (valid) group = __match_any_sync(live, owner);
#else
    for (unsigned bit = 1; bit < 256U; bit <<= 1U) {
        const auto mask = __ballot_sync(0xffffffffU, owner & bit);
        group &= (owner & bit) ? mask : ~mask;
    }
#endif
    for (unsigned j = tid; j < warps * t.world; j += Threads) warp_counts[j] = 0;
    __syncthreads();
    const auto slot = (tid >> 5U) * t.world + owner;
    const auto prior = __popc(group & ((1U << lane) - 1U));
    if (valid && prior == 0) warp_counts[slot] = __popc(group);
    __syncthreads();
    if (tid < t.world) {
        unsigned sum = 0;
#pragma unroll
        for (unsigned w = 0; w < warps; ++w) {
            const auto j = w * t.world + tid;
            const auto n = warp_counts[j];
            warp_counts[j] = sum;
            sum += n;
        }
        t.offsets[cell] = sum;
    }
    __syncthreads();
    if (valid) t.routes[i] = (owner << 16U) | (warp_counts[slot] + prior);
}

// Scanning [owner][tile] yields an absolute position in a stable permutation.
// Removing the local interval gives the wire layout; its own positions become
// zero-based indices in local_pending. Metadata is constructed only once.
template<bool Binary>
__global__ void stream3_owner_direct_scatter_kernel(
    OwnerTiles t, const std::uint64_t* values, const std::uint64_t* parent_base,
    CandidateMeta* local, std::uint32_t* local_count, CandidateMeta* remote,
    std::uint32_t* send_count, std::uint32_t* send_offset, std::uint32_t candidates_per_slot,
    bool compact_wire) {
    const auto count = *t.fatal == 0U ? *t.count : 0U;
    if (blockIdx.x != 0 && blockIdx.x * blockDim.x >= count) return;
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    const auto route = i < count ? t.routes[i] : 0U;
    unsigned owner, out;
    if constexpr (Binary) {
        const auto nonlocal = route & 1U;
        const auto preceding = t.offsets[blockIdx.x] + (route >> 1U);
        owner = t.rank ^ nonlocal;
        out = nonlocal ? preceding : i - preceding;
        if (i == (count ? count - 1U : 0U)) {
            const auto total = preceding + nonlocal;
            *local_count = count - total;
            send_count[t.rank] = 0;
            send_count[t.rank ^ 1U] = total;
            send_offset[0] = 0;
            send_offset[1] = t.rank == 0 ? 0U : total;
            send_offset[2] = total;
        }
    } else {
        const auto tiles = gridDim.x;
        const auto first = t.offsets[t.rank * tiles];
        const auto last = t.rank + 1U < t.world ? t.offsets[(t.rank + 1U) * tiles] : count;
        const auto nlocal = last - first;
        owner = route >> 16U;
        const auto absolute = t.offsets[owner * tiles + blockIdx.x] + (route & 0xffffU);
        out = absolute - (owner == t.rank ? first : (owner > t.rank ? nlocal : 0U));
        const auto peer = threadIdx.x;
        const bool report = blockIdx.x == 0 && peer < t.world;
        const auto begin = report ? t.offsets[peer * tiles] : 0U;
        const auto end = report && peer + 1U < t.world ? t.offsets[(peer + 1U) * tiles] : count;
        // For B < W there is one CTA and the scan borrows send_offset.
        if (tiles == 1U) __syncthreads();
        if (report) {
            send_count[peer] = peer == t.rank ? 0U : end - begin;
            send_offset[peer] = begin - (peer > t.rank ? nlocal : 0U);
            if (peer == t.rank) {
                *local_count = nlocal;
                send_offset[t.world] = count - nlocal;
            }
        }
    }
    if (i >= count) return;
    const auto value = values[i];
    const auto payload = static_cast<std::uint32_t>(value);
    const auto within = payload % candidates_per_slot;
    const auto parent = (parent_base ? parent_base[payload / candidates_per_slot] : 0ULL) +
                        within / static_cast<std::uint32_t>(MOVE_COUNT);
    const auto move = static_cast<std::uint8_t>(within % static_cast<std::uint32_t>(MOVE_COUNT));
    const CandidateMeta item{
        t.keys[i], parent, static_cast<std::uint32_t>(value >> 32U),
        pack_route_stream3_device(t.rank, static_cast<std::uint8_t>(owner), move)};
    if (owner == t.rank) local[out] = item;
    else stream3_store_remote(remote, out, item, compact_wire);
}

#if BEAM_EXPERIMENTAL_OWNER_RADIX
__global__ void stream3_owner_radix_fill_kernel(
    const Hash128* unique_key, const std::uint64_t* unique_val,
    const std::uint32_t* unique_count, const std::uint64_t* parent_base,
    std::uint32_t* owner_keys, CandidateMeta* metadata, std::uint16_t local_rank,
    std::uint32_t world_size, std::uint32_t b_micro, std::uint32_t capacity,
    const std::uint32_t* fatal_error_flag) {
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= capacity) return;
    const auto count = *fatal_error_flag == 0U ? *unique_count : 0U;
    if (i >= count) {
        owner_keys[i] = world_size; // Sentinel sorts after every valid owner.
        metadata[i] = CandidateMeta{};
        return;
    }
    const auto hash = unique_key[i];
    const auto value = unique_val[i];
    const auto payload_id = static_cast<std::uint32_t>(value);
    const auto candidates_per_slot = b_micro * static_cast<std::uint32_t>(MOVE_COUNT);
    const auto ring_slot = payload_id / candidates_per_slot;
    const auto local_i = payload_id % candidates_per_slot;
    const auto parent_idx = (parent_base == nullptr ? 0ULL : parent_base[ring_slot]) +
                            local_i / static_cast<std::uint32_t>(MOVE_COUNT);
    const auto move = static_cast<std::uint8_t>(local_i % static_cast<std::uint32_t>(MOVE_COUNT));
    const auto owner = owner_from_hash128_stream3_device(hash, world_size);
    owner_keys[i] = owner;
    metadata[i] = CandidateMeta{hash, parent_idx, static_cast<std::uint32_t>(value >> 32),
                                pack_route_stream3_device(local_rank, owner, move)};
}

__device__ std::uint32_t stream3_owner_lower_bound(const std::uint32_t* keys,
                                                    std::uint32_t count,
                                                    std::uint32_t owner) {
    std::uint32_t first = 0, last = count;
    while (first < last) {
        const auto middle = first + (last - first) / 2U;
        if (keys[middle] < owner) first = middle + 1U;
        else last = middle;
    }
    return first;
}

__global__ void stream3_owner_radix_counts_kernel(
    const std::uint32_t* keys, const std::uint32_t* unique_count,
    std::uint32_t* local_count, std::uint32_t* send_count,
    std::uint32_t local_rank, std::uint32_t world_size,
    const std::uint32_t* fatal_error_flag) {
    const auto peer = blockIdx.x * blockDim.x + threadIdx.x;
    if (peer >= world_size) return;
    if (*fatal_error_flag != 0U) {
        if (peer == local_rank) *local_count = 0;
        send_count[peer] = 0;
        return;
    }
    const auto count = *unique_count;
    const auto first = stream3_owner_lower_bound(keys, count, peer);
    const auto last = stream3_owner_lower_bound(keys, count, peer + 1U);
    if (peer == local_rank) {
        *local_count = last - first;
        send_count[peer] = 0;
    } else {
        send_count[peer] = last - first;
    }
}

__global__ void stream3_owner_radix_copy_kernel(
    const std::uint32_t* keys, const CandidateMeta* metadata,
    const std::uint32_t* unique_count, const std::uint32_t* local_count,
    const std::uint32_t* send_offset, CandidateMeta* local, CandidateMeta* remote,
    std::uint32_t local_rank, std::uint32_t world_size,
    const std::uint32_t* fatal_error_flag,
    bool compact_wire) {
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (*fatal_error_flag != 0U) return;
    const auto count = *unique_count;
    if (i >= count) return;
    const auto owner = keys[i];
    if (owner >= world_size) { asm("trap;"); return; }
    const auto local_start = send_offset[local_rank];
    const auto local_size = *local_count;
    if (owner == local_rank) local[i - local_start] = metadata[i];
    else stream3_store_remote(remote, i - (i >= local_start + local_size ? local_size : 0U),
                              metadata[i], compact_wire);
}
#endif

// Decode as part of the existing first partition pass. No additional
// allocation, no in-place expansion and no read of the unused receive tail.
__global__ void stream3_partition_fill_wire_kernel(
    const owner_wire::Record* input, const std::uint32_t* offsets,
    std::uint32_t* keys, CandidateMeta* values, std::uint32_t n,
    std::uint32_t shards, std::uint32_t world, std::uint32_t owner) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (i >= offsets[world]) {
        keys[i] = shards;
        values[i] = CandidateMeta{};
        return;
    }
    const unsigned source = owner_wire::source(offsets, i, world, owner);
    const auto item = owner_wire::unpack(input[i], source, owner);
    keys[i] = shard_from_hash128_stream3_device(item.hash, shards);
    values[i] = item;
}

__global__ void stream3_partition_fill_input_kernel(
    const CandidateMeta* input,
    const std::uint32_t* input_count,
    std::uint32_t* partition_key,
    CandidateMeta* partition_val,
    std::uint32_t max_candidates,
    std::uint32_t shard_count) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= max_candidates) {
        return;
    }
    const std::uint32_t count = *input_count;
    if (i < count) {
        const CandidateMeta candidate = input[i];
        partition_key[i] = shard_from_hash128_stream3_device(candidate.hash, shard_count);
        partition_val[i] = candidate;
    } else {
        partition_key[i] = shard_count;
        partition_val[i] = CandidateMeta{};
    }
}

__global__ void stream3_partition_fill_active_spill_kernel(
    const CandidateMeta* global_spill_buffer_a,
    const CandidateMeta* global_spill_buffer_b,
    const std::uint32_t* global_spill_count,
    const std::uint32_t* global_spill_active_index,
    std::uint32_t* partition_key,
    CandidateMeta* partition_val,
    std::uint32_t max_candidates,
    std::uint32_t shard_count) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= max_candidates) {
        return;
    }
    const std::uint32_t active = *global_spill_active_index & 1U;
    const CandidateMeta* input = active == 0U ? global_spill_buffer_a : global_spill_buffer_b;
    const std::uint32_t count = global_spill_count[active];
    if (i < count) {
        const CandidateMeta candidate = input[i];
        partition_key[i] = shard_from_hash128_stream3_device(candidate.hash, shard_count);
        partition_val[i] = candidate;
    } else {
        partition_key[i] = shard_count;
        partition_val[i] = CandidateMeta{};
    }
}

__global__ void stream3_prepare_partition_counts_kernel(
    const std::uint32_t* unique_shard,
    const std::uint32_t* unique_counts,
    const std::uint32_t* unique_count,
    const std::uint32_t* clean_count,
    const std::uint32_t* dirty_count,
    const std::uint32_t* processing_flag,
    std::uint32_t* shard_counts,
    std::uint32_t* shard_offsets,
    std::uint32_t* spill_counts,
    std::uint32_t* spill_offsets,
    std::uint32_t* global_spill_count,
    const std::uint32_t* global_spill_active_index,
    std::uint32_t* write_buffer_index,
    std::uint32_t shard_count,
    std::uint32_t shard_buffer_count,
    std::uint32_t shard_capacity_candidates,
    std::uint32_t stream4_batch_candidates,
    std::uint32_t global_spill_capacity,
    std::uint32_t append_to_active_spill,
    std::uint32_t* fatal_error_flag,
    std::uint64_t* fatal_error_trace) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    for (std::uint32_t shard = 0; shard < shard_count; ++shard) {
        shard_counts[shard] = 0;
        shard_offsets[shard] = 0;
        spill_counts[shard] = 0;
        spill_offsets[shard] = 0;
    }
    const std::uint32_t active = *global_spill_active_index & 1U;
    const std::uint32_t spill_index = append_to_active_spill != 0U ? active : (active ^ 1U);
    std::uint32_t source_running = 0;
    std::uint32_t spill_running = append_to_active_spill != 0U ? global_spill_count[active] : 0U;
    const std::uint32_t groups = *unique_count;
    const std::uint32_t shard_capacity = shard_capacity_candidates;
    for (std::uint32_t group = 0; group < groups; ++group) {
        const std::uint32_t shard = unique_shard[group];
        const std::uint32_t raw_count = unique_counts[group];
        if (shard >= shard_count) {
            continue;
        }
        const std::uint32_t logical_shard = shard;
        std::uint32_t selected_buffer = 0;
        std::uint32_t sibling_physical_shard = UINT32_MAX;
        std::uint32_t sibling_existing = 0;
        std::uint32_t sibling_available = 0;
        std::uint32_t sibling_clean = 0;
        std::uint32_t sibling_dirty = 0;
        std::uint32_t sibling_processing = 0;
        std::uint32_t physical_shard = shard;
        // Acquire S4's completed counts before computing the writable span.
        const auto bank_busy = [&](std::uint32_t bank) {
            cuda::atomic_ref<std::uint32_t, cuda::thread_scope_device> busy(
                const_cast<std::uint32_t&>(processing_flag[bank]));
            return busy.load(cuda::memory_order_acquire);
        };
        const auto free_space = [&](std::uint32_t bank, std::uint32_t& occupied) {
            if (bank_busy(bank)) {
                occupied = shard_capacity;
                return 0U;
            }
            occupied = clean_count[bank] + dirty_count[bank];
            return occupied < shard_capacity ? shard_capacity - occupied : 0U;
        };
        std::uint32_t existing = 0U;
        std::uint32_t available =
            shard_buffer_count == 1U ? free_space(physical_shard, existing) : 0U;
        if (shard_buffer_count > 1U && write_buffer_index != nullptr) {
            const std::uint32_t current_buffer = write_buffer_index[shard] % shard_buffer_count;
            std::uint32_t best_buffer = current_buffer;
            std::uint32_t best_physical_shard = shard * shard_buffer_count + current_buffer;
            std::uint32_t best_existing = 0U;
            std::uint32_t best_available = 0U;
            for (std::uint32_t step = 0; step < shard_buffer_count; ++step) {
                const std::uint32_t candidate_buffer = (current_buffer + step) % shard_buffer_count;
                const std::uint32_t candidate_physical_shard =
                    shard * shard_buffer_count + candidate_buffer;
                std::uint32_t candidate_existing = 0U;
                const std::uint32_t candidate_available =
                    free_space(candidate_physical_shard, candidate_existing);
                if (candidate_available >= raw_count) {
                    best_buffer = candidate_buffer;
                    best_physical_shard = candidate_physical_shard;
                    best_existing = candidate_existing;
                    best_available = candidate_available;
                    break;
                }
                if (step == 0U || candidate_available > best_available) {
                    best_buffer = candidate_buffer;
                    best_physical_shard = candidate_physical_shard;
                    best_existing = candidate_existing;
                    best_available = candidate_available;
                }
            }
            selected_buffer = best_buffer;
            for (std::uint32_t step = 0; step < shard_buffer_count; ++step) {
                const std::uint32_t candidate_buffer = (current_buffer + step) % shard_buffer_count;
                if (candidate_buffer == best_buffer) {
                    continue;
                }
                const std::uint32_t candidate_physical_shard =
                    shard * shard_buffer_count + candidate_buffer;
                const auto candidate_processing = bank_busy(candidate_physical_shard);
                const auto candidate_clean = candidate_processing ? 0U : clean_count[candidate_physical_shard];
                const auto candidate_dirty = candidate_processing ? 0U : dirty_count[candidate_physical_shard];
                const std::uint32_t candidate_existing = candidate_clean + candidate_dirty;
                const std::uint32_t candidate_available =
                    candidate_processing == 0U && candidate_existing < shard_capacity ?
                    shard_capacity - candidate_existing :
                    0U;
                if (sibling_physical_shard == UINT32_MAX || candidate_available > sibling_available) {
                    sibling_physical_shard = candidate_physical_shard;
                    sibling_existing = candidate_existing;
                    sibling_available = candidate_available;
                    sibling_clean = candidate_clean;
                    sibling_dirty = candidate_dirty;
                    sibling_processing = candidate_processing;
                }
            }
            write_buffer_index[shard] = best_buffer;
            physical_shard = best_physical_shard;
            existing = best_existing;
            available = best_available;
        }
        shard_offsets[shard] = source_running;
        const std::uint32_t write_count = raw_count < available ? raw_count : available;
        shard_counts[shard] = write_count;
        const std::uint32_t spill_count = raw_count - write_count;
        spill_counts[shard] = spill_count;
        spill_offsets[shard] = spill_running;
        const std::uint64_t spill_end =
            static_cast<std::uint64_t>(spill_running) + static_cast<std::uint64_t>(spill_count);
        const bool double_buffer_overflow = shard_buffer_count > 1U && spill_count != 0U;
        const bool spill_overflow = shard_buffer_count <= 1U && spill_count != 0U && spill_end > global_spill_capacity;
        if (fatal_error_flag != nullptr && fatal_error_trace != nullptr &&
            (double_buffer_overflow || spill_overflow) && *fatal_error_flag == 0U) {
            const std::uint32_t code =
                double_buffer_overflow ? STREAM_FATAL_STREAM3_DOUBLE_BUFFER_OVERFLOW :
                STREAM_FATAL_STREAM3_SPILL_OVERFLOW;
            *fatal_error_flag = code;
            fatal_error_trace[FatalTraceCode] = code;
            fatal_error_trace[FatalTraceShard] = physical_shard;
            fatal_error_trace[FatalTraceGroup] = group;
            fatal_error_trace[FatalTraceExisting] = existing;
            fatal_error_trace[FatalTraceAvailable] = available;
            fatal_error_trace[FatalTraceRawCount] = raw_count;
            fatal_error_trace[FatalTraceWriteCount] = write_count;
            fatal_error_trace[FatalTraceSpillCount] = spill_count;
            fatal_error_trace[FatalTraceSpillOffset] = spill_running;
            fatal_error_trace[FatalTraceSpillEnd] = spill_end;
            fatal_error_trace[FatalTraceSpillCapacity] = global_spill_capacity;
            const auto busy = bank_busy(physical_shard);
            fatal_error_trace[FatalTraceCleanCount] = busy ? 0U : clean_count[physical_shard];
            fatal_error_trace[FatalTraceDirtyCount] = busy ? 0U : dirty_count[physical_shard];
            fatal_error_trace[FatalTraceProcessingFlag] = busy;
            fatal_error_trace[FatalTraceShardCapacity] = shard_capacity;
            fatal_error_trace[FatalTraceStream4Batch] = stream4_batch_candidates;
            fatal_error_trace[FatalTraceAppendToActiveSpill] = append_to_active_spill;
            fatal_error_trace[FatalTraceLogicalShard] = logical_shard;
            fatal_error_trace[FatalTraceSelectedBuffer] = selected_buffer;
            fatal_error_trace[FatalTraceSiblingShard] = sibling_physical_shard;
            fatal_error_trace[FatalTraceSiblingExisting] = sibling_existing;
            fatal_error_trace[FatalTraceSiblingAvailable] = sibling_available;
            fatal_error_trace[FatalTraceSiblingCleanCount] = sibling_clean;
            fatal_error_trace[FatalTraceSiblingDirtyCount] = sibling_dirty;
            fatal_error_trace[FatalTraceSiblingProcessingFlag] = sibling_processing;
            fatal_error_trace[FatalTraceShardBufferCount] = shard_buffer_count;
        }
        spill_running = spill_end > static_cast<std::uint64_t>(UINT32_MAX) ? UINT32_MAX : static_cast<std::uint32_t>(spill_end);
        source_running += raw_count;
    }
    if (shard_buffer_count <= 1U) {
        global_spill_count[spill_index] = spill_running < global_spill_capacity ? spill_running : global_spill_capacity;
    }
}

__global__ void stream3_partition_scatter_kernel(
    const CandidateMeta* partition_val_sorted,
    const std::uint32_t* unique_shard,
    const std::uint32_t* unique_counts,
    const std::uint32_t* unique_count,
    CandidateMeta* survivor_shard,
    const std::uint32_t* clean_count,
    std::uint32_t* dirty_count,
    CandidateMeta* global_spill_buffer_a,
    CandidateMeta* global_spill_buffer_b,
    const std::uint32_t* global_spill_active_index,
    const std::uint32_t* write_buffer_index,
    const std::uint32_t* shard_counts,
    const std::uint32_t* shard_offsets,
    const std::uint32_t* spill_offsets,
    std::uint32_t shard_count,
    std::uint32_t shard_buffer_count,
    std::uint32_t shard_capacity_candidates,
    std::uint32_t stream4_batch_candidates,
    std::uint32_t global_spill_capacity,
    std::uint32_t append_to_active_spill,
    const std::uint32_t* fatal_error_flag) {
    const std::uint32_t group = blockIdx.x;
    const std::uint32_t groups = *unique_count;
    if (fatal_error_flag != nullptr && *fatal_error_flag != 0U) {
        return;
    }
    if (group >= groups) {
        return;
    }
    const std::uint32_t shard = unique_shard[group];
    if (shard >= shard_count) {
        return;
    }
    const std::uint32_t buffer = shard_buffer_count <= 1U ? 0U :
        (write_buffer_index[shard] % shard_buffer_count);
    const std::uint32_t physical_shard = shard * shard_buffer_count + buffer;
    const std::uint32_t raw_count = unique_counts[group];
    const std::uint32_t source_base = shard_offsets[shard];
    const std::uint32_t write_limit = shard_counts[shard];
    const std::uint32_t shard_capacity = shard_capacity_candidates;
    const std::uint32_t dirty_base = write_limit == 0U ? 0U :
        clean_count[physical_shard] + dirty_count[physical_shard];
    const std::uint32_t spill_base = spill_offsets[shard];
    const std::uint32_t active = *global_spill_active_index & 1U;
    CandidateMeta* global_spill_buffer =
        append_to_active_spill != 0U ?
        (active == 0U ? global_spill_buffer_a : global_spill_buffer_b) :
        (active == 0U ? global_spill_buffer_b : global_spill_buffer_a);
    for (std::uint32_t local = threadIdx.x; local < raw_count; local += blockDim.x) {
        const CandidateMeta candidate = partition_val_sorted[source_base + local];
        if (local < write_limit) {
            survivor_shard[static_cast<std::uint64_t>(physical_shard) * shard_capacity + dirty_base + local] = candidate;
        } else {
            const std::uint32_t spill_idx = spill_base + local - write_limit;
            if (shard_buffer_count <= 1U && spill_idx < global_spill_capacity) {
                global_spill_buffer[spill_idx] = candidate;
            }
        }
    }
    // One CTA per reduced shard. Do not advance the shared base while another
    // warp can still read it, or touch a busy bank when the group only spills.
    __syncthreads();
    if (threadIdx.x == 0 && write_limit != 0U) {
        dirty_count[physical_shard] += write_limit;
    }
}

__global__ void stream3_finalize_drain_counts_kernel(
    std::uint32_t* global_spill_count,
    std::uint32_t* global_spill_active_index) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    const std::uint32_t read = *global_spill_active_index & 1U;
    const std::uint32_t write = read ^ 1U;
    global_spill_count[read] = 0;
    *global_spill_active_index = write;
}

__global__ void stream3_build_ready_shard_queue_kernel(
    const std::uint32_t* clean_count,
    const std::uint32_t* dirty_count,
    std::uint32_t* processing_flag,
    std::uint32_t* write_buffer_index,
    std::uint32_t* ready_flag,
    std::uint32_t* ready_shard_list,
    std::uint32_t* ready_count,
    std::uint32_t shard_count,
    std::uint32_t shard_buffer_count,
    std::uint32_t shard_capacity_candidates,
    std::uint32_t stream3_batch_candidates,
    std::uint32_t stream4_trigger_candidates,
    std::uint32_t force_dirty_flush,
    std::uint32_t force_clean_flush,
    std::uint64_t receive_reserve) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    std::uint32_t out = 0;
    const std::uint32_t shard_capacity = shard_capacity_candidates;
    const std::uint32_t storage_shard_count = shard_count * shard_buffer_count;
    // A mean cannot bound a skewed submission.
    const auto pending = static_cast<std::uint64_t>(stream3_batch_candidates) + receive_reserve;
    const auto clean_ready_threshold = pending < shard_capacity
        ? shard_capacity - static_cast<std::uint32_t>(pending) : 0U;
    for (std::uint32_t shard = 0; shard < storage_shard_count; ++shard) {
        ready_flag[shard] = 0;
    }
    for (std::uint32_t logical_shard = 0; logical_shard < shard_count; ++logical_shard) {
        const std::uint32_t base = logical_shard * shard_buffer_count;
        bool logical_processing = false;
        for (std::uint32_t buffer = 0; buffer < shard_buffer_count; ++buffer) {
            // S4 releases this flag after publishing the new counters.
            // Only this serialized queue claims a bank for the next S4 job.
            cuda::atomic_ref<std::uint32_t, cuda::thread_scope_device> busy(processing_flag[base + buffer]);
            if (busy.load(cuda::memory_order_acquire)) {
                logical_processing = true;
                break;
            }
        }
        if (logical_processing) {
            continue;
        }
        const std::uint32_t current_buffer =
            shard_buffer_count <= 1U || write_buffer_index == nullptr ?
            0U :
            write_buffer_index[logical_shard] % shard_buffer_count;
        std::uint32_t selected_shard = UINT32_MAX;
        std::uint32_t selected_buffer = 0;
        std::uint32_t selected_sibling_available = 0;
        std::uint32_t selected_total = 0;
        bool selected_dirty_ready = false;
        for (std::uint32_t step = 0; step < shard_buffer_count; ++step) {
            const std::uint32_t buffer = (current_buffer + step) % shard_buffer_count;
            const std::uint32_t shard = base + buffer;
            const std::uint32_t clean = clean_count[shard];
            const std::uint32_t dirty = dirty_count[shard];
            const std::uint32_t total = clean + dirty;
            const bool near_capacity = total > clean_ready_threshold;
            const bool dirty_ready =
                dirty != 0U &&
                (force_dirty_flush != 0U || dirty >= stream4_trigger_candidates || near_capacity);
            const bool clean_ready =
                dirty == 0U && clean != 0U && (force_clean_flush != 0U || (shard_buffer_count == 1U && near_capacity));
            if (!dirty_ready && !clean_ready) {
                continue;
            }
            std::uint32_t sibling_available = 0;
            for (std::uint32_t sibling_buffer = 0; sibling_buffer < shard_buffer_count; ++sibling_buffer) {
                if (sibling_buffer == buffer) {
                    continue;
                }
                const std::uint32_t sibling_shard = base + sibling_buffer;
                const std::uint32_t sibling_total =
                    clean_count[sibling_shard] + dirty_count[sibling_shard];
                if (sibling_total < shard_capacity) {
                    const std::uint32_t available = shard_capacity - sibling_total;
                    sibling_available = available > sibling_available ? available : sibling_available;
                }
            }
            // Do not transfer the only receive-capable bank to Stream4.
            // This is a credit/ownership decision, not a wait in the receive path.
            if (!force_dirty_flush && !force_clean_flush &&
                shard_buffer_count > 1U && sibling_available < receive_reserve) {
                continue;
            }
            const bool better_candidate =
                selected_shard == UINT32_MAX ||
                (dirty_ready && !selected_dirty_ready) ||
                (dirty_ready == selected_dirty_ready && sibling_available > selected_sibling_available) ||
                (dirty_ready == selected_dirty_ready &&
                 sibling_available == selected_sibling_available &&
                 buffer != current_buffer &&
                 selected_buffer == current_buffer) ||
                (dirty_ready == selected_dirty_ready &&
                 sibling_available == selected_sibling_available &&
                 buffer == current_buffer &&
                 selected_buffer != current_buffer &&
                 selected_total >= shard_capacity);
            if (better_candidate) {
                selected_shard = shard;
                selected_buffer = buffer;
                selected_sibling_available = sibling_available;
                selected_total = total;
                selected_dirty_ready = dirty_ready;
            }
        }
        if (selected_shard != UINT32_MAX) {
            cuda::atomic_ref<std::uint32_t, cuda::thread_scope_device> selected(processing_flag[selected_shard]);
            selected.store(1U, cuda::memory_order_release);
            ready_flag[selected_shard] = 1;
            ready_shard_list[out] = selected_shard;
            ++out;
            if (shard_buffer_count > 1U && write_buffer_index != nullptr) {
                std::uint32_t best_write_buffer = UINT32_MAX;
                std::uint32_t best_write_available = 0;
                for (std::uint32_t buffer = 0; buffer < shard_buffer_count; ++buffer) {
                    if (buffer == selected_buffer) {
                        continue;
                    }
                    const std::uint32_t shard = base + buffer;
                    const std::uint32_t total = clean_count[shard] + dirty_count[shard];
                    if (total < shard_capacity) {
                        const std::uint32_t available = shard_capacity - total;
                        if (best_write_buffer == UINT32_MAX ||
                            available > best_write_available ||
                            (available == best_write_available && buffer == current_buffer)) {
                            best_write_buffer = buffer;
                            best_write_available = available;
                        }
                    }
                }
                if (best_write_buffer != UINT32_MAX) {
                    write_buffer_index[logical_shard] = best_write_buffer;
                }
            }
        }
    }
    *ready_count = out;
}

} // namespace

std::uint64_t stream3_mark_resident_candidates() {
    int device = 0, sms = 0, blocks = 0;
    check_cub(cudaGetDevice(&device), "get Stream3 device");
    check_cub(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device),
              "get Stream3 SM count");
    check_cub(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                  &blocks, stream3_mark_counts_kernel, stream3_mark_threads, 0),
              "get occupancy of compiled Stream3 threshold kernel");
    if (blocks <= 0 || sms <= 0) throw std::runtime_error("no resident Stream3 mark blocks");
    return static_cast<std::uint64_t>(sms) * blocks * stream3_mark_threads;
}

void stream3_pack_threshold_cuda(
    const std::uint32_t* score_ring,
    const Hash128* hash_ring,
    const std::uint64_t*,
    const std::uint32_t* count,
    Hash128* compact_key,
    std::uint64_t* compact_val,
    Hash128* reduce_key_scratch,
    std::uint64_t* reduce_val_scratch,
    Hash128* unique_key,
    std::uint64_t* unique_val,
    std::uint32_t* keep_flags,
    std::uint32_t* block_counts,
    std::uint32_t* block_offsets,
    std::uint32_t* unique_count,
    void* cub_temp_storage,
    std::size_t cub_temp_storage_bytes,
    std::uint32_t current_threshold,
    std::uint32_t b_micro,
    std::uint32_t stream3_batch_candidates,
    cudaStream_t stream,
    std::uint32_t* debug_threshold_pass_count_by_ring,
    std::uint32_t* debug_unique_count_by_ring,
    std::uint32_t debug_ring) {
    NvtxRange range("Stream3_threshold_compact_cub_sort_reduce_launch");
    if (cub_temp_storage == nullptr || cub_temp_storage_bytes == 0) {
        throw std::invalid_argument("stream3 CUB fixed temp storage is required");
    }
    const std::uint32_t block_size = stream3_mark_threads;
    const std::uint32_t block_count = (stream3_batch_candidates + block_size - 1U) / block_size;
    const dim3 block(block_size);
    const dim3 grid(block_count);
    stream3_mark_counts_kernel<<<grid, block, 0, stream>>>(
        score_ring,
        count,
        keep_flags,
        block_counts,
        nullptr,
        nullptr,
        current_threshold,
        b_micro,
        stream3_batch_candidates);
    stream3_scan_block_counts(
        block_counts,
        block_offsets,
        unique_count,
        block_count,
        cub_temp_storage,
        cub_temp_storage_bytes,
        stream);
#if BEAM_DEBUG_DEPTH_FLOW_TRACE
    stream3_debug_store_count_kernel<<<1, 1, 0, stream>>>(
        unique_count,
        debug_threshold_pass_count_by_ring,
        debug_ring);
#else
    (void)debug_threshold_pass_count_by_ring;
#endif
    stream3_compact_kernel<<<grid, block, 0, stream>>>(
        score_ring,
        hash_ring,
        keep_flags,
        block_offsets,
        compact_key,
        compact_val,
        stream3_batch_candidates);
    stream3_fill_sort_tail_kernel<<<grid, block, 0, stream>>>(
        compact_key,
        compact_val,
        unique_count,
        stream3_batch_candidates);
    const HashSortBuffers<std::uint64_t> hash_buffers{
        compact_key, reduce_key_scratch, compact_val, reduce_val_scratch};
    const auto hash_views = hash_reduction_views(hash_buffers);
    std::size_t sort_temp_bytes = cub_temp_storage_bytes;
    check_cub(hash_sort_pairs(cub_temp_storage, sort_temp_bytes, hash_buffers,
                              stream3_batch_candidates, Stream3HashLess{}, stream),
              "CUB hash sort stream3");
    std::size_t reduce_temp_bytes = cub_temp_storage_bytes;
    check_cub(
        cub::DeviceReduce::ReduceByKey(
            cub_temp_storage,
            reduce_temp_bytes,
            hash_views.sorted_keys,
            hash_views.reduced_keys,
            hash_views.sorted_values,
            hash_views.reduced_values,
            unique_count,
            Stream3MinValue{},
            stream3_batch_candidates,
            stream),
        "cub::DeviceReduce::ReduceByKey stream3");
    stream3_mark_valid_unique_counts_kernel<<<grid, block, 0, stream>>>(
        hash_views.reduced_values,
        keep_flags,
        block_counts,
        unique_count,
        stream3_batch_candidates);
    stream3_scan_block_counts(
        block_counts,
        block_offsets,
        unique_count,
        block_count,
        cub_temp_storage,
        cub_temp_storage_bytes,
        stream);
#if BEAM_DEBUG_DEPTH_FLOW_TRACE
    stream3_debug_store_count_kernel<<<1, 1, 0, stream>>>(
        unique_count,
        debug_unique_count_by_ring,
        debug_ring);
#else
    (void)debug_unique_count_by_ring;
    (void)debug_ring;
#endif
    stream3_compact_valid_unique_kernel<<<grid, block, 0, stream>>>(
        hash_views.reduced_keys,
        hash_views.reduced_values,
        keep_flags,
        block_offsets,
        unique_key,
        unique_val,
        stream3_batch_candidates);
}

void stream3_pack_threshold_device_threshold_cuda(
    const std::uint32_t* score_ring,
    const Hash128* hash_ring,
    const std::uint64_t* parent_base,
    const std::uint32_t* count,
    Hash128* compact_key,
    std::uint64_t* compact_val,
    Hash128* reduce_key_scratch,
    std::uint64_t* reduce_val_scratch,
    Hash128* unique_key,
    std::uint64_t* unique_val,
    std::uint32_t* keep_flags,
    std::uint32_t* block_counts,
    std::uint32_t* block_offsets,
    std::uint32_t* unique_count,
    void* cub_temp_storage,
    std::size_t cub_temp_storage_bytes,
    const std::uint32_t* current_threshold,
    const std::uint32_t* current_threshold_active_index,
    std::uint32_t b_micro,
    std::uint32_t stream3_batch_candidates,
    cudaStream_t stream,
    std::uint32_t* debug_threshold_pass_count_by_ring,
    std::uint32_t* debug_unique_count_by_ring,
    std::uint32_t debug_ring) {
    NvtxRange range("Stream3_threshold_compact_cub_sort_reduce_device_threshold_launch");
    if (cub_temp_storage == nullptr || cub_temp_storage_bytes == 0) {
        throw std::invalid_argument("stream3 CUB fixed temp storage is required");
    }
    const std::uint32_t block_size = stream3_mark_threads;
    const std::uint32_t block_count = (stream3_batch_candidates + block_size - 1U) / block_size;
    const dim3 block(block_size);
    const dim3 grid(block_count);
    stream3_mark_counts_kernel<<<grid, block, 0, stream>>>(
        score_ring,
        count,
        keep_flags,
        block_counts,
        current_threshold,
        current_threshold_active_index,
        UINT32_THRESHOLD_MAX,
        b_micro,
        stream3_batch_candidates);
    stream3_scan_block_counts(
        block_counts,
        block_offsets,
        unique_count,
        block_count,
        cub_temp_storage,
        cub_temp_storage_bytes,
        stream);
#if BEAM_DEBUG_DEPTH_FLOW_TRACE
    stream3_debug_store_count_kernel<<<1, 1, 0, stream>>>(
        unique_count,
        debug_threshold_pass_count_by_ring,
        debug_ring);
#else
    (void)debug_threshold_pass_count_by_ring;
#endif
    stream3_compact_kernel<<<grid, block, 0, stream>>>(
        score_ring,
        hash_ring,
        keep_flags,
        block_offsets,
        compact_key,
        compact_val,
        stream3_batch_candidates);
    stream3_fill_sort_tail_kernel<<<grid, block, 0, stream>>>(
        compact_key,
        compact_val,
        unique_count,
        stream3_batch_candidates);
    const HashSortBuffers<std::uint64_t> hash_buffers{
        compact_key, reduce_key_scratch, compact_val, reduce_val_scratch};
    const auto hash_views = hash_reduction_views(hash_buffers);
    std::size_t sort_temp_bytes = cub_temp_storage_bytes;
    check_cub(hash_sort_pairs(cub_temp_storage, sort_temp_bytes, hash_buffers,
                              stream3_batch_candidates, Stream3HashLess{}, stream),
              "CUB hash sort stream3");
    std::size_t reduce_temp_bytes = cub_temp_storage_bytes;
    check_cub(
        cub::DeviceReduce::ReduceByKey(
            cub_temp_storage,
            reduce_temp_bytes,
            hash_views.sorted_keys,
            hash_views.reduced_keys,
            hash_views.sorted_values,
            hash_views.reduced_values,
            unique_count,
            Stream3MinValue{},
            stream3_batch_candidates,
            stream),
        "cub::DeviceReduce::ReduceByKey stream3");
    stream3_mark_valid_unique_counts_kernel<<<grid, block, 0, stream>>>(
        hash_views.reduced_values,
        keep_flags,
        block_counts,
        unique_count,
        stream3_batch_candidates);
    stream3_scan_block_counts(
        block_counts,
        block_offsets,
        unique_count,
        block_count,
        cub_temp_storage,
        cub_temp_storage_bytes,
        stream);
#if BEAM_DEBUG_DEPTH_FLOW_TRACE
    stream3_debug_store_count_kernel<<<1, 1, 0, stream>>>(
        unique_count,
        debug_unique_count_by_ring,
        debug_ring);
#else
    (void)debug_unique_count_by_ring;
    (void)debug_ring;
#endif
    stream3_compact_valid_unique_kernel<<<grid, block, 0, stream>>>(
        hash_views.reduced_keys,
        hash_views.reduced_values,
        keep_flags,
        block_offsets,
        unique_key,
        unique_val,
        stream3_batch_candidates);
    (void)parent_base;
}

void stream3_accumulate_score_hist_cuda(
    const std::uint32_t* score_ring,
    const std::uint32_t* count,
    std::uint32_t* score_key_a,
    std::uint32_t* score_key_b,
    std::uint64_t* score_count_a,
    std::uint64_t* score_count_b,
    std::uint32_t* score_unique_count,
    std::uint64_t* score_hist,
    void* cub_temp_storage,
    std::size_t cub_temp_storage_bytes,
    std::uint32_t b_micro,
    std::uint32_t stream3_batch_candidates,
    cudaStream_t stream) {
    if (score_hist == nullptr) {
        return;
    }
    if (cub_temp_storage == nullptr || cub_temp_storage_bytes == 0) {
        throw std::invalid_argument("stream3 score hist CUB fixed temp storage is required");
    }
    const std::uint32_t block_size = 256;
    const dim3 block(block_size);
    const dim3 grid((stream3_batch_candidates + block_size - 1U) / block_size);
    stream3_score_hist_fill_input_kernel<<<grid, block, 0, stream>>>(
        score_ring,
        count,
        score_key_a,
        score_count_a,
        b_micro,
        stream3_batch_candidates);
    std::size_t sort_temp_bytes = cub_temp_storage_bytes;
    check_cub(
        cub::DeviceRadixSort::SortPairs(
            cub_temp_storage,
            sort_temp_bytes,
            score_key_a,
            score_key_b,
            score_count_a,
            score_count_b,
            static_cast<int>(stream3_batch_candidates),
            0,
            detail::SCORE_HISTOGRAM_SORT_END_BIT,
            stream),
        "cub::DeviceRadixSort::SortPairs stream3 score hist");
    std::size_t reduce_temp_bytes = cub_temp_storage_bytes;
    check_cub(
        cub::DeviceReduce::ReduceByKey(
            cub_temp_storage,
            reduce_temp_bytes,
            score_key_b,
            score_key_a,
            score_count_b,
            score_count_a,
            score_unique_count,
            Stream3ScoreCountSum{},
            static_cast<int>(stream3_batch_candidates),
            stream),
        "cub::DeviceReduce::ReduceByKey stream3 score hist");
    stream3_score_hist_accumulate_kernel<<<grid, block, 0, stream>>>(
        score_key_a,
        score_count_a,
        score_unique_count,
        score_hist,
        stream3_batch_candidates);
}

void stream3_restore_owner_split_cuda(
    const Hash128* unique_key,
    const std::uint64_t* unique_val,
    const std::uint32_t* unique_count,
    const std::uint64_t* parent_base,
    CandidateMeta* local_pending_buffer,
    std::uint32_t* local_pending_count,
    CandidateMeta* remote_send_buffer,
    std::uint32_t* send_count,
    std::uint32_t* send_offset,
    std::uint32_t* owner_scratch,
    std::uint16_t local_rank,
    std::uint32_t world_size,
    std::uint32_t b_micro,
    std::uint32_t max_candidates,
    cudaStream_t stream,
    bool compact_wire) {
    NvtxRange range("Stream3_restore_owner_split_launch");
    const std::uint32_t block_size = 256;
    const dim3 block(block_size);
    const dim3 grid((max_candidates + block_size - 1U) / block_size);
    if (world_size == 1U) {
        stream3_restore_single_owner_kernel<<<grid, block, 0, stream>>>(
            unique_key,
            unique_val,
            unique_count,
            parent_base,
            local_pending_buffer,
            local_pending_count,
            send_count,
            send_offset,
            local_rank,
            b_micro,
            nullptr);
        return;
    }
    stream3_restore_owner_split_kernel<<<grid, block, 0, stream>>>(
        unique_key,
        unique_val,
        unique_count,
        parent_base,
        local_pending_buffer,
        owner_scratch,
        local_rank,
        world_size,
        b_micro);
    stream3_count_owner_kernel<<<world_size, block, 0, stream>>>(
        owner_scratch,
        unique_count,
        local_pending_count,
        send_count,
        local_rank,
        world_size);
    stream3_scan_send_counts_kernel<<<1, 1, 0, stream>>>(send_count, send_offset, world_size);
    // Remote readers must finish before local in-place compaction overwrites scratch.
    // Same-stream kernel ordering supplies this dependency without host/device sync
    // or another CandidateMeta arena. The local pass has one block; its tile loads
    // precede writes, and compacted output never overwrites a future input tile.
    stream3_scatter_owner_kernel<<<world_size, block, 0, stream>>>(
        local_pending_buffer,
        owner_scratch,
        unique_count,
        remote_send_buffer,
        send_offset,
        local_rank,
        false, compact_wire);
    stream3_scatter_owner_kernel<<<1, block, 0, stream>>>(
        local_pending_buffer,
        owner_scratch,
        unique_count,
        remote_send_buffer,
        send_offset,
        local_rank,
        true, compact_wire);
}

void stream3_restore_owner_tiled_cuda(
    const Hash128* unique_key, const std::uint64_t* unique_val,
    const std::uint32_t* unique_count, const std::uint64_t* parent_base,
    CandidateMeta* local_pending_buffer, std::uint32_t* local_pending_count,
    CandidateMeta* remote_send_buffer, std::uint32_t* send_count, std::uint32_t* send_offset,
    std::uint32_t* owner_scratch, std::uint32_t* tile_offsets,
    std::uint16_t local_rank, std::uint32_t world_size, std::uint32_t b_micro,
    std::uint32_t max_candidates, cudaStream_t stream,
    void* cub_temp_storage, std::size_t cub_temp_storage_bytes,
    std::uint32_t* fatal_error_flag, std::uint64_t* fatal_error_trace,
    bool compact_wire) {
    NvtxRange range("Stream3_restore_owner_tiled_launch");
    if (!world_size || world_size > 256U || local_rank >= world_size || !b_micro ||
        b_micro > UINT32_MAX / MOVE_COUNT || !max_candidates ||
        max_candidates > static_cast<std::uint32_t>(INT_MAX))
        throw std::invalid_argument("stream3 owner tiled geometry is outside supported bounds");
    if (!unique_key || !unique_val || !unique_count || !local_pending_buffer ||
        !local_pending_count || !send_count || !send_offset || !fatal_error_flag || !fatal_error_trace)
        throw std::invalid_argument("stream3 owner tiled requires input, count and fatal-trace buffers");
    const auto threads = stream3_owner_tile_size(world_size);
    const auto tiles = 1U + (max_candidates - 1U) / threads;
    if (world_size == 1U) {
        stream3_owner_check_capacity_kernel<<<1, 1, 0, stream>>>(
            unique_count, max_candidates, fatal_error_flag, fatal_error_trace);
        stream3_restore_single_owner_kernel<<<tiles, threads, 0, stream>>>(unique_key, unique_val,
            unique_count, parent_base, local_pending_buffer, local_pending_count,
            send_count, send_offset, local_rank, b_micro, fatal_error_flag);
        return;
    }
    if (!remote_send_buffer || !owner_scratch || !tile_offsets || !cub_temp_storage)
        throw std::invalid_argument("stream3 owner tiled requires disjoint fixed workspace");
    const auto items = stream3_owner_tiled_scan_items(max_candidates, world_size);
    auto* offsets = items > max_candidates ? send_offset : tile_offsets;
    const OwnerTiles t{unique_key, unique_count, owner_scratch, offsets,
                       max_candidates, world_size, local_rank, fatal_error_flag, fatal_error_trace};
    const auto shared_bytes = (threads / 32U) * world_size * sizeof(std::uint32_t);
    if (world_size == 2U)
        stream3_owner_binary_tiles_kernel<<<tiles, 256, 0, stream>>>(t);
    else if (threads == 256U)
        stream3_owner_tiles_kernel<256><<<tiles, 256, shared_bytes, stream>>>(t);
    else
        stream3_owner_tiles_kernel<512><<<tiles, 512, shared_bytes, stream>>>(t);
    check_cub(cub::DeviceScan::ExclusiveSum(cub_temp_storage, cub_temp_storage_bytes,
                  offsets, offsets, static_cast<int>(items), stream),
              "cub::DeviceScan::ExclusiveSum stream3 owner tiles");
    const auto per_slot = b_micro * static_cast<std::uint32_t>(MOVE_COUNT);
    if (world_size == 2U)
        stream3_owner_direct_scatter_kernel<true><<<tiles, threads, 0, stream>>>(
            t, unique_val, parent_base, local_pending_buffer, local_pending_count,
            remote_send_buffer, send_count, send_offset, per_slot, compact_wire);
    else
        stream3_owner_direct_scatter_kernel<false><<<tiles, threads, 0, stream>>>(
            t, unique_val, parent_base, local_pending_buffer, local_pending_count,
            remote_send_buffer, send_count, send_offset, per_slot, compact_wire);
}

#if BEAM_EXPERIMENTAL_OWNER_RADIX
void stream3_restore_owner_radix_cuda(
    const Hash128* unique_key, const std::uint64_t* unique_val,
    const std::uint32_t* unique_count, const std::uint64_t* parent_base,
    CandidateMeta* local_pending_buffer, std::uint32_t* local_pending_count,
    CandidateMeta* remote_send_buffer, std::uint32_t* send_count, std::uint32_t* send_offset,
    std::uint32_t* owner_key_a, std::uint32_t* owner_key_b,
    CandidateMeta* owner_val_a, CandidateMeta* owner_val_b,
    void* cub_temp_storage, std::size_t cub_temp_storage_bytes,
    std::uint16_t local_rank, std::uint32_t world_size, std::uint32_t b_micro,
    std::uint32_t max_candidates, cudaStream_t stream,
    std::uint32_t* fatal_error_flag, std::uint64_t* fatal_error_trace,
    bool compact_wire) {
    NvtxRange range("Stream3_restore_owner_radix_launch");
    if (!world_size || world_size > 256U || local_rank >= world_size || !b_micro ||
        !max_candidates || max_candidates > static_cast<std::uint32_t>(INT_MAX))
        throw std::invalid_argument("stream3 owner radix geometry is outside supported bounds");
    if (!unique_key || !unique_val || !unique_count || !local_pending_buffer ||
        !local_pending_count || !send_count || !send_offset || !fatal_error_flag || !fatal_error_trace)
        throw std::invalid_argument("stream3 owner radix requires input, count and fatal-trace buffers");
    if (world_size == 1U) {
        const auto blocks = max_candidates / 256U + (max_candidates % 256U != 0U);
        stream3_owner_check_capacity_kernel<<<1, 1, 0, stream>>>(
            unique_count, max_candidates, fatal_error_flag, fatal_error_trace);
        stream3_restore_single_owner_kernel<<<blocks, 256, 0, stream>>>(unique_key, unique_val,
            unique_count, parent_base, local_pending_buffer, local_pending_count,
            send_count, send_offset, local_rank, b_micro, fatal_error_flag);
        return;
    }
    if (!remote_send_buffer || !owner_key_a || !owner_key_b || !owner_val_a || !owner_val_b ||
        !cub_temp_storage)
        throw std::invalid_argument("stream3 owner radix requires disjoint fixed workspace");
    unsigned bits = 0;
    for (auto value = world_size; value; value >>= 1U) ++bits;
    std::size_t required = 0;
    const auto query = cub::DeviceRadixSort::SortPairs(nullptr, required,
        owner_key_a, owner_key_b, owner_val_a, owner_val_b,
        static_cast<int>(max_candidates), 0, static_cast<int>(bits), stream);
    if (query != cudaSuccess)
        throw std::runtime_error(std::string("CUB stream3 owner radix scratch query: ") + cudaGetErrorString(query));
    if (cub_temp_storage_bytes < required)
        throw std::runtime_error("CUB stream3 owner radix scratch required=" + std::to_string(required) +
                                 " available=" + std::to_string(cub_temp_storage_bytes));
    const auto blocks = max_candidates / 256U + (max_candidates % 256U != 0U);
    stream3_owner_check_capacity_kernel<<<1, 1, 0, stream>>>(
        unique_count, max_candidates, fatal_error_flag, fatal_error_trace);
    stream3_owner_radix_fill_kernel<<<blocks, 256, 0, stream>>>(unique_key, unique_val,
        unique_count, parent_base, owner_key_a, owner_val_a, local_rank,
        world_size, b_micro, max_candidates, fatal_error_flag);
    auto bytes = cub_temp_storage_bytes;
    const auto status = cub::DeviceRadixSort::SortPairs(cub_temp_storage, bytes,
        owner_key_a, owner_key_b, owner_val_a, owner_val_b,
        static_cast<int>(max_candidates), 0, static_cast<int>(bits), stream);
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("CUB stream3 owner radix: ") + cudaGetErrorString(status) +
            " required=" + std::to_string(required) + " available=" + std::to_string(cub_temp_storage_bytes));
    }
    stream3_owner_radix_counts_kernel<<<1, 256, 0, stream>>>(owner_key_b, unique_count,
        local_pending_count, send_count, local_rank, world_size, fatal_error_flag);
    stream3_scan_send_counts_kernel<<<1, 1, 0, stream>>>(send_count, send_offset, world_size);
    stream3_owner_radix_copy_kernel<<<blocks, 256, 0, stream>>>(owner_key_b, owner_val_b,
        unique_count, local_pending_count, send_offset, local_pending_buffer,
        remote_send_buffer, local_rank, world_size, fatal_error_flag, compact_wire);
}
#endif

namespace {

void stream3_partition_sort_reduce_scatter(
    std::uint32_t* partition_key_a,
    std::uint32_t* partition_key_b,
    CandidateMeta* partition_val_a,
    CandidateMeta* partition_val_b,
    std::uint32_t* partition_unique_shard,
    std::uint32_t* partition_unique_counts,
    std::uint32_t* partition_unique_count,
    void* cub_temp_storage,
    std::size_t cub_temp_storage_bytes,
    std::uint32_t max_candidates,
    CandidateMeta* survivor_shard,
    std::uint32_t* clean_count,
    std::uint32_t* dirty_count,
    const std::uint32_t* processing_flag,
    CandidateMeta* global_spill_buffer_a,
    CandidateMeta* global_spill_buffer_b,
    std::uint32_t* global_spill_count,
    const std::uint32_t* global_spill_active_index,
    std::uint32_t* write_buffer_index,
    std::uint32_t* shard_counts,
    std::uint32_t* shard_offsets,
    std::uint32_t* spill_counts,
    std::uint32_t* spill_offsets,
    std::uint32_t shard_count,
    std::uint32_t shard_buffer_count,
    std::uint32_t shard_capacity_candidates,
    std::uint32_t stream4_batch_candidates,
    std::uint32_t global_spill_capacity,
    bool append_to_active_spill,
    std::uint32_t* fatal_error_flag,
    std::uint64_t* fatal_error_trace,
    cudaStream_t stream) {
    if (cub_temp_storage == nullptr || cub_temp_storage_bytes == 0) {
        throw std::invalid_argument("stream3 partition CUB fixed temp storage is required");
    }
    std::size_t sort_temp_bytes = cub_temp_storage_bytes;
    check_cub(
        cub::DeviceRadixSort::SortPairs(
            cub_temp_storage,
            sort_temp_bytes,
            partition_key_a,
            partition_key_b,
            partition_val_a,
            partition_val_b,
            static_cast<int>(max_candidates),
            0,
            static_cast<int>(stream3_shard_key_bits(shard_count)),
            stream),
        "cub::DeviceRadixSort::SortPairs stream3 partition");
    CubConstantInputIterator<std::uint32_t> ones(1U);
    std::size_t reduce_temp_bytes = cub_temp_storage_bytes;
    check_cub(
        cub::DeviceReduce::ReduceByKey(
            cub_temp_storage,
            reduce_temp_bytes,
            partition_key_b,
            partition_unique_shard,
            ones,
            partition_unique_counts,
            partition_unique_count,
            CubSum{},
            static_cast<int>(max_candidates),
            stream),
        "cub::DeviceReduce::ReduceByKey stream3 partition");
    stream3_prepare_partition_counts_kernel<<<1, 1, 0, stream>>>(
        partition_unique_shard,
        partition_unique_counts,
        partition_unique_count,
        clean_count,
        dirty_count,
        processing_flag,
        shard_counts,
        shard_offsets,
        spill_counts,
        spill_offsets,
        global_spill_count,
        global_spill_active_index,
        write_buffer_index,
        shard_count,
        shard_buffer_count,
        shard_capacity_candidates,
        stream4_batch_candidates,
        global_spill_capacity,
        append_to_active_spill ? 1U : 0U,
        fatal_error_flag,
        fatal_error_trace);
    stream3_partition_scatter_kernel<<<shard_count + 1U, 256, 0, stream>>>(
        partition_val_b,
        partition_unique_shard,
        partition_unique_counts,
        partition_unique_count,
        survivor_shard,
        clean_count,
        dirty_count,
        global_spill_buffer_a,
        global_spill_buffer_b,
        global_spill_active_index,
        write_buffer_index,
        shard_counts,
        shard_offsets,
        spill_offsets,
        shard_count,
        shard_buffer_count,
        shard_capacity_candidates,
        stream4_batch_candidates,
        global_spill_capacity,
        append_to_active_spill ? 1U : 0U,
        fatal_error_flag);
}

} // namespace

void stream3_collect_local_pending_cuda(
    const CandidateMeta* local_pending_buffer,
    const std::uint32_t* local_pending_count,
    CandidateMeta* survivor_shard,
    std::uint32_t* clean_count,
    std::uint32_t* dirty_count,
    const std::uint32_t* processing_flag,
    CandidateMeta* global_spill_buffer_a,
    CandidateMeta* global_spill_buffer_b,
    std::uint32_t* global_spill_count,
    std::uint32_t* global_spill_active_index,
    std::uint32_t* write_buffer_index,
    std::uint32_t* shard_counts,
    std::uint32_t* shard_offsets,
    std::uint32_t* spill_counts,
    std::uint32_t* spill_offsets,
    std::uint32_t* partition_key_a,
    std::uint32_t* partition_key_b,
    CandidateMeta* partition_val_a,
    CandidateMeta* partition_val_b,
    std::uint32_t* partition_unique_shard,
    std::uint32_t* partition_unique_counts,
    std::uint32_t* partition_unique_count,
    void* cub_temp_storage,
    std::size_t cub_temp_storage_bytes,
    std::uint32_t max_candidates,
    std::uint32_t shard_count,
    std::uint32_t shard_buffer_count,
    std::uint32_t shard_capacity_candidates,
    std::uint32_t stream4_batch_candidates,
    std::uint32_t global_spill_capacity,
    cudaStream_t stream,
    std::uint32_t* fatal_error_flag,
    std::uint64_t* fatal_error_trace) {
    NvtxRange range("Stream3_collect_local_pending_partition_launch");
    const dim3 block(256);
    const dim3 grid((max_candidates + block.x - 1U) / block.x);
    stream3_partition_fill_input_kernel<<<grid, block, 0, stream>>>(
        local_pending_buffer,
        local_pending_count,
        partition_key_a,
        partition_val_a,
        max_candidates,
        shard_count);
    stream3_partition_sort_reduce_scatter(
        partition_key_a,
        partition_key_b,
        partition_val_a,
        partition_val_b,
        partition_unique_shard,
        partition_unique_counts,
        partition_unique_count,
        cub_temp_storage,
        cub_temp_storage_bytes,
        max_candidates,
        survivor_shard,
        clean_count,
        dirty_count,
        processing_flag,
        global_spill_buffer_a,
        global_spill_buffer_b,
        global_spill_count,
        global_spill_active_index,
        write_buffer_index,
        shard_counts,
        shard_offsets,
        spill_counts,
        spill_offsets,
        shard_count,
        shard_buffer_count,
        shard_capacity_candidates,
        stream4_batch_candidates,
        global_spill_capacity,
        true,
        fatal_error_flag,
        fatal_error_trace,
        stream);
}

void stream3_restore_collect_single_owner_cuda(
    const Hash128* unique_key,
    const std::uint64_t* unique_val,
    const std::uint32_t* unique_count,
    const std::uint64_t* parent_base,
    std::uint32_t* local_pending_count,
    std::uint32_t* send_count,
    std::uint32_t* send_offset,
    CandidateMeta* survivor_shard,
    std::uint32_t* clean_count,
    std::uint32_t* dirty_count,
    const std::uint32_t* processing_flag,
    CandidateMeta* global_spill_buffer_a,
    CandidateMeta* global_spill_buffer_b,
    std::uint32_t* global_spill_count,
    std::uint32_t* global_spill_active_index,
    std::uint32_t* write_buffer_index,
    std::uint32_t* shard_counts,
    std::uint32_t* shard_offsets,
    std::uint32_t* spill_counts,
    std::uint32_t* spill_offsets,
    std::uint32_t* partition_key_a,
    std::uint32_t* partition_key_b,
    CandidateMeta* partition_val_a,
    CandidateMeta* partition_val_b,
    std::uint32_t* partition_unique_shard,
    std::uint32_t* partition_unique_counts,
    std::uint32_t* partition_unique_count,
    void* cub_temp_storage,
    std::size_t cub_temp_storage_bytes,
    std::uint16_t local_rank,
    std::uint32_t b_micro,
    std::uint32_t max_candidates,
    std::uint32_t shard_count,
    std::uint32_t shard_buffer_count,
    std::uint32_t shard_capacity_candidates,
    std::uint32_t stream4_batch_candidates,
    std::uint32_t global_spill_capacity,
    cudaStream_t stream,
    std::uint32_t* fatal_error_flag,
    std::uint64_t* fatal_error_trace) {
    NvtxRange range("Stream3_restore_collect_single_owner_partition_launch");
    const dim3 block(256);
    const dim3 grid((max_candidates + block.x - 1U) / block.x);
    stream3_restore_single_owner_partition_kernel<<<grid, block, 0, stream>>>(
        unique_key,
        unique_val,
        unique_count,
        parent_base,
        local_pending_count,
        send_count,
        send_offset,
        partition_key_a,
        partition_val_a,
        local_rank,
        b_micro,
        max_candidates,
        shard_count);
    stream3_partition_sort_reduce_scatter(
        partition_key_a,
        partition_key_b,
        partition_val_a,
        partition_val_b,
        partition_unique_shard,
        partition_unique_counts,
        partition_unique_count,
        cub_temp_storage,
        cub_temp_storage_bytes,
        max_candidates,
        survivor_shard,
        clean_count,
        dirty_count,
        processing_flag,
        global_spill_buffer_a,
        global_spill_buffer_b,
        global_spill_count,
        global_spill_active_index,
        write_buffer_index,
        shard_counts,
        shard_offsets,
        spill_counts,
        spill_offsets,
        shard_count,
        shard_buffer_count,
        shard_capacity_candidates,
        stream4_batch_candidates,
        global_spill_capacity,
        true,
        fatal_error_flag,
        fatal_error_trace,
        stream);
}

void stream3_drain_global_spill_cuda(
    CandidateMeta* global_spill_buffer_a,
    CandidateMeta* global_spill_buffer_b,
    std::uint32_t* global_spill_count,
    std::uint32_t* global_spill_active_index,
    CandidateMeta* survivor_shard,
    std::uint32_t* clean_count,
    std::uint32_t* dirty_count,
    const std::uint32_t* processing_flag,
    std::uint32_t* shard_counts,
    std::uint32_t* shard_offsets,
    std::uint32_t* spill_counts,
    std::uint32_t* spill_offsets,
    std::uint32_t* partition_key_a,
    std::uint32_t* partition_key_b,
    CandidateMeta* partition_val_a,
    CandidateMeta* partition_val_b,
    std::uint32_t* partition_unique_shard,
    std::uint32_t* partition_unique_counts,
    std::uint32_t* partition_unique_count,
    void* cub_temp_storage,
    std::size_t cub_temp_storage_bytes,
    std::uint32_t shard_count,
    std::uint32_t global_spill_capacity,
    std::uint32_t shard_capacity_candidates,
    std::uint32_t stream4_batch_candidates,
    cudaStream_t stream,
    std::uint32_t* fatal_error_flag,
    std::uint64_t* fatal_error_trace) {
    NvtxRange range("Stream3_drain_global_spill_partition_launch");
    const dim3 block(256);
    const dim3 grid((global_spill_capacity + block.x - 1U) / block.x);
    stream3_partition_fill_active_spill_kernel<<<grid, block, 0, stream>>>(
        global_spill_buffer_a,
        global_spill_buffer_b,
        global_spill_count,
        global_spill_active_index,
        partition_key_a,
        partition_val_a,
        global_spill_capacity,
        shard_count);
    stream3_partition_sort_reduce_scatter(
        partition_key_a,
        partition_key_b,
        partition_val_a,
        partition_val_b,
        partition_unique_shard,
        partition_unique_counts,
        partition_unique_count,
        cub_temp_storage,
        cub_temp_storage_bytes,
        global_spill_capacity,
        survivor_shard,
        clean_count,
        dirty_count,
        processing_flag,
        global_spill_buffer_a,
        global_spill_buffer_b,
        global_spill_count,
        global_spill_active_index,
        nullptr,
        shard_counts,
        shard_offsets,
        spill_counts,
        spill_offsets,
        shard_count,
        1U,
        shard_capacity_candidates,
        stream4_batch_candidates,
        global_spill_capacity,
        false,
        fatal_error_flag,
        fatal_error_trace,
        stream);
    stream3_finalize_drain_counts_kernel<<<1, 1, 0, stream>>>(
        global_spill_count,
        global_spill_active_index);
}

void stream3_collect_remote_recv_cuda(
    const CandidateMeta* remote_recv_buffer,
    const std::uint32_t* recv_count,
    const std::uint32_t* recv_offset,
    CandidateMeta* survivor_shard,
    std::uint32_t* clean_count,
    std::uint32_t* dirty_count,
    const std::uint32_t* processing_flag,
    CandidateMeta* global_spill_buffer_a,
    CandidateMeta* global_spill_buffer_b,
    std::uint32_t* global_spill_count,
    std::uint32_t* global_spill_active_index,
    std::uint32_t* write_buffer_index,
    std::uint32_t* shard_counts,
    std::uint32_t* shard_offsets,
    std::uint32_t* spill_counts,
    std::uint32_t* spill_offsets,
    std::uint32_t* partition_key_a,
    std::uint32_t* partition_key_b,
    CandidateMeta* partition_val_a,
    CandidateMeta* partition_val_b,
    std::uint32_t* partition_unique_shard,
    std::uint32_t* partition_unique_counts,
    std::uint32_t* partition_unique_count,
    void* cub_temp_storage,
    std::size_t cub_temp_storage_bytes,
    std::uint32_t max_candidates,
    std::uint32_t world_size,
    std::uint32_t shard_count,
    std::uint32_t shard_buffer_count,
    std::uint32_t shard_capacity_candidates,
    std::uint32_t stream4_batch_candidates,
    std::uint32_t global_spill_capacity,
    cudaStream_t stream,
    std::uint32_t* fatal_error_flag,
    std::uint64_t* fatal_error_trace,
    std::uint32_t wire_owner) {
    NvtxRange range("Stream3_collect_remote_recv_partition_launch");
    const dim3 block(256);
    const dim3 grid((max_candidates + block.x - 1U) / block.x);
    if (wire_owner == UINT32_MAX) {
        stream3_partition_fill_input_kernel<<<grid, block, 0, stream>>>(
            remote_recv_buffer, recv_offset + world_size, partition_key_a,
            partition_val_a, max_candidates, shard_count);
    } else {
        if (world_size < 2U || wire_owner >= world_size)
            throw std::invalid_argument("invalid compact receive owner");
        stream3_partition_fill_wire_kernel<<<grid, block, 0, stream>>>(
            reinterpret_cast<const owner_wire::Record*>(remote_recv_buffer), recv_offset,
            partition_key_a, partition_val_a, max_candidates, shard_count, world_size, wire_owner);
    }
    stream3_partition_sort_reduce_scatter(
        partition_key_a,
        partition_key_b,
        partition_val_a,
        partition_val_b,
        partition_unique_shard,
        partition_unique_counts,
        partition_unique_count,
        cub_temp_storage,
        cub_temp_storage_bytes,
        max_candidates,
        survivor_shard,
        clean_count,
        dirty_count,
        processing_flag,
        global_spill_buffer_a,
        global_spill_buffer_b,
        global_spill_count,
        global_spill_active_index,
        write_buffer_index,
        shard_counts,
        shard_offsets,
        spill_counts,
        spill_offsets,
        shard_count,
        shard_buffer_count,
        shard_capacity_candidates,
        stream4_batch_candidates,
        global_spill_capacity,
        true,
        fatal_error_flag,
        fatal_error_trace,
        stream);
    (void)recv_count;
}

void stream3_build_ready_shard_queue_cuda(
    const std::uint32_t* clean_count,
    const std::uint32_t* dirty_count,
    std::uint32_t* processing_flag,
    std::uint32_t* write_buffer_index,
    std::uint32_t* ready_flag,
    std::uint32_t* ready_shard_list,
    std::uint32_t* ready_count,
    std::uint32_t shard_count,
    std::uint32_t shard_buffer_count,
    std::uint32_t shard_capacity_candidates,
    std::uint32_t stream3_batch_candidates,
    std::uint32_t stream4_trigger_candidates,
    bool force_dirty_flush,
    bool force_clean_flush,
    cudaStream_t stream,
    std::uint64_t receive_reserve) {
    NvtxRange range("Stream3_build_ready_shard_queue_launch");
    stream3_build_ready_shard_queue_kernel<<<1, 1, 0, stream>>>(
        clean_count,
        dirty_count,
        processing_flag,
        write_buffer_index,
        ready_flag,
        ready_shard_list,
        ready_count,
        shard_count,
        shard_buffer_count,
        shard_capacity_candidates,
        stream3_batch_candidates,
        stream4_trigger_candidates,
        force_dirty_flush ? 1U : 0U,
        force_clean_flush ? 1U : 0U,
        receive_reserve);
}

} // namespace beam
