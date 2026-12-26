#pragma once

#include "types.hpp"

#include <cstddef>

namespace beam {

// Full-grid threshold marking has one lane per emitted candidate.
std::uint64_t stream3_mark_resident_candidates();

constexpr std::uint32_t STREAM_FATAL_TRACE_WORDS = 26;
constexpr std::uint32_t STREAM_FATAL_STREAM3_SPILL_OVERFLOW = 3001;
constexpr std::uint32_t STREAM_FATAL_STREAM3_DOUBLE_BUFFER_OVERFLOW = 3002;
constexpr std::uint32_t STREAM_FATAL_STREAM3_OWNER_COUNT_OVERFLOW = 3003;

enum StreamFatalTraceSlot : std::uint32_t {
    FatalTraceCode = 0,
    FatalTraceShard = 1,
    FatalTraceGroup = 2,
    FatalTraceExisting = 3,
    FatalTraceAvailable = 4,
    FatalTraceRawCount = 5,
    FatalTraceWriteCount = 6,
    FatalTraceSpillCount = 7,
    FatalTraceSpillOffset = 8,
    FatalTraceSpillEnd = 9,
    FatalTraceSpillCapacity = 10,
    FatalTraceCleanCount = 11,
    FatalTraceDirtyCount = 12,
    FatalTraceProcessingFlag = 13,
    FatalTraceShardCapacity = 14,
    FatalTraceStream4Batch = 15,
    FatalTraceAppendToActiveSpill = 16,
    FatalTraceLogicalShard = 17,
    FatalTraceSelectedBuffer = 18,
    FatalTraceSiblingShard = 19,
    FatalTraceSiblingExisting = 20,
    FatalTraceSiblingAvailable = 21,
    FatalTraceSiblingCleanCount = 22,
    FatalTraceSiblingDirtyCount = 23,
    FatalTraceSiblingProcessingFlag = 24,
    FatalTraceShardBufferCount = 25
};

void stream3_pack_threshold_cuda(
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
    std::uint32_t current_threshold,
    std::uint32_t b_micro,
    std::uint32_t stream3_batch_candidates,
    cudaStream_t stream,
    std::uint32_t* debug_threshold_pass_count_by_ring = nullptr,
    std::uint32_t* debug_unique_count_by_ring = nullptr,
    std::uint32_t debug_ring = 0);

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
    std::uint32_t* debug_threshold_pass_count_by_ring = nullptr,
    std::uint32_t* debug_unique_count_by_ring = nullptr,
    std::uint32_t debug_ring = 0);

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
    cudaStream_t stream);

// Multi-owner split enqueues remote scatter, then local in-place compaction on
// the caller stream (also when captured). Both use existing preallocated buffers;
// the extra kernel node adds no arena bytes. Scratch must live through both passes.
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
    bool compact_wire = false);

// One CTA per contiguous input tile. At least twice as many lanes as owners
// keeps the owner-major histogram within B words whenever B >= world_size.
inline constexpr std::uint32_t stream3_owner_tile_size(std::uint32_t world_size) {
    return world_size <= 128U ? 256U : 512U;
}

inline constexpr std::uint32_t stream3_owner_tiled_scan_items(
    std::uint32_t max_candidates, std::uint32_t world_size) {
    if (!max_candidates || world_size <= 1U) return 0U;
    const auto tiles = 1U + (max_candidates - 1U) / stream3_owner_tile_size(world_size);
    return world_size == 2U ? tiles : tiles * world_size;
}

// Stable direct scatter. owner_scratch and tile_offsets each borrow B uint32s
// until this stream finishes the partition. All inputs, scratch and outputs
// must be disjoint. CUB storage is for an in-place uint32 ExclusiveSum of the
// size above. send_offset[W+1] doubles as the prefix array only when B < W.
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
    bool compact_wire = false);

// Stable owner partition. Key/value A/B and CUB scratch are borrowed until
// all enqueued work completes; they must not alias the input or either output.
// The caller may then reuse them in the same stream. The one-owner path avoids
// the partition entirely. Compiled only in the experimental owner-radix build.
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
    bool compact_wire = false);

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
    std::uint32_t* fatal_error_flag = nullptr,
    std::uint64_t* fatal_error_trace = nullptr);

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
    std::uint32_t* fatal_error_flag = nullptr,
    std::uint64_t* fatal_error_trace = nullptr);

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
    std::uint32_t* fatal_error_flag = nullptr,
    std::uint64_t* fatal_error_trace = nullptr);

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
    std::uint32_t* fatal_error_flag = nullptr,
    std::uint64_t* fatal_error_trace = nullptr,
    std::uint32_t wire_owner = UINT32_MAX);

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
    std::uint64_t receive_reserve = 0ULL);

} // namespace beam
