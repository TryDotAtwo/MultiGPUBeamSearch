#pragma once

#include "history_backpointer.hpp"
#include "types.hpp"

#include <nccl.h>

#include <cstddef>

namespace beam {
// Read-only exact union histogram of independently sorted/unique A/B banks.
// Caller must drain every Stream4 writer before this pressure checkpoint.
void threshold_build_exact_bank_union_histogram_cuda(
    const CandidateMeta* candidates,const std::uint32_t* clean_count,
    std::uint64_t* histogram,std::uint32_t logical_shards,
    std::uint32_t capacity,cudaStream_t stream);

// Online lower-bound histogram: max of the physical-buffer CDFs per
// logical shard, then sum across disjoint logical owner domains.
// Histogram publications must remain readable until stream completion.
void threshold_build_conservative_histogram_cuda(
    const std::uint32_t* shard_score_hist_a,
    const std::uint32_t* shard_score_hist_b,
    const std::uint32_t* shard_score_hist_active_index,
    std::uint32_t* threshold_hist_active_snapshot,
    std::uint64_t* local_score_hist,
    std::uint32_t logical_shard_count,
    std::uint32_t physical_buffers_per_shard,
    cudaStream_t stream);

void threshold_build_local_histogram_cuda(
    const std::uint32_t* shard_score_hist_a,
    const std::uint32_t* shard_score_hist_b,
    const std::uint32_t* shard_score_hist_active_index,
    std::uint32_t* threshold_hist_active_snapshot,
    std::uint64_t* local_score_hist,
    std::uint32_t shard_count,
    cudaStream_t stream);

void threshold_select_cuda(
    const std::uint64_t* global_score_hist,
    std::uint32_t* current_threshold,
    std::uint32_t* threshold_initialized,
    std::uint32_t* current_threshold_active_index,
    std::uint64_t global_beam_width_effective,
    cudaStream_t stream);

void threshold_update_periodic_cuda(
    const std::uint64_t* global_score_hist,
    std::uint32_t* current_threshold,
    std::uint32_t* threshold_initialized,
    std::uint32_t* current_threshold_active_index,
    std::uint64_t global_beam_width_effective,
    cudaStream_t stream);

void threshold_allreduce_histogram_nccl_cuda(
    const std::uint64_t* local_score_hist,
    std::uint64_t* global_score_hist,
    ncclComm_t comm,
    cudaStream_t stream);

void final_allgather_counts_nccl_cuda(
    const std::uint32_t* local_keep_count,
    std::uint32_t* all_keep_counts,
    ncclComm_t comm,
    cudaStream_t stream);

void final_count_score_phase_cuda(
    const CandidateMeta* survivor_shard,
    const std::uint32_t* clean_count,
    std::uint32_t* keep_flags,
    std::uint32_t* block_counts,
    std::uint32_t* block_offsets,
    std::uint32_t* phase_count,
    std::uint32_t final_threshold,
    std::uint32_t score_phase,
    std::uint32_t shard_count,
    std::uint32_t shard_capacity_candidates,
    std::uint32_t stream4_batch_candidates,
    cudaStream_t stream);

void final_filter_load_balance_cuda(
    const CandidateMeta* survivor_shard,
    const std::uint32_t* clean_count,
    std::uint32_t* keep_flags,
    std::uint32_t* block_counts,
    std::uint32_t* block_offsets,
    CandidateMeta* final_candidate_buffer,
    std::uint32_t* final_candidate_count,
    FinalRequest* final_request_buffer,
    std::uint32_t* final_request_count,
    std::uint32_t* final_send_count,
    std::uint32_t* final_send_offset,
    std::uint32_t final_threshold,
    std::uint32_t local_rank,
    std::uint32_t world_size,
    std::uint64_t global_prefix_for_rank,
    std::uint64_t global_keep_count,
    std::uint32_t final_capacity,
    std::uint32_t shard_count,
    std::uint32_t shard_capacity_candidates,
    std::uint32_t stream4_batch_candidates,
    cudaStream_t stream,
    HistoryBackpointerLayout history_layout = {});

void final_filter_load_balance_exact_cuda(
    const CandidateMeta* survivor_shard,
    const std::uint32_t* clean_count,
    std::uint32_t* keep_flags,
    std::uint32_t* block_counts,
    std::uint32_t* block_offsets,
    void* final_candidate_buffer,
    std::uint32_t* final_candidate_count,
    std::uint32_t* phase_base_count,
    std::uint32_t final_threshold,
    std::uint64_t less_prefix_for_rank,
    std::uint64_t equal_prefix_adjusted_for_rank,
    std::uint64_t global_keep_count,
    std::uint32_t final_capacity,
    std::uint32_t shard_count,
    std::uint32_t shard_capacity_candidates,
    std::uint32_t stream4_batch_candidates,
    cudaStream_t stream,
    HistoryBackpointerLayout donor_layout = {});

} // namespace beam
