#include "history_backpointer.hpp"
#include "dispatcher.hpp"
#include "cuda_check.hpp"
#include "stream1_capture.hpp"
#include "stream1_transformer_chunk_launch.hpp"

#include "config.hpp"
#include "distributed_rank.hpp"
#include "final_materialize.hpp"
#include "final_placement.hpp"
#include "history_routes.hpp"
#include "frontier_reuse_plan.cuh"
#include "ordinal_reuse.cuh"
#include "hash.hpp"
#include "nvtx_ranges.hpp"
#include "owner_exchange.hpp"
#include "owner_wire.hpp"
#include "stream3.hpp"
#include "stream4.hpp"
#include "stream5.hpp"
#include "threshold.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifndef BEAM_DEBUG_STREAM_TIMING
#define BEAM_DEBUG_STREAM_TIMING 0
#endif

#ifndef BEAM_DEBUG_PATH_TRACE
#define BEAM_DEBUG_PATH_TRACE 0
#endif

#ifndef BEAM_DEBUG_FINAL_VALIDATE
#define BEAM_DEBUG_FINAL_VALIDATE 0
#endif

#ifndef BEAM_DEBUG_FINAL_EXCHANGE_TRACE
#define BEAM_DEBUG_FINAL_EXCHANGE_TRACE 0
#endif

#ifndef BEAM_DEBUG_FINAL_HISTOGRAM_TRACE
#define BEAM_DEBUG_FINAL_HISTOGRAM_TRACE 0
#endif

#ifndef BEAM_DEBUG_STREAM4_HISTOGRAM_TRACE
#define BEAM_DEBUG_STREAM4_HISTOGRAM_TRACE 0
#endif

#ifndef BEAM_DEBUG_DEPTH_FLOW_TRACE
#define BEAM_DEBUG_DEPTH_FLOW_TRACE 0
#endif

namespace beam {

void prepare_ordinal_kernels() {
    // Query the actual entry points from this translation unit. Static
    // CUDA functions compiled into a different TU have different handles.
    cudaFuncAttributes attributes{};
    BEAM_CUDA_CHECK(cudaFuncGetAttributes(&attributes, ordinal::pack));
    BEAM_CUDA_CHECK(cudaFuncGetAttributes(&attributes, ordinal::count_uses));
    BEAM_CUDA_CHECK(cudaFuncGetAttributes(&attributes, ordinal::build));
    BEAM_CUDA_CHECK(cudaFuncGetAttributes(&attributes, ordinal::retire));
    BEAM_CUDA_CHECK(cudaFuncGetAttributes(&attributes, ordinal::put));
    BEAM_CUDA_CHECK(cudaFuncGetAttributes(&attributes, ordinal::commit));
    BEAM_CUDA_CHECK(cudaFuncGetAttributes(&attributes, frontier_reuse_detail::count_buckets));
    BEAM_CUDA_CHECK(cudaFuncGetAttributes(&attributes, frontier_reuse_detail::bucket_targets));
    BEAM_CUDA_CHECK(cudaFuncGetAttributes(&attributes, frontier_reuse_detail::snapshot_parents));
    BEAM_CUDA_CHECK(cudaFuncGetAttributes(&attributes, frontier_reuse_detail::scatter_responses));
}

namespace {

bool predict_stats_enabled_from_env() {
    const char* value = std::getenv("BEAM_PREDICT_STATS_VERBOSE");
    return value != nullptr && value[0] != '\0' && std::strtoull(value, nullptr, 10) != 0ULL;
}

bool ring_graph_debug_sync_enabled_from_env() {
    const char* value = std::getenv("BEAM_DEBUG_RING_GRAPH_SYNC");
    return value != nullptr && value[0] != '\0' && std::strtoull(value, nullptr, 10) != 0ULL;
}

void check_cuda(cudaError_t status, const char* op) {
    if (status == cudaErrorMemoryAllocation)
        throw DeviceCapacityError(std::string(op) + ": " + cudaGetErrorString(status));
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(status));
    }
}

void check_nccl_dispatcher(ncclResult_t status, const char* op) {
    if (status != ncclSuccess) {
        throw std::runtime_error(std::string(op) + ": " + ncclGetErrorString(status));
    }
}

constexpr std::uint32_t kFinalExchangeMaxWorldSize = beam::distributed::max_world_size;

struct alignas(64) FinalExchangePlan {
    std::array<std::uint32_t, kFinalExchangeMaxWorldSize> count{};
    std::array<std::uint32_t, kFinalExchangeMaxWorldSize + 1U> offset{};
    std::uint32_t size = 0;
    std::uint32_t total = 0;
};

static_assert(alignof(FinalExchangePlan) == 64);

FinalExchangePlan make_final_exchange_plan(const std::uint32_t* counts, std::uint32_t count_size) {
    if (count_size > kFinalExchangeMaxWorldSize) {
        throw std::runtime_error("final exchange world size exceeds static control capacity");
    }
    FinalExchangePlan plan{};
    plan.size = count_size;
    std::uint64_t running = 0;
    plan.offset[0] = 0;
    for (std::uint32_t i = 0; i < count_size; ++i) {
        plan.count[i] = counts[i];
        running += counts[i];
        if (running > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())) {
            throw std::runtime_error("exchange item count exceeds uint32 range");
        }
        plan.offset[i + 1U] = static_cast<std::uint32_t>(running);
    }
    plan.total = static_cast<std::uint32_t>(running);
    return plan;
}

#if BEAM_DEBUG_STREAM_TIMING
void accumulate_elapsed_ms(
    cudaEvent_t start,
    cudaEvent_t stop,
    double& total_ms,
    double* max_ms,
    const char* op) {
    float elapsed_ms = 0.0f;
    check_cuda(cudaEventElapsedTime(&elapsed_ms, start, stop), op);
    total_ms += static_cast<double>(elapsed_ms);
    if (max_ms != nullptr) {
        *max_ms = std::max(*max_ms, static_cast<double>(elapsed_ms));
    }
}
#endif

#if BEAM_DEBUG_FINAL_VALIDATE
void validate_prefinal_survivors_host(
    const StaticMemoryPlan& plan,
    StaticDeviceMemory& memory,
    std::uint64_t current_frontier_size,
    std::uint32_t final_threshold,
    cudaStream_t stream) {
    check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize prefinal survivor validation input");
    const std::uint32_t shard_count = plan.storage_shard_count;
    const std::uint32_t shard_capacity = plan.config.shard_capacity_candidates;
    std::vector<std::uint32_t> clean_count(shard_count);
    check_cuda(cudaMemcpy(
        clean_count.data(),
        memory.streams.clean_count,
        static_cast<std::uint64_t>(shard_count) * sizeof(std::uint32_t),
        cudaMemcpyDeviceToHost), "cudaMemcpy prefinal survivor clean_count");

    std::vector<CandidateMeta> candidates;
    std::uint32_t invalid_selected_count = 0;
    std::uint64_t selected_scanned = 0;
    std::uint32_t first_shard = UINT32_MAX;
    std::uint32_t first_local = UINT32_MAX;
    CandidateMeta first_candidate{Hash128{0ULL, 0ULL}, 0ULL, 0U, 0U};

    for (std::uint32_t shard = 0; shard < shard_count; ++shard) {
        const std::uint32_t count = clean_count[shard];
        if (count > shard_capacity) {
            throw std::runtime_error(
                "prefinal survivor validation failed: clean_count exceeds shard capacity shard=" +
                std::to_string(shard) +
                " clean_count=" + std::to_string(count) +
                " shard_capacity=" + std::to_string(shard_capacity));
        }
        if (count == 0U) {
            continue;
        }
        candidates.resize(count);
        const std::uint64_t shard_offset = static_cast<std::uint64_t>(shard) * shard_capacity;
        check_cuda(cudaMemcpy(
            candidates.data(),
            memory.streams.survivor_shard + shard_offset,
            static_cast<std::uint64_t>(count) * sizeof(CandidateMeta),
            cudaMemcpyDeviceToHost), "cudaMemcpy prefinal survivor shard");
        for (std::uint32_t local = 0; local < count; ++local) {
            const CandidateMeta& candidate = candidates[local];
            if (candidate.score_key > final_threshold) {
                continue;
            }
            ++selected_scanned;
            if (candidate.parent_idx < current_frontier_size) {
                continue;
            }
            if (invalid_selected_count == 0U) {
                first_shard = shard;
                first_local = local;
                first_candidate = candidate;
            }
            ++invalid_selected_count;
        }
    }

    if (invalid_selected_count != 0U) {
        const std::uint32_t source_rank = first_candidate.route_packed >> 16U;
        const std::uint32_t owner = (first_candidate.route_packed >> 8U) & 0xffU;
        const std::uint32_t move = first_candidate.route_packed & 0xffU;
        throw std::runtime_error(
            "prefinal survivor validation failed: invalid_selected_count=" +
            std::to_string(invalid_selected_count) +
            " selected_scanned=" + std::to_string(selected_scanned) +
            " first_shard=" + std::to_string(first_shard) +
            " first_local=" + std::to_string(first_local) +
            " parent_idx=" + std::to_string(first_candidate.parent_idx) +
            " current_frontier_size=" + std::to_string(current_frontier_size) +
            " score_key=" + std::to_string(first_candidate.score_key) +
            " final_threshold=" + std::to_string(final_threshold) +
            " hash_lo=" + std::to_string(first_candidate.hash.lo) +
            " hash_hi=" + std::to_string(first_candidate.hash.hi) +
            " route_packed=" + std::to_string(first_candidate.route_packed) +
            " source_rank=" + std::to_string(source_rank) +
            " owner=" + std::to_string(owner) +
            " move=" + std::to_string(move));
    }
}
#endif

#if BEAM_DEBUG_FINAL_EXCHANGE_TRACE
void log_threshold_trace(
    const StaticMemoryPlan& plan,
    const char* label,
    const char* phase,
    bool periodic,
    bool local_histogram_only,
    std::uint64_t threshold_width) {
    std::cout << "threshold_trace"
              << " rank=" << plan.config.local_rank
              << " label=" << label
              << " phase=" << phase
              << " periodic=" << (periodic ? 1 : 0)
              << " local_histogram_only=" << (local_histogram_only ? 1 : 0)
              << " world_size=" << plan.config.world_size
              << " storage_shard_count=" << plan.storage_shard_count
              << " threshold_width=" << threshold_width
              << "\n";
}

void log_threshold_trace_committed(
    const StaticMemoryPlan& plan,
    const StaticDeviceMemory& memory,
    const char* label,
    const char* phase) {
    std::uint32_t active = 0;
    std::uint32_t threshold = UINT32_THRESHOLD_MAX;
    std::uint32_t initialized[2]{};
    check_cuda(cudaMemcpy(
        &active,
        memory.streams.current_threshold_active_index,
        sizeof(active),
        cudaMemcpyDeviceToHost), "cudaMemcpy threshold trace active index");
    check_cuda(cudaMemcpy(
        initialized,
        memory.streams.threshold_initialized,
        sizeof(initialized),
        cudaMemcpyDeviceToHost), "cudaMemcpy threshold trace initialized");
    check_cuda(cudaMemcpy(
        &threshold,
        memory.streams.current_threshold + (active & 1U),
        sizeof(threshold),
        cudaMemcpyDeviceToHost), "cudaMemcpy threshold trace value");
    std::cout << "threshold_trace"
              << " rank=" << plan.config.local_rank
              << " label=" << label
              << " phase=" << phase
              << " active_index=" << (active & 1U)
              << " threshold=" << threshold
              << " initialized0=" << initialized[0]
              << " initialized1=" << initialized[1]
              << "\n";
}

void log_final_exchange_counts(
    const char* label,
    std::uint32_t local_rank,
    const FinalExchangePlan& plan) {
    std::cout << "final_exchange_trace"
              << " rank=" << local_rank
              << " label=" << label
              << " count_size=" << plan.size
              << " offset_size=" << (plan.size + 1U);
    for (std::uint32_t i = 0; i < plan.size; ++i) {
        std::cout << " count" << i << "=" << plan.count[i];
    }
    for (std::uint32_t i = 0; i <= plan.size; ++i) {
        std::cout << " offset" << i << "=" << plan.offset[i];
    }
    std::cout << "\n";
}
#endif

#if BEAM_DEBUG_FINAL_HISTOGRAM_TRACE || BEAM_DEBUG_STREAM4_HISTOGRAM_TRACE
struct HistogramSummary {
    std::uint64_t total = 0;
    std::uint64_t less = 0;
    std::uint64_t equal = 0;
    std::uint32_t selected_threshold = UINT32_THRESHOLD_MAX;
};

std::string delta_u64_string(std::uint64_t observed, std::uint64_t expected) {
    if (observed >= expected) {
        return "+" + std::to_string(observed - expected);
    }
    return "-" + std::to_string(expected - observed);
}

template <typename Value>
HistogramSummary summarize_histogram(
    const Value* hist,
    std::uint32_t threshold,
    std::uint64_t keep_count) {
    HistogramSummary summary{};
    std::uint64_t cumulative = 0;
    for (std::uint32_t score = 0; score < SCORE_BIN_COUNT; ++score) {
        const std::uint64_t value = static_cast<std::uint64_t>(hist[score]);
        summary.total += value;
        if (score < threshold) {
            summary.less += value;
        } else if (score == threshold) {
            summary.equal = value;
        }
        if (summary.selected_threshold == UINT32_THRESHOLD_MAX) {
            cumulative += value;
            if (cumulative >= keep_count) {
                summary.selected_threshold = score;
            }
        }
    }
    if (threshold >= SCORE_BIN_COUNT) {
        summary.less = summary.total;
        summary.equal = 0;
    }
    return summary;
}
#endif

#if BEAM_DEBUG_FINAL_HISTOGRAM_TRACE
struct FinalShardExactDebug {
    std::uint64_t total = 0;
    std::uint64_t less = 0;
    std::uint64_t equal = 0;
    std::uint64_t invalid_score = 0;
    std::uint32_t min_score = UINT32_THRESHOLD_MAX;
    std::uint32_t max_score = 0;
};

struct FinalBinDiffDebug {
    std::uint32_t score = 0;
    std::uint64_t hist = 0;
    std::uint64_t exact = 0;
    std::uint64_t abs_diff = 0;
};

void log_final_histogram_trace(
    const StaticMemoryPlan& plan,
    const StaticDeviceMemory& memory,
    std::uint32_t final_threshold,
    std::uint64_t global_keep_count,
    std::uint64_t exact_global_less,
    std::uint64_t exact_global_equal,
    std::uint32_t exact_local_less,
    std::uint32_t exact_local_equal) {
    const std::uint32_t local_rank = plan.config.local_rank;
    const std::uint32_t shard_count = plan.storage_shard_count;
    const std::uint64_t shard_hist_items =
        static_cast<std::uint64_t>(shard_count) * SCORE_BIN_COUNT;

    std::vector<std::uint64_t> global_hist(SCORE_BIN_COUNT);
    std::vector<std::uint64_t> local_hist(SCORE_BIN_COUNT);
    std::vector<std::uint32_t> hist_a(shard_hist_items);
    std::vector<std::uint32_t> hist_b(shard_hist_items);
    std::vector<std::uint32_t> active_snapshot(shard_count);
    std::vector<std::uint32_t> clean_count(shard_count);
    std::vector<std::uint64_t> exact_hist(SCORE_BIN_COUNT);
    std::vector<FinalShardExactDebug> exact_shard(shard_count);

    check_cuda(cudaMemcpy(
        global_hist.data(),
        memory.streams.global_score_hist,
        SCORE_BIN_COUNT * sizeof(std::uint64_t),
        cudaMemcpyDeviceToHost), "cudaMemcpy final histogram trace global hist");
    check_cuda(cudaMemcpy(
        local_hist.data(),
        memory.streams.local_score_hist,
        SCORE_BIN_COUNT * sizeof(std::uint64_t),
        cudaMemcpyDeviceToHost), "cudaMemcpy final histogram trace local hist");
    check_cuda(cudaMemcpy(
        hist_a.data(),
        memory.streams.shard_score_hist_a,
        shard_hist_items * sizeof(std::uint32_t),
        cudaMemcpyDeviceToHost), "cudaMemcpy final histogram trace hist a");
    check_cuda(cudaMemcpy(
        hist_b.data(),
        memory.streams.shard_score_hist_b,
        shard_hist_items * sizeof(std::uint32_t),
        cudaMemcpyDeviceToHost), "cudaMemcpy final histogram trace hist b");
    check_cuda(cudaMemcpy(
        active_snapshot.data(),
        memory.streams.threshold_hist_active_snapshot,
        static_cast<std::uint64_t>(shard_count) * sizeof(std::uint32_t),
        cudaMemcpyDeviceToHost), "cudaMemcpy final histogram trace active snapshot");
    check_cuda(cudaMemcpy(
        clean_count.data(),
        memory.streams.clean_count,
        static_cast<std::uint64_t>(shard_count) * sizeof(std::uint32_t),
        cudaMemcpyDeviceToHost), "cudaMemcpy final histogram trace clean count");

    std::vector<CandidateMeta> shard_candidates;
    std::uint32_t max_clean_count = 0;
    for (std::uint32_t shard = 0; shard < shard_count; ++shard) {
        max_clean_count = std::max(max_clean_count, clean_count[shard]);
    }
    shard_candidates.resize(max_clean_count);
    for (std::uint32_t shard = 0; shard < shard_count; ++shard) {
        const std::uint32_t count = clean_count[shard];
        if (count == 0U) {
            continue;
        }
        const std::uint64_t shard_offset =
            static_cast<std::uint64_t>(shard) * plan.config.shard_capacity_candidates;
        check_cuda(cudaMemcpy(
            shard_candidates.data(),
            memory.streams.survivor_shard + shard_offset,
            static_cast<std::uint64_t>(count) * sizeof(CandidateMeta),
            cudaMemcpyDeviceToHost), "cudaMemcpy final histogram trace survivor shard");
        FinalShardExactDebug& exact = exact_shard[shard];
        for (std::uint32_t i = 0; i < count; ++i) {
            const std::uint32_t score = shard_candidates[i].score_key;
            ++exact.total;
            exact.min_score = std::min(exact.min_score, score);
            exact.max_score = std::max(exact.max_score, score);
            if (score < final_threshold) {
                ++exact.less;
            } else if (score == final_threshold) {
                ++exact.equal;
            }
            if (score < SCORE_BIN_COUNT) {
                ++exact_hist[score];
            } else {
                ++exact.invalid_score;
            }
        }
    }

    const HistogramSummary global_summary =
        summarize_histogram(global_hist.data(), final_threshold, global_keep_count);
    const HistogramSummary local_summary =
        summarize_histogram(local_hist.data(), final_threshold, global_keep_count);
    const HistogramSummary exact_local_summary =
        summarize_histogram(exact_hist.data(), final_threshold, global_keep_count);
    const bool hist_invariant_ok =
        global_summary.less <= global_keep_count &&
        global_summary.less + global_summary.equal >= global_keep_count;
    const bool exact_invariant_ok =
        exact_global_less <= global_keep_count &&
        exact_global_less + exact_global_equal >= global_keep_count;

    std::uint64_t shard_active_total_sum = 0;
    std::uint64_t shard_clean_total_sum = 0;
    std::uint64_t exact_total_sum = 0;
    std::uint64_t exact_invalid_score_sum = 0;
    std::uint32_t total_mismatch_shards = 0;
    for (std::uint32_t shard = 0; shard < shard_count; ++shard) {
        const std::uint64_t offset = static_cast<std::uint64_t>(shard) * SCORE_BIN_COUNT;
        const std::uint32_t* active_hist =
            (active_snapshot[shard] & 1U) == 0U ? hist_a.data() + offset : hist_b.data() + offset;
        const HistogramSummary shard_summary =
            summarize_histogram(active_hist, final_threshold, global_keep_count);
        shard_active_total_sum += shard_summary.total;
        shard_clean_total_sum += clean_count[shard];
        exact_total_sum += exact_shard[shard].total;
        exact_invalid_score_sum += exact_shard[shard].invalid_score;
        if (shard_summary.total != clean_count[shard]) {
            ++total_mismatch_shards;
        }
    }

    std::vector<FinalBinDiffDebug> top_bin_diff;
    top_bin_diff.reserve(SCORE_BIN_COUNT);
    for (std::uint32_t score = 0; score < SCORE_BIN_COUNT; ++score) {
        const std::uint64_t hist_value = local_hist[score];
        const std::uint64_t exact_value = exact_hist[score];
        if (hist_value == exact_value) {
            continue;
        }
        FinalBinDiffDebug diff{};
        diff.score = score;
        diff.hist = hist_value;
        diff.exact = exact_value;
        diff.abs_diff =
            hist_value > exact_value ? hist_value - exact_value : exact_value - hist_value;
        top_bin_diff.push_back(diff);
    }
    std::sort(
        top_bin_diff.begin(),
        top_bin_diff.end(),
        [](const FinalBinDiffDebug& a, const FinalBinDiffDebug& b) {
            if (a.abs_diff != b.abs_diff) {
                return a.abs_diff > b.abs_diff;
            }
            return a.score < b.score;
        });

    std::cout << "final_histogram_trace"
              << " rank=" << local_rank
              << " label=summary"
              << " final_threshold=" << final_threshold
              << " global_keep_count=" << global_keep_count
              << " hist_selected_threshold=" << global_summary.selected_threshold
              << " hist_total=" << global_summary.total
              << " hist_less=" << global_summary.less
              << " hist_equal=" << global_summary.equal
              << " exact_global_less=" << exact_global_less
              << " exact_global_equal=" << exact_global_equal
              << " local_hist_total=" << local_summary.total
              << " local_hist_less=" << local_summary.less
              << " local_hist_equal=" << local_summary.equal
              << " exact_host_total=" << exact_local_summary.total
              << " exact_host_less=" << exact_local_summary.less
              << " exact_host_equal=" << exact_local_summary.equal
              << " exact_local_less=" << exact_local_less
              << " exact_local_equal=" << exact_local_equal
              << " diff_global_less=" << delta_u64_string(exact_global_less, global_summary.less)
              << " diff_global_equal=" << delta_u64_string(exact_global_equal, global_summary.equal)
              << " diff_local_less=" << delta_u64_string(exact_local_less, local_summary.less)
              << " diff_local_equal=" << delta_u64_string(exact_local_equal, local_summary.equal)
              << " diff_host_less=" << delta_u64_string(exact_local_summary.less, local_summary.less)
              << " diff_host_equal=" << delta_u64_string(exact_local_summary.equal, local_summary.equal)
              << " hist_invariant_ok=" << (hist_invariant_ok ? 1 : 0)
              << " exact_invariant_ok=" << (exact_invariant_ok ? 1 : 0)
              << " shard_active_total_sum=" << shard_active_total_sum
              << " shard_clean_total_sum=" << shard_clean_total_sum
              << " exact_total_sum=" << exact_total_sum
              << " exact_invalid_score_sum=" << exact_invalid_score_sum
              << " total_mismatch_shards=" << total_mismatch_shards
              << " diff_bin_count=" << top_bin_diff.size()
              << "\n";

    for (std::uint32_t shard = 0; shard < shard_count; ++shard) {
        const std::uint64_t offset = static_cast<std::uint64_t>(shard) * SCORE_BIN_COUNT;
        const std::uint32_t active = active_snapshot[shard] & 1U;
        const std::uint32_t* active_hist = active == 0U ? hist_a.data() + offset : hist_b.data() + offset;
        const std::uint32_t* inactive_hist = active == 0U ? hist_b.data() + offset : hist_a.data() + offset;
        const HistogramSummary active_summary =
            summarize_histogram(active_hist, final_threshold, global_keep_count);
        const HistogramSummary inactive_summary =
            summarize_histogram(inactive_hist, final_threshold, global_keep_count);
        std::cout << "final_histogram_trace"
                  << " rank=" << local_rank
                  << " label=shard"
                  << " shard=" << shard
                  << " active=" << active
                  << " clean_count=" << clean_count[shard]
                  << " active_total=" << active_summary.total
                  << " inactive_total=" << inactive_summary.total
                  << " active_less=" << active_summary.less
                  << " active_equal=" << active_summary.equal
                  << " inactive_less=" << inactive_summary.less
                  << " inactive_equal=" << inactive_summary.equal
                  << " exact_total=" << exact_shard[shard].total
                  << " exact_less=" << exact_shard[shard].less
                  << " exact_equal=" << exact_shard[shard].equal
                  << " diff_less=" << delta_u64_string(exact_shard[shard].less, active_summary.less)
                  << " diff_equal=" << delta_u64_string(exact_shard[shard].equal, active_summary.equal)
                  << " invalid_score=" << exact_shard[shard].invalid_score
                  << " min_score="
                  << (exact_shard[shard].total == 0U ? 0U : exact_shard[shard].min_score)
                  << " max_score="
                  << (exact_shard[shard].total == 0U ? 0U : exact_shard[shard].max_score)
                  << " total_delta=" << delta_u64_string(active_summary.total, clean_count[shard])
                  << "\n";
    }

    if (final_threshold < SCORE_BIN_COUNT) {
        const std::uint32_t window_begin = final_threshold > 8U ? final_threshold - 8U : 0U;
        const std::uint32_t window_end =
            std::min<std::uint32_t>(SCORE_BIN_COUNT - 1U, final_threshold + 8U);
        for (std::uint32_t score = window_begin; score <= window_end; ++score) {
            std::cout << "final_histogram_trace"
                      << " rank=" << local_rank
                      << " label=threshold_window"
                      << " score=" << score
                      << " local_hist=" << local_hist[score]
                      << " exact_host=" << exact_hist[score]
                      << " global_hist=" << global_hist[score]
                      << " diff=" << delta_u64_string(exact_hist[score], local_hist[score])
                      << "\n";
        }
    }

    const std::uint32_t top_count =
        static_cast<std::uint32_t>(std::min<std::size_t>(top_bin_diff.size(), 32U));
    for (std::uint32_t i = 0; i < top_count; ++i) {
        const FinalBinDiffDebug& diff = top_bin_diff[i];
        std::cout << "final_histogram_trace"
                  << " rank=" << local_rank
                  << " label=top_bin_diff"
                  << " index=" << i
                  << " score=" << diff.score
                  << " local_hist=" << diff.hist
                  << " exact_host=" << diff.exact
                  << " global_hist=" << global_hist[diff.score]
                  << " abs_diff=" << diff.abs_diff
                  << " signed_diff=" << delta_u64_string(diff.exact, diff.hist)
                  << "\n";
    }
}
#endif

std::uint32_t host_shard_from_hash128(Hash128 hash, std::uint32_t shard_count) {
    return static_cast<std::uint32_t>(hash128_shard_distribution_key(hash) % shard_count);
}

std::string stream_fatal_error_message(
    const char* phase,
    std::uint32_t flag,
    const std::array<std::uint64_t, STREAM_FATAL_TRACE_WORDS>& trace) {
    if (flag == STREAM_FATAL_STREAM3_OWNER_COUNT_OVERFLOW) {
        return std::string("cuda stream fatal error: phase=") + phase +
            " code=" + std::to_string(flag) +
            " required=" + std::to_string(trace[FatalTraceRawCount]) +
            " available=" + std::to_string(trace[FatalTraceAvailable]);
    }
    return std::string("cuda stream fatal error: phase=") + phase +
        " flag=" + std::to_string(flag) +
        " code=" + std::to_string(trace[FatalTraceCode]) +
        " shard=" + std::to_string(trace[FatalTraceShard]) +
        " group=" + std::to_string(trace[FatalTraceGroup]) +
        " existing=" + std::to_string(trace[FatalTraceExisting]) +
        " available=" + std::to_string(trace[FatalTraceAvailable]) +
        " raw_count=" + std::to_string(trace[FatalTraceRawCount]) +
        " write_count=" + std::to_string(trace[FatalTraceWriteCount]) +
        " spill_count=" + std::to_string(trace[FatalTraceSpillCount]) +
        " spill_offset=" + std::to_string(trace[FatalTraceSpillOffset]) +
        " spill_end=" + std::to_string(trace[FatalTraceSpillEnd]) +
        " spill_capacity=" + std::to_string(trace[FatalTraceSpillCapacity]) +
        " clean_count=" + std::to_string(trace[FatalTraceCleanCount]) +
        " dirty_count=" + std::to_string(trace[FatalTraceDirtyCount]) +
        " processing_flag=" + std::to_string(trace[FatalTraceProcessingFlag]) +
        " shard_capacity_candidates=" + std::to_string(trace[FatalTraceShardCapacity]) +
        " stream4_batch_candidates=" + std::to_string(trace[FatalTraceStream4Batch]) +
        " append_to_active_spill=" + std::to_string(trace[FatalTraceAppendToActiveSpill]) +
        " logical_shard=" + std::to_string(trace[FatalTraceLogicalShard]) +
        " selected_buffer=" + std::to_string(trace[FatalTraceSelectedBuffer]) +
        " sibling_shard=" + std::to_string(trace[FatalTraceSiblingShard]) +
        " sibling_existing=" + std::to_string(trace[FatalTraceSiblingExisting]) +
        " sibling_available=" + std::to_string(trace[FatalTraceSiblingAvailable]) +
        " sibling_clean_count=" + std::to_string(trace[FatalTraceSiblingCleanCount]) +
        " sibling_dirty_count=" + std::to_string(trace[FatalTraceSiblingDirtyCount]) +
        " sibling_processing_flag=" + std::to_string(trace[FatalTraceSiblingProcessingFlag]) +
        " shard_buffer_count=" + std::to_string(trace[FatalTraceShardBufferCount]);
}

__device__ CandidateMeta invalid_track_candidate_device() {
    return CandidateMeta{Hash128{UINT64_MAX, UINT64_MAX}, UINT64_MAX, UINT32_MAX, UINT32_MAX};
}

__device__ bool track_candidate_less_device(CandidateMeta a, CandidateMeta b) {
    if (a.score_key != b.score_key) {
        return a.score_key < b.score_key;
    }
    if (a.parent_idx != b.parent_idx) {
        return a.parent_idx < b.parent_idx;
    }
    return a.route_packed < b.route_packed;
}

bool track_candidate_less_host(CandidateMeta a, CandidateMeta b) {
    if (a.score_key != b.score_key) {
        return a.score_key < b.score_key;
    }
    if (a.parent_idx != b.parent_idx) {
        return a.parent_idx < b.parent_idx;
    }
    return a.route_packed < b.route_packed;
}

enum TrackLocation : std::uint32_t {
    TrackLocationNone = 0,
    TrackLocationClean = 1,
    TrackLocationDirty = 2,
    TrackLocationActiveSpill = 3,
    TrackLocationInactiveSpill = 4
};

enum TrackStream4Phase : std::uint32_t {
    TrackStream4PhaseAfterStream3 = 1,
    TrackStream4PhaseInput = 2,
    TrackStream4PhaseOutput = 3
};

__global__ void track_clean_survivor_hash_kernel(
    const CandidateMeta* survivor_shard,
    const std::uint32_t* clean_count,
    std::uint32_t* block_matches,
    std::uint32_t* block_best_score,
    std::uint64_t* block_first_index,
    std::uint64_t* block_best_index,
    CandidateMeta* block_best_candidate,
    Hash128 target_hash,
    std::uint32_t shard_count,
    std::uint32_t shard_capacity_candidates,
    std::uint32_t stream4_batch_candidates) {
    __shared__ std::uint32_t match_count[256];
    __shared__ std::uint32_t best_score[256];
    __shared__ std::uint64_t first_index[256];
    __shared__ std::uint64_t best_index[256];
    __shared__ CandidateMeta best_candidate[256];
    const std::uint32_t tid = threadIdx.x;
    const std::uint64_t shard_capacity = shard_capacity_candidates;
    const std::uint64_t total = static_cast<std::uint64_t>(shard_count) * shard_capacity;
    const std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + tid;
    bool match = false;
    std::uint32_t score = UINT32_MAX;
    CandidateMeta candidate = invalid_track_candidate_device();
    if (i < total) {
        const std::uint32_t shard = static_cast<std::uint32_t>(i / shard_capacity);
        const std::uint32_t local = static_cast<std::uint32_t>(i - static_cast<std::uint64_t>(shard) * shard_capacity);
        candidate = survivor_shard[i];
        match = local < clean_count[shard] && candidate.hash == target_hash;
        score = match ? candidate.score_key : UINT32_MAX;
    }
    match_count[tid] = match ? 1U : 0U;
    best_score[tid] = score;
    first_index[tid] = match ? i : UINT64_MAX;
    best_index[tid] = match ? i : UINT64_MAX;
    best_candidate[tid] = match ? candidate : invalid_track_candidate_device();
    __syncthreads();
    for (std::uint32_t stride = blockDim.x / 2U; stride > 0; stride >>= 1U) {
        if (tid < stride) {
            match_count[tid] += match_count[tid + stride];
            if (first_index[tid + stride] < first_index[tid]) {
                first_index[tid] = first_index[tid + stride];
            }
            if (track_candidate_less_device(best_candidate[tid + stride], best_candidate[tid])) {
                best_candidate[tid] = best_candidate[tid + stride];
                best_index[tid] = best_index[tid + stride];
                best_score[tid] = best_candidate[tid].score_key;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        block_matches[blockIdx.x] = match_count[0];
        block_best_score[blockIdx.x] = best_score[0];
        block_first_index[blockIdx.x] = first_index[0];
        block_best_index[blockIdx.x] = best_index[0];
        block_best_candidate[blockIdx.x] = best_candidate[0];
    }
}

void scan_tracked_prefinal_hash(
    const StaticMemoryPlan& plan,
    StaticDeviceMemory& memory,
    DispatcherStreams& streams,
    Hash128 target_hash,
    FinalizeDepthState& state) {
    NvtxRange range("Dispatcher_track_clean_survivor_hash");
    const std::uint32_t block_size = 256;
    const std::uint64_t item_count = plan.survivor_count;
    const std::uint32_t block_count = static_cast<std::uint32_t>((item_count + block_size - 1ULL) / block_size);
    auto* block_first_index = reinterpret_cast<std::uint64_t*>(memory.final.final_keep_flags);
    auto* block_best_index = block_first_index + block_count;
    // At W>1 the history receiver aliases final_keep_flags. Keep both
    // index arrays and the per-block winners disjoint before selection.
    const auto raw = reinterpret_cast<std::uintptr_t>(block_best_index + block_count);
    const auto aligned = (raw + alignof(CandidateMeta) - 1U) &
                         ~(static_cast<std::uintptr_t>(alignof(CandidateMeta)) - 1U);
    const auto scratch_end = reinterpret_cast<std::uintptr_t>(
        memory.final.final_keep_flags + plan.survivor_count);
    if (aligned > scratch_end || block_count > (scratch_end - aligned) / sizeof(CandidateMeta))
        throw std::runtime_error("tracked preselection scratch exceeds the flag allocation");
    auto* block_best_candidate = reinterpret_cast<CandidateMeta*>(aligned);
    track_clean_survivor_hash_kernel<<<block_count, block_size, 0, streams.stream3>>>(
        memory.streams.survivor_shard,
        memory.streams.clean_count,
        memory.final.final_block_counts,
        memory.final.final_block_offsets,
        block_first_index,
        block_best_index,
        block_best_candidate,
        target_hash,
        plan.storage_shard_count,
        plan.config.shard_capacity_candidates,
        plan.config.stream4_batch_candidates);
    check_cuda(cudaStreamSynchronize(streams.stream3), "cudaStreamSynchronize tracked prefinal hash scan");

    std::vector<std::uint32_t> matches(block_count);
    std::vector<std::uint32_t> best_score(block_count);
    std::vector<std::uint64_t> first_index(block_count);
    std::vector<std::uint64_t> best_index(block_count);
    std::vector<CandidateMeta> best_candidate(block_count);
    check_cuda(cudaMemcpy(matches.data(), memory.final.final_block_counts, static_cast<std::uint64_t>(block_count) * sizeof(std::uint32_t), cudaMemcpyDeviceToHost), "cudaMemcpy tracked prefinal matches");
    check_cuda(cudaMemcpy(best_score.data(), memory.final.final_block_offsets, static_cast<std::uint64_t>(block_count) * sizeof(std::uint32_t), cudaMemcpyDeviceToHost), "cudaMemcpy tracked prefinal best score");
    check_cuda(cudaMemcpy(first_index.data(), block_first_index, static_cast<std::uint64_t>(block_count) * sizeof(std::uint64_t), cudaMemcpyDeviceToHost), "cudaMemcpy tracked prefinal first index");
    check_cuda(cudaMemcpy(best_index.data(), block_best_index, static_cast<std::uint64_t>(block_count) * sizeof(std::uint64_t), cudaMemcpyDeviceToHost), "cudaMemcpy tracked prefinal best index");
    check_cuda(cudaMemcpy(best_candidate.data(), block_best_candidate, static_cast<std::uint64_t>(block_count) * sizeof(CandidateMeta), cudaMemcpyDeviceToHost), "cudaMemcpy tracked prefinal best candidate");

    state.tracked_prefinal_enabled = true;
    state.tracked_prefinal_matches = 0;
    state.tracked_prefinal_best_score_key = UINT32_MAX;
    state.tracked_prefinal_first_index = 0;
    CandidateMeta best{Hash128{UINT64_MAX, UINT64_MAX}, UINT64_MAX, UINT32_MAX, UINT32_MAX};
    for (std::uint32_t block = 0; block < block_count; ++block) {
        if (matches[block] == 0U) {
            continue;
        }
        if (state.tracked_prefinal_matches == 0U) {
            state.tracked_prefinal_first_index = first_index[block];
        } else {
            state.tracked_prefinal_first_index = std::min(state.tracked_prefinal_first_index, first_index[block]);
        }
        state.tracked_prefinal_matches += matches[block];
        if (track_candidate_less_host(best_candidate[block], best)) {
            best = best_candidate[block];
            state.tracked_prefinal_best_index = best_index[block];
        }
    }
    if (state.tracked_prefinal_matches != 0U) {
        const std::uint64_t shard_capacity = plan.config.shard_capacity_candidates;
        state.tracked_prefinal_best_score_key = best.score_key;
        state.tracked_prefinal_best_shard = static_cast<std::uint32_t>(state.tracked_prefinal_best_index / shard_capacity);
        state.tracked_prefinal_best_local = static_cast<std::uint32_t>(state.tracked_prefinal_best_index % shard_capacity);
        state.tracked_prefinal_best_parent_idx = best.parent_idx;
        state.tracked_prefinal_best_route_packed = best.route_packed;
    }
}

void dump_final_spill_debug(
    const StaticMemoryPlan& plan,
    StaticDeviceMemory& memory,
    const std::uint32_t spill_counts[2],
    std::uint32_t spill_active,
    std::uint32_t current_threshold) {
    const std::uint32_t shard_count = plan.config.shard_count;
    const std::uint32_t shard_capacity = plan.config.shard_capacity_candidates;
    const std::uint32_t active_index = spill_active & 1U;
    const std::uint32_t active_spill_count = spill_counts[active_index];
    std::vector<std::uint32_t> clean(shard_count);
    std::vector<std::uint32_t> dirty(shard_count);
    std::vector<std::uint32_t> processing(shard_count);
    std::vector<std::uint32_t> ready(shard_count);
    std::vector<std::uint32_t> last_write(shard_count);
    std::vector<std::uint32_t> last_write_offset(shard_count);
    std::vector<std::uint32_t> last_spill(shard_count);
    std::vector<std::uint32_t> last_spill_offset(shard_count);
    check_cuda(cudaMemcpy(clean.data(), memory.streams.clean_count, static_cast<std::uint64_t>(shard_count) * sizeof(std::uint32_t), cudaMemcpyDeviceToHost), "cudaMemcpy debug clean_count");
    check_cuda(cudaMemcpy(dirty.data(), memory.streams.dirty_count, static_cast<std::uint64_t>(shard_count) * sizeof(std::uint32_t), cudaMemcpyDeviceToHost), "cudaMemcpy debug dirty_count");
    check_cuda(cudaMemcpy(processing.data(), memory.streams.processing_flag, static_cast<std::uint64_t>(shard_count) * sizeof(std::uint32_t), cudaMemcpyDeviceToHost), "cudaMemcpy debug processing_flag");
    check_cuda(cudaMemcpy(ready.data(), memory.streams.stream3_ready_flag, static_cast<std::uint64_t>(shard_count) * sizeof(std::uint32_t), cudaMemcpyDeviceToHost), "cudaMemcpy debug stream3_ready_flag");
    check_cuda(cudaMemcpy(last_write.data(), memory.streams.stream3_shard_counts, static_cast<std::uint64_t>(shard_count) * sizeof(std::uint32_t), cudaMemcpyDeviceToHost), "cudaMemcpy debug stream3_shard_counts");
    check_cuda(cudaMemcpy(last_write_offset.data(), memory.streams.stream3_shard_offsets, static_cast<std::uint64_t>(shard_count) * sizeof(std::uint32_t), cudaMemcpyDeviceToHost), "cudaMemcpy debug stream3_shard_offsets");
    check_cuda(cudaMemcpy(last_spill.data(), memory.streams.stream3_spill_counts, static_cast<std::uint64_t>(shard_count) * sizeof(std::uint32_t), cudaMemcpyDeviceToHost), "cudaMemcpy debug stream3_spill_counts");
    check_cuda(cudaMemcpy(last_spill_offset.data(), memory.streams.stream3_spill_offsets, static_cast<std::uint64_t>(shard_count) * sizeof(std::uint32_t), cudaMemcpyDeviceToHost), "cudaMemcpy debug stream3_spill_offsets");

    std::vector<std::uint64_t> spill_by_shard(shard_count, 0);
    std::vector<std::uint64_t> spill_score_sum(shard_count, 0);
    std::vector<std::uint64_t> spill_score_pass(shard_count, 0);
    std::vector<std::uint64_t> spill_score_reject(shard_count, 0);
    std::vector<std::uint32_t> spill_min_score(shard_count, std::numeric_limits<std::uint32_t>::max());
    std::vector<std::uint32_t> spill_max_score(shard_count, 0);
    if (active_spill_count != 0U) {
        std::vector<CandidateMeta> spill(active_spill_count);
        CandidateMeta* active_buffer =
            active_index == 0U ? memory.streams.global_spill_buffer_a : memory.streams.global_spill_buffer_b;
        check_cuda(cudaMemcpy(
            spill.data(),
            active_buffer,
            static_cast<std::uint64_t>(active_spill_count) * sizeof(CandidateMeta),
            cudaMemcpyDeviceToHost), "cudaMemcpy debug active spill buffer");
        for (const CandidateMeta& candidate : spill) {
            const std::uint32_t shard = host_shard_from_hash128(candidate.hash, shard_count);
            ++spill_by_shard[shard];
            spill_score_sum[shard] += candidate.score_key;
            spill_min_score[shard] = std::min(spill_min_score[shard], candidate.score_key);
            spill_max_score[shard] = std::max(spill_max_score[shard], candidate.score_key);
            if (candidate.score_key <= current_threshold) {
                ++spill_score_pass[shard];
            } else {
                ++spill_score_reject[shard];
            }
        }
    }

    std::uint64_t total_clean = 0;
    std::uint64_t total_dirty = 0;
    std::uint64_t total_spill_by_shard = 0;
    std::uint32_t full_shards = 0;
    std::uint32_t spill_shards = 0;
    std::uint32_t processing_shards = 0;
    for (std::uint32_t shard = 0; shard < shard_count; ++shard) {
        total_clean += clean[shard];
        total_dirty += dirty[shard];
        total_spill_by_shard += spill_by_shard[shard];
        full_shards += clean[shard] + dirty[shard] >= shard_capacity ? 1U : 0U;
        spill_shards += spill_by_shard[shard] != 0U ? 1U : 0U;
        processing_shards += processing[shard] != 0U ? 1U : 0U;
    }
    std::cerr
        << "final_spill_debug"
        << " active_index=" << active_index
        << " active_spill_count=" << active_spill_count
        << " inactive_spill_count=" << spill_counts[active_index ^ 1U]
        << " threshold=" << current_threshold
        << " shard_count=" << shard_count
        << " shard_capacity=" << shard_capacity
        << " total_clean=" << total_clean
        << " total_dirty=" << total_dirty
        << " total_spill_by_shard=" << total_spill_by_shard
        << " full_shards=" << full_shards
        << " spill_shards=" << spill_shards
        << " processing_shards=" << processing_shards
        << '\n';
    for (std::uint32_t shard = 0; shard < shard_count; ++shard) {
        const bool interesting =
            clean[shard] != 0U ||
            dirty[shard] != 0U ||
            processing[shard] != 0U ||
            ready[shard] != 0U ||
            last_write[shard] != 0U ||
            last_spill[shard] != 0U ||
            spill_by_shard[shard] != 0U;
        if (!interesting) {
            continue;
        }
        const std::uint32_t occupied = clean[shard] + dirty[shard];
        const std::uint32_t free_slots = occupied < shard_capacity ? shard_capacity - occupied : 0U;
        const std::uint64_t avg_score =
            spill_by_shard[shard] == 0U ? 0U : spill_score_sum[shard] / spill_by_shard[shard];
        const std::uint32_t min_score =
            spill_by_shard[shard] == 0U ? 0U : spill_min_score[shard];
        std::cerr
            << "shard_debug"
            << " shard=" << shard
            << " clean=" << clean[shard]
            << " dirty=" << dirty[shard]
            << " processing=" << processing[shard]
            << " ready=" << ready[shard]
            << " free=" << free_slots
            << " last_write=" << last_write[shard]
            << " last_write_offset=" << last_write_offset[shard]
            << " last_spill=" << last_spill[shard]
            << " last_spill_offset=" << last_spill_offset[shard]
            << " active_spill=" << spill_by_shard[shard]
            << " spill_score_pass=" << spill_score_pass[shard]
            << " spill_score_reject=" << spill_score_reject[shard]
            << " spill_min_score=" << min_score
            << " spill_max_score=" << spill_max_score[shard]
            << " spill_avg_score=" << avg_score
            << '\n';
    }
    std::cerr.flush();
}

void instantiate_captured_graph(cudaStream_t stream, cudaGraph_t& graph, cudaGraphExec_t& exec) {
    check_cuda(cudaStreamEndCapture(stream, &graph), "cudaStreamEndCapture");
    check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "cudaGraphInstantiate");
}

std::uint32_t parse_graph_execs_per_lane_env() {
    const char* value = std::getenv("BEAM_RING_GRAPH_EXECS_PER_LANE");
    if (value == nullptr || value[0] == '\0') {
        return 0U;
    }
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    if (end == value || *end != '\0' || parsed == 0UL || parsed > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("BEAM_RING_GRAPH_EXECS_PER_LANE must be a nonzero uint32 when set");
    }
    return static_cast<std::uint32_t>(parsed);
}

std::uint32_t choose_ring_slot_graph_window_rings(
    const StaticMemoryPlan& plan,
    const DispatcherNetwork& network,
    bool skip_ring_slot_templates) {
    const std::uint32_t cap_per_lane = parse_graph_execs_per_lane_env();
    if (skip_ring_slot_templates || cap_per_lane == 0U) {
        return plan.config.ring_count;
    }
    if (network.uniform_score || network.backend != DispatcherStream1Backend::PieceTransformer) {
        throw std::invalid_argument(
            "BEAM_RING_GRAPH_EXECS_PER_LANE currently supports only PieceTransformer native graph templates");
    }
    const std::uint32_t slots_per_lane = static_cast<std::uint32_t>(
        (static_cast<std::uint64_t>(plan.derived.ring_slot_count) + plan.config.inference_parallelism - 1ULL) /
        plan.config.inference_parallelism);
    if (slots_per_lane == 0U || cap_per_lane < slots_per_lane) {
        throw std::invalid_argument(
            "BEAM_RING_GRAPH_EXECS_PER_LANE is smaller than one ring worth of slots for a Stream1 lane");
    }
    const std::uint32_t window_rings = std::max<std::uint32_t>(1U, cap_per_lane / slots_per_lane);
    return std::min(plan.config.ring_count, window_rings);
}

void ensure_stream4_slot_resources(DispatcherStreams& streams, std::uint32_t slot_count) {
    if (streams.stream4_slot_streams.size() == slot_count && streams.stream4_slot_done.size() == slot_count) {
        return;
    }
    for (cudaStream_t stream : streams.stream4_slot_streams) {
        if (stream) {
            cudaStreamDestroy(stream);
        }
    }
    for (cudaEvent_t event : streams.stream4_slot_done) {
        if (event) {
            cudaEventDestroy(event);
        }
    }
    streams.stream4_slot_streams.assign(slot_count, nullptr);
    streams.stream4_slot_done.assign(slot_count, nullptr);
    for (std::uint32_t slot = 0; slot < slot_count; ++slot) {
        check_cuda(cudaStreamCreateWithFlags(&streams.stream4_slot_streams[slot], cudaStreamNonBlocking), "cudaStreamCreate stream4 slot");
        check_cuda(cudaEventCreateWithFlags(&streams.stream4_slot_done[slot], cudaEventDisableTiming), "cudaEventCreate stream4 slot done");
    }
}

void ensure_stream12_lane_resources(DispatcherStreams& streams, DispatcherEvents& events, std::uint32_t lane_count) {
    if (lane_count == 0U) {
        throw std::invalid_argument("Stream1 lane count must be nonzero");
    }
    if (streams.stream1_lanes.size() == lane_count &&
        streams.stream2_lanes.size() == lane_count &&
        events.stream1_lane_done.size() == lane_count &&
        events.stream2_lane_done.size() == lane_count) {
        return;
    }
    for (std::size_t lane = 1; lane < streams.stream1_lanes.size(); ++lane) {
        if (streams.stream1_lanes[lane]) {
            cudaStreamDestroy(streams.stream1_lanes[lane]);
        }
    }
    for (std::size_t lane = 1; lane < streams.stream2_lanes.size(); ++lane) {
        if (streams.stream2_lanes[lane]) {
            cudaStreamDestroy(streams.stream2_lanes[lane]);
        }
    }
    for (std::size_t lane = 1; lane < events.stream1_lane_done.size(); ++lane) {
        if (events.stream1_lane_done[lane]) {
            cudaEventDestroy(events.stream1_lane_done[lane]);
        }
    }
    for (std::size_t lane = 1; lane < events.stream2_lane_done.size(); ++lane) {
        if (events.stream2_lane_done[lane]) {
            cudaEventDestroy(events.stream2_lane_done[lane]);
        }
    }

    streams.stream1_lanes.assign(lane_count, nullptr);
    streams.stream2_lanes.assign(lane_count, nullptr);
    events.stream1_lane_done.assign(lane_count, nullptr);
    events.stream2_lane_done.assign(lane_count, nullptr);
    streams.stream1_lanes[0] = streams.stream1;
    streams.stream2_lanes[0] = streams.stream2;
    events.stream1_lane_done[0] = events.stream1_done;
    events.stream2_lane_done[0] = events.stream2_done;
    for (std::uint32_t lane = 1; lane < lane_count; ++lane) {
        check_cuda(cudaStreamCreateWithFlags(&streams.stream1_lanes[lane], cudaStreamNonBlocking), "cudaStreamCreate stream1 lane");
        check_cuda(cudaStreamCreateWithFlags(&streams.stream2_lanes[lane], cudaStreamNonBlocking), "cudaStreamCreate stream2 lane");
        check_cuda(cudaEventCreateWithFlags(&events.stream1_lane_done[lane], cudaEventDisableTiming), "cudaEventCreate stream1 lane done");
        check_cuda(cudaEventCreateWithFlags(&events.stream2_lane_done[lane], cudaEventDisableTiming), "cudaEventCreate stream2 lane done");
    }
}

void ensure_final_slot_events(DispatcherStreams& streams) {
    auto create_group = [](std::array<cudaEvent_t, 3>& events, const char* label) {
        for (std::uint32_t slot = 0; slot < events.size(); ++slot) {
            if (events[slot] == nullptr) {
                check_cuda(cudaEventCreateWithFlags(&events[slot], cudaEventDisableTiming), label);
            }
        }
    };
    create_group(streams.final_build_done, "cudaEventCreate final build done");
    create_group(streams.final_history_done, "cudaEventCreate final history done");
    create_group(streams.final_request_done, "cudaEventCreate final request done");
    create_group(streams.final_response_ready, "cudaEventCreate final response ready");
    create_group(streams.final_response_done, "cudaEventCreate final response done");
}

void update_threshold_global(
    const StaticMemoryPlan& plan,
    StaticDeviceMemory& memory,
    cudaStream_t stream,
    bool periodic,
    const DispatcherCollective* collective,
    bool local_histogram_only = false,
    const char* debug_label = "threshold_update",
    bool exact_banks = false) {
    const std::uint64_t threshold_width = plan.derived.global_beam_width_effective;
#if BEAM_DEBUG_FINAL_EXCHANGE_TRACE
    log_threshold_trace(plan, debug_label, "entry", periodic, local_histogram_only, threshold_width);
    log_threshold_trace(plan, debug_label, "local_histogram_begin", periodic, local_histogram_only, threshold_width);
#endif
    if (exact_banks) {
        if(plan.config.shard_buffer_count!=2U) throw std::runtime_error("exact pressure histogram requires two banks");
        threshold_build_exact_bank_union_histogram_cuda(memory.streams.survivor_shard,
            memory.streams.clean_count,memory.streams.local_score_hist,plan.config.shard_count,
            plan.config.shard_capacity_candidates,stream);
    } else if (periodic) {
        // Physical A/B survivors can share hashes. Summing their counts could
        // irreversibly prune unique candidates. max(CDF_A,CDF_B) is a lower
        // bound on the logical union; owner/shard domains remain disjoint.
        // Callers synchronize this stream before scheduling another Stream4
        // job, so a captured histogram publication cannot be reused mid-read.
        threshold_build_conservative_histogram_cuda(
            memory.streams.shard_score_hist_a,
            memory.streams.shard_score_hist_b,
            memory.streams.shard_score_hist_active_index,
            memory.streams.threshold_hist_active_snapshot,
            memory.streams.local_score_hist,
            plan.config.shard_count,
            plan.config.shard_buffer_count,
            stream);
    } else {
        // Exact summation is valid only after final logical A/B union.
        threshold_build_local_histogram_cuda(
            memory.streams.shard_score_hist_a,
            memory.streams.shard_score_hist_b,
            memory.streams.shard_score_hist_active_index,
            memory.streams.threshold_hist_active_snapshot,
            memory.streams.local_score_hist,
            plan.storage_shard_count,
            stream);
    }
#if BEAM_DEBUG_FINAL_EXCHANGE_TRACE
    log_threshold_trace(plan, debug_label, "local_histogram_enqueued", periodic, local_histogram_only, threshold_width);
    check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize threshold trace local histogram");
    log_threshold_trace(plan, debug_label, "local_histogram_done", periodic, local_histogram_only, threshold_width);
#endif
    if (plan.config.world_size == 1U || local_histogram_only) {
#if BEAM_DEBUG_FINAL_EXCHANGE_TRACE
        log_threshold_trace(plan, debug_label, "local_to_global_copy_begin", periodic, local_histogram_only, threshold_width);
#endif
        check_cuda(cudaMemcpyAsync(
            memory.streams.global_score_hist,
            memory.streams.local_score_hist,
            SCORE_BIN_COUNT * sizeof(std::uint64_t),
            cudaMemcpyDeviceToDevice,
            stream), "cudaMemcpyAsync single gpu histogram");
#if BEAM_DEBUG_FINAL_EXCHANGE_TRACE
        log_threshold_trace(plan, debug_label, "local_to_global_copy_enqueued", periodic, local_histogram_only, threshold_width);
        check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize threshold trace local histogram copy");
        log_threshold_trace(plan, debug_label, "local_to_global_copy_done", periodic, local_histogram_only, threshold_width);
#endif
    } else {
        if (collective == nullptr || collective->comm == nullptr) {
            throw std::invalid_argument("multi rank threshold update requires NCCL collective");
        }
#if BEAM_DEBUG_FINAL_EXCHANGE_TRACE
        log_threshold_trace(plan, debug_label, "nccl_histogram_allreduce_begin", periodic, local_histogram_only, threshold_width);
#endif
        threshold_allreduce_histogram_nccl_cuda(
            memory.streams.local_score_hist,
            memory.streams.global_score_hist,
            collective->comm,
            stream);
#if BEAM_DEBUG_FINAL_EXCHANGE_TRACE
        log_threshold_trace(plan, debug_label, "nccl_histogram_allreduce_enqueued", periodic, local_histogram_only, threshold_width);
        check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize threshold trace NCCL histogram");
        log_threshold_trace(plan, debug_label, "nccl_histogram_allreduce_done", periodic, local_histogram_only, threshold_width);
#endif
    }
#if BEAM_DEBUG_FINAL_EXCHANGE_TRACE
    log_threshold_trace(plan, debug_label, "threshold_publish_begin", periodic, local_histogram_only, threshold_width);
#endif
    if (periodic) {
        threshold_update_periodic_cuda(
            memory.streams.global_score_hist,
            memory.streams.current_threshold,
            memory.streams.threshold_initialized,
            memory.streams.current_threshold_active_index,
            threshold_width,
            stream);
    } else {
        threshold_select_cuda(
            memory.streams.global_score_hist,
            memory.streams.current_threshold,
            memory.streams.threshold_initialized,
            memory.streams.current_threshold_active_index,
            threshold_width,
            stream);
    }
#if BEAM_DEBUG_FINAL_EXCHANGE_TRACE
    log_threshold_trace(plan, debug_label, "threshold_publish_enqueued", periodic, local_histogram_only, threshold_width);
    check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize threshold trace publish");
    log_threshold_trace_committed(plan, memory, debug_label, "threshold_publish_done");
#endif
}

std::uint32_t read_committed_threshold_host(const StaticDeviceMemory& memory, const char* op) {
    std::uint32_t active = 0;
    std::uint32_t threshold = UINT32_THRESHOLD_MAX;
    check_cuda(cudaMemcpy(
        &active,
        memory.streams.current_threshold_active_index,
        sizeof(active),
        cudaMemcpyDeviceToHost), op);
    check_cuda(cudaMemcpy(
        &threshold,
        memory.streams.current_threshold + (active & 1U),
        sizeof(threshold),
        cudaMemcpyDeviceToHost), op);
    return threshold;
}

#if BEAM_DEBUG_DEPTH_FLOW_TRACE
struct ThresholdSnapshot {
    std::uint32_t threshold = UINT32_THRESHOLD_MAX;
    std::uint32_t initialized = 0;
};

ThresholdSnapshot read_threshold_snapshot_host(const StaticDeviceMemory& memory, const char* op) {
    std::uint32_t active = 0;
    std::uint32_t initialized[2]{};
    ThresholdSnapshot snapshot{};
    check_cuda(cudaMemcpy(
        &active,
        memory.streams.current_threshold_active_index,
        sizeof(active),
        cudaMemcpyDeviceToHost), op);
    check_cuda(cudaMemcpy(
        initialized,
        memory.streams.threshold_initialized,
        sizeof(initialized),
        cudaMemcpyDeviceToHost), op);
    check_cuda(cudaMemcpy(
        &snapshot.threshold,
        memory.streams.current_threshold + (active & 1U),
        sizeof(snapshot.threshold),
        cudaMemcpyDeviceToHost), op);
    snapshot.initialized = initialized[active & 1U];
    return snapshot;
}

std::uint32_t read_depth_index_host(const StaticDeviceMemory& memory) {
    std::uint32_t current_depth = 0;
    check_cuda(cudaMemcpy(
        &current_depth,
        memory.current_depth,
        sizeof(current_depth),
        cudaMemcpyDeviceToHost), "cudaMemcpy depth flow current depth");
    return current_depth == 0U ? UINT32_MAX : current_depth - 1U;
}

std::uint64_t sum_u32_device_array_host(
    const std::uint32_t* device,
    std::uint32_t count,
    const char* op) {
    if (count == 0U) {
        return 0;
    }
    std::vector<std::uint32_t> host(count);
    check_cuda(cudaMemcpy(
        host.data(),
        device,
        static_cast<std::uint64_t>(count) * sizeof(std::uint32_t),
        cudaMemcpyDeviceToHost), op);
    std::uint64_t total = 0;
    for (std::uint32_t value : host) {
        total += value;
    }
    return total;
}
#endif

} // namespace

void create_dispatcher_streams(DispatcherStreams& streams) {
    NvtxRange range("Dispatcher_create_streams");
    check_cuda(cudaStreamCreateWithFlags(&streams.stream1, cudaStreamNonBlocking), "cudaStreamCreate stream1");
    check_cuda(cudaStreamCreateWithFlags(&streams.stream2, cudaStreamNonBlocking), "cudaStreamCreate stream2");
    check_cuda(cudaStreamCreateWithFlags(&streams.stream3, cudaStreamNonBlocking), "cudaStreamCreate stream3");
    check_cuda(cudaStreamCreateWithFlags(&streams.stream4, cudaStreamNonBlocking), "cudaStreamCreate stream4");
    check_cuda(cudaStreamCreateWithFlags(&streams.stream5, cudaStreamNonBlocking), "cudaStreamCreate stream5");
}

void destroy_dispatcher_streams(DispatcherStreams& streams) {
    for (std::size_t lane = 1; lane < streams.stream1_lanes.size(); ++lane) {
        if (streams.stream1_lanes[lane]) {
            cudaStreamDestroy(streams.stream1_lanes[lane]);
        }
    }
    for (std::size_t lane = 1; lane < streams.stream2_lanes.size(); ++lane) {
        if (streams.stream2_lanes[lane]) {
            cudaStreamDestroy(streams.stream2_lanes[lane]);
        }
    }
    streams.stream1_lanes.clear();
    streams.stream2_lanes.clear();
    if (streams.stream1) {
        cudaStreamDestroy(streams.stream1);
    }
    if (streams.stream2) {
        cudaStreamDestroy(streams.stream2);
    }
    if (streams.stream3) {
        cudaStreamDestroy(streams.stream3);
    }
    if (streams.stream4) {
        cudaStreamDestroy(streams.stream4);
    }
    if (streams.stream5) {
        cudaStreamDestroy(streams.stream5);
    }
    for (cudaStream_t stream : streams.stream4_slot_streams) {
        if (stream) {
            cudaStreamDestroy(stream);
        }
    }
    for (cudaEvent_t event : streams.stream4_slot_done) {
        if (event) {
            cudaEventDestroy(event);
        }
    }
    auto destroy_group = [](std::array<cudaEvent_t, 3>& events) {
        for (cudaEvent_t event : events) {
            if (event) {
                cudaEventDestroy(event);
            }
        }
    };
    destroy_group(streams.final_build_done);
    destroy_group(streams.final_history_done);
    destroy_group(streams.final_request_done);
    destroy_group(streams.final_response_ready);
    destroy_group(streams.final_response_done);
    streams = DispatcherStreams{};
}

void create_dispatcher_events(DispatcherEvents& events) {
    check_cuda(cudaEventCreateWithFlags(&events.stream1_done, cudaEventDisableTiming), "cudaEventCreate stream1_done");
    check_cuda(cudaEventCreateWithFlags(&events.stream2_done, cudaEventDisableTiming), "cudaEventCreate stream2_done");
    check_cuda(cudaEventCreateWithFlags(&events.stream3_done, cudaEventDisableTiming), "cudaEventCreate stream3_done");
}

void destroy_dispatcher_events(DispatcherEvents& events) {
    for (std::size_t lane = 1; lane < events.stream1_lane_done.size(); ++lane) {
        if (events.stream1_lane_done[lane]) {
            cudaEventDestroy(events.stream1_lane_done[lane]);
        }
    }
    for (std::size_t lane = 1; lane < events.stream2_lane_done.size(); ++lane) {
        if (events.stream2_lane_done[lane]) {
            cudaEventDestroy(events.stream2_lane_done[lane]);
        }
    }
    events.stream1_lane_done.clear();
    events.stream2_lane_done.clear();
    if (events.stream1_done) {
        cudaEventDestroy(events.stream1_done);
    }
    if (events.stream2_done) {
        cudaEventDestroy(events.stream2_done);
    }
    if (events.stream3_done) {
        cudaEventDestroy(events.stream3_done);
    }
    events = DispatcherEvents{};
}

void instantiate_cuda_graph_job_templates(
    const StaticMemoryPlan& plan,
    StaticDeviceMemory& memory,
    const DispatcherDeviceTables& tables,
    const DispatcherNetwork& network,
    Stream2SolvedBuffers solved,
    DispatcherStreams& streams,
    DispatcherEvents& events,
    CudaGraphJobTemplates& graphs,
    bool skip_ring_slot_templates) {
    NvtxRange range("Dispatcher_instantiate_cuda_graph_job_templates");
    if (!memory.current_frontier_states || !memory.scratch_pool || !tables.generators || !tables.central_state || !tables.zobrist) {
        throw std::invalid_argument("dispatcher graph templates require preallocated architecture memory and read-only tables");
    }
    if (plan.config.inference_parallelism == 0U ||
        plan.config.inference_parallelism > plan.derived.ring_slot_count) {
        throw std::invalid_argument("Stream1 concurrency must be in [1, RING_SLOT_COUNT]");
    }
    const bool known_stream1_backend =
        network.backend == DispatcherStream1Backend::Mlp ||
        network.backend == DispatcherStream1Backend::PieceTransformer;
    if (!known_stream1_backend) {
        throw std::invalid_argument("unknown Stream1 dispatcher backend");
    }
    if (!skip_ring_slot_templates && !network.uniform_score) {
        if (network.backend == DispatcherStream1Backend::Mlp &&
            network.mlp_scratch_lanes.size() < plan.config.inference_parallelism) {
            throw std::invalid_argument("Stream1 MLP scratch lane count is smaller than Stream1 concurrency");
        }
        if (network.backend == DispatcherStream1Backend::PieceTransformer &&
            network.transformer_scratch_lanes.size() < plan.config.inference_parallelism) {
            throw std::invalid_argument("Stream1 transformer scratch lane count is smaller than Stream1 concurrency");
        }
    }
    ensure_stream12_lane_resources(streams, events, plan.config.inference_parallelism);
    ensure_stream4_slot_resources(streams, plan.config.stream4_active_sort_slots);
    const bool predict_stats_enabled = predict_stats_enabled_from_env();

    const std::uint32_t ring_slot_job_count = plan.config.ring_count * plan.derived.ring_slot_count;
    const std::uint32_t ring_slot_window_rings = choose_ring_slot_graph_window_rings(plan, network, skip_ring_slot_templates);
    const std::uint32_t ring_slot_graph_job_count = ring_slot_window_rings * plan.derived.ring_slot_count;
    graphs.ring_slot_physical_jobs = ring_slot_job_count;
    graphs.ring_slot_window_rings = ring_slot_window_rings;
    graphs.ring_slot_window_jobs = ring_slot_graph_job_count;
    graphs.ring_slot_windowed = ring_slot_window_rings < plan.config.ring_count;
    graphs.ring_slot_graphs.resize(ring_slot_graph_job_count, nullptr);
    graphs.ring_slot_execs.resize(ring_slot_graph_job_count, nullptr);
    graphs.ring_slot_done.assign(ring_slot_graph_job_count, nullptr);
    graphs.ring_slot_in_use.assign(ring_slot_graph_job_count, 0U);
    if (graphs.ring_slot_windowed) {
        check_cuda(
            cudaMalloc(
                reinterpret_cast<void**>(&graphs.ring_slot_job_index),
                static_cast<std::uint64_t>(ring_slot_graph_job_count) * sizeof(std::uint32_t)),
            "cudaMalloc ring slot graph job index");
        check_cuda(
            cudaMemset(graphs.ring_slot_job_index, 0, static_cast<std::uint64_t>(ring_slot_graph_job_count) * sizeof(std::uint32_t)),
            "cudaMemset ring slot graph job index");
        for (std::uint32_t job = 0; job < ring_slot_graph_job_count; ++job) {
            check_cuda(
                cudaEventCreateWithFlags(&graphs.ring_slot_done[job], cudaEventDisableTiming),
                "cudaEventCreate ring slot graph done");
        }
    }
    if (!skip_ring_slot_templates) {
        const std::uint64_t candidates_per_slot = static_cast<std::uint64_t>(plan.config.b_micro) * MOVE_COUNT;
        for (std::uint32_t graph_job = 0; graph_job < ring_slot_graph_job_count; ++graph_job) {
            const std::uint32_t ring_slot = graph_job % plan.derived.ring_slot_count;
            const std::uint32_t lane = ring_slot % plan.config.inference_parallelism;
            cudaStream_t stream1_lane = streams.stream1_lanes[lane];
            cudaStream_t stream2_lane = streams.stream2_lanes[lane];
            cudaEvent_t stream1_done = events.stream1_lane_done[lane];
            cudaEvent_t stream2_done = events.stream2_lane_done[lane];
            const std::uint64_t candidate_offset = static_cast<std::uint64_t>(graph_job) * candidates_per_slot;
            const std::uint32_t* graph_job_index =
                graphs.ring_slot_windowed ? graphs.ring_slot_job_index + graph_job : nullptr;
            Stream1Capture capture(stream1_lane, cudaStreamCaptureModeGlobal);
            check_cuda(cudaEventRecord(stream1_done, stream1_lane), "cudaEventRecord ring_slot_fork");
            if (network.uniform_score) {
                check_cuda(cudaMemsetAsync(
                    memory.streams.score_ring + candidate_offset,
                    0,
                    candidates_per_slot * sizeof(std::uint32_t),
                    stream1_lane), "cudaMemsetAsync uniform score ring");
            } else if (network.backend == DispatcherStream1Backend::Mlp) {
                stream1_inference_cutlass_cuda(
                    memory.current_frontier_states,
                    memory.streams.parent_base + graph_job,
                    memory.streams.count + graph_job,
                    tables.generators,
                    network.mlp_view,
                    network.mlp_scratch_lanes[lane],
                    memory.streams.score_ring + candidate_offset,
                    plan.config.b_micro,
                    stream1_lane, memory.frontier_logical_to_physical);
            } else if (network.backend == DispatcherStream1Backend::PieceTransformer) {
                const std::uint32_t transformer_micro =
                    network.transformer_micro == 0U ? plan.config.b_micro : network.transformer_micro;
                launch_stream1_transformer_chunks_cuda(memory.current_frontier_states,
                    memory.streams.parent_base + (graphs.ring_slot_windowed ? 0U : graph_job),
                    memory.streams.count + (graphs.ring_slot_windowed ? 0U : graph_job),
                    graph_job_index, graphs.ring_slot_windowed, network.transformer_view,
                    network.transformer_scratch_lanes[lane],
                    memory.streams.score_ring + (graphs.ring_slot_windowed ? 0ULL : candidate_offset),
                    plan.config.b_micro, transformer_micro, stream1_lane,
                    Stream1NoChunkObserver{}, network.transformer_policy_snapshot, network.transformer_execution_contract,
                    memory.frontier_logical_to_physical);
            } else {
                throw std::invalid_argument("unknown Stream1 dispatcher backend");
            }
            // Fork from the original event only after Stream1 has been captured.
            // A failed GEMM can then end capture without an unjoined branch.
            check_cuda(cudaStreamWaitEvent(stream2_lane, stream1_done, 0), "cudaStreamWaitEvent stream2_fork");
            if (graphs.ring_slot_windowed) {
                stream2_hash_goal_graph_job_cuda(
                    memory.current_frontier_states,
                    memory.streams.parent_base,
                    memory.streams.count,
                    graph_job_index,
                    tables.generators,
                    tables.central_state,
                    tables.zobrist,
                    memory.streams.hash_ring,
                    plan.config.b_micro,
                    0,
                    plan.config.local_rank,
                    solved,
                    stream2_lane, memory.frontier_logical_to_physical);
            } else {
                stream2_hash_goal_cuda(
                    memory.current_frontier_states,
                    memory.streams.parent_base + graph_job,
                    memory.streams.count + graph_job,
                    tables.generators,
                    tables.central_state,
                    tables.zobrist,
                    memory.streams.hash_ring + candidate_offset,
                    0,
                    0,
                    plan.config.b_micro,
                    0,
                    plan.config.local_rank,
                    solved,
                    stream2_lane, memory.frontier_logical_to_physical);
            }
            check_cuda(cudaEventRecord(stream2_done, stream2_lane), "cudaEventRecord ring_slot_join");
            check_cuda(cudaStreamWaitEvent(stream1_lane, stream2_done, 0), "cudaStreamWaitEvent stream1_join");
            capture.instantiate(graphs.ring_slot_graphs[graph_job], graphs.ring_slot_execs[graph_job]);
        }
    }
    graphs.stream3_ring_graphs.resize(plan.config.ring_count, nullptr);
    graphs.stream3_ring_execs.resize(plan.config.ring_count, nullptr);
    for (std::uint32_t ring = 0; ring < plan.config.ring_count; ++ring) {
        const std::uint64_t ring_candidate_offset = static_cast<std::uint64_t>(ring) * plan.config.stream3_batch_candidates;
        // Stream1 can prefill other rings. Stream3 and the corresponding
        // exchange drain in order, so they can use a single physical slot.
        const auto stream5_send_slot = ring % plan.stream5_slot_count;
        CandidateMeta* ring_remote_send_buffer =
            memory.streams.remote_send_buffer + stream5_send_slot * plan.stream5_send_slot_capacity;
        check_cuda(cudaStreamBeginCapture(streams.stream3, cudaStreamCaptureModeGlobal), "cudaStreamBeginCapture stream3_ring_graph");
        if (predict_stats_enabled) {
            stream3_accumulate_score_hist_cuda(
                memory.streams.score_ring + ring_candidate_offset,
                memory.streams.count + static_cast<std::uint64_t>(ring) * plan.derived.ring_slot_count,
                memory.streams.stream3_score_key_a,
                memory.streams.stream3_score_key_b,
                memory.streams.stream3_score_count_a,
                memory.streams.stream3_score_count_b,
                memory.streams.stream3_score_unique_count,
                memory.streams.stream3_score_hist,
                memory.streams.stream3_cub_temp,
                memory.streams.stream3_cub_temp_bytes,
                plan.config.b_micro,
                plan.config.stream3_batch_candidates,
                streams.stream3);
        }
        stream3_pack_threshold_device_threshold_cuda(
            memory.streams.score_ring + ring_candidate_offset,
            memory.streams.hash_ring + ring_candidate_offset,
            memory.streams.parent_base + static_cast<std::uint64_t>(ring) * plan.derived.ring_slot_count,
            memory.streams.count + static_cast<std::uint64_t>(ring) * plan.derived.ring_slot_count,
            memory.streams.stream3_key_a,
            memory.streams.stream3_val_a,
            memory.streams.stream3_key_b,
            memory.streams.stream3_val_b,
            memory.streams.unique_key,
            memory.streams.unique_val,
            memory.streams.stream3_keep_flags,
            memory.streams.stream3_block_counts,
            memory.streams.stream3_block_offsets,
            memory.streams.unique_count,
            memory.streams.stream3_cub_temp,
            memory.streams.stream3_cub_temp_bytes,
            memory.streams.current_threshold,
            memory.streams.current_threshold_active_index,
            plan.config.b_micro,
            plan.config.stream3_batch_candidates,
            streams.stream3,
#if BEAM_DEBUG_DEPTH_FLOW_TRACE
            memory.streams.stream3_threshold_pass_count_by_ring,
            memory.streams.stream3_unique_count_by_ring,
#else
            nullptr,
            nullptr,
#endif
            ring);
        if (plan.config.world_size != 1U) {
            if (plan.config.stream3_owner_tiled) {
                stream3_restore_owner_tiled_cuda(
                    memory.streams.unique_key, memory.streams.unique_val, memory.streams.unique_count,
                    memory.streams.parent_base + static_cast<std::uint64_t>(ring) * plan.derived.ring_slot_count,
                    memory.streams.local_pending_buffer, memory.streams.local_pending_count,
                    ring_remote_send_buffer, memory.streams.send_count, memory.streams.send_offset,
                    memory.streams.stream3_owner, memory.streams.stream3_partition_key_a,
                    static_cast<std::uint16_t>(plan.config.local_rank), plan.config.world_size,
                    plan.config.b_micro, plan.config.stream3_batch_candidates, streams.stream3,
                    memory.streams.stream3_cub_temp, memory.streams.stream3_cub_temp_bytes,
                    memory.streams.fatal_error_flag, memory.streams.fatal_error_trace,
                    plan.config.stream5_compact_wire);
            } else {
#if BEAM_EXPERIMENTAL_OWNER_RADIX
            // These partition arrays and CUB scratch are next used by the
            // shard collector on this same stream, after routing has finished.
            stream3_restore_owner_radix_cuda(
                memory.streams.unique_key, memory.streams.unique_val, memory.streams.unique_count,
                memory.streams.parent_base + static_cast<std::uint64_t>(ring) * plan.derived.ring_slot_count,
                memory.streams.local_pending_buffer, memory.streams.local_pending_count,
                ring_remote_send_buffer, memory.streams.send_count, memory.streams.send_offset,
                memory.streams.stream3_partition_key_a, memory.streams.stream3_partition_key_b,
                memory.streams.stream3_partition_val_a, memory.streams.stream3_partition_val_b,
                memory.streams.stream3_cub_temp, memory.streams.stream3_cub_temp_bytes,
                static_cast<std::uint16_t>(plan.config.local_rank), plan.config.world_size,
                plan.config.b_micro, plan.config.stream3_batch_candidates, streams.stream3,
                memory.streams.fatal_error_flag, memory.streams.fatal_error_trace,
                    plan.config.stream5_compact_wire);
#else
            stream3_restore_owner_split_cuda(
                memory.streams.unique_key,
                memory.streams.unique_val,
                memory.streams.unique_count,
                memory.streams.parent_base + static_cast<std::uint64_t>(ring) * plan.derived.ring_slot_count,
                memory.streams.local_pending_buffer,
                memory.streams.local_pending_count,
                ring_remote_send_buffer,
                memory.streams.send_count,
                memory.streams.send_offset,
                memory.streams.stream3_owner,
                static_cast<std::uint16_t>(plan.config.local_rank),
                plan.config.world_size,
                plan.config.b_micro,
                plan.config.stream3_batch_candidates,
                streams.stream3,
                    plan.config.stream5_compact_wire);
#endif
            }
        }
        if (plan.config.shard_buffer_count == 1U) {
            stream3_drain_global_spill_cuda(
                memory.streams.global_spill_buffer_a,
                memory.streams.global_spill_buffer_b,
                memory.streams.global_spill_count,
                memory.streams.global_spill_active_index,
                memory.streams.survivor_shard,
                memory.streams.clean_count,
                memory.streams.dirty_count,
                memory.streams.processing_flag,
                memory.streams.stream3_shard_counts,
                memory.streams.stream3_shard_offsets,
                memory.streams.stream3_spill_counts,
                memory.streams.stream3_spill_offsets,
                memory.streams.stream3_partition_key_a,
                memory.streams.stream3_partition_key_b,
                memory.streams.stream3_partition_val_a,
                memory.streams.stream3_partition_val_b,
                memory.streams.stream3_partition_unique_shard,
                memory.streams.stream3_partition_unique_counts,
                memory.streams.stream3_partition_unique_count,
                memory.streams.stream3_cub_temp,
                memory.streams.stream3_cub_temp_bytes,
                plan.config.shard_count,
                plan.config.global_spill_capacity,
                plan.config.shard_capacity_candidates,
                plan.config.stream4_batch_candidates,
                streams.stream3,
                memory.streams.fatal_error_flag,
                memory.streams.fatal_error_trace);
        }
        if (plan.config.world_size == 1U) {
            stream3_restore_collect_single_owner_cuda(
                memory.streams.unique_key,
                memory.streams.unique_val,
                memory.streams.unique_count,
                memory.streams.parent_base + static_cast<std::uint64_t>(ring) * plan.derived.ring_slot_count,
                memory.streams.local_pending_count,
                memory.streams.send_count,
                memory.streams.send_offset,
                memory.streams.survivor_shard,
                memory.streams.clean_count,
                memory.streams.dirty_count,
                memory.streams.processing_flag,
                memory.streams.global_spill_buffer_a,
                memory.streams.global_spill_buffer_b,
                memory.streams.global_spill_count,
                memory.streams.global_spill_active_index,
                memory.streams.stream3_write_buffer_index,
                memory.streams.stream3_shard_counts,
                memory.streams.stream3_shard_offsets,
                memory.streams.stream3_spill_counts,
                memory.streams.stream3_spill_offsets,
                memory.streams.stream3_partition_key_a,
                memory.streams.stream3_partition_key_b,
                memory.streams.stream3_partition_val_a,
                memory.streams.stream3_partition_val_b,
                memory.streams.stream3_partition_unique_shard,
                memory.streams.stream3_partition_unique_counts,
                memory.streams.stream3_partition_unique_count,
                memory.streams.stream3_cub_temp,
                memory.streams.stream3_cub_temp_bytes,
                static_cast<std::uint16_t>(plan.config.local_rank),
                plan.config.b_micro,
                plan.config.stream3_batch_candidates,
                plan.config.shard_count,
                plan.config.shard_buffer_count,
                plan.config.shard_capacity_candidates,
                plan.config.stream4_batch_candidates,
                plan.config.global_spill_capacity,
                streams.stream3,
                memory.streams.fatal_error_flag,
                memory.streams.fatal_error_trace);
        } else {
            stream3_collect_local_pending_cuda(
                memory.streams.local_pending_buffer,
                memory.streams.local_pending_count,
                memory.streams.survivor_shard,
                memory.streams.clean_count,
                memory.streams.dirty_count,
                memory.streams.processing_flag,
                memory.streams.global_spill_buffer_a,
                memory.streams.global_spill_buffer_b,
                memory.streams.global_spill_count,
                memory.streams.global_spill_active_index,
                memory.streams.stream3_write_buffer_index,
                memory.streams.stream3_shard_counts,
                memory.streams.stream3_shard_offsets,
                memory.streams.stream3_spill_counts,
                memory.streams.stream3_spill_offsets,
                memory.streams.stream3_partition_key_a,
                memory.streams.stream3_partition_key_b,
                memory.streams.stream3_partition_val_a,
                memory.streams.stream3_partition_val_b,
                memory.streams.stream3_partition_unique_shard,
                memory.streams.stream3_partition_unique_counts,
                memory.streams.stream3_partition_unique_count,
                memory.streams.stream3_cub_temp,
                memory.streams.stream3_cub_temp_bytes,
                plan.config.stream3_batch_candidates,
                plan.config.shard_count,
                plan.config.shard_buffer_count,
                plan.config.shard_capacity_candidates,
                plan.config.stream4_batch_candidates,
                plan.config.global_spill_capacity,
                streams.stream3,
                memory.streams.fatal_error_flag,
                memory.streams.fatal_error_trace);
        }
        stream3_build_ready_shard_queue_cuda(
            memory.streams.clean_count,
            memory.streams.dirty_count,
            memory.streams.processing_flag,
            memory.streams.stream3_write_buffer_index,
            memory.streams.stream3_ready_flag,
            memory.streams.stream3_ready_shard_list,
            memory.streams.stream3_ready_count,
            plan.config.shard_count,
            plan.config.shard_buffer_count,
            plan.config.shard_capacity_candidates,
            plan.config.stream3_batch_candidates,
            plan.config.stream4_trigger_candidates,
            false,
            false,
            streams.stream3,
            owner_receive_credit(plan.config, plan.stream5_recv_slot_capacity));
        instantiate_captured_graph(streams.stream3, graphs.stream3_ring_graphs[ring], graphs.stream3_ring_execs[ring]);
    }

    const std::uint32_t stream4_slot_count = plan.config.stream4_active_sort_slots;
    graphs.stream4_shard_graphs.resize(
        static_cast<std::uint64_t>(plan.storage_shard_count) * stream4_slot_count,
        nullptr);
    graphs.stream4_shard_execs.resize(
        static_cast<std::uint64_t>(plan.storage_shard_count) * stream4_slot_count,
        nullptr);
    const std::uint32_t stream4_capacity = plan.config.shard_capacity_candidates;
    const std::uint32_t stream4_block_count = (stream4_capacity + 255U) / 256U;
    for (std::uint32_t shard = 0; shard < plan.storage_shard_count; ++shard) {
        const std::uint64_t shard_candidate_offset = static_cast<std::uint64_t>(shard) * stream4_capacity;
        for (std::uint32_t slot = 0; slot < stream4_slot_count; ++slot) {
            const std::uint64_t graph_idx = static_cast<std::uint64_t>(shard) * stream4_slot_count + slot;
            const std::uint64_t slot_candidate_offset = static_cast<std::uint64_t>(slot) * stream4_capacity;
            const std::uint64_t slot_block_offset = static_cast<std::uint64_t>(slot) * stream4_block_count;
            const HistogramAfterHash hist_a(memory.streams.stream4_key_a + slot_candidate_offset, stream4_capacity);
            const HistogramAfterHash hist_b(memory.streams.stream4_key_b + slot_candidate_offset, stream4_capacity);
            auto* slot_cub_temp =
                static_cast<std::byte*>(memory.streams.stream4_cub_temp) +
                static_cast<std::uint64_t>(slot) * memory.streams.stream4_cub_temp_bytes;
            check_cuda(cudaStreamBeginCapture(streams.stream4, cudaStreamCaptureModeGlobal), "cudaStreamBeginCapture stream4_shard_graph");
            stream4_shard_job_device_threshold_cuda(
                memory.streams.survivor_shard + shard_candidate_offset,
                memory.streams.clean_count + shard,
                memory.streams.dirty_count + shard,
                memory.streams.processing_flag + shard,
                memory.streams.current_threshold,
                memory.streams.current_threshold_active_index,
                stream4_capacity,
                memory.streams.stream4_key_a + slot_candidate_offset,
                memory.streams.stream4_key_b + slot_candidate_offset,
                memory.streams.stream4_val_a + slot_candidate_offset,
                memory.streams.stream4_val_b + slot_candidate_offset,
                hist_a.keys, hist_b.keys, hist_a.counts, hist_b.counts,
                memory.streams.stream4_keep_flags + slot_candidate_offset,
                memory.streams.stream4_block_counts + slot_block_offset,
                memory.streams.stream4_block_offsets + slot_block_offset,
                memory.streams.stream4_count + slot,
                memory.streams.shard_score_hist_a + static_cast<std::uint64_t>(shard) * SCORE_BIN_COUNT,
                memory.streams.shard_score_hist_b + static_cast<std::uint64_t>(shard) * SCORE_BIN_COUNT,
                memory.streams.shard_score_hist_active_index + shard,
                slot_cub_temp,
                memory.streams.stream4_cub_temp_bytes,
                streams.stream4);
            instantiate_captured_graph(
                streams.stream4,
                graphs.stream4_shard_graphs[graph_idx],
                graphs.stream4_shard_execs[graph_idx]);
        }
    }
}

void destroy_cuda_graph_job_templates(CudaGraphJobTemplates& graphs) {
    for (cudaGraphExec_t exec : graphs.ring_slot_execs) {
        if (exec) {
            cudaGraphExecDestroy(exec);
        }
    }
    for (cudaGraph_t graph : graphs.ring_slot_graphs) {
        if (graph) {
            cudaGraphDestroy(graph);
        }
    }
    for (cudaEvent_t event : graphs.ring_slot_done) {
        if (event) {
            cudaEventDestroy(event);
        }
    }
    if (graphs.ring_slot_job_index != nullptr) {
        cudaFree(graphs.ring_slot_job_index);
    }
    for (cudaGraphExec_t exec : graphs.stream3_ring_execs) {
        if (exec) {
            cudaGraphExecDestroy(exec);
        }
    }
    for (cudaGraph_t graph : graphs.stream3_ring_graphs) {
        if (graph) {
            cudaGraphDestroy(graph);
        }
    }
    for (cudaGraphExec_t exec : graphs.stream4_shard_execs) {
        if (exec) {
            cudaGraphExecDestroy(exec);
        }
    }
    for (cudaGraph_t graph : graphs.stream4_shard_graphs) {
        if (graph) {
            cudaGraphDestroy(graph);
        }
    }
    graphs = CudaGraphJobTemplates{};
}

DepthDispatchState run_depth_cuda_graphs(
    const StaticMemoryPlan& plan,
    StaticDeviceMemory& memory,
    CudaGraphJobTemplates& graphs,
    DispatcherStreams& streams,
    std::uint64_t frontier_size,
    GeneratedTrackRequest track_request,
    const DispatcherCollective* collective,
    const DispatcherRingSlotLauncher* ring_slot_launcher,
    DepthDispatchStopStage stop_stage) {
    NvtxRange range("Dispatcher_depth_cuda_graphs");
#if !BEAM_DEBUG_PATH_TRACE
    track_request = {};
#endif
    const std::uint32_t ring_slot_job_count = plan.config.ring_count * plan.derived.ring_slot_count;
    const std::uint64_t candidates_per_slot = static_cast<std::uint64_t>(plan.config.b_micro) * MOVE_COUNT;
    const bool use_custom_ring_slot_launcher = ring_slot_launcher != nullptr;
    if (!use_custom_ring_slot_launcher &&
        (graphs.ring_slot_physical_jobs != ring_slot_job_count ||
         graphs.ring_slot_window_jobs == 0U ||
         graphs.ring_slot_window_rings == 0U ||
         graphs.ring_slot_execs.size() != graphs.ring_slot_window_jobs)) {
        throw std::invalid_argument("depth dispatcher ring-slot graph window does not match static memory plan");
    }
    if (graphs.stream3_ring_execs.size() != plan.config.ring_count ||
        graphs.stream4_shard_execs.size() !=
            static_cast<std::uint64_t>(plan.storage_shard_count) * plan.config.stream4_active_sort_slots) {
        throw std::invalid_argument("depth dispatcher graph template counts do not match static memory plan");
    }
    if (track_request.enabled && track_request.move >= MOVE_COUNT) {
        throw std::invalid_argument("generated track request move exceeds MOVE_COUNT");
    }
    if (stop_stage != DepthDispatchStopStage::Full && plan.config.world_size != 1U) {
        throw std::invalid_argument("dispatcher stop-stage smoke modes are single-process only");
    }
    const bool multi_rank = plan.config.world_size > 1U;
    if (multi_rank && (collective == nullptr || collective->comm == nullptr)) {
        throw std::invalid_argument("multi rank depth dispatch requires NCCL collective");
    }
    if (plan.config.inference_parallelism == 0U ||
        plan.config.inference_parallelism > plan.derived.ring_slot_count ||
        streams.stream1_lanes.size() < plan.config.inference_parallelism ||
        streams.stream2_lanes.size() < plan.config.inference_parallelism) {
        throw std::invalid_argument("Stream1 concurrency resources do not match runtime config");
    }
    if (ring_slot_launcher != nullptr && ring_slot_launcher->launch == nullptr) {
        throw std::invalid_argument("custom ring-slot launcher requires a launch callback");
    }
    const std::uint64_t parents_per_stream3_round =
        static_cast<std::uint64_t>(plan.derived.ring_slot_count) * plan.config.b_micro;
    const std::uint64_t local_exchange_rounds =
        frontier_size == 0U
            ? 0U
            : (frontier_size + parents_per_stream3_round - 1ULL) / parents_per_stream3_round;
    const bool calibration_progress=std::getenv("BEAM_CALIBRATION_PROGRESS")!=nullptr;
    const auto progress_trace=[&](const char* phase){
        if(calibration_progress) std::cerr << "calibration_progress rank=" << plan.config.local_rank
            << " phase=" << phase << std::endl;
    };
    std::uint64_t global_exchange_rounds = local_exchange_rounds;
    if (multi_rank) {
        check_cuda(cudaMemcpyAsync(
            memory.streams.stream5_local_round_count,
            &local_exchange_rounds,
            sizeof(local_exchange_rounds),
            cudaMemcpyHostToDevice,
            streams.stream5), "cudaMemcpyAsync local stream5 round count");
        check_nccl_dispatcher(
            ncclAllReduce(
                memory.streams.stream5_local_round_count,
                memory.streams.stream5_global_round_count,
                1,
                ncclUint64,
                ncclMax,
                collective->comm,
                streams.stream5),
            "ncclAllReduce stream5 round count");
        check_cuda(cudaMemcpyAsync(
            &global_exchange_rounds,
            memory.streams.stream5_global_round_count,
            sizeof(global_exchange_rounds),
            cudaMemcpyDeviceToHost,
            streams.stream5), "cudaMemcpyAsync global stream5 round count");
        progress_trace("round-count-wait");
        check_cuda(cudaStreamSynchronize(streams.stream5), "cudaStreamSynchronize stream5 round count");
        progress_trace("round-count-ready");
    }

    DepthDispatchState state;
    state.frontier_size = frontier_size;
    if (predict_stats_enabled_from_env()) {
        check_cuda(cudaMemsetAsync(
            memory.streams.stream3_score_hist,
            0,
            SCORE_BIN_COUNT * sizeof(std::uint64_t),
            streams.stream3), "cudaMemsetAsync stream3 score hist");
    }
#if BEAM_DEBUG_DEPTH_FLOW_TRACE
    state.depth_for_log = read_depth_index_host(memory);
    const ThresholdSnapshot threshold_start = read_threshold_snapshot_host(
        memory,
        "cudaMemcpy depth flow threshold start");
    state.threshold_start = threshold_start.threshold;
    state.threshold_start_initialized = threshold_start.initialized;
#endif
    state.tracked_generated.enabled = track_request.enabled;
    state.tracked_generated.request_parent_idx = track_request.parent_idx;
    state.tracked_generated.request_move = track_request.move;
    state.tracked_stream3.enabled = track_request.enabled;
    state.tracked_stream4.enabled = track_request.enabled;
    std::vector<std::uint32_t> host_dirty(plan.storage_shard_count);
    std::vector<std::uint32_t> host_clean(plan.storage_shard_count);
    std::vector<std::uint32_t> host_processing(plan.storage_shard_count);
    std::vector<std::uint32_t> host_ready_shards(plan.storage_shard_count);
    std::vector<std::uint32_t> host_send_count(plan.config.world_size);
    std::vector<std::uint32_t> host_send_offset(static_cast<std::uint64_t>(plan.config.world_size) + 1ULL);
    std::vector<std::uint32_t> host_recv_count(plan.config.world_size);
    std::vector<std::uint32_t> host_recv_offset(static_cast<std::uint64_t>(plan.config.world_size) + 1ULL);
    const bool wave_exchange = plan.config.stream5_shared_slot || plan.config.world_size > 2U;
    std::vector<std::uint32_t> host_routes(wave_exchange ?
        static_cast<std::size_t>(plan.config.world_size) * plan.config.world_size : 0);
    std::vector<std::uint64_t> host_parent_base(ring_slot_job_count, 0);
    std::vector<std::uint32_t> host_count(ring_slot_job_count, 0);
    std::vector<std::uint32_t> pending_stream4_shards;
    pending_stream4_shards.reserve(plan.storage_shard_count * plan.config.ring_count);
    std::uint32_t pending_stream4_head = 0;
    std::vector<std::uint8_t> stream4_pending_shard_queued(plan.storage_shard_count, 0);
    std::vector<std::uint8_t> stream4_logical_running(plan.config.shard_count, 0);
    std::vector<std::uint32_t> stream4_logical_running_shard(
        plan.config.shard_count,
        plan.storage_shard_count);
    std::vector<bool> stream4_slot_busy(plan.config.stream4_active_sort_slots, false);
    std::vector<std::uint32_t> stream4_slot_shard(plan.config.stream4_active_sort_slots, plan.storage_shard_count);
    std::deque<std::uint32_t> stream4_free_slots;
    std::deque<std::uint32_t> stream4_busy_slots;
    for (std::uint32_t slot = 0; slot < plan.config.stream4_active_sort_slots; ++slot) {
        stream4_free_slots.push_back(slot);
    }
    std::uint32_t stream4_jobs_since_threshold_update = 0;
    const bool pipeline_stats_enabled = std::getenv("BEAM_DEBUG_PIPELINE_STATS") != nullptr;
    const char* prefill_selector = std::getenv("BEAM_STREAM5_PREFILL_BEFORE_WAIT");
    if (prefill_selector && std::strcmp(prefill_selector, "0") && std::strcmp(prefill_selector, "1"))
        throw std::invalid_argument("BEAM_STREAM5_PREFILL_BEFORE_WAIT must be 0 or 1");
    const bool prefill_before_wait = prefill_selector && !std::strcmp(prefill_selector, "1");
    const bool ring_graph_debug_sync_enabled = ring_graph_debug_sync_enabled_from_env();

    std::vector<cudaEvent_t> ring_done(plan.config.ring_count, nullptr);
    std::vector<cudaEvent_t> ring_lane_done(
        static_cast<std::uint64_t>(plan.config.ring_count) * plan.config.inference_parallelism,
        nullptr);
    std::vector<cudaEvent_t> stream3_done(plan.config.ring_count, nullptr);
#if BEAM_DEBUG_STREAM_TIMING
    std::vector<cudaEvent_t> ring_timing_start(plan.config.ring_count, nullptr);
    std::vector<cudaEvent_t> ring_timing_stop(plan.config.ring_count, nullptr);
    std::vector<cudaEvent_t> stream3_timing_start(plan.config.ring_count, nullptr);
    std::vector<cudaEvent_t> stream3_timing_stop(plan.config.ring_count, nullptr);
    std::vector<cudaEvent_t> stream4_timing_start(plan.config.stream4_active_sort_slots, nullptr);
    std::vector<cudaEvent_t> stream4_timing_stop(plan.config.stream4_active_sort_slots, nullptr);
    std::vector<cudaEvent_t> stream5_timing_start(1, nullptr);
    std::vector<cudaEvent_t> stream5_timing_stop(1, nullptr);
    std::vector<cudaEvent_t> stream3_spill_drain_timing_start(1, nullptr);
    std::vector<cudaEvent_t> stream3_spill_drain_timing_stop(1, nullptr);
#endif
    for (std::uint32_t ring = 0; ring < plan.config.ring_count; ++ring) {
        check_cuda(cudaEventCreateWithFlags(&ring_done[ring], cudaEventDisableTiming), "cudaEventCreate ring done");
        check_cuda(cudaEventCreateWithFlags(&stream3_done[ring], cudaEventDisableTiming), "cudaEventCreate stream3 done");
        for (std::uint32_t lane = 0; lane < plan.config.inference_parallelism; ++lane) {
            check_cuda(
                cudaEventCreateWithFlags(
                    &ring_lane_done[
                        static_cast<std::uint64_t>(ring) * plan.config.inference_parallelism + lane],
                    cudaEventDisableTiming),
                "cudaEventCreate stream1 ring lane done");
        }
#if BEAM_DEBUG_STREAM_TIMING
        check_cuda(cudaEventCreate(&ring_timing_start[ring]), "cudaEventCreate ring timing start");
        check_cuda(cudaEventCreate(&ring_timing_stop[ring]), "cudaEventCreate ring timing stop");
        check_cuda(cudaEventCreate(&stream3_timing_start[ring]), "cudaEventCreate stream3 timing start");
        check_cuda(cudaEventCreate(&stream3_timing_stop[ring]), "cudaEventCreate stream3 timing stop");
#endif
    }
#if BEAM_DEBUG_STREAM_TIMING
    for (std::uint32_t slot = 0; slot < plan.config.stream4_active_sort_slots; ++slot) {
        check_cuda(cudaEventCreate(&stream4_timing_start[slot]), "cudaEventCreate stream4 timing start");
        check_cuda(cudaEventCreate(&stream4_timing_stop[slot]), "cudaEventCreate stream4 timing stop");
    }
    check_cuda(cudaEventCreate(&stream5_timing_start[0]), "cudaEventCreate stream5 timing start");
    check_cuda(cudaEventCreate(&stream5_timing_stop[0]), "cudaEventCreate stream5 timing stop");
    check_cuda(cudaEventCreate(&stream3_spill_drain_timing_start[0]), "cudaEventCreate stream3 spill drain timing start");
    check_cuda(cudaEventCreate(&stream3_spill_drain_timing_stop[0]), "cudaEventCreate stream3 spill drain timing stop");
#endif
    struct EventCleanup {
        std::vector<std::vector<cudaEvent_t>*>& groups;
        ~EventCleanup() {
            for (std::vector<cudaEvent_t>* group : groups) {
                for (cudaEvent_t event : *group) {
                    if (event) {
                        cudaEventDestroy(event);
                    }
                }
            }
        }
    };
    std::vector<std::vector<cudaEvent_t>*> event_groups{
        &ring_done,
        &ring_lane_done,
        &stream3_done
#if BEAM_DEBUG_STREAM_TIMING
        ,
        &ring_timing_start,
        &ring_timing_stop,
        &stream3_timing_start,
        &stream3_timing_stop,
        &stream4_timing_start,
        &stream4_timing_stop,
        &stream5_timing_start,
        &stream5_timing_stop,
        &stream3_spill_drain_timing_start,
        &stream3_spill_drain_timing_stop
#endif
    };
    EventCleanup event_cleanup{event_groups};

    const auto refresh_stop_requested = [&]() -> bool {
        if (multi_rank) {
            return false;
        }
        if (state.stop_requested) {
            return true;
        }
        std::uint32_t stop_value = 0;
        check_cuda(cudaMemcpy(
            &stop_value,
            memory.stop_flag,
            sizeof(stop_value),
            cudaMemcpyDeviceToHost), "cudaMemcpy stop flag to host scheduler");
        state.stop_requested = stop_value != 0U;
        return state.stop_requested;
    };

    const auto throw_if_stream_fatal_error = [&](const char* phase) {
        std::uint32_t flag = 0;
        check_cuda(cudaMemcpy(
            &flag,
            memory.streams.fatal_error_flag,
            sizeof(flag),
            cudaMemcpyDeviceToHost), "cudaMemcpy stream fatal flag");
        if (flag == 0U) {
            return;
        }
        std::array<std::uint64_t, STREAM_FATAL_TRACE_WORDS> trace{};
        check_cuda(cudaMemcpy(
            trace.data(),
            memory.streams.fatal_error_trace,
            trace.size() * sizeof(std::uint64_t),
            cudaMemcpyDeviceToHost), "cudaMemcpy stream fatal trace");
        throw std::runtime_error(stream_fatal_error_message(phase, flag, trace));
    };

    enum class RingState : std::uint8_t {
        Free,
        Stream1Running,
        ReadyForStream3,
        Stream3Running
    };
    std::vector<RingState> ring_state(plan.config.ring_count, RingState::Free);
    std::deque<std::uint32_t> stream1_running_rings;
    std::deque<std::uint32_t> stream3_ready_rings;
    bool stream3_active = false;
    std::uint32_t stream3_active_ring = plan.config.ring_count;
    std::function<void(std::uint32_t)> scan_tracked_stream4_output;

    const auto pending_stream4_count = [&]() -> std::uint32_t {
        return static_cast<std::uint32_t>(pending_stream4_shards.size() - pending_stream4_head);
    };

    const auto stream4_logical_shard = [&](std::uint32_t shard) -> std::uint32_t {
        const std::uint32_t shard_buffer_count = std::max(1U, plan.config.shard_buffer_count);
        return shard / shard_buffer_count;
    };

    const auto debug_stream4_pending_skip = [&](
        const char* phase,
        const char* reason,
        std::uint32_t shard,
        std::uint32_t logical_shard) {
#if BEAM_DEBUG_STREAM4_HISTOGRAM_TRACE
        std::uint32_t pending = 0;
        std::uint32_t running = 0;
        std::uint32_t running_shard = plan.storage_shard_count;
        if (shard < plan.storage_shard_count) {
            pending = stream4_pending_shard_queued[shard];
        }
        if (logical_shard < plan.config.shard_count) {
            running = stream4_logical_running[logical_shard];
            running_shard = stream4_logical_running_shard[logical_shard];
        }
        std::cout << "stream4_pending_skip"
                  << " rank=" << plan.config.local_rank
                  << " phase=" << phase
                  << " reason=" << reason
                  << " shard=" << shard
                  << " logical_shard=" << logical_shard
                  << " pending_queued=" << pending
                  << " running=" << running
                  << " running_shard=" << running_shard
                  << " pending_count=" << pending_stream4_count()
                  << " busy_slots=" << stream4_busy_slots.size()
                  << " free_slots=" << stream4_free_slots.size()
                  << "\n";
#else
        (void)phase;
        (void)reason;
        (void)shard;
        (void)logical_shard;
#endif
    };

    const auto debug_pipeline_stats = [&](
        const char* phase,
        std::uint32_t a = UINT32_MAX,
        std::uint32_t b = UINT32_MAX) {
        if (!pipeline_stats_enabled) {
            return;
        }
        std::vector<std::uint32_t> clean(plan.storage_shard_count);
        std::vector<std::uint32_t> dirty(plan.storage_shard_count);
        std::vector<std::uint32_t> processing(plan.storage_shard_count);
        std::vector<std::uint32_t> last_spill(plan.config.shard_count);
        std::uint32_t spill_counts[2]{};
        std::uint32_t spill_active = 0;
        check_cuda(cudaMemcpy(
            clean.data(),
            memory.streams.clean_count,
            static_cast<std::uint64_t>(plan.storage_shard_count) * sizeof(std::uint32_t),
            cudaMemcpyDeviceToHost), "cudaMemcpy pipeline clean");
        check_cuda(cudaMemcpy(
            dirty.data(),
            memory.streams.dirty_count,
            static_cast<std::uint64_t>(plan.storage_shard_count) * sizeof(std::uint32_t),
            cudaMemcpyDeviceToHost), "cudaMemcpy pipeline dirty");
        check_cuda(cudaMemcpy(
            processing.data(),
            memory.streams.processing_flag,
            static_cast<std::uint64_t>(plan.storage_shard_count) * sizeof(std::uint32_t),
            cudaMemcpyDeviceToHost), "cudaMemcpy pipeline processing");
        check_cuda(cudaMemcpy(
            last_spill.data(),
            memory.streams.stream3_spill_counts,
            static_cast<std::uint64_t>(plan.config.shard_count) * sizeof(std::uint32_t),
            cudaMemcpyDeviceToHost), "cudaMemcpy pipeline last spill");
        check_cuda(cudaMemcpy(
            spill_counts,
            memory.streams.global_spill_count,
            sizeof(spill_counts),
            cudaMemcpyDeviceToHost), "cudaMemcpy pipeline spill counts");
        check_cuda(cudaMemcpy(
            &spill_active,
            memory.streams.global_spill_active_index,
            sizeof(spill_active),
            cudaMemcpyDeviceToHost), "cudaMemcpy pipeline spill active");
        spill_active &= 1U;
        std::uint64_t clean_total = 0;
        std::uint64_t dirty_total = 0;
        std::uint64_t last_spill_total = 0;
        std::uint32_t busy_shards = 0;
        std::uint32_t dirty_shards = 0;
        for (std::uint32_t shard = 0; shard < plan.storage_shard_count; ++shard) {
            clean_total += clean[shard];
            dirty_total += dirty[shard];
            busy_shards += processing[shard] != 0U ? 1U : 0U;
            dirty_shards += dirty[shard] != 0U ? 1U : 0U;
        }
        for (std::uint32_t shard = 0; shard < plan.config.shard_count; ++shard) {
            last_spill_total += last_spill[shard];
        }
        std::cout << "pipeline_stats"
                  << " phase=" << phase
                  << " a=" << a
                  << " b=" << b
                  << " stream3_jobs=" << state.stream3_jobs_launched
                  << " stream4_jobs=" << state.stream4_jobs_launched
                  << " pending=" << pending_stream4_count()
                  << " busy_slots=" << stream4_busy_slots.size()
                  << " free_slots=" << stream4_free_slots.size()
                  << " busy_shards=" << busy_shards
                  << " dirty_shards=" << dirty_shards
                  << " clean_total=" << clean_total
                  << " dirty_total=" << dirty_total
                  << " last_spill_total=" << last_spill_total
                  << " spill_active_idx=" << spill_active
                  << " active_spill=" << spill_counts[spill_active]
                  << " inactive_spill=" << spill_counts[spill_active ^ 1U]
                  << "\n";
        if (plan.storage_shard_count <= 32U) {
            auto print_array = [&](const char* name, const std::vector<std::uint32_t>& values) {
                std::cout << " " << name << "=";
                for (std::uint32_t shard = 0; shard < values.size(); ++shard) {
                    if (shard != 0U) {
                        std::cout << ",";
                    }
                    std::cout << values[shard];
                }
            };
            std::cout << "pipeline_shards"
                      << " phase=" << phase
                      << " a=" << a
                      << " b=" << b;
            print_array("clean", clean);
            print_array("dirty", dirty);
            print_array("processing", processing);
            print_array("last_spill", last_spill);
            std::cout << "\n";
        }
    };

#if BEAM_DEBUG_DEPTH_FLOW_TRACE
    const auto sum_stream3_partition_counts = [&](const std::uint32_t* device_counts) -> std::uint64_t {
        return sum_u32_device_array_host(
            device_counts,
            plan.config.shard_count,
            "cudaMemcpy depth flow stream3 partition counts");
    };

    const auto accumulate_stream3_local_flow = [&](std::uint32_t ring) {
        std::uint32_t threshold_pass = 0;
        std::uint32_t unique_count = 0;
        std::uint32_t local_pending_count = 0;
        std::uint64_t ring_generated = 0;
        for (std::uint32_t slot = 0; slot < plan.derived.ring_slot_count; ++slot) {
            const std::uint32_t job = ring * plan.derived.ring_slot_count + slot;
            ring_generated += static_cast<std::uint64_t>(host_count[job]) * MOVE_COUNT;
        }
        check_cuda(cudaMemcpy(
            &threshold_pass,
            memory.streams.stream3_threshold_pass_count_by_ring + ring,
            sizeof(threshold_pass),
            cudaMemcpyDeviceToHost), "cudaMemcpy depth flow stream3 threshold pass");
        check_cuda(cudaMemcpy(
            &unique_count,
            memory.streams.stream3_unique_count_by_ring + ring,
            sizeof(unique_count),
            cudaMemcpyDeviceToHost), "cudaMemcpy depth flow stream3 unique");
        check_cuda(cudaMemcpy(
            &local_pending_count,
            memory.streams.local_pending_count,
            sizeof(local_pending_count),
            cudaMemcpyDeviceToHost), "cudaMemcpy depth flow local pending");
        check_cuda(cudaMemcpy(
            host_send_count.data(),
            memory.streams.send_count,
            static_cast<std::uint64_t>(plan.config.world_size) * sizeof(std::uint32_t),
            cudaMemcpyDeviceToHost), "cudaMemcpy depth flow send counts");
        std::uint64_t send_total = 0;
        for (std::uint32_t count : host_send_count) {
            send_total += count;
        }
        state.stream3_threshold_pass_total += threshold_pass;
        state.stream3_unique_total += unique_count;
        state.stream3_local_pending_total += local_pending_count;
        state.stream3_remote_send_total += send_total;
        state.stream3_local_write_total += sum_stream3_partition_counts(memory.streams.stream3_shard_counts);
        state.stream3_local_spill_total += sum_stream3_partition_counts(memory.streams.stream3_spill_counts);
        const bool trace_ring =
            ring < 2U ||
            ring + 2U >= plan.config.ring_count ||
            static_cast<std::uint64_t>(threshold_pass) != ring_generated;
        if (trace_ring) {
            std::cout << "depth_flow_trace"
                      << " rank=" << plan.config.local_rank
                      << " depth=" << state.depth_for_log
                      << " phase=stream3_ring"
                      << " ring=" << ring
                      << " generated=" << ring_generated
                      << " threshold_pass=" << threshold_pass
                      << " unique_count=" << unique_count
                      << " local_pending=" << local_pending_count
                      << " remote_send=" << send_total
                      << "\n";
        }
    };

    const auto accumulate_stream3_remote_flow = [&](std::uint64_t recv_total) {
        state.stream5_recv_total += recv_total;
        state.stream3_remote_write_total += sum_stream3_partition_counts(memory.streams.stream3_shard_counts);
        state.stream3_remote_spill_total += sum_stream3_partition_counts(memory.streams.stream3_spill_counts);
    };
#endif

#if BEAM_DEBUG_STREAM4_HISTOGRAM_TRACE
    std::vector<std::uint32_t> stream4_trace_hist_a(SCORE_BIN_COUNT);
    std::vector<std::uint32_t> stream4_trace_hist_b(SCORE_BIN_COUNT);
    const auto debug_stream4_histogram_trace = [&](
        const char* phase,
        std::uint32_t shard,
        std::uint32_t slot) {
        if (shard >= plan.storage_shard_count) {
            return;
        }
        const std::uint64_t shard_hist_offset =
            static_cast<std::uint64_t>(shard) * SCORE_BIN_COUNT;
        std::uint32_t active = 0;
        std::uint32_t clean = 0;
        std::uint32_t dirty = 0;
        std::uint32_t processing = 0;
        std::uint32_t scratch_count = 0;
        std::uint32_t threshold_active = 0;
        std::uint32_t threshold = UINT32_THRESHOLD_MAX;
        std::uint32_t threshold_initialized[2]{};
        check_cuda(cudaMemcpy(
            &active,
            memory.streams.shard_score_hist_active_index + shard,
            sizeof(active),
            cudaMemcpyDeviceToHost), "cudaMemcpy stream4 histogram trace active index");
        check_cuda(cudaMemcpy(
            &clean,
            memory.streams.clean_count + shard,
            sizeof(clean),
            cudaMemcpyDeviceToHost), "cudaMemcpy stream4 histogram trace clean count");
        check_cuda(cudaMemcpy(
            &dirty,
            memory.streams.dirty_count + shard,
            sizeof(dirty),
            cudaMemcpyDeviceToHost), "cudaMemcpy stream4 histogram trace dirty count");
        check_cuda(cudaMemcpy(
            &processing,
            memory.streams.processing_flag + shard,
            sizeof(processing),
            cudaMemcpyDeviceToHost), "cudaMemcpy stream4 histogram trace processing flag");
        check_cuda(cudaMemcpy(
            stream4_trace_hist_a.data(),
            memory.streams.shard_score_hist_a + shard_hist_offset,
            SCORE_BIN_COUNT * sizeof(std::uint32_t),
            cudaMemcpyDeviceToHost), "cudaMemcpy stream4 histogram trace hist a");
        check_cuda(cudaMemcpy(
            stream4_trace_hist_b.data(),
            memory.streams.shard_score_hist_b + shard_hist_offset,
            SCORE_BIN_COUNT * sizeof(std::uint32_t),
            cudaMemcpyDeviceToHost), "cudaMemcpy stream4 histogram trace hist b");
        if (slot < plan.config.stream4_active_sort_slots) {
            check_cuda(cudaMemcpy(
                &scratch_count,
                memory.streams.stream4_count + slot,
                sizeof(scratch_count),
                cudaMemcpyDeviceToHost), "cudaMemcpy stream4 histogram trace scratch count");
        }
        check_cuda(cudaMemcpy(
            &threshold_active,
            memory.streams.current_threshold_active_index,
            sizeof(threshold_active),
            cudaMemcpyDeviceToHost), "cudaMemcpy stream4 histogram trace threshold active");
        check_cuda(cudaMemcpy(
            threshold_initialized,
            memory.streams.threshold_initialized,
            sizeof(threshold_initialized),
            cudaMemcpyDeviceToHost), "cudaMemcpy stream4 histogram trace threshold initialized");
        check_cuda(cudaMemcpy(
            &threshold,
            memory.streams.current_threshold + (threshold_active & 1U),
            sizeof(threshold),
            cudaMemcpyDeviceToHost), "cudaMemcpy stream4 histogram trace threshold");

        active &= 1U;
        const std::uint32_t inactive = active ^ 1U;
        const std::uint32_t* active_hist =
            active == 0U ? stream4_trace_hist_a.data() : stream4_trace_hist_b.data();
        const std::uint32_t* inactive_hist =
            active == 0U ? stream4_trace_hist_b.data() : stream4_trace_hist_a.data();
        const HistogramSummary a_summary =
            summarize_histogram(stream4_trace_hist_a.data(), threshold, plan.derived.global_beam_width_effective);
        const HistogramSummary b_summary =
            summarize_histogram(stream4_trace_hist_b.data(), threshold, plan.derived.global_beam_width_effective);
        const HistogramSummary active_summary =
            summarize_histogram(active_hist, threshold, plan.derived.global_beam_width_effective);
        const HistogramSummary inactive_summary =
            summarize_histogram(inactive_hist, threshold, plan.derived.global_beam_width_effective);
        const std::uint32_t shard_buffer_count = std::max(1U, plan.config.shard_buffer_count);
        const std::uint32_t logical_shard = shard / shard_buffer_count;
        const std::uint32_t physical_buffer = shard % shard_buffer_count;
        const std::uint64_t clean_dirty_total =
            static_cast<std::uint64_t>(clean) + static_cast<std::uint64_t>(dirty);

        std::cout << "stream4_histogram_trace"
                  << " rank=" << plan.config.local_rank
                  << " phase=" << phase
                  << " shard=" << shard
                  << " logical_shard=" << logical_shard
                  << " physical_buffer=" << physical_buffer
                  << " slot=" << slot
                  << " active_index=" << active
                  << " inactive_index=" << inactive
                  << " clean_count=" << clean
                  << " dirty_count=" << dirty
                  << " clean_dirty_total=" << clean_dirty_total
                  << " processing=" << processing
                  << " threshold_active_index=" << (threshold_active & 1U)
                  << " threshold=" << threshold
                  << " threshold_initialized0=" << threshold_initialized[0]
                  << " threshold_initialized1=" << threshold_initialized[1]
                  << " a_total=" << a_summary.total
                  << " b_total=" << b_summary.total
                  << " active_total=" << active_summary.total
                  << " inactive_total=" << inactive_summary.total
                  << " active_less=" << active_summary.less
                  << " active_equal=" << active_summary.equal
                  << " inactive_less=" << inactive_summary.less
                  << " inactive_equal=" << inactive_summary.equal
                  << " active_total_delta=" << delta_u64_string(active_summary.total, clean)
                  << " inactive_total_delta=" << delta_u64_string(inactive_summary.total, clean)
                  << " active_matches_clean=" << (active_summary.total == clean ? 1 : 0)
                  << " inactive_matches_clean=" << (inactive_summary.total == clean ? 1 : 0)
                  << " scratch_count=" << scratch_count
                  << " stream3_jobs=" << state.stream3_jobs_launched
                  << " stream4_jobs=" << state.stream4_jobs_launched
                  << " jobs_since_threshold=" << stream4_jobs_since_threshold_update
                  << " pending=" << pending_stream4_count()
                  << " busy_slots=" << stream4_busy_slots.size()
                  << " free_slots=" << stream4_free_slots.size()
                  << "\n";
    };
#else
    const auto debug_stream4_histogram_trace = [](
        const char*,
        std::uint32_t,
        std::uint32_t) {};
#endif

    const auto update_stream4_queue_peaks = [&]() {
        state.stream4_pending_shards_max =
            std::max(state.stream4_pending_shards_max, pending_stream4_count());
        state.stream4_busy_slots_max =
            std::max<std::uint32_t>(
                state.stream4_busy_slots_max,
                static_cast<std::uint32_t>(stream4_busy_slots.size()));
    };

    const auto stream3_has_writable_buffer = [&](std::uint64_t local, std::uint64_t remote = 0ULL) -> bool {
        NvtxRange service_range("Dispatcher_Stream3_writable_metadata");
        if (plan.config.shard_buffer_count <= 1U) {
            return true;
        }
        // All keys in a submission can land in the same shard.
        // During this host-side check S4 can release a bank but no new S4
        // work can claim it. Reject busy banks before sampling their counts.
        check_cuda(cudaMemcpy(
            host_processing.data(),
            memory.streams.processing_flag,
            static_cast<std::uint64_t>(plan.storage_shard_count) * sizeof(std::uint32_t),
            cudaMemcpyDeviceToHost), "cudaMemcpy stream3 writable processing");
        check_cuda(cudaMemcpy(
            host_clean.data(),
            memory.streams.clean_count,
            static_cast<std::uint64_t>(plan.storage_shard_count) * sizeof(std::uint32_t),
            cudaMemcpyDeviceToHost), "cudaMemcpy stream3 writable clean");
        check_cuda(cudaMemcpy(
            host_dirty.data(),
            memory.streams.dirty_count,
            static_cast<std::uint64_t>(plan.storage_shard_count) * sizeof(std::uint32_t),
            cudaMemcpyDeviceToHost), "cudaMemcpy stream3 writable dirty");
        for (std::uint32_t logical_shard = 0; logical_shard < plan.config.shard_count; ++logical_shard) {
            std::uint32_t largest = 0, second = 0;
            for (std::uint32_t buffer = 0; buffer < plan.config.shard_buffer_count; ++buffer) {
                const std::uint32_t physical_shard =
                    logical_shard * plan.config.shard_buffer_count + buffer;
                const std::uint32_t occupied =
                    host_clean[physical_shard] + host_dirty[physical_shard];
                if (host_processing[physical_shard] || occupied >= plan.config.shard_capacity_candidates)
                    continue;
                const auto available = plan.config.shard_capacity_candidates - occupied;
                second = std::max(second, std::min(largest, available));
                largest = std::max(largest, available);
            }
            if (!owner_writes_fit(largest, second, local, remote)) {
                debug_pipeline_stats("stream3_backpressure", logical_shard, UINT32_MAX);
                return false;
            }
        }
        return true;
    };

#if BEAM_DEBUG_STREAM_TIMING
    const auto update_global_spill_peak = [&]() {
        std::uint32_t spill_counts[2]{};
        check_cuda(cudaMemcpy(
            spill_counts,
            memory.streams.global_spill_count,
            sizeof(spill_counts),
            cudaMemcpyDeviceToHost), "cudaMemcpy global spill counts timing");
        state.global_spill_peak = std::max(state.global_spill_peak, spill_counts[0]);
        state.global_spill_peak = std::max(state.global_spill_peak, spill_counts[1]);
    };
#else
    const auto update_global_spill_peak = [&]() {};
#endif

    const auto mark_stream4_slot_complete = [&](std::uint32_t slot) {
#if BEAM_DEBUG_STREAM_TIMING
        accumulate_elapsed_ms(
            stream4_timing_start[slot],
            stream4_timing_stop[slot],
            state.stream4_ms_total,
            &state.stream4_ms_max,
            "cudaEventElapsedTime stream4 job");
#endif
        if (scan_tracked_stream4_output) {
            scan_tracked_stream4_output(slot);
        }
        const std::uint32_t completed_shard = stream4_slot_shard[slot];
        debug_stream4_histogram_trace("stream4_complete_post", completed_shard, slot);
        debug_pipeline_stats("stream4_complete", completed_shard, slot);
        if (completed_shard < plan.storage_shard_count) {
            const std::uint32_t logical_shard = stream4_logical_shard(completed_shard);
            if (logical_shard >= plan.config.shard_count) {
                throw std::runtime_error("stream4 completed shard logical index exceeds shard count");
            }
            if (stream4_logical_running_shard[logical_shard] != completed_shard ||
                stream4_logical_running[logical_shard] == 0U) {
                throw std::runtime_error("stream4 completed shard has no matching logical running state");
            }
            stream4_logical_running[logical_shard] = 0U;
            stream4_logical_running_shard[logical_shard] = plan.storage_shard_count;
        }
        stream4_slot_busy[slot] = false;
        stream4_slot_shard[slot] = plan.storage_shard_count;
        stream4_free_slots.push_back(slot);
        ++stream4_jobs_since_threshold_update;
        update_stream4_queue_peaks();
    };

    const auto release_completed_stream4_slots_nonblocking = [&]() -> bool {
        bool progressed = false;
        for (auto pending = stream4_busy_slots.begin(); pending != stream4_busy_slots.end();) {
            const std::uint32_t slot = *pending;
            const cudaError_t status = cudaEventQuery(streams.stream4_slot_done[slot]);
            if (status == cudaSuccess) {
                pending = stream4_busy_slots.erase(pending);
                mark_stream4_slot_complete(slot);
                progressed = true;
            } else if (status != cudaErrorNotReady) {
                check_cuda(status, "cudaEventQuery stream4 slot done");
            } else {
                ++pending;
            }
        }
        return progressed;
    };

    const auto wait_all_stream4_slots = [&]() {
        while (!stream4_busy_slots.empty()) {
            const std::uint32_t slot = stream4_busy_slots.front();
            progress_trace("stream4-slot-wait");
            check_cuda(cudaEventSynchronize(streams.stream4_slot_done[slot]), "cudaEventSynchronize stream4 drain slot");
            stream4_busy_slots.pop_front();
            mark_stream4_slot_complete(slot);
            release_completed_stream4_slots_nonblocking();
        }
    };

    const auto wait_completed_stream4_slot = [&]() -> bool {
        NvtxRange wait_range("Dispatcher_Stream4_no_free_slot_wait");
        if (stream4_busy_slots.empty()) {
            return false;
        }
        if (stream4_busy_slots.size() == 1U) {
            const std::uint32_t slot = stream4_busy_slots.front();
            check_cuda(cudaEventSynchronize(streams.stream4_slot_done[slot]), "cudaEventSynchronize stream4 sort slot");
            stream4_busy_slots.pop_front();
            mark_stream4_slot_complete(slot);
            return true;
        }
        // No dependency requires the oldest physical slot to finish first.
        // Reuse any finished slot through the existing ownership callback.
        // Querying events does not read candidate counts back to the host.
        while (!release_completed_stream4_slots_nonblocking()) {
            std::this_thread::yield();
        }
        return true;
    };

    const auto acquire_stream4_slot_nonblocking = [&]() -> std::uint32_t {
        release_completed_stream4_slots_nonblocking();
        if (!stream4_free_slots.empty()) {
            const std::uint32_t slot = stream4_free_slots.front();
            stream4_free_slots.pop_front();
            return slot;
        }
        return plan.config.stream4_active_sort_slots;
    };

    const auto acquire_stream4_slot_blocking = [&]() -> std::uint32_t {
        const std::uint32_t free_slot = acquire_stream4_slot_nonblocking();
        if (free_slot < plan.config.stream4_active_sort_slots) {
            return free_slot;
        }
        if (!wait_completed_stream4_slot()) {
            throw std::runtime_error("stream4 blocking slot acquire has no busy slot to wait on");
        }
        const std::uint32_t acquired_slot = stream4_free_slots.front();
        stream4_free_slots.pop_front();
        return acquired_slot;
    };

    const auto read_current_threshold_host = [&]() -> std::uint32_t {
        return read_committed_threshold_host(memory, "cudaMemcpy tracked stream4 threshold");
    };

    const auto scan_candidate_array_for_hash = [&](
        const CandidateMeta* device_items,
        std::uint32_t count,
        Hash128 target_hash,
        std::uint32_t& local,
        CandidateMeta& candidate) -> bool {
        if (count == 0U) {
            return false;
        }
        std::vector<CandidateMeta> items(count);
        check_cuda(cudaMemcpy(
            items.data(),
            device_items,
            static_cast<std::uint64_t>(count) * sizeof(CandidateMeta),
            cudaMemcpyDeviceToHost), "cudaMemcpy tracked candidate array");
        for (std::uint32_t i = 0; i < count; ++i) {
            if (items[i].hash == target_hash) {
                local = i;
                candidate = items[i];
                return true;
            }
        }
        return false;
    };

    const auto scan_tracked_shard = [&](
        std::uint32_t shard,
        bool include_dirty,
        std::uint32_t& clean,
        std::uint32_t& dirty,
        std::uint32_t& location,
        std::uint32_t& local,
        CandidateMeta& candidate) -> bool {
        clean = 0;
        dirty = 0;
        location = TrackLocationNone;
        local = UINT32_MAX;
        if (!state.tracked_generated.found || shard >= plan.config.shard_count) {
            return false;
        }
        const std::uint32_t shard_capacity = plan.config.shard_capacity_candidates;
        for (std::uint32_t buffer = 0; buffer < plan.config.shard_buffer_count; ++buffer) {
            const std::uint32_t physical_shard = shard * plan.config.shard_buffer_count + buffer;
            std::uint32_t physical_clean = 0;
            std::uint32_t physical_dirty = 0;
            check_cuda(cudaMemcpy(
                &physical_clean,
                memory.streams.clean_count + physical_shard,
                sizeof(physical_clean),
                cudaMemcpyDeviceToHost), "cudaMemcpy tracked shard clean count");
            check_cuda(cudaMemcpy(
                &physical_dirty,
                memory.streams.dirty_count + physical_shard,
                sizeof(physical_dirty),
                cudaMemcpyDeviceToHost), "cudaMemcpy tracked shard dirty count");
            clean += physical_clean;
            dirty += physical_dirty;
            const std::uint32_t scan_count = std::min<std::uint32_t>(
                include_dirty ? physical_clean + physical_dirty : physical_clean,
                shard_capacity);
            const CandidateMeta* shard_base =
                memory.streams.survivor_shard + static_cast<std::uint64_t>(physical_shard) * shard_capacity;
            if (scan_candidate_array_for_hash(shard_base, scan_count, state.tracked_generated.hash, local, candidate)) {
                location = local < physical_clean ? TrackLocationClean : TrackLocationDirty;
                local += buffer * shard_capacity;
                return true;
            }
        }
        return false;
    };

    const auto scan_tracked_spill = [&](
        std::uint32_t& location,
        std::uint32_t& local,
        std::uint32_t& active_count,
        std::uint32_t& inactive_count,
        CandidateMeta& candidate) -> bool {
        location = TrackLocationNone;
        local = UINT32_MAX;
        active_count = 0;
        inactive_count = 0;
        if (!state.tracked_generated.found) {
            return false;
        }
        std::uint32_t counts[2]{};
        std::uint32_t active = 0;
        check_cuda(cudaMemcpy(
            counts,
            memory.streams.global_spill_count,
            sizeof(counts),
            cudaMemcpyDeviceToHost), "cudaMemcpy tracked spill counts");
        check_cuda(cudaMemcpy(
            &active,
            memory.streams.global_spill_active_index,
            sizeof(active),
            cudaMemcpyDeviceToHost), "cudaMemcpy tracked spill active index");
        active &= 1U;
        const std::uint32_t inactive = active ^ 1U;
        active_count = counts[active];
        inactive_count = counts[inactive];
        CandidateMeta* buffers[2] = {memory.streams.global_spill_buffer_a, memory.streams.global_spill_buffer_b};
        if (scan_candidate_array_for_hash(
                buffers[active],
                std::min(active_count, plan.config.global_spill_capacity),
                state.tracked_generated.hash,
                local,
                candidate)) {
            location = TrackLocationActiveSpill;
            return true;
        }
        if (scan_candidate_array_for_hash(
                buffers[inactive],
                std::min(inactive_count, plan.config.global_spill_capacity),
                state.tracked_generated.hash,
                local,
                candidate)) {
            location = TrackLocationInactiveSpill;
            return true;
        }
        return false;
    };

    const auto scan_tracked_after_stream3 = [&](std::uint32_t ring) {
        if (!state.tracked_generated.found ||
            state.tracked_generated.ring != ring ||
            state.tracked_stream4.after_stream3_scanned) {
            return;
        }
        state.tracked_stream4.after_stream3_scanned = true;
        state.tracked_stream4.after_stream3_threshold = read_current_threshold_host();
        CandidateMeta candidate{};
        std::uint32_t location = TrackLocationNone;
        std::uint32_t local = UINT32_MAX;
        std::uint32_t clean = 0;
        std::uint32_t dirty = 0;
        Stream4TrackEvent event{};
        event.phase = TrackStream4PhaseAfterStream3;
        event.shard = state.tracked_stream4.shard;
        event.threshold = state.tracked_stream4.after_stream3_threshold;
        event.score_key = state.tracked_stream4.score_key;
        if (scan_tracked_shard(state.tracked_stream4.shard, true, clean, dirty, location, local, candidate)) {
            state.tracked_stream4.after_stream3_found = true;
            state.tracked_stream4.after_stream3_location = location;
            state.tracked_stream4.after_stream3_local = local;
            state.tracked_stream4.after_stream3_clean_count = clean;
            state.tracked_stream4.after_stream3_dirty_count = dirty;
            event.found = true;
            event.location = location;
            event.local = local;
            event.clean_count = clean;
            event.dirty_count = dirty;
            state.tracked_stream4_events.push_back(event);
            return;
        }
        state.tracked_stream4.after_stream3_clean_count = clean;
        state.tracked_stream4.after_stream3_dirty_count = dirty;
        event.clean_count = clean;
        event.dirty_count = dirty;
        std::uint32_t active_count = 0;
        std::uint32_t inactive_count = 0;
        if (scan_tracked_spill(location, local, active_count, inactive_count, candidate)) {
            state.tracked_stream4.after_stream3_found = true;
            state.tracked_stream4.after_stream3_location = location;
            state.tracked_stream4.after_stream3_local = local;
            event.found = true;
            event.location = location;
            event.local = local;
        }
        state.tracked_stream4.after_stream3_active_spill_count = active_count;
        state.tracked_stream4.after_stream3_inactive_spill_count = inactive_count;
        event.active_spill_count = active_count;
        event.inactive_spill_count = inactive_count;
        state.tracked_stream4_events.push_back(event);
    };

    const auto scan_tracked_stream3_path = [&](std::uint32_t ring) {
        if (!state.tracked_generated.found ||
            state.tracked_generated.ring != ring ||
            state.tracked_stream3.scanned) {
            return;
        }
        state.tracked_stream3.scanned = true;
        std::uint32_t unique_count = 0;
        check_cuda(cudaMemcpy(
            &unique_count,
            memory.streams.unique_count,
            sizeof(unique_count),
            cudaMemcpyDeviceToHost), "cudaMemcpy tracked stream3 unique count");
        unique_count = std::min(unique_count, plan.config.stream3_batch_candidates);
        state.tracked_stream3.unique_count = unique_count;
        if (unique_count != 0U) {
            std::vector<Hash128> unique_key(unique_count);
            std::vector<std::uint64_t> unique_val(unique_count);
            check_cuda(cudaMemcpy(
                unique_key.data(),
                memory.streams.unique_key,
                static_cast<std::uint64_t>(unique_count) * sizeof(Hash128),
                cudaMemcpyDeviceToHost), "cudaMemcpy tracked stream3 unique keys");
            check_cuda(cudaMemcpy(
                unique_val.data(),
                memory.streams.unique_val,
                static_cast<std::uint64_t>(unique_count) * sizeof(std::uint64_t),
                cudaMemcpyDeviceToHost), "cudaMemcpy tracked stream3 unique values");
            for (std::uint32_t i = 0; i < unique_count; ++i) {
                if (unique_key[i] == state.tracked_generated.hash) {
                    const std::uint64_t value = unique_val[i];
                    const std::uint32_t payload_id = static_cast<std::uint32_t>(value & 0xffffffffULL);
                    const std::uint32_t ring_slot = payload_id / static_cast<std::uint32_t>(candidates_per_slot);
                    const std::uint32_t local_i = payload_id % static_cast<std::uint32_t>(candidates_per_slot);
                    const std::uint32_t parent_local = local_i / static_cast<std::uint32_t>(MOVE_COUNT);
                    const std::uint32_t job = ring * plan.derived.ring_slot_count + ring_slot;
                    state.tracked_stream3.unique_found = true;
                    state.tracked_stream3.unique_local = i;
                    state.tracked_stream3.unique_score_key = static_cast<std::uint32_t>(value >> 32);
                    state.tracked_stream3.unique_payload_id = payload_id;
                    state.tracked_stream3.unique_parent_idx = host_parent_base[job] + parent_local;
                    state.tracked_stream3.unique_move =
                        static_cast<std::uint8_t>(local_i % static_cast<std::uint32_t>(MOVE_COUNT));
                    break;
                }
            }
        }

        std::uint32_t local_pending_count = 0;
        check_cuda(cudaMemcpy(
            &local_pending_count,
            memory.streams.local_pending_count,
            sizeof(local_pending_count),
            cudaMemcpyDeviceToHost), "cudaMemcpy tracked stream3 local pending count");
        local_pending_count = std::min(local_pending_count, plan.config.stream3_batch_candidates);
        state.tracked_stream3.local_pending_count = local_pending_count;
        if (local_pending_count != 0U) {
            std::vector<CandidateMeta> partition(local_pending_count);
            check_cuda(cudaMemcpy(
                partition.data(),
                memory.streams.stream3_partition_val_b,
                static_cast<std::uint64_t>(local_pending_count) * sizeof(CandidateMeta),
                cudaMemcpyDeviceToHost), "cudaMemcpy tracked stream3 partition values");
            for (std::uint32_t i = 0; i < local_pending_count; ++i) {
                if (partition[i].hash == state.tracked_generated.hash) {
                    state.tracked_stream3.partition_found = true;
                    state.tracked_stream3.partition_local = i;
                    break;
                }
            }
        }

        std::uint32_t partition_unique_count = 0;
        check_cuda(cudaMemcpy(
            &partition_unique_count,
            memory.streams.stream3_partition_unique_count,
            sizeof(partition_unique_count),
            cudaMemcpyDeviceToHost), "cudaMemcpy tracked stream3 partition unique count");
        partition_unique_count = std::min(partition_unique_count, plan.config.shard_count + 1U);
        state.tracked_stream3.partition_unique_count = partition_unique_count;
        if (partition_unique_count != 0U) {
            std::vector<std::uint32_t> unique_shard(partition_unique_count);
            std::vector<std::uint32_t> unique_counts(partition_unique_count);
            check_cuda(cudaMemcpy(
                unique_shard.data(),
                memory.streams.stream3_partition_unique_shard,
                static_cast<std::uint64_t>(partition_unique_count) * sizeof(std::uint32_t),
                cudaMemcpyDeviceToHost), "cudaMemcpy tracked stream3 partition unique shards");
            check_cuda(cudaMemcpy(
                unique_counts.data(),
                memory.streams.stream3_partition_unique_counts,
                static_cast<std::uint64_t>(partition_unique_count) * sizeof(std::uint32_t),
                cudaMemcpyDeviceToHost), "cudaMemcpy tracked stream3 partition unique counts");
            for (std::uint32_t group = 0; group < partition_unique_count; ++group) {
                if (unique_shard[group] == state.tracked_generated.shard) {
                    state.tracked_stream3.group_raw_count = unique_counts[group];
                    break;
                }
            }
        }

        const std::uint32_t shard = state.tracked_generated.shard;
        if (shard < plan.config.shard_count) {
            check_cuda(cudaMemcpy(
                &state.tracked_stream3.group_offset,
                memory.streams.stream3_shard_offsets + shard,
                sizeof(state.tracked_stream3.group_offset),
                cudaMemcpyDeviceToHost), "cudaMemcpy tracked stream3 shard offset");
            check_cuda(cudaMemcpy(
                &state.tracked_stream3.shard_write_count,
                memory.streams.stream3_shard_counts + shard,
                sizeof(state.tracked_stream3.shard_write_count),
                cudaMemcpyDeviceToHost), "cudaMemcpy tracked stream3 shard write count");
            check_cuda(cudaMemcpy(
                &state.tracked_stream3.shard_spill_count,
                memory.streams.stream3_spill_counts + shard,
                sizeof(state.tracked_stream3.shard_spill_count),
                cudaMemcpyDeviceToHost), "cudaMemcpy tracked stream3 shard spill count");
            check_cuda(cudaMemcpy(
                &state.tracked_stream3.shard_spill_offset,
                memory.streams.stream3_spill_offsets + shard,
                sizeof(state.tracked_stream3.shard_spill_offset),
                cudaMemcpyDeviceToHost), "cudaMemcpy tracked stream3 shard spill offset");
            check_cuda(cudaMemcpy(
                &state.tracked_stream3.clean_count,
                memory.streams.clean_count + shard,
                sizeof(state.tracked_stream3.clean_count),
                cudaMemcpyDeviceToHost), "cudaMemcpy tracked stream3 clean count");
            check_cuda(cudaMemcpy(
                &state.tracked_stream3.dirty_count,
                memory.streams.dirty_count + shard,
                sizeof(state.tracked_stream3.dirty_count),
                cudaMemcpyDeviceToHost), "cudaMemcpy tracked stream3 dirty count");
            check_cuda(cudaMemcpy(
                &state.tracked_stream3.processing_flag,
                memory.streams.processing_flag + shard,
                sizeof(state.tracked_stream3.processing_flag),
                cudaMemcpyDeviceToHost), "cudaMemcpy tracked stream3 processing flag");
        }
        std::uint32_t spill_counts[2]{};
        std::uint32_t spill_active = 0;
        check_cuda(cudaMemcpy(
            spill_counts,
            memory.streams.global_spill_count,
            sizeof(spill_counts),
            cudaMemcpyDeviceToHost), "cudaMemcpy tracked stream3 spill counts");
        check_cuda(cudaMemcpy(
            &spill_active,
            memory.streams.global_spill_active_index,
            sizeof(spill_active),
            cudaMemcpyDeviceToHost), "cudaMemcpy tracked stream3 spill active");
        spill_active &= 1U;
        state.tracked_stream3.active_spill_count = spill_counts[spill_active];
        state.tracked_stream3.inactive_spill_count = spill_counts[spill_active ^ 1U];
        state.tracked_stream3.spill_capacity = plan.config.global_spill_capacity;
        if (state.tracked_stream3.partition_found &&
            state.tracked_stream3.partition_local >= state.tracked_stream3.group_offset) {
            state.tracked_stream3.local_in_group =
                state.tracked_stream3.partition_local - state.tracked_stream3.group_offset;
            if (state.tracked_stream3.local_in_group >= state.tracked_stream3.shard_write_count) {
                state.tracked_stream3.spill_idx =
                    state.tracked_stream3.shard_spill_offset +
                    state.tracked_stream3.local_in_group -
                    state.tracked_stream3.shard_write_count;
                state.tracked_stream3.spill_capacity_drop =
                    state.tracked_stream3.spill_idx >= plan.config.global_spill_capacity;
            }
        }
    };

    const auto scan_tracked_stream4_input = [&](std::uint32_t shard, std::uint32_t slot, std::uint64_t graph_idx) {
        if (!state.tracked_generated.found ||
            shard != state.tracked_stream4.shard) {
            return;
        }
        ++state.tracked_stream4.input_scan_count;
        const std::uint32_t threshold = read_current_threshold_host();
        CandidateMeta candidate{};
        std::uint32_t location = TrackLocationNone;
        std::uint32_t local = UINT32_MAX;
        std::uint32_t clean = 0;
        std::uint32_t dirty = 0;
        const bool found = scan_tracked_shard(shard, true, clean, dirty, location, local, candidate);
        Stream4TrackEvent event{};
        event.phase = TrackStream4PhaseInput;
        event.found = found;
        event.shard = shard;
        event.slot = slot;
        event.job = static_cast<std::uint32_t>(graph_idx);
        event.location = found ? location : TrackLocationNone;
        event.local = found ? local : UINT32_MAX;
        event.clean_count = clean;
        event.dirty_count = dirty;
        event.threshold = threshold;
        event.score_key = state.tracked_stream4.score_key;
        state.tracked_stream4_events.push_back(event);
        if (found && !state.tracked_stream4.input_found) {
            state.tracked_stream4.input_slot = slot;
            state.tracked_stream4.input_job = static_cast<std::uint32_t>(graph_idx);
            state.tracked_stream4.input_threshold = threshold;
            state.tracked_stream4.input_clean_count = clean;
            state.tracked_stream4.input_dirty_count = dirty;
            state.tracked_stream4.input_found = true;
            state.tracked_stream4.input_location = location;
            state.tracked_stream4.input_local = local;
        } else if (!state.tracked_stream4.input_found) {
            state.tracked_stream4.input_slot = slot;
            state.tracked_stream4.input_job = static_cast<std::uint32_t>(graph_idx);
            state.tracked_stream4.input_threshold = threshold;
            state.tracked_stream4.input_clean_count = clean;
            state.tracked_stream4.input_dirty_count = dirty;
        }
    };

    scan_tracked_stream4_output = [&](std::uint32_t slot) {
        const std::uint32_t shard = stream4_slot_shard[slot];
        if (!state.tracked_generated.found ||
            shard != state.tracked_stream4.shard) {
            return;
        }
        ++state.tracked_stream4.output_scan_count;
        const std::uint32_t job =
            static_cast<std::uint32_t>(static_cast<std::uint64_t>(shard) * plan.config.stream4_active_sort_slots + slot);
        const std::uint32_t threshold = read_current_threshold_host();
        CandidateMeta candidate{};
        std::uint32_t location = TrackLocationNone;
        std::uint32_t local = UINT32_MAX;
        std::uint32_t clean = 0;
        std::uint32_t dirty = 0;
        const bool found = scan_tracked_shard(shard, false, clean, dirty, location, local, candidate);
        Stream4TrackEvent event{};
        event.phase = TrackStream4PhaseOutput;
        event.found = found;
        event.shard = shard;
        event.slot = slot;
        event.job = job;
        event.location = found ? location : TrackLocationNone;
        event.local = found ? local : UINT32_MAX;
        event.clean_count = clean;
        event.dirty_count = dirty;
        event.threshold = threshold;
        event.score_key = state.tracked_stream4.score_key;
        state.tracked_stream4_events.push_back(event);
        if (found && !state.tracked_stream4.output_found) {
            state.tracked_stream4.output_slot = slot;
            state.tracked_stream4.output_job = job;
            state.tracked_stream4.output_threshold = threshold;
            state.tracked_stream4.output_clean_count = clean;
            state.tracked_stream4.output_dirty_count = dirty;
            state.tracked_stream4.output_found = true;
            state.tracked_stream4.output_local = local;
        } else if (!state.tracked_stream4.output_found) {
            state.tracked_stream4.output_slot = slot;
            state.tracked_stream4.output_job = job;
            state.tracked_stream4.output_threshold = threshold;
            state.tracked_stream4.output_clean_count = clean;
            state.tracked_stream4.output_dirty_count = dirty;
        }
    };

    const auto ring_slot_graph_template_job = [&](std::uint32_t ring, std::uint32_t slot) -> std::uint32_t {
        if (!graphs.ring_slot_windowed) {
            return ring * plan.derived.ring_slot_count + slot;
        }
        return (ring % graphs.ring_slot_window_rings) * plan.derived.ring_slot_count + slot;
    };

    const auto ring_slot_graph_template_available = [&](std::uint32_t template_job) -> bool {
        if (!graphs.ring_slot_windowed || graphs.ring_slot_in_use[template_job] == 0U) {
            return true;
        }
        const cudaError_t status = cudaEventQuery(graphs.ring_slot_done[template_job]);
        if (status == cudaSuccess) {
            graphs.ring_slot_in_use[template_job] = 0U;
            return true;
        }
        if (status != cudaErrorNotReady) {
            check_cuda(status, "cudaEventQuery ring slot graph done");
        }
        return false;
    };

    const auto ring_slot_graph_templates_available_for_ring = [&](std::uint32_t ring) -> bool {
        if (use_custom_ring_slot_launcher || !graphs.ring_slot_windowed) {
            return true;
        }
        for (std::uint32_t slot = 0; slot < plan.derived.ring_slot_count; ++slot) {
            const std::uint32_t template_job = ring_slot_graph_template_job(ring, slot);
            if (!ring_slot_graph_template_available(template_job)) {
                return false;
            }
        }
        return true;
    };
    const auto launch_free_rings = [&]() -> bool {
        if (state.stop_requested) {
            return false;
        }
        bool launched_any = false;
        for (std::uint32_t ring = 0; ring < plan.config.ring_count && state.frontier_cursor < frontier_size; ++ring) {
            if (ring_state[ring] != RingState::Free) {
                continue;
            }
            if (!ring_slot_graph_templates_available_for_ring(ring)) {
                continue;
            }
            ring_state[ring] = RingState::Stream1Running;
#if BEAM_DEBUG_STREAM_TIMING
            check_cuda(cudaEventRecord(ring_timing_start[ring], streams.stream1), "cudaEventRecord stream12 timing start");
#endif
            for (std::uint32_t slot = 0; slot < plan.derived.ring_slot_count; ++slot) {
                const std::uint32_t job = ring * plan.derived.ring_slot_count + slot;
                const std::uint32_t lane = slot % plan.config.inference_parallelism;
                cudaStream_t lane_stream = streams.stream1_lanes[lane];
                std::uint64_t parent_base_value = 0;
                std::uint32_t count_value = 0;
                if (state.frontier_cursor < frontier_size) {
                    parent_base_value = state.frontier_cursor;
                    const std::uint64_t remaining_for_job = frontier_size - state.frontier_cursor;
                    count_value = static_cast<std::uint32_t>(
                        std::min<std::uint64_t>(plan.config.b_micro, remaining_for_job));
                    state.frontier_cursor += count_value;
                }
                host_parent_base[job] = parent_base_value;
                host_count[job] = count_value;
#if BEAM_DEBUG_DEPTH_FLOW_TRACE
                state.generated_candidates_total +=
                    static_cast<std::uint64_t>(count_value) * MOVE_COUNT;
#endif
                check_cuda(cudaMemcpyAsync(
                    memory.streams.parent_base + job,
                    &parent_base_value,
                    sizeof(parent_base_value),
                    cudaMemcpyHostToDevice,
                    lane_stream), "cudaMemcpyAsync parent_base");
                check_cuda(cudaMemcpyAsync(
                    memory.streams.count + job,
                    &count_value,
                    sizeof(count_value),
                    cudaMemcpyHostToDevice,
                    lane_stream), "cudaMemcpyAsync count");
                if (count_value != 0U) {
                    if (use_custom_ring_slot_launcher) {
                        DispatcherRingSlotLaunchContext launch_context{};
                        launch_context.job = job;
                        launch_context.ring = ring;
                        launch_context.ring_slot = slot;
                        launch_context.lane = lane;
                        launch_context.b_micro = plan.config.b_micro;
                        launch_context.candidate_offset = static_cast<std::uint64_t>(job) * candidates_per_slot;
                        launch_context.parent_base = parent_base_value;
                        launch_context.count = count_value;
                        launch_context.stream1_lane = lane_stream;
                        launch_context.stream2_lane = streams.stream2_lanes[lane];
                        ring_slot_launcher->launch(launch_context, ring_slot_launcher->user);
                    } else {
                        const std::uint32_t template_job = ring_slot_graph_template_job(ring, slot);
                        if (template_job >= graphs.ring_slot_execs.size() || graphs.ring_slot_execs[template_job] == nullptr) {
                            throw std::runtime_error("ring-slot graph template is missing and no custom launcher is installed");
                        }
                        if (graphs.ring_slot_windowed) {
                            check_cuda(cudaMemcpyAsync(
                                graphs.ring_slot_job_index + template_job,
                                &job,
                                sizeof(job),
                                cudaMemcpyHostToDevice,
                                lane_stream), "cudaMemcpyAsync ring slot graph job index");
                        }
                        check_cuda(cudaGraphLaunch(graphs.ring_slot_execs[template_job], lane_stream), "cudaGraphLaunch ring_slot");
                        if (graphs.ring_slot_windowed) {
                            check_cuda(
                                cudaEventRecord(graphs.ring_slot_done[template_job], lane_stream),
                                "cudaEventRecord ring slot graph done");
                            graphs.ring_slot_in_use[template_job] = 1U;
                            if (ring_graph_debug_sync_enabled) {
                                const cudaError_t sync_status = cudaStreamSynchronize(lane_stream);
                                if (sync_status != cudaSuccess) {
                                    std::cerr
                                        << "ring_slot_graph_debug_error"
                                        << " rank=" << plan.config.local_rank
                                        << " ring=" << ring
                                        << " slot=" << slot
                                        << " lane=" << lane
                                        << " job=" << job
                                        << " template_job=" << template_job
                                        << " parent_base=" << parent_base_value
                                        << " count=" << count_value
                                        << " b_micro=" << plan.config.b_micro
                                        << " cuda_op=cudaStreamSynchronize"
                                        << " cuda_status=" << cudaGetErrorString(sync_status)
                                        << '\n';
                                    std::cerr.flush();
                                    check_cuda(sync_status, "cudaStreamSynchronize ring slot graph debug");
                                }
                            }
                        }
                    }
                    ++state.ring_slot_jobs_launched;
                }
            }
            for (std::uint32_t lane = 0; lane < plan.config.inference_parallelism; ++lane) {
                cudaEvent_t lane_done =
                    ring_lane_done[
                        static_cast<std::uint64_t>(ring) * plan.config.inference_parallelism + lane];
                check_cuda(cudaEventRecord(lane_done, streams.stream1_lanes[lane]), "cudaEventRecord stream1 lane ring done");
                check_cuda(cudaStreamWaitEvent(streams.stream1, lane_done, 0), "cudaStreamWaitEvent stream1 control lane done");
            }
#if BEAM_DEBUG_STREAM_TIMING
            check_cuda(cudaEventRecord(ring_timing_stop[ring], streams.stream1), "cudaEventRecord stream12 timing stop");
#endif
            check_cuda(cudaEventRecord(ring_done[ring], streams.stream1), "cudaEventRecord ring score hash done");
            stream1_running_rings.push_back(ring);
            launched_any = true;
        }
        return launched_any;
    };

    const auto compact_pending_stream4_queue = [&]() {
        if (pending_stream4_head == 0U) {
            return;
        }
        if (pending_stream4_head == pending_stream4_shards.size()) {
            pending_stream4_shards.clear();
            pending_stream4_head = 0;
            return;
        }
        if (pending_stream4_head * 2U >= pending_stream4_shards.size()) {
            pending_stream4_shards.erase(
                pending_stream4_shards.begin(),
                pending_stream4_shards.begin() + static_cast<std::ptrdiff_t>(pending_stream4_head));
            pending_stream4_head = 0;
        }
    };

    const auto append_stream3_ready_queue = [&]() -> std::uint32_t {
        std::uint32_t ready_count = 0;
        check_cuda(cudaMemcpy(
            &ready_count,
            memory.streams.stream3_ready_count,
            sizeof(ready_count),
            cudaMemcpyDeviceToHost), "cudaMemcpy stream3 ready count to host scheduler");
        if (ready_count == 0U) {
            return 0;
        }
        if (ready_count > plan.storage_shard_count) {
            throw std::runtime_error("stream3 ready shard count exceeds storage shard count");
        }
        check_cuda(cudaMemcpy(
            host_ready_shards.data(),
            memory.streams.stream3_ready_shard_list,
            static_cast<std::uint64_t>(ready_count) * sizeof(std::uint32_t),
            cudaMemcpyDeviceToHost), "cudaMemcpy stream3 ready shard list to host scheduler");
        const std::uint32_t zero_ready_count = 0;
        check_cuda(cudaMemcpy(
            memory.streams.stream3_ready_count,
            &zero_ready_count,
            sizeof(zero_ready_count),
            cudaMemcpyHostToDevice), "cudaMemcpy consume stream3 ready count");
        std::uint32_t accepted_count = 0;
        for (std::uint32_t i = 0; i < ready_count; ++i) {
            const std::uint32_t shard = host_ready_shards[i];
            if (shard >= plan.storage_shard_count) {
                throw std::runtime_error("stream3 ready shard index exceeds storage shard count");
            }
            const std::uint32_t logical_shard = stream4_logical_shard(shard);
            if (logical_shard >= plan.config.shard_count) {
                throw std::runtime_error("stream3 ready shard logical index exceeds shard count");
            }
            if (stream4_pending_shard_queued[shard] != 0U) {
                debug_stream4_pending_skip(
                    "ready_queue_append",
                    "duplicate_pending_physical",
                    shard,
                    logical_shard);
                continue;
            }
            stream4_pending_shard_queued[shard] = 1U;
            pending_stream4_shards.push_back(shard);
            ++accepted_count;
        }
        update_stream4_queue_peaks();
        debug_pipeline_stats("ready_queue_append", accepted_count, ready_count);
        return accepted_count;
    };

    // A distributed request is local progress over physical A/B banks.
    // Only a single rank may schedule its update by the CLI period.
    const auto request_work = multi_rank ? plan.storage_shard_count
                                         : plan.config.global_threshold_update_period_shards;
    const auto periodic_threshold_due = [&]() -> bool {
        return request_work != 0U && stream4_jobs_since_threshold_update >= request_work;
    };

    std::uint64_t completed_exchange_rounds = 0;
    std::function<void()> pressure_flush_stream4;
    const auto maybe_run_stream5_threshold_update = [&](bool force_local_request,
            bool capacity_pressure=true, std::uint64_t local_rows=0, std::uint64_t remote_rows=0) -> bool {
        const auto required = local_rows + remote_rows;
        std::uint32_t local_request =
            force_local_request ? (capacity_pressure ? 2U : 1U) : (periodic_threshold_due() ? 1U : 0U);
#if BEAM_DEBUG_DEPTH_FLOW_TRACE
        // A trace build can force a checkpoint after a nonempty round.
        // A single requesting rank reaches every peer via the same vote.
        if (capacity_pressure && completed_exchange_rounds == 1 && plan.config.local_rank == 0 &&
            std::getenv("BEAM_TEST_PRESSURE_UNION") != nullptr) local_request = 3U;
#endif
        std::uint32_t global_request = 0;
        progress_trace("threshold-request-begin");
#if BEAM_DEBUG_FINAL_EXCHANGE_TRACE
        std::cout << "threshold_trace"
                  << " rank=" << plan.config.local_rank
                  << " label=stream5_collective_periodic"
                  << " phase=request_begin"
                  << " local_request=" << local_request
                  << " force_local_request=" << (force_local_request ? 1 : 0)
                  << " stream4_jobs_since_update=" << stream4_jobs_since_threshold_update
                  << " local_period=" << request_work
                  << "\n";
#endif
        if (multi_rank) {
            check_cuda(cudaMemcpyAsync(
                memory.streams.threshold_request_local,
                &local_request,
                sizeof(local_request),
                cudaMemcpyHostToDevice,
                streams.stream5), "cudaMemcpyAsync stream5 threshold local request");
            check_nccl_dispatcher(
                ncclAllReduce(
                    memory.streams.threshold_request_local,
                    memory.streams.threshold_request_global,
                    1,
                    ncclUint32,
                    ncclMax,
                    collective->comm,
                    streams.stream5),
                "ncclAllReduce stream5 threshold request");
            check_cuda(cudaMemcpyAsync(
                &global_request,
                memory.streams.threshold_request_global,
                sizeof(global_request),
                cudaMemcpyDeviceToHost,
                streams.stream5), "cudaMemcpyAsync stream5 threshold global request");
            check_cuda(cudaStreamSynchronize(streams.stream5), "cudaStreamSynchronize stream5 threshold request");
            progress_trace("threshold-request-ready");
#if BEAM_DEBUG_FINAL_EXCHANGE_TRACE
            std::cout << "threshold_trace"
                      << " rank=" << plan.config.local_rank
                      << " label=stream5_collective_periodic"
                      << " phase=request_done"
                      << " local_request=" << local_request
                      << " global_request=" << global_request
                      << "\n";
#endif
        } else {
            global_request = local_request;
        }
        if (global_request == 0U) {
            return false;
        }
#if BEAM_DEBUG_DEPTH_FLOW_TRACE
        const bool exercise_union = global_request == 3U;
        if (exercise_union) global_request = 2U;
#else
        constexpr bool exercise_union = false;
#endif
        const bool exact_pressure=global_request==2U && plan.config.shard_buffer_count==2U;
        if(exact_pressure) pressure_flush_stream4();
        progress_trace("threshold-update-begin");
#if BEAM_DEBUG_STREAM_TIMING
        check_cuda(cudaEventRecord(stream5_timing_start[0], streams.stream5), "cudaEventRecord stream5 threshold timing start");
#endif
        update_threshold_global(plan, memory, streams.stream5, true, collective, false,
            "stream5_collective_periodic",exact_pressure);
#if BEAM_DEBUG_STREAM_TIMING
        check_cuda(cudaEventRecord(stream5_timing_stop[0], streams.stream5), "cudaEventRecord stream5 threshold timing stop");
#endif
        check_cuda(cudaStreamSynchronize(streams.stream5), "cudaStreamSynchronize stream5 threshold update");
        progress_trace("threshold-update-ready");
        if(exact_pressure) pressure_flush_stream4();
        // A rank-local throw after a global pressure request would strand
        // peers entering the next NCCL operation. Only pressure pays this cost.
        if (global_request == 2U) {
            auto& v = memory.streams;
            const auto world = plan.config.world_size;
            const auto rank = plan.config.local_rank;
            // One vote reports both failure count and support for rebuilding
            // paired banks. Non-uniform ranks cannot diverge into a collective.
            constexpr auto max_world = kFinalExchangeMaxWorldSize;
            static_assert((1ULL + max_world) * (1ULL + max_world) <= UINT32_MAX);
            static_assert(2ULL * max_world <= SCORE_BIN_COUNT);
            const auto radix = world + 1U;
            const auto pressure_vote = [&]() {
                const bool failed = required && !stream3_has_writable_buffer(local_rows, remote_rows);
                const std::uint32_t local = (exact_pressure ? 0U : radix) + static_cast<unsigned>(failed);
                if (!multi_rank) return local;
                std::uint32_t total = 0;
                check_cuda(cudaMemcpyAsync(v.threshold_request_local, &local, sizeof(local),
                    cudaMemcpyHostToDevice, streams.stream5), "copy pressure admission");
                check_nccl_dispatcher(ncclAllReduce(v.threshold_request_local, v.threshold_request_global,
                    1, ncclUint32, ncclSum, collective->comm, streams.stream5), "agree pressure admission");
                check_cuda(cudaMemcpyAsync(&total, v.threshold_request_global, sizeof(total),
                    cudaMemcpyDeviceToHost, streams.stream5), "read pressure admission");
                check_cuda(cudaStreamSynchronize(streams.stream5), "wait pressure admission");
                return total;
            };
            const auto vote = pressure_vote();
            if (vote % radix || exercise_union) {
                if (vote >= radix)
                    throw std::runtime_error("Stream3 pressure requires two survivor banks on every rank");
                // All Stream4 slots are idle after the second flush. Its
                // score-only cleanup cannot change the exact union below or
                // at the boundary measured just before that flush.
                const auto threshold = read_committed_threshold_host(memory, "read pressure boundary");
                stream4_pressure_counts_cuda(v.local_score_hist, v.global_score_hist,
                    threshold, streams.stream5);
                if (multi_rank)
                    check_nccl_dispatcher(ncclAllGather(v.local_score_hist, v.global_score_hist, 2,
                        ncclUint64, collective->comm, streams.stream5), "agree exact pressure tie prefix");
                std::array<std::uint64_t, 2 * max_world> counts{};
                check_cuda(cudaMemcpyAsync(counts.data(), multi_rank ? v.global_score_hist : v.local_score_hist,
                    2ULL * world * sizeof(std::uint64_t), cudaMemcpyDeviceToHost, streams.stream5),
                    "read pressure prefixes");
                check_cuda(cudaStreamSynchronize(streams.stream5), "wait pressure prefixes");
                const auto width = plan.derived.global_beam_width_effective;
                std::uint64_t remaining = width > counts[0] ? width - counts[0] : 0ULL;
                for (unsigned peer = 0; peer < world; ++peer) {
                    if (counts[2 * peer] != counts[0])
                        throw std::runtime_error("inconsistent pressure histogram on ranks");
                    if (peer < rank) remaining -= std::min(remaining, counts[2 * peer + 1]);
                }
                // The final union is sorted by hash within each logical
                // shard. Earlier tied hashes and every strictly better hash
                // remain witnesses after later inserts or better payloads.
                stream4_pressure_union_cuda(v.survivor_shard, v.clean_count,
                    v.shard_score_hist_a, v.shard_score_hist_active_index,
                    v.stream4_val_a, v.stream4_val_b, v.stream4_score_count_a,
                    v.stream4_score_count_b, v.local_score_hist,
                    plan.config.shard_count, plan.config.shard_capacity_candidates,
                    threshold, remaining, streams.stream5);
                check_cuda(cudaStreamSynchronize(streams.stream5), "finish pressure union");
                const auto retry = pressure_vote();
                std::cout << "exact_pressure_union rank=" << rank << " threshold=" << threshold
                          << " better=" << counts[0] << " local_ties=" << counts[2 * rank + 1]
                          << " rank_tie_room=" << remaining << " required=" << required
                          << " blocked_before=" << vote << " blocked_after=" << retry << std::endl;
                if (retry)
                    throw std::runtime_error("Stream3 round cannot reserve capacity after exact global union");
            }
        }
#if BEAM_DEBUG_STREAM_TIMING
        accumulate_elapsed_ms(
            stream5_timing_start[0],
            stream5_timing_stop[0],
            state.stream5_ms_total,
            nullptr,
            "cudaEventElapsedTime stream5 threshold");
#endif
        ++state.threshold_updates;
        stream4_jobs_since_threshold_update = 0;
        const std::uint32_t zero = 0;
        check_cuda(cudaMemcpyAsync(
            memory.streams.threshold_request_local,
            &zero,
            sizeof(zero),
            cudaMemcpyHostToDevice,
            streams.stream5), "cudaMemcpyAsync clear stream5 threshold local request");
        check_cuda(cudaMemcpyAsync(
            memory.streams.threshold_request_global,
            &zero,
            sizeof(zero),
            cudaMemcpyHostToDevice,
            streams.stream5), "cudaMemcpyAsync clear stream5 threshold global request");
        check_cuda(cudaStreamSynchronize(streams.stream5), "cudaStreamSynchronize clear stream5 threshold request");
        return true;
    };

    bool stream3_round_reserved = false;
    const auto receive_credit = owner_receive_credit(plan.config, plan.stream5_recv_slot_capacity);
    const auto reserve_stream3_round = [&](std::uint64_t local_rows) {
        if (!multi_rank || stream3_round_reserved) return;
        release_completed_stream4_slots_nonblocking();
        const bool room = stream3_has_writable_buffer(local_rows, receive_credit);
        // Move the existing once-per-round collective to admission, before any
        // local append. Stream1 keeps its independent lane/ring ownership.
        maybe_run_stream5_threshold_update(!room, true, local_rows, receive_credit);
        stream3_round_reserved = true;
    };
    const auto run_stream5_exchange_and_collect = [&](std::uint32_t ring, bool zero_send) {
        NvtxRange service_range("Dispatcher_Stream5_exchange_collect");
        if (!multi_rank) {
            return;
        }
        // Ranks with no remaining local work still participate in round admission.
        if (zero_send) reserve_stream3_round(0);
        if (!stream3_round_reserved) throw std::runtime_error("unreserved Stream3 exchange");
        if(calibration_progress) std::cerr << "calibration_progress rank=" << plan.config.local_rank
            << " phase=exchange-start round=" << completed_exchange_rounds
            << " cursor=" << state.frontier_cursor << std::endl;
        if (ring >= plan.config.ring_count) throw std::runtime_error("invalid Stream3 ring");
        const auto slot = ring % plan.stream5_slot_count;
        auto* send_buffer = memory.streams.remote_send_buffer + slot * plan.stream5_send_slot_capacity;
        auto* recv_buffer = memory.streams.remote_recv_buffer + slot * plan.stream5_recv_slot_capacity;
        const auto world = plan.config.world_size;
        const auto rank = plan.config.local_rank;
        const auto credit = static_cast<std::uint32_t>(receive_credit);
        if (!wave_exchange) {
            if (zero_send) {
                std::fill(host_send_count.begin(), host_send_count.end(), 0U);
                std::fill(host_send_offset.begin(), host_send_offset.end(), 0U);
                check_cuda(cudaMemcpyAsync(
                    memory.streams.send_count,
                    host_send_count.data(),
                    static_cast<std::uint64_t>(plan.config.world_size) * sizeof(std::uint32_t),
                    cudaMemcpyHostToDevice,
                    streams.stream5), "cudaMemcpyAsync zero stream5 send counts");
                check_cuda(cudaMemcpyAsync(
                    memory.streams.send_offset,
                    host_send_offset.data(),
                    (static_cast<std::uint64_t>(plan.config.world_size) + 1ULL) * sizeof(std::uint32_t),
                    cudaMemcpyHostToDevice,
                    streams.stream5), "cudaMemcpyAsync zero stream5 send offsets");
            } else {
                check_cuda(cudaMemcpy(
                    host_send_count.data(),
                    memory.streams.send_count,
                    static_cast<std::uint64_t>(plan.config.world_size) * sizeof(std::uint32_t),
                    cudaMemcpyDeviceToHost), "cudaMemcpy stream5 send counts");
                check_cuda(cudaMemcpy(
                    host_send_offset.data(),
                    memory.streams.send_offset,
                    (static_cast<std::uint64_t>(plan.config.world_size) + 1ULL) * sizeof(std::uint32_t),
                    cudaMemcpyDeviceToHost), "cudaMemcpy stream5 send offsets");
                if (host_send_offset[plan.config.world_size] > plan.stream5_send_slot_capacity) {
                    throw std::runtime_error("stream5 send count exceeds slot capacity");
                }
            }
        } else {
            // The diagonal never carries records. Advertise each receiver's
            // actual staging AND sort limit without a second collective.
            if (zero_send) check_cuda(cudaMemsetAsync(memory.streams.send_count, 0,
                world * sizeof(std::uint32_t), streams.stream5), "clear idle owner counts");
            check_cuda(cudaMemcpyAsync(memory.streams.send_count + rank, &credit, sizeof(credit),
                cudaMemcpyHostToDevice, streams.stream5), "post owner credit");
        }
#if BEAM_DEBUG_STREAM_TIMING
        check_cuda(cudaEventRecord(stream5_timing_start[0], streams.stream5), "start owner counts");
#endif
        // An all-gather delivers the whole row to every other peer.
        state.candidate_count_bytes += static_cast<std::uint64_t>(world - 1U)
            * (wave_exchange ? world : 1U) * sizeof(std::uint32_t);
        if (wave_exchange) {
            check_nccl_dispatcher(ncclAllGather(memory.streams.send_count,
                memory.streams.recv_count, world, ncclUint32, collective->comm,
                streams.stream5), "gather owner counts and credits");
        } else {
            stream5_exchange_counts_nccl_cuda(
                memory.streams.send_count,
                memory.streams.recv_count,
                plan.config.local_rank,
                plan.config.world_size,
                collective->comm,
                streams.stream5);
        }
        if (prefill_before_wait) launch_free_rings();
        progress_trace("exchange-count-wait");
        check_cuda(cudaStreamSynchronize(streams.stream5), "wait for owner counts");
        progress_trace("exchange-count-ready");

        const auto transfer_and_collect = [&](std::uint64_t recv_total_64) {
            stream5_write_recv_offsets_cuda(
                memory.streams.recv_offset,
                host_recv_offset.data(),
                plan.config.world_size,
                streams.stream5);
            // Offsets and credits are record counts for either layout.
            // The packed send row can be sliced repeatedly without re-encoding.
            for (std::uint32_t peer = 0; peer < world; ++peer) {
                if (peer != rank) state.candidate_send_items += host_send_count[peer];
            }
            state.candidate_recv_items += recv_total_64;
            if (plan.config.stream5_compact_wire) {
                stream5_exchange_u64_payload_nccl_cuda(
                    send_buffer, recv_buffer, host_send_count.data(), host_send_offset.data(),
                    host_recv_count.data(), host_recv_offset.data(), owner_wire::words,
                    rank, world, collective->comm, streams.stream5);
            } else {
                stream5_exchange_payload_nccl_cuda(
                    send_buffer, memory.streams.send_count, memory.streams.send_offset,
                    recv_buffer, memory.streams.recv_offset,
                    host_send_count.data(), host_send_offset.data(),
                    host_recv_count.data(), host_recv_offset.data(),
                    rank, world, collective->comm, streams.stream5);
            }
#if BEAM_DEBUG_STREAM_TIMING
            check_cuda(cudaEventRecord(stream5_timing_stop[0], streams.stream5), "cudaEventRecord stream5 exchange timing stop");
#endif
            if (prefill_before_wait) launch_free_rings();
            progress_trace("exchange-payload-wait");
            check_cuda(cudaStreamSynchronize(streams.stream5), "cudaStreamSynchronize stream5 payload exchange");
            progress_trace("exchange-payload-ready");
#if BEAM_DEBUG_STREAM_TIMING
            accumulate_elapsed_ms(
                stream5_timing_start[0],
                stream5_timing_stop[0],
                state.stream5_ms_total,
                nullptr,
                "cudaEventElapsedTime stream5 exchange");
#endif
            // Local collection preserves the pre-admitted receive credit. The
            // existing device overflow guard diagnoses violations without another
            // host metadata copy, pressure flush or capacity wait on this path.
            if (recv_total_64 != 0ULL) {
                progress_trace("remote-collect-begin");
                stream3_collect_remote_recv_cuda(
                    recv_buffer,
                    memory.streams.recv_count,
                    memory.streams.recv_offset,
                    memory.streams.survivor_shard,
                    memory.streams.clean_count,
                    memory.streams.dirty_count,
                    memory.streams.processing_flag,
                    memory.streams.global_spill_buffer_a,
                    memory.streams.global_spill_buffer_b,
                    memory.streams.global_spill_count,
                    memory.streams.global_spill_active_index,
                    memory.streams.stream3_write_buffer_index,
                    memory.streams.stream3_shard_counts,
                    memory.streams.stream3_shard_offsets,
                    memory.streams.stream3_spill_counts,
                    memory.streams.stream3_spill_offsets,
                    memory.streams.stream3_partition_key_a,
                    memory.streams.stream3_partition_key_b,
                    memory.streams.stream3_partition_val_a,
                    memory.streams.stream3_partition_val_b,
                    memory.streams.stream3_partition_unique_shard,
                    memory.streams.stream3_partition_unique_counts,
                    memory.streams.stream3_partition_unique_count,
                    memory.streams.stream3_cub_temp,
                    memory.streams.stream3_cub_temp_bytes,
                    static_cast<std::uint32_t>(recv_total_64),
                    plan.config.world_size,
                    plan.config.shard_count,
                    plan.config.shard_buffer_count,
                    plan.config.shard_capacity_candidates,
                    plan.config.stream4_batch_candidates,
                    plan.config.global_spill_capacity,
                    streams.stream3,
                    memory.streams.fatal_error_flag,
                    memory.streams.fatal_error_trace,
                    plan.config.stream5_compact_wire ? rank : UINT32_MAX);
                check_cuda(cudaStreamSynchronize(streams.stream3), "cudaStreamSynchronize stream3 remote recv collect");
                progress_trace("remote-collect-ready");
                throw_if_stream_fatal_error("stream3_remote_recv_collect");
                progress_trace("remote-fatal-gate-ready");
                update_global_spill_peak();
                progress_trace("remote-spill-peak-ready");
#if BEAM_DEBUG_DEPTH_FLOW_TRACE
                accumulate_stream3_remote_flow(recv_total_64);
#endif
                append_stream3_ready_queue();
                progress_trace("remote-ready-queue-ready");
            }
        };

        if (wave_exchange) {
            check_cuda(cudaMemcpy(host_routes.data(), memory.streams.recv_count,
                host_routes.size() * sizeof(std::uint32_t), cudaMemcpyDeviceToHost),
                "read owner counts and credits");
            const OwnerExchangePlan routes(host_routes.data(), world, rank, plan.stream5_send_slot_capacity);
            for (std::uint64_t wave = 0; wave < routes.wave_count(); ++wave) {
                const auto n = routes.wave(wave, host_send_count.data(), host_send_offset.data(),
                    host_recv_count.data(), host_recv_offset.data());
                if (wave) {
                    // Every peer participates, even with n=0. Previous waves
                    // are drained. Publish queued local work before pressure.
                    append_stream3_ready_queue();
                    release_completed_stream4_slots_nonblocking();
                    const bool full = n && !stream3_has_writable_buffer(n);
                    maybe_run_stream5_threshold_update(full, true, n);
#if BEAM_DEBUG_STREAM_TIMING
                    check_cuda(cudaEventRecord(stream5_timing_start[0], streams.stream5), "start owner wave");
#endif
                }
                transfer_and_collect(n);
            }
        } else {
            // Original matched two-rank transport for the control run.
            check_cuda(cudaMemcpy(
                host_recv_count.data(),
                memory.streams.recv_count,
                static_cast<std::uint64_t>(plan.config.world_size) * sizeof(std::uint32_t),
                cudaMemcpyDeviceToHost), "cudaMemcpy stream5 recv counts");
            std::uint64_t recv_total_64 = 0;
            host_recv_offset[0] = 0;
            for (std::uint32_t peer = 0; peer < plan.config.world_size; ++peer) {
                recv_total_64 += host_recv_count[peer];
                if (recv_total_64 > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())) {
                    throw std::runtime_error("stream5 recv count exceeds uint32 range");
                }
                host_recv_offset[peer + 1U] = static_cast<std::uint32_t>(recv_total_64);
            }
            if (recv_total_64 > plan.stream5_recv_slot_capacity) {
                throw std::runtime_error(
                    "stream5 recv count exceeds slot capacity: recv=" +
                    std::to_string(recv_total_64) +
                    " capacity=" + std::to_string(plan.stream5_recv_slot_capacity) +
                    " scale_ppm=" + std::to_string(plan.config.stream5_recv_capacity_scale_ppm));
            }
            if (recv_total_64 > credit) throw std::runtime_error("receiver exceeds partition scratch");
            transfer_and_collect(recv_total_64);
        }
        stream3_round_reserved = false;
        ++completed_exchange_rounds;
    };

    const auto force_periodic_threshold_update = [&]() {
        if (multi_rank) {
            return;
        }
        if (stream3_active) {
            throw std::runtime_error("periodic threshold update requested while stream3 is active");
        }
        wait_all_stream4_slots();
#if BEAM_DEBUG_STREAM_TIMING
        check_cuda(cudaEventRecord(stream5_timing_start[0], streams.stream5), "cudaEventRecord stream5 timing start");
#endif
        update_threshold_global(plan, memory, streams.stream5, true, collective, false, "single_gpu_periodic");
#if BEAM_DEBUG_STREAM_TIMING
        check_cuda(cudaEventRecord(stream5_timing_stop[0], streams.stream5), "cudaEventRecord stream5 timing stop");
#endif
        check_cuda(cudaStreamSynchronize(streams.stream5), "cudaStreamSynchronize stream5 periodic threshold update");
#if BEAM_DEBUG_STREAM_TIMING
        accumulate_elapsed_ms(
            stream5_timing_start[0],
            stream5_timing_stop[0],
            state.stream5_ms_total,
            nullptr,
            "cudaEventElapsedTime stream5 threshold");
#endif
        ++state.threshold_updates;
        stream4_jobs_since_threshold_update = 0;
    };

    const auto pending_stream4_entry_launch_state = [&](
        std::uint32_t shard,
        const char* phase,
        bool emit_blocked_log) -> std::uint32_t {
        if (shard >= plan.storage_shard_count) {
            throw std::runtime_error("pending stream4 shard index exceeds storage shard count");
        }
        const std::uint32_t logical_shard = stream4_logical_shard(shard);
        if (logical_shard >= plan.config.shard_count) {
            throw std::runtime_error("pending stream4 shard logical index exceeds shard count");
        }
        if (stream4_pending_shard_queued[shard] == 0U) {
            debug_stream4_pending_skip(
                phase,
                "stale_or_consumed_physical",
                shard,
                logical_shard);
            return 0U;
        }
        if (stream4_logical_running[logical_shard] != 0U) {
            if (emit_blocked_log) {
                debug_stream4_pending_skip(
                    phase,
                    "logical_already_running",
                    shard,
                    logical_shard);
            }
            return 1U;
        }
        return 2U;
    };

    const auto take_launchable_pending_stream4_shard = [&](const char* phase) -> std::uint32_t {
        for (std::uint32_t index = pending_stream4_head;
             index < pending_stream4_shards.size();) {
            const std::uint32_t shard = pending_stream4_shards[index];
            const std::uint32_t state =
                pending_stream4_entry_launch_state(shard, phase, false);
            if (state == 0U) {
                pending_stream4_shards.erase(
                    pending_stream4_shards.begin() + static_cast<std::ptrdiff_t>(index));
                continue;
            }
            if (state == 1U) {
                ++index;
                continue;
            }
            stream4_pending_shard_queued[shard] = 0U;
            pending_stream4_shards.erase(
                pending_stream4_shards.begin() + static_cast<std::ptrdiff_t>(index));
            return shard;
        }
        return plan.storage_shard_count;
    };

    const auto launch_stream4_shard_on_slot = [&](
        std::uint32_t shard,
        std::uint32_t slot,
        const char* stats_phase) {
        const std::uint32_t logical_shard = stream4_logical_shard(shard);
        if (stream4_logical_running[logical_shard] != 0U) {
            throw std::runtime_error("stream4 launch violates logical shard running guard");
        }
        stream4_logical_running[logical_shard] = 1U;
        stream4_logical_running_shard[logical_shard] = shard;
        const std::uint64_t graph_idx =
            static_cast<std::uint64_t>(shard) * plan.config.stream4_active_sort_slots + slot;
        scan_tracked_stream4_input(shard, slot, graph_idx);
        debug_stream4_histogram_trace("stream4_launch_pre", shard, slot);
        debug_pipeline_stats(stats_phase, shard, slot);
#if BEAM_DEBUG_STREAM_TIMING
        check_cuda(
            cudaEventRecord(stream4_timing_start[slot], streams.stream4_slot_streams[slot]),
            "cudaEventRecord stream4 timing start");
#endif
        check_cuda(
            cudaGraphLaunch(graphs.stream4_shard_execs[graph_idx], streams.stream4_slot_streams[slot]),
            "cudaGraphLaunch stream4");
#if BEAM_DEBUG_STREAM_TIMING
        check_cuda(
            cudaEventRecord(stream4_timing_stop[slot], streams.stream4_slot_streams[slot]),
            "cudaEventRecord stream4 timing stop");
#endif
        check_cuda(
            cudaEventRecord(streams.stream4_slot_done[slot], streams.stream4_slot_streams[slot]),
            "cudaEventRecord stream4 slot done");
        stream4_slot_busy[slot] = true;
        stream4_slot_shard[slot] = shard;
        stream4_busy_slots.push_back(slot);
        update_stream4_queue_peaks();
        ++state.stream4_jobs_launched;
        state.stream4_active_sort_slots_used = std::max(state.stream4_active_sort_slots_used, slot + 1U);
    };

    const auto launch_pending_stream4_shards = [&]() -> std::uint32_t {
        release_completed_stream4_slots_nonblocking();
        std::uint32_t launched = 0;
        while (!stream4_free_slots.empty()) {
            const std::uint32_t shard =
                take_launchable_pending_stream4_shard("stream4_launch_nonblocking");
            if (shard >= plan.storage_shard_count) {
                break;
            }
            const std::uint32_t slot = stream4_free_slots.front();
            stream4_free_slots.pop_front();
            launch_stream4_shard_on_slot(shard, slot, "stream4_launch");
            ++launched;
        }
        compact_pending_stream4_queue();
        return launched;
    };

    const auto drain_pending_stream4_shards = [&]() -> std::uint32_t {
        std::uint32_t launched = 0;
        while (pending_stream4_head < pending_stream4_shards.size()) {
            launched += launch_pending_stream4_shards();
            if (pending_stream4_head < pending_stream4_shards.size()) {
                if (stream4_busy_slots.empty()) {
                    throw std::runtime_error("stream4 pending queue has no launchable shard and no running slot");
                }
                const std::uint32_t slot = acquire_stream4_slot_blocking();
                const std::uint32_t shard =
                    take_launchable_pending_stream4_shard("stream4_launch_blocking");
                if (shard >= plan.storage_shard_count) {
                    stream4_free_slots.push_front(slot);
                    compact_pending_stream4_queue();
                    continue;
                }
                launch_stream4_shard_on_slot(shard, slot, "stream4_launch_blocking");
                ++launched;
            }
            compact_pending_stream4_queue();
        }
        wait_all_stream4_slots();
        return launched;
    };

    pressure_flush_stream4=[&]() {
        // Global request already agreed on Stream5. Pause only local writers;
        // sorting here introduces no additional NCCL sequence or shard top-k.
        drain_pending_stream4_shards();wait_all_stream4_slots();
        const std::uint32_t one=1;
        for(std::uint32_t shard=0;shard<plan.storage_shard_count;++shard) {
            const auto slot=acquire_stream4_slot_blocking();
            check_cuda(cudaMemcpyAsync(memory.streams.processing_flag+shard,&one,sizeof(one),cudaMemcpyHostToDevice,
                streams.stream4_slot_streams[slot]),"pressure Stream4 ownership");
            launch_stream4_shard_on_slot(shard,slot,"pressure_compact_sort");
            wait_all_stream4_slots();
        }
        throw_if_stream_fatal_error("pressure_compact_sort");
    };

    const auto any_active_ring = [&]() -> bool {
        for (RingState value : ring_state) {
            if (value != RingState::Free) {
                return true;
            }
        }
        return false;
    };

    const auto discard_ready_rings_after_stop = [&]() -> bool {
        bool progressed = false;
        while (!stream3_ready_rings.empty()) {
            const std::uint32_t ring = stream3_ready_rings.front();
            stream3_ready_rings.pop_front();
            if (ring_state[ring] == RingState::ReadyForStream3) {
                ring_state[ring] = RingState::Free;
                progressed = true;
            }
        }
        return progressed;
    };

    const auto scan_tracked_generated_candidate = [&](std::uint32_t ring) -> bool {
        if (!track_request.enabled || state.tracked_generated.found) {
            return false;
        }
        for (std::uint32_t slot = 0; slot < plan.derived.ring_slot_count; ++slot) {
            const std::uint32_t job = ring * plan.derived.ring_slot_count + slot;
            const std::uint64_t base = host_parent_base[job];
            const std::uint32_t count = host_count[job];
            if (count == 0U || track_request.parent_idx < base) {
                continue;
            }
            const std::uint64_t parent_delta = track_request.parent_idx - base;
            if (parent_delta >= count) {
                continue;
            }
            const std::uint64_t payload_id =
                static_cast<std::uint64_t>(slot) * candidates_per_slot +
                parent_delta * MOVE_COUNT +
                track_request.move;
            const std::uint64_t global_offset =
                static_cast<std::uint64_t>(job) * candidates_per_slot +
                parent_delta * MOVE_COUNT +
                track_request.move;
            std::uint32_t score_key = UINT32_MAX;
            Hash128 hash{UINT64_MAX, UINT64_MAX};
            std::uint32_t threshold = UINT32_THRESHOLD_MAX;
            check_cuda(cudaMemcpy(
                &score_key,
                memory.streams.score_ring + global_offset,
                sizeof(score_key),
                cudaMemcpyDeviceToHost), "cudaMemcpy tracked generated score");
            check_cuda(cudaMemcpy(
                &hash,
                memory.streams.hash_ring + global_offset,
                sizeof(hash),
                cudaMemcpyDeviceToHost), "cudaMemcpy tracked generated hash");
            threshold = read_current_threshold_host();
            State128 parent_state{};
            check_cuda(cudaMemcpy(
                &parent_state,
                memory.current_frontier_states + track_request.parent_idx,
                sizeof(parent_state),
                cudaMemcpyDeviceToHost), "cudaMemcpy tracked generated parent state");
            std::array<std::uint32_t, MOVE_COUNT> move_score_keys{};
            check_cuda(cudaMemcpy(
                move_score_keys.data(),
                memory.streams.score_ring + global_offset - track_request.move,
                MOVE_COUNT * sizeof(std::uint32_t),
                cudaMemcpyDeviceToHost), "cudaMemcpy tracked generated all move scores");
            state.tracked_generated.found = true;
            state.tracked_generated.ring = ring;
            state.tracked_generated.ring_slot = slot;
            state.tracked_generated.job = job;
            state.tracked_generated.parent_base = base;
            state.tracked_generated.count = count;
            state.tracked_generated.parent_local = static_cast<std::uint32_t>(parent_delta);
            state.tracked_generated.payload_id = payload_id;
            state.tracked_generated.score_ring_offset = global_offset;
            state.tracked_generated.score_key = score_key;
            state.tracked_generated.hash = hash;
            state.tracked_generated.owner = owner_from_hash128(hash, plan.config.world_size);
            state.tracked_generated.shard = shard_from_hash128(hash, plan.config.shard_count);
            state.tracked_generated.current_threshold = threshold;
            state.tracked_generated.parent_state_copied = true;
            state.tracked_generated.parent_state = parent_state;
            state.tracked_generated.all_move_scores_copied = true;
            state.tracked_generated.move_score_keys = move_score_keys;
            state.tracked_stream4.hash = hash;
            state.tracked_stream4.score_key = score_key;
            state.tracked_stream4.shard = state.tracked_generated.shard;
            return true;
        }
        return false;
    };

    const auto try_launch_stream3 = [&]() -> bool {
        if (stream3_active || stream3_ready_rings.empty()) {
            return false;
        }
        const std::uint32_t ring = stream3_ready_rings.front();
        // Slot jobs in a ready ring received consecutive parents. Charge
        // only the rows that this ring can generate, including a partial tail.
        const auto base = host_parent_base[ring * plan.derived.ring_slot_count];
        const auto parents = std::min<std::uint64_t>(frontier_size - base,
            static_cast<std::uint64_t>(plan.derived.ring_slot_count) * plan.config.b_micro);
        const auto local_rows = parents * MOVE_COUNT;
        reserve_stream3_round(local_rows);
        // Local shard capacity applies before owner exchange as well. Waiting
        // for local Stream4 slots adds no collective and preserves Stream5's
        // exchange-round order across ranks.
        if (!multi_rank && !stream3_has_writable_buffer(local_rows)) {
            if (stop_stage != DepthDispatchStopStage::Full) {
                throw std::runtime_error("dispatcher stop-stage smoke hit Stream3 shard backpressure; increase BEAM_SHARD_CAPACITY_CANDIDATES or reduce BEAM_PIPELINE_SMOKE_RINGS");
            }
            stream3_build_ready_shard_queue_cuda(
                memory.streams.clean_count,
                memory.streams.dirty_count,
                memory.streams.processing_flag,
                memory.streams.stream3_write_buffer_index,
                memory.streams.stream3_ready_flag,
                memory.streams.stream3_ready_shard_list,
                memory.streams.stream3_ready_count,
                plan.config.shard_count,
                plan.config.shard_buffer_count,
                plan.config.shard_capacity_candidates,
                plan.config.stream3_batch_candidates,
                plan.config.stream4_trigger_candidates,
                false,
                false,
                streams.stream3);
            check_cuda(cudaStreamSynchronize(streams.stream3), "cudaStreamSynchronize stream3 backpressure ready queue");
            throw_if_stream_fatal_error("stream3_backpressure_ready_queue");
            const std::uint32_t queued = append_stream3_ready_queue();
            const std::uint32_t launched = launch_pending_stream4_shards();
            if (queued != 0U || launched != 0U ||
                pending_stream4_count() != 0U || !stream4_busy_slots.empty()) {
                return queued != 0U || launched != 0U;
            }
            // Waiting for outstanding sorts did not free a whole write.
            // Merge both banks at the exact global cutoff and recheck.
            maybe_run_stream5_threshold_update(true, true, local_rows);
        }
        stream3_ready_rings.pop_front();
        if (ring_state[ring] != RingState::ReadyForStream3) {
            throw std::runtime_error("stream3 ready queue contains a non-ready ring");
        }
        scan_tracked_generated_candidate(ring);
        debug_pipeline_stats("stream3_launch", ring, UINT32_MAX);
#if BEAM_DEBUG_STREAM_TIMING
        check_cuda(cudaEventRecord(stream3_timing_start[ring], streams.stream3), "cudaEventRecord stream3 timing start");
#endif
        check_cuda(cudaGraphLaunch(graphs.stream3_ring_execs[ring], streams.stream3), "cudaGraphLaunch stream3");
#if BEAM_DEBUG_STREAM_TIMING
        check_cuda(cudaEventRecord(stream3_timing_stop[ring], streams.stream3), "cudaEventRecord stream3 timing stop");
#endif
        check_cuda(cudaEventRecord(stream3_done[ring], streams.stream3), "cudaEventRecord stream3 ring done");
        ring_state[ring] = RingState::Stream3Running;
        stream3_active = true;
        stream3_active_ring = ring;
        ++state.stream3_jobs_launched;
        return true;
    };

    const auto maybe_update_threshold = [&]() -> bool {
        if (multi_rank || !periodic_threshold_due() || stream3_active) {
            return false;
        }
        drain_pending_stream4_shards();
        force_periodic_threshold_update();
        return true;
    };

    const auto release_completed_rings_nonblocking = [&]() -> bool {
        bool progressed = false;
        while (!stream1_running_rings.empty()) {
            const std::uint32_t ring = stream1_running_rings.front();
            const cudaError_t status = cudaEventQuery(ring_done[ring]);
            if (status == cudaSuccess) {
                stream1_running_rings.pop_front();
#if BEAM_DEBUG_STREAM_TIMING
                accumulate_elapsed_ms(
                    ring_timing_start[ring],
                    ring_timing_stop[ring],
                    state.stream12_ms_total,
                    &state.stream12_ms_max,
                    "cudaEventElapsedTime stream12 ring");
#endif
                ring_state[ring] = RingState::ReadyForStream3;
                stream3_ready_rings.push_back(ring);
                progressed = true;
            } else if (status != cudaErrorNotReady) {
                check_cuda(status, "cudaEventQuery ring done");
            } else {
                break;
            }
        }
        return progressed;
    };

    const auto wait_oldest_ring = [&]() -> bool {
        if (stream1_running_rings.empty()) {
            return false;
        }
        const std::uint32_t ring = stream1_running_rings.front();
        progress_trace("stream1-ring-wait");
        check_cuda(cudaEventSynchronize(ring_done[ring]), "cudaEventSynchronize ring done");
        stream1_running_rings.pop_front();
#if BEAM_DEBUG_STREAM_TIMING
        accumulate_elapsed_ms(
            ring_timing_start[ring],
            ring_timing_stop[ring],
            state.stream12_ms_total,
            &state.stream12_ms_max,
            "cudaEventElapsedTime stream12 ring");
#endif
        ring_state[ring] = RingState::ReadyForStream3;
        stream3_ready_rings.push_back(ring);
        release_completed_rings_nonblocking();
        refresh_stop_requested();
        return true;
    };

    const auto complete_stream3_ring = [&]() {
        if (!stream3_active || stream3_active_ring >= plan.config.ring_count) {
            throw std::runtime_error("stream3 completion without active ring");
        }
        const std::uint32_t ring = stream3_active_ring;
        throw_if_stream_fatal_error("stream3_ring_complete");
#if BEAM_DEBUG_STREAM_TIMING
        accumulate_elapsed_ms(
            stream3_timing_start[ring],
            stream3_timing_stop[ring],
            state.stream3_ring_ms_total,
            &state.stream3_ring_ms_max,
            "cudaEventElapsedTime stream3 ring");
#endif
        update_global_spill_peak();
        stream3_active = false;
        stream3_active_ring = plan.config.ring_count;
#if BEAM_DEBUG_DEPTH_FLOW_TRACE
        accumulate_stream3_local_flow(ring);
#endif
        run_stream5_exchange_and_collect(ring, false);
        ring_state[ring] = RingState::Free;
        if (!state.stop_requested) {
            append_stream3_ready_queue();
        }
        scan_tracked_stream3_path(ring);
        scan_tracked_after_stream3(ring);
        debug_pipeline_stats("stream3_complete", ring, UINT32_MAX);
    };

    const auto release_stream3_nonblocking = [&]() -> bool {
        if (!stream3_active) {
            return false;
        }
        const cudaError_t status = cudaEventQuery(stream3_done[stream3_active_ring]);
        if (status == cudaSuccess) {
            complete_stream3_ring();
            return true;
        }
        if (status != cudaErrorNotReady) {
            check_cuda(status, "cudaEventQuery stream3 done");
        }
        return false;
    };

    const auto wait_stream3 = [&]() -> bool {
        if (!stream3_active) {
            return false;
        }
        progress_trace("stream3-wait");
        check_cuda(cudaEventSynchronize(stream3_done[stream3_active_ring]), "cudaEventSynchronize stream3 done");
        complete_stream3_ring();
        return true;
    };

    check_cuda(cudaMemset(memory.streams.fatal_error_flag, 0, sizeof(std::uint32_t)), "cudaMemset stream fatal flag");

    if (stop_stage == DepthDispatchStopStage::AfterStream12) {
        launch_free_rings();
        while (state.frontier_cursor < frontier_size || !stream1_running_rings.empty() || !stream3_ready_rings.empty()) {
            bool progressed = release_completed_rings_nonblocking();
            progressed = discard_ready_rings_after_stop() || progressed;
            progressed = launch_free_rings() || progressed;
            if (!progressed) {
                if (!stream1_running_rings.empty()) {
                    wait_oldest_ring();
                    discard_ready_rings_after_stop();
                } else {
                    std::this_thread::yield();
                }
            }
        }
        throw_if_stream_fatal_error("after_stream12_stop_stage");
        state.depth_drained = true;
        return state;
    }

    if (stop_stage == DepthDispatchStopStage::AfterStream3) {
        launch_free_rings();
        while (state.frontier_cursor < frontier_size || any_active_ring() || stream3_active || !stream3_ready_rings.empty()) {
            bool progressed = release_completed_rings_nonblocking();
            progressed = release_stream3_nonblocking() || progressed;
            progressed = launch_free_rings() || progressed;
            progressed = try_launch_stream3() || progressed;
            if (!progressed) {
                if (stream3_active) {
                    wait_stream3();
                } else if (!stream1_running_rings.empty()) {
                    wait_oldest_ring();
                } else if (!stream3_ready_rings.empty()) {
                    if (!try_launch_stream3()) {
                        throw std::runtime_error("dispatcher stop-stage Stream3 queue could not launch despite ready rings");
                    }
                } else {
                    std::this_thread::yield();
                }
            }
        }
        throw_if_stream_fatal_error("after_stream3_stop_stage");
        state.depth_drained = true;
        return state;
    }
    launch_free_rings();
    while ((!state.stop_requested && state.frontier_cursor < frontier_size) ||
        any_active_ring() ||
        stream3_active ||
        !stream4_busy_slots.empty()) {
        bool progressed = false;
        const bool stream4_slots_completed = release_completed_stream4_slots_nonblocking();
        progressed = stream4_slots_completed || progressed;
        const bool rings_completed = release_completed_rings_nonblocking();
        progressed = rings_completed || progressed;
        progressed = release_stream3_nonblocking() || progressed;
        if (rings_completed && refresh_stop_requested()) {
            progressed = discard_ready_rings_after_stop() || progressed;
        }

        if (state.stop_requested) {
            if (!progressed) {
                if (stream3_active) {
                    wait_stream3();
                } else if (!stream1_running_rings.empty()) {
                    wait_oldest_ring();
                } else if (!stream4_busy_slots.empty()) {
                    wait_completed_stream4_slot();
                } else {
                    discard_ready_rings_after_stop();
                }
            }
            continue;
        }

        if (!stream3_active) {
            progressed = maybe_update_threshold() || progressed;
        }
        const std::uint32_t launched_shards = launch_pending_stream4_shards();
        progressed = (launched_shards != 0U) || progressed;
        progressed = launch_free_rings() || progressed;
        progressed = try_launch_stream3() || progressed;
        if (!stream3_active) {
            progressed = maybe_update_threshold() || progressed;
        }

        if (!progressed) {
            if (stream3_active) {
                wait_stream3();
            } else if (!stream1_running_rings.empty()) {
                wait_oldest_ring();
            } else if (!stream4_busy_slots.empty()) {
                wait_completed_stream4_slot();
            } else {
                std::this_thread::yield();
            }
        }
    }

    if (state.stop_requested) {
        wait_all_stream4_slots();
        state.depth_drained = true;
        return state;
    }

    while (multi_rank && completed_exchange_rounds < global_exchange_rounds) {
        const std::uint32_t ring =
            static_cast<std::uint32_t>(completed_exchange_rounds % plan.stream5_slot_count);
        run_stream5_exchange_and_collect(ring, true);
        launch_pending_stream4_shards();
    }
    if (multi_rank) {
        release_completed_stream4_slots_nonblocking();
    }
    if (multi_rank) {
        // Every rank must enter the boundary request collective. A rank with no
        // local Stream4 work can still receive a global threshold request from
        // another rank before final spill drain starts.
        maybe_run_stream5_threshold_update(stream4_jobs_since_threshold_update != 0U,false);
    }

    drain_pending_stream4_shards();
    if (!multi_rank) {
        force_periodic_threshold_update();
    }

    const std::uint32_t max_final_flush_rounds =
        plan.storage_shard_count * 4U + 8U;
    for (std::uint32_t flush_round = 0; flush_round < max_final_flush_rounds; ++flush_round) {
#if BEAM_DEBUG_STREAM_TIMING
        check_cuda(
            cudaEventRecord(stream3_spill_drain_timing_start[0], streams.stream3),
            "cudaEventRecord stream3 spill drain timing start");
#endif
        if (plan.config.shard_buffer_count == 1U) {
            stream3_drain_global_spill_cuda(
                memory.streams.global_spill_buffer_a,
                memory.streams.global_spill_buffer_b,
                memory.streams.global_spill_count,
                memory.streams.global_spill_active_index,
                memory.streams.survivor_shard,
                memory.streams.clean_count,
                memory.streams.dirty_count,
                memory.streams.processing_flag,
                memory.streams.stream3_shard_counts,
                memory.streams.stream3_shard_offsets,
                memory.streams.stream3_spill_counts,
                memory.streams.stream3_spill_offsets,
                memory.streams.stream3_partition_key_a,
                memory.streams.stream3_partition_key_b,
                memory.streams.stream3_partition_val_a,
                memory.streams.stream3_partition_val_b,
                memory.streams.stream3_partition_unique_shard,
                memory.streams.stream3_partition_unique_counts,
                memory.streams.stream3_partition_unique_count,
                memory.streams.stream3_cub_temp,
                memory.streams.stream3_cub_temp_bytes,
                plan.config.shard_count,
                plan.config.global_spill_capacity,
                plan.config.shard_capacity_candidates,
                plan.config.stream4_batch_candidates,
                streams.stream3,
                memory.streams.fatal_error_flag,
                memory.streams.fatal_error_trace);
        }
        stream3_build_ready_shard_queue_cuda(
            memory.streams.clean_count,
            memory.streams.dirty_count,
            memory.streams.processing_flag,
            memory.streams.stream3_write_buffer_index,
            memory.streams.stream3_ready_flag,
            memory.streams.stream3_ready_shard_list,
            memory.streams.stream3_ready_count,
            plan.config.shard_count,
            plan.config.shard_buffer_count,
            plan.config.shard_capacity_candidates,
            plan.config.stream3_batch_candidates,
            plan.config.stream4_trigger_candidates,
            true,
            true,
            streams.stream3);
#if BEAM_DEBUG_STREAM_TIMING
        check_cuda(
            cudaEventRecord(stream3_spill_drain_timing_stop[0], streams.stream3),
            "cudaEventRecord stream3 spill drain timing stop");
#endif
        check_cuda(cudaStreamSynchronize(streams.stream3), "cudaStreamSynchronize final spill drain");
#if BEAM_DEBUG_STREAM_TIMING
        accumulate_elapsed_ms(
            stream3_spill_drain_timing_start[0],
            stream3_spill_drain_timing_stop[0],
            state.stream3_spill_drain_ms_total,
            nullptr,
            "cudaEventElapsedTime stream3 spill drain");
#endif
        throw_if_stream_fatal_error("final_spill_drain");
        update_global_spill_peak();
        debug_pipeline_stats("final_spill_drain", flush_round, UINT32_MAX);
        append_stream3_ready_queue();
        drain_pending_stream4_shards();
        std::uint32_t spill_counts[2]{};
        std::uint32_t spill_active = 0;
        check_cuda(cudaMemcpy(
            spill_counts,
            memory.streams.global_spill_count,
            sizeof(spill_counts),
            cudaMemcpyDeviceToHost), "cudaMemcpy global spill counts final flush");
        check_cuda(cudaMemcpy(
            &spill_active,
            memory.streams.global_spill_active_index,
            sizeof(spill_active),
            cudaMemcpyDeviceToHost), "cudaMemcpy global spill active final flush");
        check_cuda(cudaMemcpy(
            host_clean.data(),
            memory.streams.clean_count,
            static_cast<std::uint64_t>(plan.storage_shard_count) * sizeof(std::uint32_t),
            cudaMemcpyDeviceToHost), "cudaMemcpy clean_count final flush");
        check_cuda(cudaMemcpy(
            host_dirty.data(),
            memory.streams.dirty_count,
            static_cast<std::uint64_t>(plan.storage_shard_count) * sizeof(std::uint32_t),
            cudaMemcpyDeviceToHost), "cudaMemcpy dirty_count final flush");
        bool any_dirty = false;
        std::uint64_t total_dirty = 0;
        for (std::uint32_t dirty : host_dirty) {
            any_dirty = any_dirty || dirty != 0U;
            total_dirty += dirty;
        }
        std::uint64_t total_clean = 0;
        for (std::uint32_t clean : host_clean) {
            total_clean += clean;
        }
#if BEAM_DEBUG_DEPTH_FLOW_TRACE
        state.stream4_clean_after_drain_total = total_clean;
        state.stream4_dirty_after_drain_total = total_dirty;
#endif
        const bool spill_remaining = spill_counts[spill_active & 1U] != 0U || any_dirty;
        if (stream4_jobs_since_threshold_update != 0U &&
            (periodic_threshold_due() || spill_remaining)) {
            force_periodic_threshold_update();
        }
        if (!spill_remaining ||
            (!any_dirty && total_clean >= plan.derived.global_beam_width_effective)) {
            break;
        }
        if (flush_round + 1U == max_final_flush_rounds) {
            const std::uint32_t debug_threshold = read_current_threshold_host();
            dump_final_spill_debug(plan, memory, spill_counts, spill_active, debug_threshold);
            throw std::runtime_error(
                "final stream3 spill flush did not converge: active_spill_count=" +
                std::to_string(spill_counts[spill_active & 1U]) +
                " inactive_spill_count=" + std::to_string(spill_counts[(spill_active + 1U) & 1U]) +
                " any_dirty=" + std::to_string(any_dirty ? 1U : 0U) +
                " current_threshold=" + std::to_string(debug_threshold) +
                " stream4_jobs_since_threshold=" +
                std::to_string(stream4_jobs_since_threshold_update) +
                " threshold_updates=" + std::to_string(state.threshold_updates) +
                " stream4_jobs_launched=" + std::to_string(state.stream4_jobs_launched));
        }
    }
#if BEAM_DEBUG_DEPTH_FLOW_TRACE
    {
        const ThresholdSnapshot threshold_end = read_threshold_snapshot_host(
            memory,
            "cudaMemcpy depth flow threshold end");
        state.threshold_end = threshold_end.threshold;
        state.threshold_end_initialized = threshold_end.initialized;
    }
#endif
    for (const auto clean : host_clean) {
        if (clean > plan.config.shard_capacity_candidates) {
            throw std::runtime_error("final clean snapshot exceeds physical shard capacity");
        }
    }
    state.final_clean_counts = std::move(host_clean);
    state.depth_drained = true;
    return state;
}

FinalizeDepthState finalize_depth_single_gpu(
    const StaticMemoryPlan& plan,
    StaticDeviceMemory& memory,
    const DispatcherDeviceTables& tables,
    DispatcherStreams& streams,
    std::uint64_t current_frontier_size,
    CandidateMeta* history_host_buffer,
    std::uint32_t history_host_capacity,
    cudaStream_t history_stream,
    cudaEvent_t history_copy_done,
    const Hash128* tracked_prefinal_hash,
    const DispatcherCollective* collective,
    const std::vector<std::uint32_t>* final_clean_counts,
    FinalHistoryCopyOptions history_options) {
    NvtxRange range("Dispatcher_finalize_depth_single_gpu");
    const auto history_layout = history_options.layout;
    const bool compact_history = history_layout.is_compact();
    const bool direct_history = compact_history && history_options.direct_history;
    const auto direct_layout = direct_history ? history_layout : HistoryBackpointerLayout{};
    if (history_layout.entry_bytes() > plan.final_history_entry_bytes ||
        (plan.config.compact_history_storage && history_layout.entry_bytes() != plan.final_history_entry_bytes) ||
        compact_history != (history_options.compact_host != nullptr) ||
        (compact_history && history_host_buffer != nullptr) ||
        !history_layout.supports(plan.frontier_states, plan.config.world_size, MOVE_COUNT)) {
        throw std::invalid_argument("history layout and host destination do not match the frontier");
    }
    // Both formats use the same arena prefix. Diagnostics also borrow the
    // wide allocation as CandidateMeta scratch.
    void* history_host = compact_history ? history_options.compact_host : history_host_buffer;
    const auto copy_history = [&](std::uint32_t count) {
        if (history_host == nullptr) return;
        if (history_stream == nullptr || history_copy_done == nullptr) {
            throw std::invalid_argument("history copy requires history stream and completion event");
        }
        if (count > history_host_capacity) {
            throw std::runtime_error("history host buffer capacity is smaller than final candidate count");
        }
        if (history_options.copy_started != nullptr) {
            check_cuda(cudaEventRecord(history_options.copy_started, history_stream), "cudaEventRecord history copy start");
        }
        // Match startup registration boundaries for pageable-range pinning.
        constexpr std::uint64_t chunk = 1ULL << 30;
        const std::uint64_t entry_bytes = history_layout.entry_bytes();
        const std::uint64_t bytes = count * entry_bytes;
        for (std::uint64_t offset = 0; offset < bytes; offset += chunk) {
            check_cuda(cudaMemcpyAsync(
                static_cast<char*>(history_host) + offset,
                reinterpret_cast<const char*>(memory.final.final_candidate_buffer) + offset,
                std::min(chunk, bytes - offset), cudaMemcpyDeviceToHost, history_stream),
                "cudaMemcpyAsync final candidates to host history");
        }
        check_cuda(cudaEventRecord(history_copy_done, history_stream), "cudaEventRecord history copy done");
    };
    const bool multi_rank = plan.config.world_size > 1U;
    if (!multi_rank && plan.config.local_rank != 0) {
        throw std::invalid_argument("single gpu finalization requires WORLD_SIZE=1 and LOCAL_RANK=0");
    }
    if (multi_rank && (collective == nullptr || collective->comm == nullptr)) {
        throw std::invalid_argument("multi rank finalization requires NCCL collective");
    }
    if (plan.config.direct_ordinal &&
        (!multi_rank || !direct_history || !plan.config.single_frontier ||
         !plan.config.compact_final_selection || collective->final_placement_control))
        throw std::invalid_argument("ordinal exchange needs direct compact ordinal history");
    if (current_frontier_size > plan.frontier_states) {
        throw std::invalid_argument("current frontier exceeds its local capacity");
    }
    if (tables.generators == nullptr) {
        throw std::invalid_argument("finalization requires generators");
    }
    if (final_clean_counts != nullptr) {
        if (final_clean_counts->size() != plan.storage_shard_count) {
            throw std::invalid_argument("final clean snapshot has wrong storage shard count");
        }
        for (const auto clean : *final_clean_counts) {
            if (clean > plan.config.shard_capacity_candidates) {
                throw std::invalid_argument("final clean snapshot exceeds physical shard capacity");
            }
        }
    }

    FinalizeDepthState result{};
#if BEAM_DEBUG_STREAM_TIMING
    cudaEvent_t timing_start = nullptr;
    cudaEvent_t timing_stop = nullptr;
    check_cuda(cudaEventCreate(&timing_start), "cudaEventCreate finalize timing start");
    check_cuda(cudaEventCreate(&timing_stop), "cudaEventCreate finalize timing stop");
    struct FinalizeTimingCleanup {
        cudaEvent_t& start;
        cudaEvent_t& stop;
        ~FinalizeTimingCleanup() {
            if (start) {
                cudaEventDestroy(start);
            }
            if (stop) {
                cudaEventDestroy(stop);
            }
        }
    } finalize_timing_cleanup{timing_start, timing_stop};

    auto record_timing_start = [&](cudaStream_t stream, const char* op) {
        check_cuda(cudaEventRecord(timing_start, stream), op);
    };
    auto record_timing_stop_and_sync = [&](cudaStream_t stream, double& output_ms, const char* record_op, const char* sync_op, const char* elapsed_op) {
        check_cuda(cudaEventRecord(timing_stop, stream), record_op);
        check_cuda(cudaStreamSynchronize(stream), sync_op);
        accumulate_elapsed_ms(timing_start, timing_stop, output_ms, nullptr, elapsed_op);
    };
#endif
#if BEAM_DEBUG_STREAM_TIMING
    record_timing_start(streams.stream5, "cudaEventRecord final threshold timing start");
#endif
#if BEAM_DEBUG_FINAL_EXCHANGE_TRACE
    std::cout << "threshold_trace"
              << " rank=" << plan.config.local_rank
              << " label=final_select"
              << " phase=final_threshold_begin"
              << " multi_rank=" << (multi_rank ? 1 : 0)
              << " current_frontier_size=" << current_frontier_size
              << "\n";
#endif
    if (plan.config.shard_buffer_count == 2U) {
        // run_depth_cuda_graphs has drained all writers before this boundary.
        // One sequential union arena overlays dead Stream1/3/4 scratch; do not
        // pass the old transient dirty/processing counters into this phase.
        auto& u = memory.final_union;
        for (std::uint32_t logical = 0; logical < plan.config.shard_count; ++logical) {
            const std::uint64_t physical = 2ULL * logical;
            const std::uint64_t sort_bound = final_clean_counts == nullptr ? 0ULL :
                std::max<std::uint64_t>(1ULL,
                    static_cast<std::uint64_t>((*final_clean_counts)[physical]) +
                    (*final_clean_counts)[physical + 1ULL]);
            if (sort_bound > INT_MAX) {
                throw std::invalid_argument("final union sort bound exceeds CUB item limit");
            }
            stream4_finalize_logical_shard_union_cuda(
                memory.streams.survivor_shard + physical * plan.config.shard_capacity_candidates,
                memory.streams.clean_count + physical, u.dirty, u.processing,
                // Retain all already-clean candidates here. Exact final
                // selection applies the cutoff after dedup; no host readback.
                UINT32_THRESHOLD_MAX, plan.config.shard_capacity_candidates,
                u.key_a, u.key_b, u.value_a, u.value_b,
                u.score_a, u.score_b, u.score_count_a, u.score_count_b,
                u.keep, u.blocks, u.offsets, u.count,
                memory.streams.shard_score_hist_a + physical * SCORE_BIN_COUNT,
                memory.streams.shard_score_hist_b + physical * SCORE_BIN_COUNT,
                memory.streams.shard_score_hist_active_index + physical,
                u.cub_temp, plan.union_cub_temp_bytes, streams.stream5,
                static_cast<std::uint32_t>(sort_bound));
        }
    }
    update_threshold_global(plan, memory, streams.stream5, false, collective, false, "final_select");
#if BEAM_DEBUG_STREAM_TIMING
    record_timing_stop_and_sync(
        streams.stream5,
        result.stream5_threshold_ms,
        "cudaEventRecord final threshold timing stop",
        "cudaStreamSynchronize stream5 final threshold",
        "cudaEventElapsedTime stream5 final threshold");
#else
    check_cuda(cudaStreamSynchronize(streams.stream5), "cudaStreamSynchronize stream5 final threshold");
#endif
    const std::uint32_t final_threshold =
        read_committed_threshold_host(memory, "cudaMemcpy final threshold");

    result.final_threshold = final_threshold;
#if BEAM_DEBUG_DEPTH_FLOW_TRACE
    result.local_clean_before_final = sum_u32_device_array_host(
        memory.streams.clean_count,
        plan.storage_shard_count,
        "cudaMemcpy depth flow final local clean count");
#endif
#if BEAM_DEBUG_FINAL_EXCHANGE_TRACE
    std::cout << "threshold_trace"
              << " rank=" << plan.config.local_rank
              << " label=final_select"
              << " phase=final_threshold_done"
              << " final_threshold=" << final_threshold
              << " stream5_threshold_ms=" << result.stream5_threshold_ms
              << "\n";
#endif
    if (tracked_prefinal_hash != nullptr) {
        scan_tracked_prefinal_hash(plan, memory, streams, *tracked_prefinal_hash, result);
    }
#if BEAM_DEBUG_FINAL_VALIDATE
    validate_prefinal_survivors_host(plan, memory, current_frontier_size, final_threshold, streams.stream3);
#endif

    if (multi_rank) {
        const std::uint32_t world_size = plan.config.world_size;
        const std::uint32_t local_rank = plan.config.local_rank;
        if (world_size > kFinalExchangeMaxWorldSize) {
            throw std::runtime_error("WORLD_SIZE exceeds static final exchange control capacity");
        }
        const auto ceil_div_local = [](std::uint64_t a, std::uint64_t b) {
            return b == 0ULL ? 0ULL : (a + b - 1ULL) / b;
        };
        const auto exchange_u64_items = [&](
            const char* exchange_name,
            const void* host_send,
            const FinalExchangePlan& send_plan,
            void* device_send,
            std::uint32_t device_send_capacity,
            void* device_recv,
            std::uint32_t device_recv_capacity,
            std::uint32_t words_per_item,
            void* host_recv,
            cudaEvent_t done_event,
            std::uint32_t& recv_total_out) {
            const FinalExchangePlan send_plan_snapshot = send_plan;
            result.final_peer_count_bytes += (world_size - 1U) * sizeof(std::uint32_t);
            // The total can include locally handled requests. Use actual
            // non-self counts at the call site, before any buffer reuse.
            for (std::uint32_t peer = 0; peer < world_size; ++peer) {
                if (peer != local_rank)
                    result.final_peer_payload_bytes += static_cast<std::uint64_t>(
                        send_plan_snapshot.count[peer]) * words_per_item * sizeof(std::uint64_t);
            }
#if BEAM_DEBUG_FINAL_EXCHANGE_TRACE
            std::cout << "final_exchange_trace"
                      << " rank=" << local_rank
                      << " label=" << exchange_name
                      << " phase=entry"
                      << " send_total=" << send_plan_snapshot.total
                      << " device_send_capacity=" << device_send_capacity
                      << " device_recv_capacity=" << device_recv_capacity
                      << " words_per_item=" << words_per_item
                      << " host_send=" << (host_send != nullptr ? 1 : 0)
                      << " host_recv=" << (host_recv != nullptr ? 1 : 0)
                      << "\n";
            log_final_exchange_counts(
                (std::string(exchange_name) + "_send_snapshot").c_str(),
                local_rank,
                send_plan_snapshot);
#endif
            if (send_plan_snapshot.total > device_send_capacity) {
                throw std::runtime_error("exchange send total exceeds device capacity");
            }
            if (send_plan_snapshot.total != 0U && host_send != nullptr) {
                check_cuda(cudaMemcpyAsync(
                    device_send,
                    host_send,
                    static_cast<std::uint64_t>(send_plan_snapshot.total) * words_per_item * sizeof(std::uint64_t),
                    cudaMemcpyHostToDevice,
                    streams.stream5), "cudaMemcpyAsync exchange host send to device");
            }
            check_cuda(cudaMemcpyAsync(
                memory.final.final_send_count,
                send_plan_snapshot.count.data(),
                static_cast<std::uint64_t>(world_size) * sizeof(std::uint32_t),
                cudaMemcpyHostToDevice,
                streams.stream5), "cudaMemcpyAsync exchange send counts");
            check_cuda(cudaMemcpyAsync(
                memory.final.final_send_offset,
                send_plan_snapshot.offset.data(),
                (static_cast<std::uint64_t>(world_size) + 1ULL) * sizeof(std::uint32_t),
                cudaMemcpyHostToDevice,
                streams.stream5), "cudaMemcpyAsync exchange send offsets");
            stream5_exchange_counts_nccl_cuda(
                memory.final.final_send_count,
                memory.final.final_recv_count,
                local_rank,
                world_size,
                collective->comm,
                streams.stream5);
            check_cuda(cudaStreamSynchronize(streams.stream5), "cudaStreamSynchronize exchange counts");
            std::array<std::uint32_t, kFinalExchangeMaxWorldSize> recv_counts{};
            check_cuda(cudaMemcpy(
                recv_counts.data(),
                memory.final.final_recv_count,
                static_cast<std::uint64_t>(world_size) * sizeof(std::uint32_t),
                cudaMemcpyDeviceToHost), "cudaMemcpy exchange recv counts");
            const FinalExchangePlan recv_plan = make_final_exchange_plan(recv_counts.data(), world_size);
#if BEAM_DEBUG_FINAL_EXCHANGE_TRACE
            log_final_exchange_counts(
                (std::string(exchange_name) + "_recv").c_str(),
                local_rank,
                recv_plan);
            std::cout << "final_exchange_trace"
                      << " rank=" << local_rank
                      << " label=" << exchange_name
                      << " phase=recv_ready"
                      << " recv_total=" << recv_plan.total
                      << "\n";
#endif
            if (recv_plan.total > device_recv_capacity) {
                throw std::runtime_error("exchange recv total exceeds device capacity");
            }
            stream5_write_recv_offsets_cuda(
                memory.final.final_recv_offset,
                recv_plan.offset.data(),
                world_size,
                streams.stream5);
            check_cuda(cudaStreamSynchronize(streams.stream5), "cudaStreamSynchronize exchange recv offsets");
            stream5_exchange_u64_payload_nccl_cuda(
                device_send,
                device_recv,
                send_plan_snapshot.count.data(),
                send_plan_snapshot.offset.data(),
                recv_plan.count.data(),
                recv_plan.offset.data(),
                words_per_item,
                local_rank,
                world_size,
                collective->comm,
                streams.stream5);
            if (recv_plan.total != 0U && host_recv != nullptr) {
                check_cuda(cudaMemcpyAsync(
                    host_recv,
                    device_recv,
                    static_cast<std::uint64_t>(recv_plan.total) * words_per_item * sizeof(std::uint64_t),
                    cudaMemcpyDeviceToHost,
                    streams.stream5), "cudaMemcpyAsync exchange device recv to host");
            }
            if (done_event != nullptr) {
                check_cuda(cudaEventRecord(done_event, streams.stream5), "cudaEventRecord final exchange payload done");
            }
            recv_total_out = recv_plan.total;
        };

        final_count_score_phase_cuda(
            memory.streams.survivor_shard,
            memory.streams.clean_count,
            memory.final.final_keep_flags,
            memory.final.final_block_counts,
            memory.final.final_block_offsets,
            memory.final.final_candidate_count,
            final_threshold,
            0,
            plan.storage_shard_count,
            plan.config.shard_capacity_candidates,
            plan.config.stream4_batch_candidates,
            streams.stream3);
        check_cuda(cudaStreamSynchronize(streams.stream3), "cudaStreamSynchronize final less count");
        final_allgather_counts_nccl_cuda(
            memory.final.final_candidate_count,
            memory.final.final_recv_count,
            collective->comm,
            streams.stream5);
        check_cuda(cudaStreamSynchronize(streams.stream5), "cudaStreamSynchronize final less allgather");
        std::array<std::uint32_t, kFinalExchangeMaxWorldSize> less_counts{};
        check_cuda(cudaMemcpy(
            less_counts.data(),
            memory.final.final_recv_count,
            static_cast<std::uint64_t>(world_size) * sizeof(std::uint32_t),
            cudaMemcpyDeviceToHost), "cudaMemcpy final less counts");

        final_count_score_phase_cuda(
            memory.streams.survivor_shard,
            memory.streams.clean_count,
            memory.final.final_keep_flags,
            memory.final.final_block_counts,
            memory.final.final_block_offsets,
            memory.final.final_request_count,
            final_threshold,
            1,
            plan.storage_shard_count,
            plan.config.shard_capacity_candidates,
            plan.config.stream4_batch_candidates,
            streams.stream3);
        check_cuda(cudaStreamSynchronize(streams.stream3), "cudaStreamSynchronize final equal count");
        final_allgather_counts_nccl_cuda(
            memory.final.final_request_count,
            memory.final.final_send_count,
            collective->comm,
            streams.stream5);
        check_cuda(cudaStreamSynchronize(streams.stream5), "cudaStreamSynchronize final equal allgather");
        std::array<std::uint32_t, kFinalExchangeMaxWorldSize> equal_counts{};
        check_cuda(cudaMemcpy(
            equal_counts.data(),
            memory.final.final_send_count,
            static_cast<std::uint64_t>(world_size) * sizeof(std::uint32_t),
            cudaMemcpyDeviceToHost), "cudaMemcpy final equal counts");

        std::uint64_t less_prefix = 0;
        std::uint64_t equal_prefix = 0;
        std::uint64_t global_less = 0;
        std::uint64_t global_equal = 0;
        for (std::uint32_t rank = 0; rank < world_size; ++rank) {
            if (rank < local_rank) {
                less_prefix += less_counts[rank];
                equal_prefix += equal_counts[rank];
            }
            global_less += less_counts[rank];
            global_equal += equal_counts[rank];
        }
        const std::uint64_t total_available = global_less + global_equal;
        const std::uint64_t global_keep_count =
            std::min<std::uint64_t>(plan.derived.global_beam_width_effective, total_available);
        result.final_global_keep_count = global_keep_count;
#if BEAM_DEBUG_DEPTH_FLOW_TRACE
        result.local_clean_before_final = sum_u32_device_array_host(
            memory.streams.clean_count,
            plan.storage_shard_count,
            "cudaMemcpy depth flow final clean count");
        result.final_global_less = global_less;
        result.final_global_equal = global_equal;
        result.final_total_available = total_available;
#endif
#if BEAM_DEBUG_FINAL_HISTOGRAM_TRACE
        log_final_histogram_trace(
            plan,
            memory,
            final_threshold,
            global_keep_count,
            global_less,
            global_equal,
            less_counts[local_rank],
            equal_counts[local_rank]);
#endif
#if BEAM_DEBUG_FINAL_EXCHANGE_TRACE
        std::cout << "final_exchange_trace"
                  << " rank=" << local_rank
                  << " label=threshold"
                  << " final_threshold=" << final_threshold
                  << " less_prefix=" << less_prefix
                  << " equal_prefix=" << equal_prefix
                  << " global_less=" << global_less
                  << " global_equal=" << global_equal
                  << " total_available=" << total_available
                  << " global_keep_count=" << global_keep_count
                  << " global_beam_width_effective=" << plan.derived.global_beam_width_effective
                  << "\n";
        const FinalExchangePlan trace_less_plan = make_final_exchange_plan(less_counts.data(), world_size);
        const FinalExchangePlan trace_equal_plan = make_final_exchange_plan(equal_counts.data(), world_size);
        log_final_exchange_counts("less_counts", local_rank, trace_less_plan);
        log_final_exchange_counts("equal_counts", local_rank, trace_equal_plan);
#endif
        const std::uint32_t candidate_capacity =
            static_cast<std::uint32_t>(plan.final_selected_candidate_capacity);
        const auto donor_layout = plan.config.compact_final_selection ? direct_layout : HistoryBackpointerLayout{};
        if (donor_layout.entry_bytes() != plan.final_selected_entry_bytes)
            throw std::invalid_argument("incompatible final selection and direct history strides");
        const FinalWinners selected_device{memory.final.final_selected_buffer, donor_layout};
        if (selected_device.data == nullptr) {
            throw std::runtime_error("multi rank final selected buffer is missing");
        }
        final_filter_load_balance_exact_cuda(
            memory.streams.survivor_shard,
            memory.streams.clean_count,
            memory.final.final_keep_flags,
            memory.final.final_block_counts,
            memory.final.final_block_offsets,
            memory.final.final_selected_buffer,
            memory.final.final_candidate_count,
            memory.final.final_request_count,
            final_threshold,
            less_prefix,
            global_less + equal_prefix,
            global_keep_count,
            candidate_capacity,
            plan.storage_shard_count,
            plan.config.shard_capacity_candidates,
            plan.config.stream4_batch_candidates,
            streams.stream3, donor_layout);
        check_cuda(cudaStreamSynchronize(streams.stream3), "cudaStreamSynchronize final exact filter");
        std::uint32_t selected_count = 0;
        check_cuda(cudaMemcpy(
            &selected_count,
            memory.final.final_candidate_count,
            sizeof(selected_count),
            cudaMemcpyDeviceToHost), "cudaMemcpy final selected count");
        if (selected_count > candidate_capacity) {
            throw std::runtime_error("final selected count exceeds candidate capacity");
        }

        std::uint64_t running_equal_prefix = 0;
        std::uint32_t max_selected_count = 0;
        std::array<std::uint32_t, kFinalExchangeMaxWorldSize> selected_equal_counts{};
        for (std::uint32_t rank = 0; rank < world_size; ++rank) {
            const std::uint64_t equal_global_begin = global_less + running_equal_prefix;
            const std::uint64_t equal_room =
                global_keep_count > equal_global_begin ? global_keep_count - equal_global_begin : 0ULL;
            const std::uint64_t selected_equal =
                std::min<std::uint64_t>(equal_counts[rank], equal_room);
            const std::uint64_t selected_for_rank =
                static_cast<std::uint64_t>(less_counts[rank]) + selected_equal;
            if (selected_for_rank > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())) {
                throw std::runtime_error("final selected count exceeds uint32 range");
            }
            selected_equal_counts[rank] = static_cast<std::uint32_t>(selected_equal);
            max_selected_count = std::max(max_selected_count, static_cast<std::uint32_t>(selected_for_rank));
            running_equal_prefix += equal_counts[rank];
        }
        if (selected_count !=
            less_counts[local_rank] + selected_equal_counts[local_rank]) {
            throw std::runtime_error("final selected count does not match score phase counts");
        }

        const std::uint64_t local_target_begin =
            ceil_div_local(static_cast<std::uint64_t>(local_rank) * global_keep_count, world_size);
        const std::uint64_t local_target_end =
            ceil_div_local(static_cast<std::uint64_t>(local_rank + 1U) * global_keep_count, world_size);
        const std::uint32_t local_target_count =
            static_cast<std::uint32_t>(local_target_end - local_target_begin);
        if (local_target_count > plan.frontier_states) {
            throw std::runtime_error("final target count exceeds local frontier capacity");
        }
        if (history_host != nullptr && local_target_count > history_host_capacity) {
            throw std::runtime_error("history host buffer capacity is smaller than local final target count");
        }

        const std::uint32_t chunk_capacity =
            static_cast<std::uint32_t>(plan.final_materialize_chunk_capacity);
        const std::uint32_t exchange_capacity =
            static_cast<std::uint32_t>(plan.final_materialize_exchange_capacity);
        const std::uint32_t slot_count = plan.final_materialize_slot_count;
        if (chunk_capacity == 0U || exchange_capacity == 0U || slot_count != 3U) {
            throw std::runtime_error("final materialize static slot layout is invalid");
        }
        ensure_final_slot_events(streams);
        // Ranks can have different inference batches and final slots. Use
        // common ordinal intervals. In the staged path even a many-to-one
        // burst of all admitted donors must fit the smallest receiver.
        std::uint32_t stripe = chunk_capacity, donors = world_size;
        if (collective->final_placement_control == nullptr && global_keep_count &&
            !plan.config.direct_ordinal) {
            std::uint32_t limits[]{chunk_capacity, exchange_capacity};
            auto* scratch = memory.final.final_send_count; // world_size >= 2
            check_cuda(cudaMemcpyAsync(scratch, limits, sizeof(limits), cudaMemcpyHostToDevice,
                streams.stream3), "upload ordinal slot capacities");
            check_nccl_dispatcher(ncclAllReduce(scratch, scratch, 2, ncclUint32, ncclMin,
                collective->comm, streams.stream3), "reduce ordinal slot capacities");
            check_cuda(cudaMemcpyAsync(limits, scratch, sizeof(limits), cudaMemcpyDeviceToHost,
                streams.stream3), "read ordinal slot capacities");
            check_cuda(cudaStreamSynchronize(streams.stream3), "agree ordinal slot capacities");
            result.final_peer_count_bytes += sizeof(limits) * (world_size - 1ULL);
            stripe = limits[0];
            if (!direct_history || !plan.config.single_frontier) {
                donors = std::min(world_size, limits[1]);
                stripe = std::min(stripe, limits[1] / donors);
            }
        }
        const auto waves = (world_size + donors - 1U) / donors;
        const auto global_chunk_rounds =
            ((std::uint64_t{max_selected_count} + stripe - 1U) / stripe) * waves;
        std::uint64_t history_recv_total_all = 0;
        std::uint64_t request_work_total_all = 0;
        std::uint32_t response_recv_total_all = 0;

        auto fill_target_plan_for_chunk = [&](std::uint32_t chunk_begin, std::uint32_t chunk_count) {
            std::array<std::uint32_t, kFinalExchangeMaxWorldSize> counts{};
            auto add_global_range = [&](std::uint64_t begin, std::uint64_t end) {
                if (end <= begin) {
                    return;
                }
                for (std::uint32_t rank = 0; rank < world_size; ++rank) {
                    const std::uint64_t rank_begin =
                        ceil_div_local(static_cast<std::uint64_t>(rank) * global_keep_count, world_size);
                    const std::uint64_t rank_end =
                        ceil_div_local(static_cast<std::uint64_t>(rank + 1U) * global_keep_count, world_size);
                    const std::uint64_t overlap_begin = std::max(begin, rank_begin);
                    const std::uint64_t overlap_end = std::min(end, rank_end);
                    if (overlap_end > overlap_begin) {
                        counts[rank] += static_cast<std::uint32_t>(overlap_end - overlap_begin);
                    }
                }
            };
            const std::uint32_t chunk_end = chunk_begin + chunk_count;
            const std::uint32_t local_less_count = less_counts[local_rank];
            if (chunk_begin < local_less_count) {
                const std::uint32_t less_end = std::min(chunk_end, local_less_count);
                add_global_range(less_prefix + chunk_begin, less_prefix + less_end);
            }
            if (chunk_end > local_less_count) {
                const std::uint32_t equal_begin_local = std::max(chunk_begin, local_less_count);
                const std::uint32_t equal_end_local = chunk_end;
                add_global_range(
                    global_less + equal_prefix + static_cast<std::uint64_t>(equal_begin_local - local_less_count),
                    global_less + equal_prefix + static_cast<std::uint64_t>(equal_end_local - local_less_count));
            }
            return make_final_exchange_plan(counts.data(), world_size);
        };

        auto make_device_count_plan = [&](const char* label, std::uint32_t item_count) {
            FinalExchangePlan plan_from_device{};
            plan_from_device.size = world_size;
            plan_from_device.total = item_count;
            check_cuda(cudaMemcpy(
                plan_from_device.count.data(),
                memory.final.final_send_count,
                static_cast<std::uint64_t>(world_size) * sizeof(std::uint32_t),
                cudaMemcpyDeviceToHost), "cudaMemcpy final chunk counts");
            check_cuda(cudaMemcpy(
                plan_from_device.offset.data(),
                memory.final.final_send_offset,
                (static_cast<std::uint64_t>(world_size) + 1ULL) * sizeof(std::uint32_t),
                cudaMemcpyDeviceToHost), "cudaMemcpy final chunk offsets");
#if BEAM_DEBUG_FINAL_EXCHANGE_TRACE
            log_final_exchange_counts(label, local_rank, plan_from_device);
#endif
            return plan_from_device;
        };

#if BEAM_DEBUG_FINAL_EXCHANGE_TRACE
        std::cout << "final_exchange_trace"
                  << " rank=" << local_rank
                  << " label=selected_summary"
                  << " selected_count=" << selected_count
                  << " global_chunk_rounds=" << global_chunk_rounds
                  << " chunk_capacity=" << chunk_capacity
                  << " exchange_capacity=" << exchange_capacity
                  << "\n";
#endif

        std::array<bool, 3> slot_response_pending{};
        std::array<std::uint32_t, 3> slot_response_recv_total{};
        std::optional<FrontierReuseLayer> reused;
        FrontierReuseParents reuse_parents{};
        const auto drain_response_slot = [&](std::uint32_t slot) {
            if (!slot_response_pending[slot]) {
                return;
            }
            const std::uint64_t slot_exchange_offset =
                static_cast<std::uint64_t>(slot) * exchange_capacity;
            FinalResponse* response_recv_slot =
                memory.final.final_mat_response_recv + slot_exchange_offset;
            check_cuda(
                cudaStreamWaitEvent(streams.stream3, streams.final_response_done[slot], 0),
                "cudaStreamWaitEvent final response exchange done");
            if (slot_response_recv_total[slot] != 0U) {
                const auto count = slot_response_recv_total[slot];
                if (reused) {
                    frontier_reuse_scatter_cuda(response_recv_slot, count, reused->take(count),
                        memory.current_frontier_states, memory.frontier_next_logical_to_physical, streams.stream3);
                } else {
                    final_scatter_responses_cuda(response_recv_slot, memory.final.next_frontier_states_tmp,
                        count, streams.stream3);
                }
            }
            response_recv_total_all += slot_response_recv_total[slot];
            slot_response_recv_total[slot] = 0U;
            slot_response_pending[slot] = false;
        };

        // After exact selection, destination intervals are fixed. Publish
        // final words in place on stream5. The same per-slot completion
        // event orders stream3 before reuse or any read of those words.
        const auto place_history = [&](std::uint32_t slot, const history_routes::Plan& routes,
                                       FinalHistoryRecord* staged, std::uint32_t count) {
            if (count > chunk_capacity)
                throw std::runtime_error("direct history exceeds send slot");
            const auto traffic = stream5_place_history_nccl_cuda(routes, staged,
                memory.final.final_candidate_buffer, count, local_target_count,
                direct_layout.entry_bytes(), local_rank, world_size, collective->comm, streams.stream5);
            check_cuda(cudaEventRecord(streams.final_history_done[slot], streams.stream5),
                "cudaEventRecord direct history");
            history_recv_total_all += traffic.received;
            result.final_peer_payload_bytes += traffic.peer_bytes;
        };

        const auto exchange_history_chunk = [&](
            std::uint32_t slot,
            const FinalExchangePlan& history_plan,
            FinalHistoryRecord* history_send) {
            auto* history_recv_slot = memory.final.final_mat_history_recv
                + static_cast<std::uint64_t>(slot) * exchange_capacity;
            std::uint32_t history_recv_total = 0;
            exchange_u64_items(
                "history_chunk",
                nullptr,
                history_plan,
                history_send,
                chunk_capacity,
                history_recv_slot,
                exchange_capacity,
                static_cast<std::uint32_t>(sizeof(FinalHistoryRecord) / sizeof(std::uint64_t)),
                nullptr,
                streams.final_history_done[slot],
                history_recv_total);
            history_recv_total_all += history_recv_total;
            return history_recv_total;
        };

        const auto scatter_history_chunk = [&](std::uint32_t slot, std::uint32_t count) {
            check_cuda(cudaStreamWaitEvent(streams.stream3, streams.final_history_done[slot], 0),
                "cudaStreamWaitEvent final history exchange done");
            if (count != 0U) {
                final_scatter_history_records_cuda(memory.final.final_mat_history_recv
                        + static_cast<std::uint64_t>(slot) * exchange_capacity,
                    memory.final.final_candidate_buffer, count, streams.stream3, history_layout);
            }
        };

        // All ranks enter this sequence once per admitted round. A staged
        // donor's send buffers may belong to a different slot from the work
        // buffers used for incoming requests and outgoing responses.
        const auto run_materialize_round = [&](
            std::uint32_t slot,
            std::uint32_t history_recv_total,
            FinalExchangePlan request_plan,
            FinalRequest* request_send) {
            const std::uint64_t slot_exchange_offset =
                static_cast<std::uint64_t>(slot) * exchange_capacity;
            std::uint32_t* key_a = memory.final.final_mat_key_a + slot_exchange_offset;
            std::uint32_t* key_b = memory.final.final_mat_key_b + slot_exchange_offset;
            FinalRequest* request_a = memory.final.final_mat_request_a + slot_exchange_offset;
            FinalRequest* request_b = memory.final.final_mat_request_b + slot_exchange_offset;
            FinalRequest* request_recv_slot = memory.final.final_mat_request_recv + slot_exchange_offset;
            FinalResponse* response_send_slot = memory.final.final_mat_response_send + slot_exchange_offset;
            FinalResponse* response_recv_slot = memory.final.final_mat_response_recv + slot_exchange_offset;
            const std::uint32_t local_source_count = request_plan.count[local_rank];
            const std::uint32_t local_source_offset = request_plan.offset[local_rank];
            request_plan.count[local_rank] = 0U;
            std::uint32_t request_recv_total = 0;
            exchange_u64_items(
                "request_chunk",
                nullptr,
                request_plan,
                request_send,
                exchange_capacity,
                request_recv_slot,
                exchange_capacity,
                static_cast<std::uint32_t>(sizeof(FinalRequest) / sizeof(std::uint64_t)),
                nullptr,
                streams.final_request_done[slot],
                request_recv_total);
            if (static_cast<std::uint64_t>(local_source_count) + request_recv_total > exchange_capacity) {
                throw std::runtime_error("final response work chunk exceeds static capacity");
            }
            if (!reused) scatter_history_chunk(slot, history_recv_total);
            if (local_source_count != 0U) {
                check_cuda(cudaMemcpyAsync(
                    request_a,
                    request_send + local_source_offset,
                    static_cast<std::uint64_t>(local_source_count) * sizeof(FinalRequest),
                    cudaMemcpyDeviceToDevice,
                    streams.stream3), "cudaMemcpyAsync local source requests to response work");
            }
            check_cuda(
                cudaStreamWaitEvent(streams.stream3, streams.final_request_done[slot], 0),
                "cudaStreamWaitEvent final request exchange done");
            if (request_recv_total != 0U) {
                check_cuda(cudaMemcpyAsync(
                    request_a + local_source_count,
                    request_recv_slot,
                    static_cast<std::uint64_t>(request_recv_total) * sizeof(FinalRequest),
                    cudaMemcpyDeviceToDevice,
                    streams.stream3), "cudaMemcpyAsync remote requests to response work");
            }
            const std::uint32_t response_work_count = local_source_count + request_recv_total;
            request_work_total_all += response_work_count;
            if (response_work_count != 0U) {
                final_build_return_rank_keys_cuda(request_a, key_a, response_work_count, streams.stream3);
                final_sort_requests_by_key_cuda(
                    key_a,
                    key_b,
                    request_a,
                    request_b,
                    response_work_count,
                    memory.final.final_mat_cub_temp,
                    memory.final.final_mat_cub_temp_bytes,
                    streams.stream3);
                final_count_sorted_rank_keys_cuda(
                    key_b,
                    response_work_count,
                    memory.final.final_send_count,
                    memory.final.final_send_offset,
                    world_size,
                    streams.stream3);
            } else {
                check_cuda(cudaMemsetAsync(
                    memory.final.final_send_count,
                    0,
                    static_cast<std::uint64_t>(world_size) * sizeof(std::uint32_t),
                    streams.stream3), "cudaMemsetAsync zero response counts");
                check_cuda(cudaMemsetAsync(
                    memory.final.final_send_offset,
                    0,
                    (static_cast<std::uint64_t>(world_size) + 1ULL) * sizeof(std::uint32_t),
                    streams.stream3), "cudaMemsetAsync zero response offsets");
            }
            check_cuda(cudaStreamSynchronize(streams.stream3), "cudaStreamSynchronize final response grouping");
            FinalExchangePlan response_plan = make_device_count_plan("response_chunk_send_counts", response_work_count);
            const std::uint32_t local_return_count = response_plan.count[local_rank];
            const std::uint32_t local_return_offset = response_plan.offset[local_rank];
            if (local_return_count != 0U) {
                if (reused) {
                    frontier_reuse_local_cuda(reuse_parents, request_b + local_return_offset,
                        tables.generators, local_return_count, reused->take(local_return_count),
                        memory.current_frontier_states, memory.frontier_next_logical_to_physical, streams.stream3);
                } else {
                    final_materialize_cuda(memory.current_frontier_states, request_b + local_return_offset,
                        tables.generators, nullptr, memory.final.next_frontier_states_tmp,
                        local_return_count, streams.stream3);
                }
            }
            response_recv_total_all += local_return_count;
            response_plan.count[local_rank] = 0U;
            for (std::uint32_t peer = 0; peer < world_size; ++peer) {
                if (peer == local_rank || response_plan.count[peer] == 0U) {
                    continue;
                }
                const auto* peer_requests = request_b + response_plan.offset[peer];
                auto* peer_response = response_send_slot + response_plan.offset[peer];
                const auto peer_count = response_plan.count[peer];
                if (reused) {
                    frontier_reuse_responses_cuda(reuse_parents, peer_requests, tables.generators,
                        peer_count, peer_response, streams.stream3);
                } else {
                    final_materialize_responses_cuda(memory.current_frontier_states, peer_requests,
                        tables.generators, peer_response, peer_count, streams.stream3);
                }
            }
            check_cuda(
                cudaEventRecord(streams.final_response_ready[slot], streams.stream3),
                "cudaEventRecord final response ready");
            check_cuda(
                cudaStreamWaitEvent(streams.stream5, streams.final_response_ready[slot], 0),
                "cudaStreamWaitEvent final response ready");
            std::uint32_t response_recv_total = 0;
            exchange_u64_items(
                "response_chunk",
                nullptr,
                response_plan,
                response_send_slot,
                exchange_capacity,
                response_recv_slot,
                exchange_capacity,
                static_cast<std::uint32_t>(sizeof(FinalResponse) / sizeof(std::uint64_t)),
                nullptr,
                streams.final_response_done[slot],
                response_recv_total);
            slot_response_recv_total[slot] = response_recv_total;
            slot_response_pending[slot] = true;
        };

        if (collective->final_placement_control != nullptr && global_keep_count != 0U) {
            auto* control = collective->final_placement_control;
            const auto gather_control = [&](std::uint32_t columns, std::uint32_t* rows) {
                check_nccl_dispatcher(ncclAllGather(control, control + columns, columns,
                    ncclUint32, collective->comm, streams.stream5), "ncclAllGather final placement control");
                check_cuda(cudaMemcpyAsync(rows, control + columns,
                    static_cast<std::size_t>(world_size) * columns * sizeof(*control),
                    cudaMemcpyDeviceToHost, streams.stream5), "cudaMemcpyAsync final placement rows");
                check_cuda(cudaStreamSynchronize(streams.stream5), "cudaStreamSynchronize final placement rows");
            };
            const auto upload_control = [&](const std::uint32_t* row, std::uint32_t columns) {
                check_cuda(cudaMemcpyAsync(control, row, columns * sizeof(*row),
                    cudaMemcpyHostToDevice, streams.stream5), "cudaMemcpyAsync final placement control");
            };
            const std::size_t matrix = static_cast<std::size_t>(world_size) * world_size;
            std::vector<std::uint32_t> winners(2U * matrix);
            std::vector<std::uint32_t> birth_rows(matrix + world_size);
            std::array<std::uint32_t, 2> phase_max{};
            for (std::uint32_t phase = 0U; phase < 2U; ++phase) {
                const auto& phase_counts = phase == 0U ? less_counts : selected_equal_counts;
                const auto phase_input = selected_device.from(phase == 0U ? 0U : less_counts[local_rank]);
                final_count_births_cuda(
                    phase_input, phase_counts[local_rank], world_size, control, streams.stream3);
                check_cuda(cudaStreamSynchronize(streams.stream3), "cudaStreamSynchronize final births");
                gather_control(world_size + 1U, birth_rows.data());
                for (std::uint32_t donor = 0U; donor < world_size; ++donor) {
                    const auto* row = birth_rows.data() + donor * (world_size + 1U);
                    if (row[world_size] != 0U ||
                        std::accumulate(row, row + world_size, std::uint64_t{0}) != phase_counts[donor]) {
                        throw std::runtime_error("final placement birth counts do not match selected winners");
                    }
                    std::copy_n(row, world_size, winners.data() + phase * matrix + donor * world_size);
                    phase_max[phase] = std::max(phase_max[phase], phase_counts[donor]);
                }
            }

            std::vector<std::uint32_t> quotas(world_size);
            for (std::uint32_t rank = 0U; rank < world_size; ++rank) {
                const auto begin = ceil_div_local(rank * global_keep_count, world_size);
                const auto end = ceil_div_local((rank + 1U) * global_keep_count, world_size);
                quotas[rank] = static_cast<std::uint32_t>(end - begin);
            }
            auto placement = final_placement::plan(winners, quotas, collective->final_node_ids);
            if (local_rank == 0U) {
                std::cout << "final_birth_placement winners=" << global_keep_count
                          << " moved=" << placement.moved << " inter_node=";
                if (collective->final_cuda_groups && placement.inter_node)
                    std::cout << "unknown inter_cuda_group=" << *placement.inter_node;
                else if (placement.inter_node) std::cout << *placement.inter_node;
                else std::cout << "unknown";
                std::cout << '\n';
            }

            const std::array<std::uint32_t, 3> local_caps{
                chunk_capacity, exchange_capacity, plan.frontier_parent_chunk};
            std::vector<std::uint32_t> caps(world_size * local_caps.size());
            upload_control(local_caps.data(), local_caps.size());
            gather_control(local_caps.size(), caps.data());
            std::vector<std::uint32_t> exchange_caps(world_size);
            std::uint32_t stripe_capacity = std::numeric_limits<std::uint32_t>::max();
            auto common_chunk = plan.frontier_parent_chunk;
            for (std::uint32_t rank = 0; rank < world_size; ++rank) {
                const auto base = local_caps.size() * rank;
                exchange_caps[rank] = caps[base + 1U];
                stripe_capacity = std::min({stripe_capacity, caps[base], exchange_caps[rank]});
                common_chunk = std::min(common_chunk, caps[base + 2U]);
            }
            if (stripe_capacity == 0U) throw std::runtime_error("final placement has a zero slot capacity");

            // Slot 0 retains this rank's send buffers until its stripe is
            // admitted. Slot 1 carries each exchange. Slot 2 provides a second
            // stable grouping, restoring original selected order within each
            // destination after the birth grouping.
            constexpr std::uint32_t work_slot = 1U;
            const auto target_sort_offset = 2ULL * exchange_capacity;
            auto* staged_requests = memory.final.final_mat_request_a;
            auto* staged_history = memory.final.final_mat_history_send;
            auto* birth_order = memory.final.final_mat_request_b;
            auto* target_order_in = memory.final.final_mat_request_a + target_sort_offset;
            auto* target_order = memory.final.final_mat_request_b + target_sort_offset;
            auto* keys_in = memory.final.final_mat_key_a;
            auto* keys_out = memory.final.final_mat_key_b;
            auto* placement_spans = reinterpret_cast<final_placement::Span*>(control);
            std::vector<final_placement::Span> spans;
            spans.reserve(matrix);
            std::vector<std::uint32_t> chunk_rows(2U * matrix);
            std::vector<std::uint32_t> target_bases(world_size);
            std::array<std::uint32_t, kFinalExchangeMaxWorldSize> receive_bases{}, receive_limits{};
            // In one arena requests are regenerated only after all history
            // is visible. A direct send needs no target-index array here.
            const bool history_only = direct_history && plan.config.single_frontier;
            std::vector<std::size_t> route_cursor(world_size);
            std::vector<std::uint32_t> local_row(2U * world_size);
            final_placement::RoundSchedule schedule(world_size);
            std::array<std::uint32_t, kFinalExchangeMaxWorldSize> zeros{};
            const auto no_send = make_final_exchange_plan(zeros.data(), world_size);

            for (std::uint32_t phase = 0U; phase < 2U; ++phase) {
                const auto local_begin = phase == 0U ? 0U : less_counts[local_rank];
                const auto local_count = phase == 0U ? less_counts[local_rank] : selected_equal_counts[local_rank];
                const auto row_offset = phase * matrix + local_rank * world_size;
                std::copy_n(placement.target_bases.data() + row_offset, world_size, target_bases.begin());
                if (direct_history) {
                    for (std::size_t donor = 0; donor < world_size; ++donor) {
                        const auto i = phase * matrix + donor * world_size + local_rank;
                        receive_bases[donor] = placement.target_bases[i];
                        receive_limits[donor] = i + world_size < placement.target_bases.size()
                            ? placement.target_bases[i + world_size] : local_target_count;
                    }
                }
                final_placement::StripeBirths births(winners.data() + row_offset, world_size);
                std::fill(route_cursor.begin(), route_cursor.end(), 0U);
                for (std::uint64_t begin = 0; begin < phase_max[phase]; begin += stripe_capacity) {
                    const auto count = begin < local_count
                        ? std::min(stripe_capacity, local_count - static_cast<std::uint32_t>(begin)) : 0U;
                    const auto input = selected_device.from(local_begin + std::min<std::uint64_t>(begin, local_count));
                    drain_response_slot(work_slot);
                    if (births.needs_histogram(count)) {
                        // Read the selected records, never the exchange scratch or
                        // a second set of counts derived from temporary sort keys.
                        final_count_births_cuda(input, count, world_size, control, streams.stream3);
                        check_cuda(cudaMemcpyAsync(local_row.data(), control,
                            (world_size + 1U) * sizeof(*control), cudaMemcpyDeviceToHost,
                            streams.stream3), "cudaMemcpyAsync final stripe births");
                        check_cuda(cudaStreamSynchronize(streams.stream3), "synchronize final stripe births");
                    }
                    const bool birth_ordered = births.consume(count, local_row.data());
                    final_placement::consume_stripe(placement, row_offset, local_row.data(),
                        route_cursor, spans, local_row.data() + world_size);
                    const auto requests = make_final_exchange_plan(local_row.data(), world_size);
                    const auto history = make_final_exchange_plan(local_row.data() + world_size, world_size);
                    const auto covered = spans.empty() ? 0U : spans.back().end;
                    if (requests.total != count || history.total != count || covered != count ||
                        spans.size() > matrix) {
                        throw std::runtime_error("final placement stripe mismatch: rank=" +
                            std::to_string(local_rank) + " phase=" + std::to_string(phase) +
                            " begin=" + std::to_string(begin) + " expected=" + std::to_string(count) +
                            " births=" + std::to_string(requests.total) + " targets=" +
                            std::to_string(history.total) + " covered=" + std::to_string(covered) +
                            " spans=" + std::to_string(spans.size()));
                    }
                    if (count != 0U) {
                        final_index_births_cuda(input, count, keys_in,
                            birth_ordered ? birth_order : staged_requests, streams.stream3);
                        if (!birth_ordered)
                            final_sort_requests_by_key_cuda(
                                keys_in, keys_out, staged_requests, birth_order, count,
                                memory.final.final_mat_cub_temp, memory.final.final_mat_cub_temp_bytes, streams.stream3);
                        // Spans are two u32 words each. The control allocation
                        // also has room for a world-sized target base vector.
                        static_assert(sizeof(final_placement::Span) == 2U * sizeof(*control));
                        auto* device_bases = control + 2U * spans.size();
                        check_cuda(cudaMemcpyAsync(placement_spans, spans.data(),
                            spans.size() * sizeof(final_placement::Span), cudaMemcpyHostToDevice,
                            streams.stream3), "cudaMemcpyAsync final placement spans");
                        if (!history_only)
                            check_cuda(cudaMemcpyAsync(device_bases, target_bases.data(),
                                world_size * sizeof(*control), cudaMemcpyHostToDevice,
                                streams.stream3), "cudaMemcpyAsync final placement target bases");
                        final_index_targets_cuda(birth_order, count, placement_spans,
                            static_cast<std::uint32_t>(spans.size()), keys_in, target_order_in, streams.stream3);
                        final_sort_requests_by_key_cuda(
                            keys_in, keys_out, target_order_in, target_order, count,
                            memory.final.final_mat_cub_temp, memory.final.final_mat_cub_temp_bytes, streams.stream3);
                        if (!history_only)
                            final_count_sorted_rank_keys_cuda(keys_out, count, memory.final.final_send_count,
                                memory.final.final_send_offset, world_size, streams.stream3);
                        final_build_placed_chunk_cuda(input, birth_order, keys_out, target_order,
                            memory.final.final_send_offset, device_bases,
                            history_only ? nullptr : staged_requests, staged_history,
                            count, streams.stream3, direct_layout);
                        check_cuda(cudaStreamSynchronize(streams.stream3), "cudaStreamSynchronize final placement stage");
                        for (std::uint32_t target = 0U; target < world_size; ++target) {
                            target_bases[target] += history.count[target];
                        }
                    }
                    upload_control(local_row.data(), 2U * world_size);
                    gather_control(2U * world_size, chunk_rows.data());
                    if (!history_only) schedule.prepare(chunk_rows, exchange_caps);
                    const auto rounds = history_only ? 1U : schedule.size();
                    for (std::size_t round = 0; round < rounds; ++round) {
                        drain_response_slot(work_slot);
                        const bool send = history_only || schedule.sends(round, local_rank);
                        std::uint32_t received = 0;
                        if (direct_history) {
                            const auto routes = history_routes::placed(world_size, local_rank,
                                chunk_rows.data(), history_only ? nullptr : &schedule, round,
                                receive_bases.data(), receive_limits.data());
                            place_history(work_slot, routes, staged_history, send ? count : 0U);
                        } else {
                            received = exchange_history_chunk(work_slot, send ? history : no_send, staged_history);
                        }
                        if (plan.config.single_frontier) {
                            // Zero means direct placement or an empty receiver.
                            // Wait on the event even when there is no scatter.
                            scatter_history_chunk(work_slot, received);
                            if (!direct_history)
                                check_cuda(cudaStreamSynchronize(streams.stream3), "consume final history stripe");
                        } else {
                            run_materialize_round(
                                work_slot, received, send ? requests : no_send, staged_requests);
                        }
                    }
                }
                if (direct_history && receive_bases != receive_limits)
                    throw std::runtime_error("final history left a donor interval incomplete");
                for (std::uint32_t birth = 0U; birth < world_size; ++birth) {
                    if (route_cursor[birth] != placement.cells[row_offset + birth].size()) {
                        throw std::runtime_error("final placement left unconsumed birth routes");
                    }
                }
            }
            if (plan.config.single_frontier) {
                if (history_recv_total_all != local_target_count) {
                    throw std::runtime_error("single frontier history does not cover local destinations");
                }
                const auto old_count = static_cast<std::uint32_t>(current_frontier_size);
                std::vector<std::uint32_t> old_counts(world_size);
                upload_control(&old_count, 1U);
                gather_control(1U, old_counts.data());
                const auto groups = prepare_frontier_reuse_groups(plan, memory, history_layout,
                    local_target_count, streams.stream3, [&](std::uint32_t* data, std::size_t size) {
                        check_nccl_dispatcher(ncclAllReduce(data, data, size, ncclUint32, ncclSum,
                            collective->comm, streams.stream3), "ncclAllReduce frontier reuse groups");
                    }, common_chunk);
                reused.emplace(plan, memory, old_count, streams.stream3);
                std::vector<std::vector<FrontierParentChunk>> orders(world_size);
                std::vector<bool> exports(world_size);
                std::vector<std::size_t> next(world_size);
                std::vector<const FrontierParentChunk*> active(world_size);
                std::vector<std::uint32_t> cursor(world_size);
                std::vector<std::uint32_t> end(world_size);
                for (std::uint32_t rank = 0; rank < world_size; ++rank) {
                    if (old_counts[rank] > plan.frontier_states) {
                        throw std::runtime_error("single frontier rank has incompatible parent capacity");
                    }
                    orders[rank] = frontier_parent_order(plan, groups, rank, old_counts[rank]);
                    const auto kept = std::accumulate(orders[rank].begin(), orders[rank].end(), 0ULL,
                        [](std::uint64_t n, const FrontierParentChunk& chunk) { return n + chunk.kept; });
                    exports[rank] = std::any_of(orders[rank].begin(), orders[rank].end(),
                        [](const FrontierParentChunk& chunk) { return chunk.children > chunk.kept; });
                    if (kept > quotas[rank] || (exports[rank] && kept != quotas[rank])) {
                        throw std::runtime_error("single frontier requires disjoint state senders and receivers");
                    }
                }
                // Receivers can finish their local children independently, which leaves
                // at least quota-kept slots for the later excess from the donors.
                if (!exports[local_rank]) {
                    for (const auto& chunk : orders[local_rank]) {
                        materialize_local_frontier_chunk(*reused, chunk, groups, memory, history_layout,
                            tables.generators, static_cast<std::uint16_t>(local_rank), staged_requests,
                            stripe_capacity, streams.stream3);
                        request_work_total_all += chunk.kept;
                        response_recv_total_all += chunk.kept;
                    }
                }
                {
                    for (;;) {
                        bool any = false;
                        std::uint64_t remaining = 0;
                        for (std::uint32_t rank = 0; rank < world_size; ++rank) {
                            active[rank] = nullptr;
                            cursor[rank] = end[rank] = 0U;
                            if (!exports[rank] || next[rank] == orders[rank].size()) continue;
                            const auto& chunk = orders[rank][next[rank]++];
                            any = true;
                            active[rank] = &chunk;
                            remaining += chunk.children;
                            cursor[rank] = groups.offsets[chunk.group];
                            end[rank] = groups.offsets[chunk.group + 1U];
                        }
                        if (!any) break;
                        const auto* local = active[local_rank];
                        if (local != nullptr) {
                            reused->begin(*local);
                            reuse_parents = reused->parents(*local);
                        }
                        while (remaining != 0U) {
                            drain_response_slot(work_slot);
                            std::fill(local_row.begin(), local_row.end(), 0U);
                            std::uint32_t total = 0;
                            for (std::uint32_t rank = 0; rank < world_size && total < stripe_capacity; ++rank) {
                                const auto count = std::min(end[rank] - cursor[rank], stripe_capacity - total);
                                if (count == 0U) continue;
                                frontier_reuse_requests_cuda(memory.final.final_candidate_buffer, history_layout,
                                    memory.final.frontier_group_indices + cursor[rank], count,
                                    static_cast<std::uint16_t>(local_rank), staged_requests + total, streams.stream3);
                                cursor[rank] += count;
                                local_row[rank] = count;
                                total += count;
                            }
                            // Responses to this stripe can only return to this rank.
                            local_row[world_size + local_rank] = total;
                            const auto send_plan = make_final_exchange_plan(local_row.data(), world_size);
                            check_cuda(cudaStreamSynchronize(streams.stream3), "prepare frontier reuse request stripe");
                            upload_control(local_row.data(), 2U * world_size);
                            gather_control(2U * world_size, chunk_rows.data());
                            std::uint64_t admitted = 0;
                            for (std::uint32_t rank = 0; rank < world_size; ++rank) {
                                admitted += chunk_rows[rank * 2U * world_size + world_size + rank];
                            }
                            if (admitted == 0U || admitted > remaining) {
                                throw std::runtime_error("single frontier request stripes disagree with source counts");
                            }
                            schedule.prepare(chunk_rows, exchange_caps);
                            for (std::size_t round = 0; round < schedule.size(); ++round) {
                                drain_response_slot(work_slot);
                                run_materialize_round(work_slot, 0U,
                                    schedule.sends(round, local_rank) ? send_plan : no_send, staged_requests);
                            }
                            remaining -= admitted;
                        }
                        drain_response_slot(work_slot);
                        if (local != nullptr) reused->end(*local);
                    }
                }
            }
        } else {
            // With compact ordinal donors the two exact phases already
            // have the receiver's word layout. Each interval has a final,
            // disjoint destination. No intermediate request sort or
            // re-encoding is needed, even with skewed donor sizes.
            if (plan.config.direct_ordinal && global_keep_count) {
                const auto routes = history_routes::ordinal(world_size, local_rank,
                    less_counts.data(), selected_equal_counts.data(), global_keep_count,
                    0U, max_selected_count);
                const auto traffic = stream5_place_history_nccl_cuda(routes, selected_device.data,
                    memory.final.final_candidate_buffer, selected_count, local_target_count,
                    direct_layout.entry_bytes(), local_rank, world_size, collective->comm, streams.stream3);
                history_recv_total_all = traffic.received;
                result.final_peer_payload_bytes += traffic.peer_bytes;
            }
            for (std::uint64_t round = 0; !plan.config.direct_ordinal && round < global_chunk_rounds; ++round) {
                const auto slot = static_cast<std::uint32_t>(round % slot_count);
                drain_response_slot(slot);
                const auto chunk_begin = static_cast<std::uint32_t>((round / waves) * stripe);
                const auto active = [&](std::uint32_t peer) { return peer / donors == round % waves; };
                const std::uint32_t chunk_count = active(local_rank) && chunk_begin < selected_count
                    ? std::min(stripe, selected_count - chunk_begin) : 0U;
                const std::uint64_t slot_exchange_offset =
                    static_cast<std::uint64_t>(slot) * exchange_capacity;
                const std::uint64_t slot_chunk_offset =
                    static_cast<std::uint64_t>(slot) * chunk_capacity;
                std::uint32_t* key_a = memory.final.final_mat_key_a + slot_exchange_offset;
                std::uint32_t* key_b = memory.final.final_mat_key_b + slot_exchange_offset;
                FinalRequest* request_a = memory.final.final_mat_request_a + slot_exchange_offset;
                FinalRequest* request_b = memory.final.final_mat_request_b + slot_exchange_offset;
                FinalHistoryRecord* history_send_slot = memory.final.final_mat_history_send + slot_chunk_offset;

                if (chunk_count != 0U) {
                    final_build_materialize_chunk_cuda(
                        selected_device,
                        chunk_begin,
                        chunk_count,
                        less_counts[local_rank],
                        less_prefix,
                        global_less,
                        equal_prefix,
                        global_keep_count,
                        local_rank,
                        world_size,
                        key_a,
                        request_a,
                        history_send_slot,
                        streams.stream3, direct_layout);
                }
                check_cuda(
                    cudaEventRecord(streams.final_build_done[slot], streams.stream3),
                    "cudaEventRecord final chunk build done");
                check_cuda(
                    cudaStreamWaitEvent(streams.stream5, streams.final_build_done[slot], 0),
                    "cudaStreamWaitEvent final chunk build done");
                std::uint32_t received = 0;
                if (direct_history) {
                    auto routes = history_routes::ordinal(world_size, local_rank,
                        less_counts.data(), selected_equal_counts.data(), global_keep_count,
                        chunk_begin, stripe);
                    if (waves > 1U) {
                        for (auto& phase : routes.send) if (!active(local_rank)) phase.fill({});
                        for (auto& phase : routes.recv)
                            for (std::uint32_t peer = 0; peer < world_size; ++peer)
                                if (!active(peer)) phase[peer] = {};
                    }
                    place_history(slot, routes, history_send_slot, chunk_count);
                } else {
                    const auto history_plan = fill_target_plan_for_chunk(chunk_begin, chunk_count);
                    received = exchange_history_chunk(slot, history_plan, history_send_slot);
                }
                if (plan.config.single_frontier) {
                    scatter_history_chunk(slot, received);
                    continue;
                }
                if (chunk_count != 0U) {
                    final_sort_requests_by_key_cuda(
                        key_a,
                        key_b,
                        request_a,
                        request_b,
                        chunk_count,
                        memory.final.final_mat_cub_temp,
                        memory.final.final_mat_cub_temp_bytes,
                        streams.stream3);
                    final_count_sorted_rank_keys_cuda(
                        key_b,
                        chunk_count,
                        memory.final.final_send_count,
                        memory.final.final_send_offset,
                        world_size,
                        streams.stream3);
                } else {
                    check_cuda(cudaMemsetAsync(
                        memory.final.final_send_count,
                        0,
                        static_cast<std::uint64_t>(world_size) * sizeof(std::uint32_t),
                        streams.stream3), "cudaMemsetAsync zero source counts");
                    check_cuda(cudaMemsetAsync(
                        memory.final.final_send_offset,
                        0,
                        (static_cast<std::uint64_t>(world_size) + 1ULL) * sizeof(std::uint32_t),
                        streams.stream3), "cudaMemsetAsync zero source offsets");
                }
                check_cuda(cudaStreamSynchronize(streams.stream3), "cudaStreamSynchronize final request grouping");

                FinalExchangePlan request_plan = make_device_count_plan("request_chunk_send_counts", chunk_count);
                run_materialize_round(slot, received, request_plan, request_b);
            }
            if (plan.config.single_frontier && global_keep_count) {
                if (history_recv_total_all != local_target_count)
                    throw std::runtime_error("incomplete ordinal history before parent retirement");
                const auto old_count = static_cast<std::uint32_t>(current_frontier_size);
                reused.emplace(plan, memory, old_count, streams.stream3);
                const auto traffic = ordinal::materialize(plan, memory, *reused, history_layout,
                    tables.generators, old_count, local_target_count, collective->comm, streams.stream3);
                request_work_total_all = traffic.requests;
                response_recv_total_all = static_cast<std::uint32_t>(traffic.arrivals);
                result.final_peer_payload_bytes += traffic.payload;
                result.final_peer_count_bytes += traffic.control;
                result.ordinal_prepass = traffic.prepass;
                result.ordinal_credit_rounds = traffic.credits;
                result.ordinal_tail_rounds = traffic.tail;
                result.ordinal_staged = traffic.parked;
            }
        }
        for (std::uint32_t slot = 0; slot < slot_count; ++slot) {
            drain_response_slot(slot);
        }

        if (history_recv_total_all != local_target_count) {
            throw std::runtime_error("history recv count does not match local final target count");
        }
        if (response_recv_total_all != local_target_count) {
            throw std::runtime_error("response recv count does not match local final target count");
        }
        check_cuda(cudaStreamSynchronize(streams.stream3), "cudaStreamSynchronize final chunk pipeline before history copy");
        copy_history(local_target_count);
        if (plan.config.single_frontier && global_keep_count == 0U) {
            reused.emplace(plan, memory, static_cast<std::uint32_t>(current_frontier_size), streams.stream3);
            const FrontierParentChunk empty{0U, 0U, static_cast<std::uint32_t>(current_frontier_size), 0U, 0U};
            reused->end(empty);
        }
        if (reused) {
            reused->publish(local_target_count);
        } else if (local_target_count != 0U) {
            check_cuda(cudaMemcpyAsync(
                memory.current_frontier_states,
                memory.final.next_frontier_states_tmp,
                static_cast<std::uint64_t>(local_target_count) * sizeof(State128),
                cudaMemcpyDeviceToDevice,
                streams.stream3), "cudaMemcpyAsync multi next frontier to current");
        }
        check_cuda(cudaStreamSynchronize(streams.stream3), "cudaStreamSynchronize multi final materialize");
        // Stream3's reset writes the overlay used for history staging.
        if (history_host != nullptr && local_target_count != 0U) {
            check_cuda(cudaStreamWaitEvent(streams.stream3, history_copy_done, 0),
                       "cudaStreamWaitEvent multi final history before scratch reuse");
        }

        result.final_candidate_count = local_target_count;
        result.final_request_count = request_work_total_all;
        result.next_frontier_size = local_target_count;

        check_cuda(cudaMemsetAsync(
            memory.streams.clean_count,
            0,
            static_cast<std::uint64_t>(plan.storage_shard_count) * sizeof(std::uint32_t),
            streams.stream3), "cudaMemsetAsync reset clean count");
        check_cuda(cudaMemsetAsync(
            memory.streams.dirty_count,
            0,
            static_cast<std::uint64_t>(plan.storage_shard_count) * sizeof(std::uint32_t),
            streams.stream3), "cudaMemsetAsync reset dirty count");
        check_cuda(cudaMemsetAsync(
            memory.streams.processing_flag,
            0,
            static_cast<std::uint64_t>(plan.storage_shard_count) * sizeof(std::uint32_t),
            streams.stream3), "cudaMemsetAsync reset processing flag");
        check_cuda(cudaMemsetAsync(
            memory.streams.stream3_ready_flag,
            0,
            static_cast<std::uint64_t>(plan.storage_shard_count) * sizeof(std::uint32_t),
            streams.stream3), "cudaMemsetAsync reset stream3 ready flag");
        check_cuda(cudaMemsetAsync(
            memory.streams.stream3_ready_shard_list,
            0,
            static_cast<std::uint64_t>(plan.storage_shard_count) * sizeof(std::uint32_t),
            streams.stream3), "cudaMemsetAsync reset stream3 ready shard list");
        check_cuda(cudaMemsetAsync(
            memory.streams.stream3_ready_count,
            0,
            sizeof(std::uint32_t),
            streams.stream3), "cudaMemsetAsync reset stream3 ready count");
        check_cuda(cudaMemsetAsync(
            memory.streams.global_spill_count,
            0,
            2ULL * sizeof(std::uint32_t),
            streams.stream3), "cudaMemsetAsync reset global spill counts");
        check_cuda(cudaMemsetAsync(
            memory.streams.global_spill_active_index,
            0,
            sizeof(std::uint32_t),
            streams.stream3), "cudaMemsetAsync reset global spill active index");
        check_cuda(cudaMemsetAsync(
            memory.streams.stream3_write_buffer_index,
            0,
            static_cast<std::uint64_t>(plan.config.shard_count) * sizeof(std::uint32_t),
            streams.stream3), "cudaMemsetAsync reset stream3 write buffer index");
        check_cuda(cudaMemsetAsync(
            memory.streams.shard_score_hist_a,
            0,
            static_cast<std::uint64_t>(plan.storage_shard_count) * SCORE_BIN_COUNT * sizeof(std::uint32_t),
            streams.stream3), "cudaMemsetAsync reset shard score hist a");
        check_cuda(cudaMemsetAsync(
            memory.streams.shard_score_hist_b,
            0,
            static_cast<std::uint64_t>(plan.storage_shard_count) * SCORE_BIN_COUNT * sizeof(std::uint32_t),
            streams.stream3), "cudaMemsetAsync reset shard score hist b");
        check_cuda(cudaMemsetAsync(
            memory.streams.shard_score_hist_active_index,
            0,
            static_cast<std::uint64_t>(plan.storage_shard_count) * sizeof(std::uint32_t),
            streams.stream3), "cudaMemsetAsync reset shard score hist active index");
        check_cuda(cudaMemsetAsync(
            memory.streams.threshold_initialized,
            0,
            2ULL * sizeof(std::uint32_t),
            streams.stream3), "cudaMemsetAsync reset threshold initialized");
        check_cuda(cudaMemsetAsync(
            memory.streams.current_threshold,
            0xff,
            2ULL * sizeof(std::uint32_t),
            streams.stream3), "cudaMemsetAsync reset threshold");
        check_cuda(cudaMemsetAsync(
            memory.streams.current_threshold_active_index,
            0,
            sizeof(std::uint32_t),
            streams.stream3), "cudaMemsetAsync reset threshold active index");
        check_cuda(cudaMemsetAsync(
            memory.streams.threshold_request_local,
            0,
            sizeof(std::uint32_t),
            streams.stream3), "cudaMemsetAsync reset threshold local request");
        check_cuda(cudaMemsetAsync(
            memory.streams.threshold_request_global,
            0,
            sizeof(std::uint32_t),
            streams.stream3), "cudaMemsetAsync reset threshold global request");
        check_cuda(cudaStreamSynchronize(streams.stream3), "cudaStreamSynchronize multi final reset");
        return result;
    }

#if BEAM_DEBUG_STREAM_TIMING
    record_timing_start(streams.stream3, "cudaEventRecord final filter timing start");
#endif
#if BEAM_DEBUG_FINAL_VALIDATE
    check_cuda(cudaMemsetAsync(
        memory.final.final_request_buffer,
        0xff,
        static_cast<std::uint64_t>(plan.frontier_states) * sizeof(FinalRequest),
        streams.stream3), "cudaMemsetAsync debug init final request buffer");
#endif
    final_filter_load_balance_cuda(
        memory.streams.survivor_shard,
        memory.streams.clean_count,
        memory.final.final_keep_flags,
        memory.final.final_block_counts,
        memory.final.final_block_offsets,
        memory.final.final_candidate_buffer,
        memory.final.final_candidate_count,
        memory.final.final_request_buffer,
        memory.final.final_request_count,
        memory.final.final_send_count,
        memory.final.final_send_offset,
        final_threshold,
        plan.config.local_rank,
        plan.config.world_size,
        0,
        plan.derived.global_beam_width_effective,
        static_cast<std::uint32_t>(plan.frontier_states),
        plan.storage_shard_count,
        plan.config.shard_capacity_candidates,
        plan.config.stream4_batch_candidates,
        streams.stream3,
        history_layout);
#if BEAM_DEBUG_STREAM_TIMING
    record_timing_stop_and_sync(
        streams.stream3,
        result.stream3_final_filter_ms,
        "cudaEventRecord final filter timing stop",
        "cudaStreamSynchronize final filter load balance",
        "cudaEventElapsedTime stream3 final filter");
#else
    check_cuda(cudaStreamSynchronize(streams.stream3), "cudaStreamSynchronize final filter load balance");
#endif

    std::uint32_t final_candidate_count = 0;
    std::uint32_t final_request_count = 0;
    check_cuda(cudaMemcpy(
        &final_candidate_count,
        memory.final.final_candidate_count,
        sizeof(final_candidate_count),
        cudaMemcpyDeviceToHost), "cudaMemcpy final candidate count");
    check_cuda(cudaMemcpy(
        &final_request_count,
        memory.final.final_request_count,
        sizeof(final_request_count),
        cudaMemcpyDeviceToHost), "cudaMemcpy final request count");
    if (final_candidate_count > plan.frontier_states || final_request_count > plan.frontier_states) {
        throw std::runtime_error(
            "final output count exceeds allocated local frontier capacity: candidates=" +
            std::to_string(final_candidate_count) +
            " requests=" + std::to_string(final_request_count) +
            " capacity=" + std::to_string(plan.frontier_states));
    }
    copy_history(final_candidate_count);

#if BEAM_DEBUG_STREAM_TIMING
    record_timing_start(streams.stream3, "cudaEventRecord final materialize timing start");
#endif
    if (plan.config.single_frontier) {
        if (final_candidate_count != final_request_count) {
            throw std::runtime_error("single frontier requires one history entry per child");
        }
        const auto old_count = static_cast<std::uint32_t>(current_frontier_size);
        const auto groups = prepare_frontier_reuse_groups(plan, memory, history_layout,
            final_request_count, streams.stream3, [](std::uint32_t*, std::size_t) {});
        FrontierReuseLayer reuse(plan, memory, old_count, streams.stream3);
        const auto chunks = frontier_parent_order(plan, groups, 0U, old_count);
        std::uint32_t written = 0;
        for (const auto& chunk : chunks) {
            materialize_local_frontier_chunk(reuse, chunk, groups, memory, history_layout,
                tables.generators, 0U, memory.final.final_request_buffer,
                static_cast<std::uint32_t>(plan.final_materialize_chunk_capacity), streams.stream3);
            written += chunk.kept;
        }
        if (written != final_request_count) {
            throw std::runtime_error("single frontier materialized an incomplete layer");
        }
        reuse.publish(final_request_count);
    } else if (final_request_count != 0) {
#if BEAM_DEBUG_FINAL_VALIDATE
        validate_final_requests_cuda(
            memory.final.final_request_buffer,
            final_request_count,
            current_frontier_size,
            final_request_count,
            memory.final.final_validation_error,
            streams.stream3);
#endif
        final_materialize_cuda(
            memory.current_frontier_states,
            memory.final.final_request_buffer,
            tables.generators,
            memory.final.final_response_buffer,
            memory.final.next_frontier_states_tmp,
            final_request_count,
            streams.stream3);
        check_cuda(cudaMemcpyAsync(
            memory.current_frontier_states,
            memory.final.next_frontier_states_tmp,
            static_cast<std::uint64_t>(final_request_count) * sizeof(State128),
            cudaMemcpyDeviceToDevice,
            streams.stream3), "cudaMemcpyAsync next frontier to current");
    }
#if BEAM_DEBUG_STREAM_TIMING
    record_timing_stop_and_sync(
        streams.stream3,
        result.stream3_final_materialize_ms,
        "cudaEventRecord final materialize timing stop",
        "cudaStreamSynchronize final materialize",
        "cudaEventElapsedTime stream3 final materialize");
#else
    check_cuda(cudaStreamSynchronize(streams.stream3), "cudaStreamSynchronize final materialize");
#endif
    // Stream3's reset can overwrite the history copy's source in the overlay.
    if (history_host != nullptr && final_candidate_count != 0U) {
        check_cuda(cudaStreamWaitEvent(streams.stream3, history_copy_done, 0),
                   "cudaStreamWaitEvent final history before scratch reuse");
    }
#if BEAM_DEBUG_STREAM_TIMING
    record_timing_start(streams.stream3, "cudaEventRecord final reset timing start");
#endif
    check_cuda(cudaMemsetAsync(
        memory.streams.clean_count,
        0,
        static_cast<std::uint64_t>(plan.storage_shard_count) * sizeof(std::uint32_t),
        streams.stream3), "cudaMemsetAsync reset clean count");
    check_cuda(cudaMemsetAsync(
        memory.streams.dirty_count,
        0,
        static_cast<std::uint64_t>(plan.storage_shard_count) * sizeof(std::uint32_t),
        streams.stream3), "cudaMemsetAsync reset dirty count");
    check_cuda(cudaMemsetAsync(
        memory.streams.processing_flag,
        0,
        static_cast<std::uint64_t>(plan.storage_shard_count) * sizeof(std::uint32_t),
        streams.stream3), "cudaMemsetAsync reset processing flag");
    check_cuda(cudaMemsetAsync(
        memory.streams.stream3_ready_flag,
        0,
        static_cast<std::uint64_t>(plan.storage_shard_count) * sizeof(std::uint32_t),
        streams.stream3), "cudaMemsetAsync reset stream3 ready flag");
    check_cuda(cudaMemsetAsync(
        memory.streams.stream3_ready_shard_list,
        0,
        static_cast<std::uint64_t>(plan.storage_shard_count) * sizeof(std::uint32_t),
        streams.stream3), "cudaMemsetAsync reset stream3 ready shard list");
    check_cuda(cudaMemsetAsync(
        memory.streams.stream3_ready_count,
        0,
        sizeof(std::uint32_t),
        streams.stream3), "cudaMemsetAsync reset stream3 ready count");
    check_cuda(cudaMemsetAsync(
        memory.streams.global_spill_count,
        0,
        2ULL * sizeof(std::uint32_t),
        streams.stream3), "cudaMemsetAsync reset global spill count");
    check_cuda(cudaMemsetAsync(
        memory.streams.global_spill_active_index,
        0,
        sizeof(std::uint32_t),
        streams.stream3), "cudaMemsetAsync reset global spill active index");
    check_cuda(cudaMemsetAsync(
        memory.streams.stream3_write_buffer_index,
        0,
        static_cast<std::uint64_t>(plan.config.shard_count) * sizeof(std::uint32_t),
        streams.stream3), "cudaMemsetAsync reset stream3 write buffer index");
    check_cuda(cudaMemsetAsync(
        memory.streams.shard_score_hist_a,
        0,
        static_cast<std::uint64_t>(plan.storage_shard_count) * SCORE_BIN_COUNT * sizeof(std::uint32_t),
        streams.stream3), "cudaMemsetAsync reset shard score hist a");
    check_cuda(cudaMemsetAsync(
        memory.streams.shard_score_hist_b,
        0,
        static_cast<std::uint64_t>(plan.storage_shard_count) * SCORE_BIN_COUNT * sizeof(std::uint32_t),
        streams.stream3), "cudaMemsetAsync reset shard score hist b");
    check_cuda(cudaMemsetAsync(
        memory.streams.shard_score_hist_active_index,
        0,
        static_cast<std::uint64_t>(plan.storage_shard_count) * sizeof(std::uint32_t),
        streams.stream3), "cudaMemsetAsync reset shard score hist active index");
    check_cuda(cudaMemsetAsync(memory.streams.current_threshold, 0xff, 2ULL * sizeof(std::uint32_t), streams.stream3),
        "cudaMemsetAsync reset current threshold");
    check_cuda(cudaMemsetAsync(memory.streams.threshold_initialized, 0, 2ULL * sizeof(std::uint32_t), streams.stream3),
        "cudaMemsetAsync reset threshold initialized");
    check_cuda(cudaMemsetAsync(memory.streams.current_threshold_active_index, 0, sizeof(std::uint32_t), streams.stream3),
        "cudaMemsetAsync reset current threshold active index");
    check_cuda(cudaMemsetAsync(memory.streams.threshold_request_local, 0, sizeof(std::uint32_t), streams.stream3),
        "cudaMemsetAsync reset threshold local request");
    check_cuda(cudaMemsetAsync(memory.streams.threshold_request_global, 0, sizeof(std::uint32_t), streams.stream3),
        "cudaMemsetAsync reset threshold global request");
#if BEAM_DEBUG_STREAM_TIMING
    record_timing_stop_and_sync(
        streams.stream3,
        result.stream3_reset_ms,
        "cudaEventRecord final reset timing stop",
        "cudaStreamSynchronize threshold reset",
        "cudaEventElapsedTime stream3 final reset");
#else
    check_cuda(cudaStreamSynchronize(streams.stream3), "cudaStreamSynchronize threshold reset");
#endif

    result.next_frontier_size = final_request_count;
    // On one GPU the selected local frontier is the complete global frontier.
    // Natural-growth calibration consumes the same field as multi-rank runs.
    result.final_global_keep_count = final_request_count;
    result.final_threshold = final_threshold;
    result.final_candidate_count = final_candidate_count;
    result.final_request_count = final_request_count;
    return result;
}

} // namespace beam
