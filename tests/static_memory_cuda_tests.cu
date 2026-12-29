#include "cuda_check.hpp"
#include "../cuda/static_memory.hpp"
#include "../src/distributed_rank.hpp"
#include "../src/history_backpointer.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace beam;

namespace {
void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

std::uintptr_t addr(const void* ptr) {
    return reinterpret_cast<std::uintptr_t>(ptr);
}

// Called before any blanket test initialization, including for overlapping
// phase views. With compute-sanitizer initcheck this also checks initialization
// state, not merely the values returned by cudaMalloc on a particular driver.
void require_cub_scratch_initialized(const StaticMemoryPlan& plan, const StaticDeviceMemory& memory) {
    const auto check = [&](const void* ptr, std::size_t bytes, const char* name) {
        if (bytes == 0) return;
        require(ptr != nullptr, "nonempty CUB scratch has no pointer");
        const auto base = addr(memory.scratch_pool);
        const auto start = addr(ptr);
        require(start >= base, "CUB scratch precedes the scratch pool");
        const auto offset = start - base;
        require(offset <= memory.scratch_pool_bytes && bytes <= memory.scratch_pool_bytes - offset,
                "CUB scratch exceeds the scratch pool");
        std::vector<unsigned char> values(bytes, 0xff);
        BEAM_CUDA_CHECK(cudaMemcpy(values.data(), ptr, bytes, cudaMemcpyDeviceToHost));
        if (!std::all_of(values.begin(), values.end(), [](unsigned char x) { return x == 0; })) {
            throw std::runtime_error(std::string(name) + " CUB scratch was not initialized");
        }
        std::cout << "initialized_cub_scratch " << name << " bytes=" << bytes << '\n';
    };
    check(memory.streams.stream3_cub_temp, plan.stream3_cub_temp_bytes, "stream3");
    check(memory.streams.stream4_cub_temp,
          plan.stream4_cub_temp_bytes * plan.config.stream4_active_sort_slots, "stream4");
    check(memory.final_union.cub_temp, plan.union_cub_temp_bytes, "final_union");
    check(memory.final.final_mat_cub_temp, memory.final.final_mat_cub_temp_bytes, "final_materialize");
}

bool ranges_overlap(std::uintptr_t a, std::size_t a_bytes, std::uintptr_t b, std::size_t b_bytes) {
    return a < b + b_bytes && b < a + a_bytes;
}

void require_no_overlap(
    std::uintptr_t a,
    std::size_t a_bytes,
    const void* b,
    std::size_t b_bytes,
    const char* message) {
    require(!ranges_overlap(a, a_bytes, addr(b), b_bytes), message);
}

void require_final_layout_preserves_persistent_stream_storage(
    const StaticMemoryPlan& plan,
    const StaticDeviceMemory& memory) {
    const std::uintptr_t final_begin = addr(memory.scratch_pool);
    const std::size_t final_bytes = plan.layout_final_bytes;
    const std::size_t shard_hist_bytes =
        static_cast<std::size_t>(plan.storage_shard_count) * SCORE_BIN_COUNT * sizeof(std::uint32_t);
    const std::size_t storage_shard_u32_bytes =
        static_cast<std::size_t>(plan.storage_shard_count) * sizeof(std::uint32_t);
    const auto survivor_bytes = static_cast<std::size_t>(plan.survivor_count) * sizeof(CandidateMeta);
    require_no_overlap(final_begin, std::max(plan.layout_phase2_select_bytes, plan.layout_union_bytes),
        memory.streams.survivor_shard, survivor_bytes, "union/selection overlaps live records");
    require_no_overlap(addr(memory.final.post_depth_scratch), plan.post_depth_scratch_bytes,
        memory.streams.survivor_shard, survivor_bytes, "solved communication overlaps live records");
    require(addr(memory.streams.survivor_shard) - final_begin == plan.survivor_offset_bytes,
            "survivor offset differs from reservation");
    const auto offset = plan.survivor_offset_bytes;
    const auto extent = plan.layout_phase3_materialize_bytes;
    require(plan.survivor_overlap_bytes == (extent > offset ? extent - offset : 0U) &&
            plan.survivor_overlap_bytes <= survivor_bytes, "invalid materialization overlap");
    if (!plan.config.reuse_retired_survivors) {
        require(plan.survivor_overlap_bytes == 0, "legacy survivor storage must be disjoint");
    }
    require_no_overlap(
        final_begin,
        final_bytes,
        memory.streams.clean_count,
        storage_shard_u32_bytes,
        "final layout must not overlap persistent clean count storage");
    require_no_overlap(
        final_begin,
        final_bytes,
        memory.streams.shard_score_hist_a,
        shard_hist_bytes,
        "final layout must not overlap persistent shard histogram a storage");
    require_no_overlap(
        final_begin,
        final_bytes,
        memory.streams.shard_score_hist_b,
        shard_hist_bytes,
        "final layout must not overlap persistent shard histogram b storage");
    require_no_overlap(
        final_begin,
        final_bytes,
        memory.streams.shard_score_hist_active_index,
        storage_shard_u32_bytes,
        "final layout must not overlap persistent shard histogram active index");
    require_no_overlap(
        final_begin,
        final_bytes,
        memory.streams.threshold_hist_active_snapshot,
        storage_shard_u32_bytes,
        "final layout must not overlap persistent threshold histogram snapshot");
    require_no_overlap(
        final_begin,
        final_bytes,
        memory.streams.local_score_hist,
        SCORE_BIN_COUNT * sizeof(std::uint64_t),
        "final layout must not overlap persistent local score histogram");
    require_no_overlap(
        final_begin,
        final_bytes,
        memory.streams.global_score_hist,
        SCORE_BIN_COUNT * sizeof(std::uint64_t),
        "final layout must not overlap persistent global score histogram");
    require_no_overlap(
        final_begin,
        final_bytes,
        memory.streams.current_threshold,
        2 * sizeof(std::uint32_t),
        "final layout must not overlap persistent current threshold");
    require_no_overlap(
        final_begin,
        final_bytes,
        memory.streams.threshold_initialized,
        2 * sizeof(std::uint32_t),
        "final layout must not overlap persistent threshold initialized");
    require_no_overlap(
        final_begin,
        final_bytes,
        memory.streams.current_threshold_active_index,
        sizeof(std::uint32_t),
        "final layout must not overlap persistent threshold active index");
    require_no_overlap(
        final_begin,
        final_bytes,
        memory.streams.threshold_request_local,
        sizeof(std::uint32_t),
        "final layout must not overlap persistent threshold request local");
    require_no_overlap(
        final_begin,
        final_bytes,
        memory.streams.threshold_request_global,
        sizeof(std::uint32_t),
        "final layout must not overlap persistent threshold request global");
}

void require_packed_receiver(RuntimeConfig config) {
    config.compact_history_storage = true;
    const auto single = make_static_memory_plan(config);
    const auto single_stride = HistoryBackpointerLayout::select(single.frontier_states, 1, MOVE_COUNT).entry_bytes();
    require(single.final_history_entry_bytes == single_stride,
            "single-rank selection must reserve the negotiated history format");
    StaticDeviceMemory one;
    allocate_static_device_memory(single, one);
    require(addr(one.final.final_request_buffer) - addr(one.final.final_candidate_buffer) ==
                round_up(single.final_history_buffer_bytes(), alignof(FinalRequest)),
            "single-rank history prefix disagrees with the request offset");
    free_static_device_memory(one);
    // Cross the packed parent boundary with one extra logical candidate.
    // The last rank still has the old quota and must use the new common stride.
    config.world_size = distributed::max_world_size;
    config.local_rank = config.world_size - 1;
    // A single parent per rank can be smaller than an all-gather packet.
    auto narrow = config;
    narrow.user_global_beam_width = narrow.world_size;
    narrow.compact_final_selection = true;
    narrow.single_frontier = false;
    for (bool reuse : {false, true}) {
        narrow.reuse_retired_survivors = reuse;
        const auto plan = make_static_memory_plan(narrow);
        require(plan.frontier_states == 1 &&
                plan.post_depth_scratch_bytes >= solution_scratch_bytes(narrow.world_size) &&
                plan.final_history_buffer_bytes() >= solution_sync_bytes(narrow.world_size),
                "one-parent layout lost distributed control space");
        StaticDeviceMemory memory;
        allocate_static_device_memory(plan, memory);
        require_final_layout_preserves_persistent_stream_storage(plan, memory);
        free_static_device_memory(memory);
    }
    const auto bits = [](std::uint32_t count) {
        unsigned n = 0;
        for (--count; count; count >>= 1) ++n;
        return n;
    };
    const auto capacity = 1U << (32 - 2 * bits(config.world_size) - bits(MOVE_COUNT));
    config.shard_capacity_candidates = std::max(capacity + 1, config.stream3_batch_candidates);
    for (unsigned extra : {0U, 1U}) {
        config.single_frontier = extra != 0;
        config.user_global_beam_width = std::uint64_t{capacity} * config.world_size + extra;
        config.compact_history_storage = false;
        config.compact_final_selection = false;
        const auto wide = make_static_memory_plan(config);
        config.compact_history_storage = true;
        const auto legacy = make_static_memory_plan(config);
        config.compact_final_selection = true;
        const auto packed = make_static_memory_plan(config);
        const auto stride = extra ? sizeof(std::uint64_t) : sizeof(std::uint32_t);
        require(wide.final_history_entry_bytes == sizeof(CandidateMeta) &&
                packed.final_history_entry_bytes == stride && packed.frontier_states == capacity + extra,
                "incorrect receiver stride for the common rank capacity");
        require(legacy.layout_phase2_select_bytes == wide.layout_phase2_select_bytes &&
                legacy.layout_phase3_materialize_bytes < wide.layout_phase3_materialize_bytes &&
                legacy.final_selected_entry_bytes == sizeof(CandidateMeta) &&
                packed.final_selected_entry_bytes == stride &&
                packed.layout_phase2_select_bytes < legacy.layout_phase2_select_bytes &&
                packed.layout_phase3_materialize_bytes < legacy.layout_phase3_materialize_bytes &&
                packed.total_device_bytes <= legacy.total_device_bytes,
                "compact donors must shrink both final phases while the old wire retains the full record");
        StaticDeviceMemory memory;
        allocate_static_device_memory(packed, memory);
        require(addr(memory.final.final_candidate_count) - addr(memory.final.final_selected_buffer) ==
                    stride * packed.final_selected_candidate_capacity,
                "donor reservation does not match the selected strides");
        const auto start = addr(memory.final.final_candidate_buffer);
        const auto next = addr(config.single_frontier ? memory.final.frontier_parent_snapshot
                                                      : memory.final.next_frontier_states_tmp);
        require(start == addr(memory.final.final_keep_flags) &&
                next - start == round_up(stride * (capacity + extra), alignof(State128)),
                "receiver reservation does not match the physical cursor");
        require_final_layout_preserves_persistent_stream_storage(packed, memory);
        free_static_device_memory(memory);
    }
}
} // namespace

int main() {
    std::filesystem::create_directories("test_results");
    std::ofstream report("test_results/static_memory_cuda_tests_2026-05-22.md");
    report << "# Static Memory CUDA Tests 2026-05-22\n\n";

    BEAM_CUDA_CHECK(cudaSetDevice(0));
    RuntimeConfig config;
    config.b_micro = 8;
    config.stream3_batch_candidates = 8 * static_cast<std::uint32_t>(MOVE_COUNT) * 2;
    config.stream4_batch_candidates = 64;
    config.stream4_active_sort_slots = 2;
    config.ring_count = 2;
    config.shard_count = 4;
    config.shard_capacity_candidates = 128;
    config.global_spill_capacity = 128;
    config.stream4_batch_alignment = 1;
    config.user_global_beam_width = 256;
    config.solved_result_capacity = 16;
    const StaticMemoryPlan plan = make_static_memory_plan(config);
    require(plan.derived.ring_slot_count == 2, "ring slot count must follow stream3 batch formula");
    require(plan.layout_phase1_streams_bytes == plan.layout_streams_bytes, "phase1 layout must alias streams layout");
    require(
        plan.layout_final_bytes == std::max({plan.layout_phase2_select_bytes, plan.layout_phase3_materialize_bytes, plan.layout_union_bytes}),
        "final layout must fit union, select and materialize phases");
    require(plan.scratch_pool_bytes >= plan.layout_streams_bytes, "scratch pool must fit streams layout");
    require(plan.scratch_pool_bytes >= plan.layout_phase2_select_bytes, "scratch pool must fit final select layout");
    require(
        plan.scratch_pool_bytes >= plan.layout_phase3_materialize_bytes,
        "scratch pool must fit final materialize layout");
    require(plan.scratch_pool_bytes >= plan.layout_final_bytes, "scratch pool must fit final layout");

    // Deliberately invalidate each phase's advertised extent after producing a
    // valid plan. The allocator must roll back the cudaMalloc on either error.
    const auto require_failed_allocation_released = [](const StaticMemoryPlan& invalid, const char* message) {
        StaticDeviceMemory failed;
        bool threw = false;
        try {
            allocate_static_device_memory(invalid, failed);
        } catch (const std::exception&) {
            threw = true;
        }
        const bool released = failed.allocation == nullptr && failed.scratch_pool == nullptr;
        if (!released) free_static_device_memory(failed); // keep the red test leak-free
        require(threw, "invalid layout unexpectedly allocated successfully");
        require(released, message);
    };
    auto invalid_union = plan;
    invalid_union.layout_union_bytes = 1;
    require_failed_allocation_released(invalid_union, "union layout failure leaked the arena");
    auto invalid_streams = plan;
    invalid_streams.layout_phase1_streams_bytes = 1;
    require_failed_allocation_released(invalid_streams, "streams layout failure leaked the arena");

    StaticDeviceMemory memory;
    allocate_static_device_memory(plan, memory);
    require_cub_scratch_initialized(plan, memory);
    const auto original_allocation = memory.allocation;
    bool rejected_reallocation = false;
    try {
        allocate_static_device_memory(plan, memory);
    } catch (const std::invalid_argument&) {
        rejected_reallocation = true;
    }
    require(rejected_reallocation && memory.allocation == original_allocation,
            "reallocation rejection must preserve the original arena");
    require(memory.allocation != nullptr, "static allocation must exist");
    require(memory.current_frontier_states != nullptr, "current frontier must exist outside scratch");
    require(memory.scratch_pool != nullptr, "scratch pool must exist");
    require(addr(memory.current_frontier_states) < addr(memory.scratch_pool), "current frontier must be before scratch pool");
    require(addr(memory.solved_flag) < addr(memory.scratch_pool), "solved buffers must be outside scratch pool");
    require(memory.solved_suffix_list != nullptr && addr(memory.solved_suffix_list) < addr(memory.scratch_pool), "solved suffix list must be outside scratch pool");
    require(memory.current_depth != nullptr && addr(memory.current_depth) < addr(memory.scratch_pool), "current depth must be outside scratch pool");
    require(addr(memory.streams.score_ring) == addr(memory.scratch_pool), "streams layout must start at scratch pool");
    require(addr(memory.streams.hash_ring) % alignof(Hash128) == 0, "hash ring alignment failed");
    require(memory.streams.stream3_keep_flags != nullptr, "stream3 keep flags missing");
    require(memory.streams.stream3_block_counts != nullptr, "stream3 block counts missing");
    require(memory.streams.stream3_block_offsets != nullptr, "stream3 block offsets missing");
    require(memory.streams.stream3_owner != nullptr, "stream3 owner scratch missing");
    require(memory.streams.stream3_shard_counts != nullptr, "stream3 shard counts missing");
    require(memory.streams.stream3_shard_offsets != nullptr, "stream3 shard offsets missing");
    require(memory.streams.stream3_spill_counts != nullptr, "stream3 spill counts missing");
    require(memory.streams.stream3_spill_offsets != nullptr, "stream3 spill offsets missing");
    require(memory.streams.stream3_ready_flag != nullptr, "stream3 ready flag missing");
    require(memory.streams.stream3_ready_shard_list != nullptr, "stream3 ready shard list missing");
    require(memory.streams.stream3_ready_count != nullptr, "stream3 ready count missing");
    require(memory.streams.stream3_partition_key_a != nullptr, "stream3 partition key a missing");
    require(memory.streams.stream3_partition_key_b != nullptr, "stream3 partition key b missing");
    require(memory.streams.stream3_partition_val_a != nullptr, "stream3 partition value a missing");
    require(memory.streams.stream3_partition_val_b != nullptr, "stream3 partition value b missing");
    require(memory.streams.stream3_partition_unique_shard != nullptr, "stream3 partition unique shard missing");
    require(memory.streams.stream3_partition_unique_counts != nullptr, "stream3 partition unique counts missing");
    require(memory.streams.stream3_partition_unique_count != nullptr, "stream3 partition unique count missing");
    require(addr(memory.streams.stream3_partition_val_a) % alignof(CandidateMeta) == 0, "stream3 partition value alignment failed");
    require(memory.streams.stream3_cub_temp != nullptr, "stream3 CUB fixed temp storage missing");
    require(memory.streams.stream3_cub_temp_bytes > 0, "stream3 CUB fixed temp storage bytes missing");
    require(memory.streams.local_pending_buffer != nullptr, "stream3 local pending buffer missing");
    require(memory.streams.local_pending_count != nullptr, "stream3 local pending count missing");
    require(memory.streams.remote_send_buffer != nullptr, "stream3 remote send buffer missing");
    require(memory.streams.remote_recv_buffer != nullptr, "stream3 remote recv buffer missing");
    require(memory.streams.send_count != nullptr, "stream3 send count missing");
    require(memory.streams.send_offset != nullptr, "stream3 send offset missing");
    require(memory.streams.recv_count != nullptr, "stream3 recv count missing");
    require(memory.streams.recv_offset != nullptr, "stream3 recv offset missing");
    require(memory.streams.global_spill_buffer_a != nullptr, "global spill buffer a missing");
    require(memory.streams.global_spill_buffer_b != nullptr, "global spill buffer b missing");
    require(memory.streams.global_spill_count != nullptr, "global spill count missing");
    require(memory.streams.global_spill_active_index != nullptr, "global spill active index missing");
    require(memory.streams.shard_score_hist_a != nullptr, "shard score histogram a missing");
    require(memory.streams.shard_score_hist_b != nullptr, "shard score histogram b missing");
    require(memory.streams.shard_score_hist_active_index != nullptr, "shard score histogram active index missing");
    require(memory.streams.threshold_hist_active_snapshot != nullptr, "threshold histogram active snapshot missing");
    require(memory.streams.current_threshold != nullptr, "current threshold buffer missing");
    require(memory.streams.threshold_initialized != nullptr, "threshold initialized flag missing");
    require(memory.streams.current_threshold_active_index != nullptr, "current threshold active index missing");
    require(memory.streams.threshold_request_local != nullptr, "threshold local request missing");
    require(memory.streams.threshold_request_global != nullptr, "threshold global request missing");
    const auto require_stream_extent = [&](const void* pointer, std::size_t bytes) {
        const auto offset = addr(pointer) - addr(memory.scratch_pool);
        require(addr(pointer) >= addr(memory.scratch_pool), "stream pointer before scratch pool");
        require(offset <= plan.layout_phase1_streams_bytes &&
                bytes <= plan.layout_phase1_streams_bytes - offset,
                "threshold metadata exceeds planned streams extent");
        require(offset <= memory.scratch_pool_bytes && bytes <= memory.scratch_pool_bytes - offset,
                "threshold metadata exceeds allocated scratch extent");
    };
    require_stream_extent(memory.streams.current_threshold, 2 * sizeof(std::uint32_t));
    require_stream_extent(memory.streams.threshold_initialized, 2 * sizeof(std::uint32_t));
    require_stream_extent(memory.streams.current_threshold_active_index, sizeof(std::uint32_t));
    require_stream_extent(memory.streams.threshold_request_local, sizeof(std::uint32_t));
    require_stream_extent(memory.streams.threshold_request_global, sizeof(std::uint32_t));
    require(addr(memory.streams.survivor_shard) % alignof(CandidateMeta) == 0, "candidate alignment failed");
    require(addr(memory.streams.stream4_key_a) % alignof(Hash128) == 0, "stream4 sort key alignment failed");
    require(addr(memory.streams.stream4_val_a) % alignof(CandidateMeta) == 0, "stream4 sort value alignment failed");
    require(memory.streams.stream4_key_b != nullptr, "stream4 reduce key missing");
    require(memory.streams.stream4_val_b != nullptr, "stream4 reduce value missing");
    require(memory.streams.stream4_score_key_a != nullptr, "stream4 score histogram key a missing");
    require(memory.streams.stream4_score_key_b != nullptr, "stream4 score histogram key b missing");
    require(memory.streams.stream4_score_count_a != nullptr, "stream4 score histogram count a missing");
    require(memory.streams.stream4_score_count_b != nullptr, "stream4 score histogram count b missing");
    require(memory.streams.stream4_keep_flags != nullptr, "stream4 keep flags missing");
    require(memory.streams.stream4_block_counts != nullptr, "stream4 block counts missing");
    require(memory.streams.stream4_block_offsets != nullptr, "stream4 block offsets missing");
    require(memory.streams.stream4_count != nullptr, "stream4 scratch count missing");
    require(memory.streams.stream4_cub_temp != nullptr, "stream4 CUB fixed temp storage missing");
    require(memory.streams.stream4_cub_temp_bytes > 0, "stream4 CUB fixed temp storage bytes missing");
    require(memory.final.final_candidate_buffer != nullptr, "final candidate buffer missing");
    require(memory.final.final_candidate_count != nullptr, "final candidate count missing");
    require(memory.final.final_keep_flags != nullptr, "final keep flags missing");
    require(memory.final.final_block_counts != nullptr, "final block counts missing");
    require(memory.final.final_block_offsets != nullptr, "final block offsets missing");
    require(memory.final.final_request_buffer != nullptr, "single rank final request buffer missing");
    require(addr(memory.final.final_request_buffer) % alignof(FinalRequest) == 0, "final request alignment failed");
    require(memory.final.final_request_count != nullptr, "final request count missing");
    require(memory.final.final_validation_error != nullptr, "final validation error storage missing");
    require(
        addr(memory.final.next_frontier_states_tmp) == addr(memory.final.final_keep_flags),
        "single rank phase2 and phase3 temp layouts must overlay after common final outputs");
    require_final_layout_preserves_persistent_stream_storage(plan, memory);
    require(
        addr(memory.final.final_validation_error) % alignof(FinalRequestValidationError) == 0,
        "final validation error alignment failed");
    BEAM_CUDA_CHECK(cudaMemset(memory.allocation, 0, memory.allocation_bytes));
    BEAM_CUDA_CHECK(cudaDeviceSynchronize());
    free_static_device_memory(memory);
    require(memory.allocation == nullptr, "free must reset memory struct");

    RuntimeConfig multi_config = config;
    multi_config.world_size = 2;
    multi_config.local_rank = 0;
    multi_config.user_global_beam_width = 512;
    const StaticMemoryPlan multi_plan = make_static_memory_plan(multi_config);
    require(multi_plan.final_materialize_slot_count == 3, "final materialize must use 3 slots");
    require(multi_plan.final_materialize_chunk_capacity > 0, "final materialize chunk capacity missing");
    require(
        multi_plan.final_materialize_exchange_capacity ==
            multi_plan.final_materialize_chunk_capacity * multi_config.world_size,
        "final materialize exchange capacity mismatch");
    require(
        multi_plan.final_selected_candidate_capacity ==
            std::min<std::uint64_t>(multi_plan.derived.global_beam_width_effective, multi_plan.survivor_count),
        "final selected candidate capacity must be min(global beam, survivors)");
    require(multi_plan.final_materialize_cub_temp_bytes > 0, "final materialize CUB temp missing");

    StaticDeviceMemory multi_memory;
    allocate_static_device_memory(multi_plan, multi_memory);
    require_cub_scratch_initialized(multi_plan, multi_memory);
    require(
        addr(multi_memory.final.final_candidate_buffer) == addr(multi_memory.final.final_keep_flags),
        "multi rank phase2 and phase3 temp layouts must overlay after selected buffer");
    require_final_layout_preserves_persistent_stream_storage(multi_plan, multi_memory);
    require(multi_memory.final.final_selected_buffer != nullptr, "layout3 selected buffer missing");
    require(multi_memory.final.final_request_buffer == nullptr, "multi-rank full final request buffer must be omitted");
    require(multi_memory.final.final_response_buffer == nullptr, "multi-rank full final response buffer must be omitted");
    require(multi_memory.final.final_validation_error != nullptr, "layout3 validation error storage missing");
    require(multi_memory.final.final_mat_key_a != nullptr, "layout3 key a missing");
    require(multi_memory.final.final_mat_key_b != nullptr, "layout3 key b missing");
    require(multi_memory.final.final_mat_request_a != nullptr, "layout3 request a missing");
    require(multi_memory.final.final_mat_request_b != nullptr, "layout3 request b missing");
    require(multi_memory.final.final_mat_request_recv != nullptr, "layout3 request recv missing");
    require(multi_memory.final.final_mat_response_send != nullptr, "layout3 response send missing");
    require(multi_memory.final.final_mat_response_recv != nullptr, "layout3 response recv missing");
    require(multi_memory.final.final_mat_history_send != nullptr, "layout3 history send missing");
    require(multi_memory.final.final_mat_history_recv != nullptr, "layout3 history recv missing");
    require(multi_memory.final.final_mat_cub_temp != nullptr, "layout3 CUB temp missing");
    require(
        multi_memory.final.final_mat_cub_temp_bytes == multi_plan.final_materialize_cub_temp_bytes,
        "layout3 CUB temp size mismatch");
    require(
        addr(multi_memory.final.final_selected_buffer) % alignof(CandidateMeta) == 0,
        "layout3 selected buffer alignment failed");
    require(
        addr(multi_memory.final.final_validation_error) % alignof(FinalRequestValidationError) == 0,
        "layout3 validation error alignment failed");
    require(addr(multi_memory.final.final_mat_key_a) % alignof(std::uint32_t) == 0, "layout3 key a alignment failed");
    require(addr(multi_memory.final.final_mat_key_b) % alignof(std::uint32_t) == 0, "layout3 key b alignment failed");
    require(addr(multi_memory.final.final_mat_request_a) % alignof(FinalRequest) == 0, "layout3 request a alignment failed");
    require(addr(multi_memory.final.final_mat_request_b) % alignof(FinalRequest) == 0, "layout3 request b alignment failed");
    require(
        addr(multi_memory.final.final_mat_request_recv) % alignof(FinalRequest) == 0,
        "layout3 request recv alignment failed");
    require(
        addr(multi_memory.final.final_mat_response_send) % alignof(CandidateMeta) == 0,
        "layout3 response send alignment failed");
    require(
        addr(multi_memory.final.final_mat_response_recv) % alignof(CandidateMeta) == 0,
        "layout3 response recv alignment failed");
    require(
        addr(multi_memory.final.final_mat_history_send) % alignof(FinalHistoryRecord) == 0,
        "layout3 history send alignment failed");
    require(
        addr(multi_memory.final.final_mat_history_recv) % alignof(FinalHistoryRecord) == 0,
        "layout3 history recv alignment failed");
    require(addr(multi_memory.final.final_mat_cub_temp) % 256 == 0, "layout3 CUB temp alignment failed");
    BEAM_CUDA_CHECK(cudaMemset(multi_memory.allocation, 0, multi_memory.allocation_bytes));
    BEAM_CUDA_CHECK(cudaDeviceSynchronize());
    free_static_device_memory(multi_memory);
    require(multi_memory.allocation == nullptr, "free must reset multi-rank memory struct");
    require_packed_receiver(config);

    report << "- pre_start_single_allocation=pass\n";
    report << "- current_frontier_outside_scratch=pass\n";
    report << "- solved_buffers_outside_scratch=pass\n";
    report << "- current_depth_outside_scratch=pass\n";
    report << "- streams_final_overlay=pass\n";
    report << "- alignment=pass\n";
    report << "- stream4_active_sort_slots_scratch=pass\n";
    report << "- stream4_cub_fixed_temp=pass\n";
    report << "- stream3_scan_scratch=pass\n";
    report << "- stream3_cub_fixed_temp=pass\n";
    report << "- stream3_split_buffers=pass\n";
    report << "- global_spill_pingpong=pass\n";
    report << "- threshold_initialized=pass\n";
    report << "- threshold_fixed_shard_histogram=pass\n";
    report << "- stream4_score_histogram_scratch=pass\n";
    report << "- final_candidate_buffers=pass\n";
    report << "- final_filter_scan_scratch=pass\n";
    report << "- final_layout_preserves_persistent_stream_storage=pass\n";
    report << "- final_validation_error_static_storage=pass\n";
    report << "- final_materialize_layout3_slots=pass\n";
    report << "- final_materialize_layout3_alignment=pass\n";
    report << "\nstatus=pass\n";
    std::cout << "static_memory_cuda_tests=pass\n";
    return 0;
}
