#pragma once

#include "types.hpp"

#include <cstdint>
#include <vector>

namespace beam {

inline constexpr std::uint32_t SOLVED_NEIGHBORHOOD_BUCKET_SIZE = 4;
inline constexpr std::uint32_t STREAM2_SUFFIX_BACKEND_BASE_GENERATORS = 1;
inline constexpr std::uint32_t STREAM2_SUFFIX_BACKEND_COMPOSED_PERMUTATIONS = 2;

struct SolvedNeighborhoodDeviceTable {
    const std::uint32_t* fingerprint_slots = nullptr;
    const Hash128* hash_slots = nullptr;
    std::uint32_t bucket_mask = 0;
    std::uint32_t enabled = 0;
};

struct Stream2SuffixDeviceTable {
    const std::uint64_t* packed_moves = nullptr;
    const std::uint8_t* lengths = nullptr;
    const std::uint8_t* composed_permutations = nullptr;
    std::uint32_t suffix_count = 0;
    std::uint32_t backend = 0;
    std::uint32_t enabled = 0;
};

// Column m contains exactly the entries changed by generator m. Row
// zero stores lengths. Reading the same ordinal of successive moves is
// contiguous, including when a move set spans more than one warp.
inline std::vector<std::uint32_t> stream2_changes(const std::uint8_t* generators) {
    std::vector<std::uint32_t> result(MOVE_COUNT);
    for (std::size_t move = 0; move < MOVE_COUNT; ++move) {
        for (std::size_t p = 0; p < STATE_STORAGE_LEN; ++p) {
            const auto src = generators[move * STATE_STORAGE_LEN + p];
            if (src == p) continue;
            const auto pos = ++result[move];
            if (result.size() <= pos * MOVE_COUNT) result.resize((pos + 1U) * MOVE_COUNT);
            result[pos * MOVE_COUNT + move] = (static_cast<std::uint32_t>(p) << 8) | src;
        }
    }
    return result;
}

struct Stream2SolvedBuffers {
    std::uint32_t* solved_flag = nullptr;
    std::uint32_t* stop_flag = nullptr;
    std::uint32_t* solved_count = nullptr;
    std::uint32_t* solved_overflow = nullptr;
    CandidateMeta* solved_meta_list = nullptr;
    std::uint32_t* solved_depth_list = nullptr;
    std::uint32_t solved_result_capacity = 0;
    const std::uint32_t* current_depth = nullptr;
    SolvedNeighborhoodDeviceTable solved_neighborhood;
    Stream2SuffixDeviceTable stream2_suffix;
    std::uint32_t* solved_suffix_list = nullptr;
    std::uint32_t stop_on_found = 1;
    const std::uint32_t* changes = nullptr;
    Hash128 central_hash{};
};

void stream2_hash_goal_cuda(
    const State128* current_frontier_states,
    const std::uint64_t* parent_base,
    const std::uint32_t* count,
    const std::uint8_t* generators,
    const State128* central_state,
    const Hash128* zobrist,
    Hash128* hash_ring,
    std::uint32_t ring,
    std::uint32_t ring_slot,
    std::uint32_t b_micro,
    std::uint32_t depth,
    std::uint32_t local_rank,
    Stream2SolvedBuffers solved,
    cudaStream_t stream,
    const std::uint32_t* frontier_logical_to_physical = nullptr);

void stream2_hash_goal_graph_job_cuda(
    const State128* current_frontier_states,
    const std::uint64_t* parent_base,
    const std::uint32_t* count,
    const std::uint32_t* graph_job_index,
    const std::uint8_t* generators,
    const State128* central_state,
    const Hash128* zobrist,
    Hash128* hash_ring,
    std::uint32_t b_micro,
    std::uint32_t depth,
    std::uint32_t local_rank,
    Stream2SolvedBuffers solved,
    cudaStream_t stream,
    const std::uint32_t* frontier_logical_to_physical = nullptr);

} // namespace beam
