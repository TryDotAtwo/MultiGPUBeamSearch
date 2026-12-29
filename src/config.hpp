#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

namespace beam {

inline constexpr std::size_t STATE_LEN = BEAM_STATE_LOGICAL_BYTES;
inline constexpr std::size_t STATE_STORAGE_LEN = BEAM_STATE_PHYSICAL_BYTES;
inline constexpr std::size_t STATE_ALIGNMENT = BEAM_STATE_ALIGNMENT;
// Larger permutation puzzles include sticker IDs 128..149 (Cube555).
// Keep the historical alphabet/table footprint for <=128-position builds.
inline constexpr std::size_t STATE_VALUE_PAD = STATE_LEN > 128 ? 256 : 128;
inline constexpr std::size_t MOVE_COUNT = BEAM_MOVE_COUNT;
// Each solved-record gather sends one packet and receives one per rank.
inline constexpr std::size_t SOLVE_GATHER_WORDS_PER_RECORD = 8;
// Packets live alongside one query and one response while tracing a path.
inline constexpr std::uint32_t SOLUTION_PACKET_WORDS = 8;
inline constexpr std::uint32_t SOLUTION_QUERY_WORDS = 4;
inline constexpr std::uint32_t SOLUTION_RESPONSE_WORDS = 2;
constexpr std::size_t solution_sync_bytes(std::uint32_t world) {
    return world > 1U ? (std::size_t(world) + 1U) * SOLUTION_PACKET_WORDS * sizeof(std::uint64_t) : 0;
}
constexpr std::size_t solution_scratch_bytes(std::uint32_t world) {
    if (world <= 1U) return 0;
    const auto trace = solution_sync_bytes(world)
        + (SOLUTION_QUERY_WORDS + SOLUTION_RESPONSE_WORDS) * sizeof(std::uint64_t);
    const auto gather = (std::size_t(world) + 1U) * SOLVE_GATHER_WORDS_PER_RECORD * sizeof(std::uint64_t);
    return trace > gather ? trace : gather;
}
inline constexpr std::size_t SOLVE_GATHER_MAX_RECORDS = 65'536;
inline constexpr std::size_t FINAL_RESPONSE_TARGET_LOCAL_IDX_OFFSET = STATE_LEN;
static_assert(STATE_LEN > 0);
static_assert(MOVE_COUNT > 0);
static_assert(MOVE_COUNT <= 255);
static_assert(STATE_STORAGE_LEN >= STATE_LEN);
static_assert(STATE_ALIGNMENT == 16 || STATE_ALIGNMENT == 32 || STATE_ALIGNMENT == 64);
static_assert(STATE_STORAGE_LEN % STATE_ALIGNMENT == 0);
static_assert(STATE_STORAGE_LEN >= STATE_LEN + sizeof(std::uint32_t), "FinalResponse requires 4 padding bytes");
static_assert(STATE_VALUE_PAD <= 256);
inline constexpr std::uint32_t STREAM1_SINGLE_SCORE_OUTPUT_DIM = 1;
inline constexpr std::uint32_t STREAM1_BACKEND_MLP = 0;
inline constexpr std::uint32_t STREAM1_BACKEND_PIECE_TRANSFORMER = 1;
inline constexpr std::uint32_t STREAM1_DTYPE_FP16 = 0;
inline constexpr std::uint32_t STREAM1_DTYPE_BF16 = 1;
inline constexpr std::uint32_t STREAM1_NORM_NONE = 0;
inline constexpr std::uint32_t STREAM1_NORM_LAYERNORM = 1;
inline constexpr std::uint32_t STREAM1_ACTIVATION_SILU = 0;
inline constexpr std::uint32_t STREAM1_ACTIVATION_RELU = 1;
inline constexpr float STREAM1_SINGLE_OUTPUT_SCORE_OFFSET = 3.0f;

inline constexpr float SCORE_MAX_Q = 300.0f;
inline constexpr std::uint32_t SCORE_SCALE = 1024;
inline constexpr std::uint32_t SCORE_MAX_KEY = static_cast<std::uint32_t>(SCORE_MAX_Q) * SCORE_SCALE;
inline constexpr std::uint32_t SCORE_BIN_COUNT = SCORE_MAX_KEY + 1;
inline constexpr std::uint32_t GOAL_SCORE_KEY = 0;
inline constexpr std::uint32_t UINT32_THRESHOLD_MAX = std::numeric_limits<std::uint32_t>::max();

struct Stream1ModelConfig {
    std::uint32_t backend = STREAM1_BACKEND_MLP;
    std::uint32_t state_len = static_cast<std::uint32_t>(STATE_LEN);
    std::uint32_t num_classes = static_cast<std::uint32_t>(STATE_LEN);
    std::uint32_t hidden1 = 1536;
    std::uint32_t hidden2 = 512;
    std::uint32_t residual_count = 2;
    std::uint32_t output_dim = static_cast<std::uint32_t>(MOVE_COUNT);
    std::uint32_t dtype = STREAM1_DTYPE_FP16;
    std::uint32_t normalization = STREAM1_NORM_NONE;
    std::uint32_t num_pieces = 0;
    std::uint32_t max_piece_size = 0;
    std::uint32_t seq_len = 0;
    std::uint32_t d_model = 0;
    std::uint32_t nhead = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t transformer_layers = 0;
    std::uint32_t ff_dim = 0;
    std::uint32_t activation = STREAM1_ACTIVATION_SILU;
};

struct RuntimeConfig {
    std::uint32_t b_micro = 256;
    std::uint32_t inference_parallelism = 1;
    std::uint32_t stream3_batch_candidates = 256 * static_cast<std::uint32_t>(MOVE_COUNT);
    std::uint32_t stream4_batch_candidates = 65536;
    std::uint32_t stream4_trigger_candidates = 65536;
    std::uint32_t stream4_batch_alignment = 1024;
    std::uint32_t stream4_active_sort_slots = 1;
    std::uint32_t ring_count = 4;
    std::uint32_t world_size = 1;
    std::uint32_t local_rank = 0;
    std::uint32_t shard_count = 64;
    std::uint32_t shard_buffer_count = 2;
    std::uint32_t shard_capacity_candidates = 131072;
    std::uint32_t shard_capacity_scale_ppm = 1'000'000;
    std::uint32_t global_spill_capacity = 1 << 20;
    std::uint32_t global_spill_scale_ppm = 2'000'000;
    // One full incoming batch. Extra receiver storage can only help
    // when the partition workspace can accept more than one batch.
    std::uint32_t stream5_recv_capacity_scale_ppm = 1'000'000;
    bool stream3_owner_tiled = false;
    bool stream5_shared_slot = false;
    bool stream5_compact_wire = false;
    std::uint32_t final_materialize_chunk_candidates = 0;
    std::uint32_t final_materialize_exchange_scale_ppm = 2'000'000;
    bool single_frontier = false;
    bool reuse_retired_survivors = true;
    std::uint64_t user_global_beam_width = 1'000'000;
    std::uint32_t global_threshold_update_period_shards = shard_count * shard_buffer_count;
    // Each invertible move has at most one preimage of the exact goal
    // in a unique frontier. Larger goal sets use post-drain pages.
    std::uint32_t solved_result_capacity = static_cast<std::uint32_t>(MOVE_COUNT);
    std::uint64_t solve_bucket_gather_scratch_bytes = 0;
    // Opt in only when the final consumer can take compact history.
    bool compact_history_storage = false;
    // Multi-rank donor packing additionally requires a negotiated direct wire.
    bool compact_final_selection = false;
    // Negotiated by the caller. All selected words already have the
    // exact layout consumed by ordinal history on this rank.
    bool direct_ordinal = false;
    bool automatic_ordinal_packets = false;
};

struct FinalMaterializeExtent {
    std::uint64_t chunk;
    std::uint64_t exchange;
};

// Both admission and arena sizing use the actual per-rank quota and the
// caller's scale. The default world * batch can exceed even uint32.
constexpr FinalMaterializeExtent final_materialize_extent(
    const RuntimeConfig& c, std::uint64_t frontier) {
    const auto requested = c.final_materialize_chunk_candidates
        ? c.final_materialize_chunk_candidates : c.stream3_batch_candidates;
    const std::uint64_t bounded = frontier < requested ? frontier : requested;
    const auto chunk = bounded ? bounded : 1ULL;
    const auto scaled = (chunk * c.final_materialize_exchange_scale_ppm + 999'999ULL) / 1'000'000ULL;
    return {chunk, scaled < chunk ? chunk : scaled};
}

constexpr bool uses_final_request_sort(const RuntimeConfig& c) {
    return c.world_size > 1U && !c.direct_ordinal;
}

constexpr bool final_request_sort_fits(const RuntimeConfig& c, std::uint64_t frontier) {
    return !uses_final_request_sort(c) ||
        final_materialize_extent(c, frontier).exchange <= std::numeric_limits<int>::max();
}

// All ranks agree on L in the startup protocol. Every peer sends at
// most L rows. One wave is additionally limited by partition scratch
// and the posted receive slot, even if that slot is overprovisioned.
constexpr std::uint64_t owner_receive_credit(const RuntimeConfig& c, std::uint64_t slot) {
    if (c.world_size <= 1U) return 0;
    const std::uint64_t local = c.stream3_batch_candidates;
    const auto peers = local * (c.world_size - 1U);
    const auto scratch = local > c.global_spill_capacity ? local : c.global_spill_capacity;
    const auto writable = scratch < slot ? scratch : slot;
    return writable < peers ? writable : peers;
}

// S3 chooses the first bank with room for each append. With two free
// banks a local write can use either, so reserve the remote credit in
// both unless a single bank can accept the two appends together.
constexpr bool owner_writes_fit(std::uint64_t largest, std::uint64_t second,
                                std::uint64_t local, std::uint64_t remote) {
    return largest >= local && (largest - local >= remote || second >= remote);
}

struct DerivedConfig {
    std::uint32_t ring_slot_count = 0;
    std::uint64_t beam_width_alignment = 0;
    std::uint64_t global_beam_width_effective = 0;
};

bool stream1_uses_child_rows(const Stream1ModelConfig& model);
std::uint32_t stream1_rows_per_parent(const Stream1ModelConfig& model);
std::uint32_t stream1_parent_batch_from_row_budget(std::uint32_t row_budget, const Stream1ModelConfig& model);
std::uint64_t stream1_inference_rows(std::uint32_t parent_batch, const Stream1ModelConfig& model);
std::uint64_t round_up(std::uint64_t value, std::uint64_t alignment);
DerivedConfig derive_config(const RuntimeConfig& config);
std::uint64_t logical_rank_frontier(std::uint64_t width, std::uint32_t world, std::uint32_t rank);
// One producer ring and one held by the downstream owner exchange suffice
// to expose overlap. A deeper measured queue can absorb arrival jitter.
inline constexpr std::uint32_t overlap_ring_count = 2;
std::uint32_t useful_ring_count(const RuntimeConfig& config, std::uint32_t staging_slots,
                                std::uint32_t requested_depth = overlap_ring_count);

// The mark kernel has one element per thread and one shared flag per lane.
inline constexpr std::uint32_t stream4_mark_threads = 256;
struct Stream4Residency {
    std::uint64_t blocks_per_wave = 0;   // smallest resident mark grid
    std::uint64_t concurrent_blocks = 0; // widest concurrency-capable rank
};
std::uint32_t covering_sort_slots(std::uint32_t shards, std::uint32_t capacity,
                                  const Stream4Residency& resident);
std::uint32_t q_to_score_key(float q);

} // namespace beam
