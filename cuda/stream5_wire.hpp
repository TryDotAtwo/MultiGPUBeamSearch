#pragma once

#include "types.hpp"

namespace beam {

// Source and owner are the sender and receiver of this NCCL segment.
// Native score keys use 19 bits, moves 8, and local frontier indices at most 32.
struct Stream5WireCandidate {
    std::uint64_t hash_lo;
    std::uint64_t hash_hi;
    std::uint64_t parent_move_score;
};

inline constexpr unsigned STREAM5_SCORE_BITS = 19;
inline constexpr unsigned STREAM5_PARENT_SHIFT = STREAM5_SCORE_BITS + 8;
inline constexpr std::uint64_t STREAM5_SCORE_MASK = (1ULL << STREAM5_SCORE_BITS) - 1;
static_assert(SCORE_MAX_KEY <= STREAM5_SCORE_MASK);
static_assert(STREAM5_PARENT_SHIFT + 32 <= 64);
static_assert(sizeof(Stream5WireCandidate) == 3 * sizeof(std::uint64_t));

#ifdef __CUDACC__
__host__ __device__
#endif
inline Stream5WireCandidate pack_stream5_wire(CandidateMeta candidate) {
    return {candidate.hash.lo, candidate.hash.hi,
        (candidate.parent_idx << STREAM5_PARENT_SHIFT) |
        (static_cast<std::uint64_t>(candidate.route_packed & 0xffU) << STREAM5_SCORE_BITS) |
        candidate.score_key};
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline CandidateMeta unpack_stream5_wire(Stream5WireCandidate candidate,
                                       std::uint32_t sender, std::uint32_t owner) {
    const auto tail = candidate.parent_move_score;
    return {{candidate.hash_lo, candidate.hash_hi}, tail >> STREAM5_PARENT_SHIFT,
        static_cast<std::uint32_t>(tail & STREAM5_SCORE_MASK),
        (sender << 16U) | (owner << 8U) |
        static_cast<std::uint32_t>((tail >> STREAM5_SCORE_BITS) & 0xffU)};
}

} // namespace beam
