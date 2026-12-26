#pragma once

#include "types.hpp"

#include <cstdint>
#include <limits>

#if defined(__CUDACC__)
#define BEAM_WIRE_HD __host__ __device__
#else
#define BEAM_WIRE_HD
#endif

namespace beam::owner_wire {

// This layout exists only between owner scatter and receive partition fill.
// The local CandidateMeta ABI and all persistent representations stay intact.
// Hash128 is aligned to 16 bytes. Use two scalars here so consecutive records
// have an 8-byte aligned stride without forcing a 32-byte struct.
struct Record {
    std::uint64_t hash_lo, hash_hi;
    std::uint32_t parent, score_move;
};
static_assert(sizeof(Record) == 3 * sizeof(std::uint64_t));
static_assert(alignof(Record) <= alignof(std::uint64_t));
static_assert(sizeof(CandidateMeta) == 32 && alignof(CandidateMeta) == 32);

inline constexpr unsigned score_sentinel = 0x00ffffffU;
static_assert(SCORE_MAX_KEY < score_sentinel && MOVE_COUNT <= 255);
inline constexpr unsigned words = sizeof(Record) / sizeof(std::uint64_t);

BEAM_WIRE_HD inline bool fits(const CandidateMeta& c) {
    return c.parent_idx <= UINT32_MAX &&
           (c.score_key < score_sentinel || c.score_key == UINT32_MAX);
}

BEAM_WIRE_HD inline Record pack(const CandidateMeta& c) {
    // The native frontier capacity is checked against UINT32_MAX when the
    // arena is built. All production scores are bounded by SCORE_MAX_KEY.
    const auto score = c.score_key == UINT32_MAX ? score_sentinel : c.score_key;
    return {c.hash.lo, c.hash.hi, static_cast<std::uint32_t>(c.parent_idx),
            (score << 8U) | (c.route_packed & 255U)};
}

// Each NCCL receive interval belongs to a single sender. Prefixes can
// repeat (including the zero self interval) and restart on every wave.
// Find the first exclusive end strictly after i. The caller bounds i by
// offsets[world] and excludes self sends.
BEAM_WIRE_HD inline unsigned source(const std::uint32_t* offsets, unsigned i,
                                    unsigned world, unsigned owner) {
    if (world == 2) return owner ^ 1U;
    unsigned lo = 0, hi = world;
    while (lo < hi) {
        const unsigned m = lo + (hi - lo) / 2;
        if (offsets[m + 1U] <= i) lo = m + 1U;
        else hi = m;
    }
    return lo;
}

BEAM_WIRE_HD inline CandidateMeta unpack(Record r, unsigned sender, unsigned owner) {
    const auto score = r.score_move >> 8U;
    return {{r.hash_lo, r.hash_hi}, r.parent,
            score == score_sentinel ? UINT32_MAX : score,
            (sender << 16U) | (owner << 8U) | (r.score_move & 255U)};
}

} // namespace beam::owner_wire
#undef BEAM_WIRE_HD
