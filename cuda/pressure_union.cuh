#pragma once
#include "stream4_merge.cuh"
#include <cub/block/block_scan.cuh>

// Included only by stream4.cu. A pressure rebuild runs after every writer
// has drained. The next ordinary Stream4 job may reuse all of this scratch.
namespace beam::pressure_union {
constexpr unsigned threads = 256;
using Scan = cub::BlockScan<std::uint64_t, threads>;

// High word counts strictly better keys, low word counts boundary ties.
// The existing pair limit guarantees 2 * capacity <= INT_MAX. Therefore
// even a completely uniform key cannot carry from one field into the other.
__device__ inline std::uint64_t contribution(std::uint32_t score, std::uint32_t threshold) {
    if (score >= SCORE_BIN_COUNT || score > threshold) return 0;
    return score < threshold ? (1ULL << 32) : 1ULL;
}

__global__ void counts(std::uint64_t* local, const std::uint64_t* global,
                       std::uint32_t threshold) {
    if (blockIdx.x || threadIdx.x) return;
    const auto ties = threshold < SCORE_BIN_COUNT ? local[threshold] : 0ULL;
    std::uint64_t below = 0;
    for (unsigned i = 0; i < threshold && i < SCORE_BIN_COUNT; ++i) below += global[i];
    // This is the last use of the pressure histograms until the next rebuild.
    local[0] = below;
    local[1] = ties;
}

template<class Pick>
__global__ void merge(const CandidateMeta* rows, const std::uint32_t* clean,
                      CandidateMeta* first, CandidateMeta* second, std::uint64_t* prefix,
                      unsigned capacity, unsigned threshold, unsigned bound, Pick best) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned na = clean[0], nb = clean[1];
    if (na > capacity || nb > capacity || na + nb > bound) { asm("trap;"); return; }
    const auto* b = rows + capacity;
    CandidateMeta value{{0, 0}, 0, UINT32_MAX, 0};
    if (i < na + nb) {
        const detail::Stream4CandidateKeys left{rows}, right{b};
        const unsigned aidx = detail::stream4_merge_partition(left, na, right, nb, i);
        const unsigned bidx = i - aidx;
        // Each clean bank is individually unique and ordered by (hi, lo).
        // The A item wins the physical slot on a hash tie. Pick the original
        // reducer's payload there, even for pairs that straddle a CTA.
        if (aidx < na && (bidx == nb || !detail::stream4_hash_less(right(bidx), left(aidx)))) {
            value = rows[aidx];
            if (bidx < nb && value.hash == b[bidx].hash) value = best(value, b[bidx]);
        } else if (aidx == 0 || !(rows[aidx - 1].hash == b[bidx].hash)) {
            value = b[bidx];
        }
    }
    if (i < capacity) first[i] = value;
    else if (i < 2U * capacity) second[i - capacity] = value;

    __shared__ Scan::TempStorage temp;
    std::uint64_t before, total;
    Scan(temp).ExclusiveSum(contribution(value.score_key, threshold), before, total);
    if (threadIdx.x == 0) prefix[blockIdx.x] = total;
}

// The single CTA walks block counts in tiles. Carry the rank's remaining
// tie allowance between logical shards in their actual finalization order.
__global__ void offsets(std::uint64_t* prefix, unsigned blocks, std::uint64_t* remaining,
                        std::uint64_t* allowance, std::uint32_t* clean, unsigned capacity,
                        bool first_shard, std::uint64_t rank_ties) {
    __shared__ Scan::TempStorage temp;
    std::uint64_t carry = 0;
    for (unsigned tile = 0; tile < blocks; tile += threads) {
        const auto i = tile + threadIdx.x;
        const std::uint64_t value = i < blocks ? prefix[i] : 0ULL;
        std::uint64_t before, total;
        Scan(temp).ExclusiveSum(value, before, total);
        if (i < blocks) prefix[i] = carry + before;
        carry += total;
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const std::uint64_t equal = static_cast<unsigned>(carry);
        const std::uint64_t budget = first_shard ? rank_ties : *remaining;
        const std::uint64_t take = equal < budget ? equal : budget;
        *remaining = budget - take;
        *allowance = take;
        const auto n = static_cast<unsigned>((carry >> 32) + take);
        clean[0] = n < capacity ? n : capacity;
        clean[1] = n - clean[0];
    }
}

__global__ void scatter(const CandidateMeta* first, const CandidateMeta* second,
                        CandidateMeta* rows, const std::uint64_t* prefix,
                        const std::uint64_t* allowance, unsigned* histogram,
                        unsigned capacity, unsigned threshold) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    CandidateMeta value{{0, 0}, 0, UINT32_MAX, 0};
    if (i < capacity) value = first[i];
    else if (i < 2U * capacity) value = second[i - capacity];
    const auto delta = contribution(value.score_key, threshold);
    __shared__ Scan::TempStorage temp;
    std::uint64_t before;
    Scan(temp).ExclusiveSum(delta, before);
    if (!delta) return;
    before += prefix[blockIdx.x];
    const std::uint64_t equal = static_cast<unsigned>(before);
    const auto take = *allowance;
    if (delta == 1ULL && equal >= take) return;
    const auto out = (before >> 32) + (equal < take ? equal : take);
    rows[out] = value;
    // The inactive histogram is not observed until its next full rewrite.
    const auto bin = value.score_key + (out >= capacity ? SCORE_BIN_COUNT : 0U);
    const auto peers = __match_any_sync(__activemask(), bin);
    if ((threadIdx.x & 31) == __ffs(peers) - 1) atomicAdd(histogram + bin, __popc(peers));
}
} // namespace beam::pressure_union
