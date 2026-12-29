#pragma once

#include "distributed_rank.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace beam::ordinal {

// Rows are canonical destinations, columns are parent ranks. Both sides
// have a bounded packet. An edge count fits a local uint32 ordinal, but
// the combined requests at one parent rank need a wider accumulator.
using Counts = std::vector<std::uint32_t>;

struct Packet {
    Counts counts;
    Counts targets;
    Counts sources;
    explicit Packet(std::uint32_t n)
        : counts(static_cast<std::size_t>(n) * n), targets(n), sources(n) {}

    void clear() {
        std::fill(counts.begin(), counts.end(), 0U);
        std::fill(targets.begin(), targets.end(), 0U);
        std::fill(sources.begin(), sources.end(), 0U);
    }

    void add(std::uint32_t r, std::uint32_t s, std::uint32_t n) {
        counts[r * targets.size() + s] = n;
        targets[r] += n;
        sources[s] += n;
    }
};

class Schedule {
    std::uint32_t world_, limit_;
    Counts left_;
    Packet packet_;

public:
    Schedule(std::uint32_t world, std::uint32_t limit, const Counts& need)
        : world_(world), limit_(limit), left_(need),
          packet_(world <= distributed::max_world_size ? world : 0U) {
        if (!world || world > distributed::max_world_size || !limit ||
            need.size() != static_cast<std::size_t>(world) * world)
            throw std::invalid_argument("bad ordinal exchange dimensions");
        for (std::uint32_t r = 0; r < world; ++r) {
            std::uint64_t total = 0;
            for (std::uint32_t s = 0; s < world; ++s) total += need[r * world + s];
            if (total > UINT32_MAX) throw std::overflow_error("ordinal target capacity");
        }
    }

    const Packet& packet() const { return packet_; }
    const Counts& remaining() const { return left_; }

    // Allow for rounding on one incident edge per peer. On a narrower
    // transport a fractional round is itself split into cyclic matchings.
    std::uint32_t slack() const {
        return (limit_ < world_ ? 2U * world_ : world_) - 1U;
    }

    // F = capacity - unretired parents - written states.
    // D = pending arrivals, O = pending reads on this source.
    // Each live parent has at least one read left, so the total number
    // of extra reads E is bounded by sum(min(D,F)) over all ranks.
    // Process free destinations first while E could exceed the snapshot.
    bool credits(const Counts& free, std::uint32_t snapshot) {
        if (free.size() != world_ || snapshot < slack())
            throw std::invalid_argument("bad ordinal credit geometry");
        std::uint64_t available = 0;
        for (std::uint32_t r = 0; r < world_; ++r) {
            std::uint64_t pending = 0;
            for (std::uint32_t s = 0; s < world_; ++s) pending += left_[r * world_ + s];
            available += std::min<std::uint64_t>(free[r], pending);
        }
        if (available <= snapshot - slack()) return false;

        packet_.clear();
        // Fill independent matchings. Either a source saturates or every
        // receiver consumes its available credits up to the packet limit.
        for (std::uint32_t d = 0; d < world_; ++d) {
            for (std::uint32_t r = 0; r < world_; ++r) {
                const auto s = (r + d) % world_;
                auto& n = left_[r * world_ + s];
                const auto take = std::min({n, std::min(free[r], limit_) - packet_.targets[r],
                                            limit_ - packet_.sources[s]});
                packet_.add(r, s, take);
                n -= take;
            }
        }
        return true;
    }

    // The prefix at time p=t/rounds contains floor(p*M[r,s]) of each
    // edge. For every rank, arrivals minus reads are at most
    // max(0,D-O) + slack(). At most E reads fail to free a slot.
    // Since F >= max(0,D-O), all spill fits the snapshot, even on cycles.
    template<class Emit>
    void proportional(Emit&& emit) {
        std::uint64_t busiest = 0;
        std::uint32_t largest = 0;
        for (std::uint32_t r = 0; r < world_; ++r) {
            std::uint64_t row = 0, column = 0;
            for (std::uint32_t s = 0; s < world_; ++s) {
                row += left_[r * world_ + s];
                column += left_[s * world_ + r];
                largest = std::max(largest, left_[r * world_ + s]);
            }
            busiest = std::max({busiest, row, column});
        }
        if (!largest) return;
        // With at least W seats, the sum of per-edge ceilings exceeds
        // the average by less than W. At 'largest' rounds each edge
        // advances by at most one, even if column totals exceed uint32.
        std::uint64_t rounds = largest;
        if (limit_ >= world_) {
            const auto usable = limit_ - (world_ - 1U);
            rounds = std::min(rounds, (busiest + usable - 1U) / usable);
        }
        const auto width = std::min(world_, limit_);
        for (std::uint64_t t = 1; t <= rounds; ++t) {
            for (std::uint32_t start = 0; start < world_; start += width) {
                packet_.clear();
                bool active = false;
                for (auto d = start; d < std::min(world_, start + width); ++d) {
                    for (std::uint32_t r = 0; r < world_; ++r) {
                        const auto s = (r + d) % world_;
                        const auto m = left_[r * world_ + s];
                        const auto count = t * m / rounds - (t - 1U) * m / rounds;
                        if (!count) continue;
                        packet_.add(r, s, static_cast<std::uint32_t>(count));
                        active = true;
                    }
                }
                if (active) emit(packet_);
            }
        }
    }
};

} // namespace beam::ordinal
