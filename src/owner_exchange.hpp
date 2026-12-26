#pragma once

#include "distributed_rank.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>

namespace beam {

// Row-major AllGather: [source, destination] is a CandidateMeta count.
// Local entries never travel, so [d, d] carries d's receive capacity instead.
// Each destination slices its source-ordered input into capacity-sized waves.
// Only the local row and column need to survive the scan of the matrix.
class OwnerExchangePlan {
public:
    OwnerExchangePlan(const std::uint32_t* matrix, std::uint32_t world_size,
                      std::uint32_t local_rank, std::uint64_t send_capacity)
        : world_(world_size), rank_(local_rank) {
        if (!matrix || world_ > distributed::max_world_size || rank_ >= world_)
            throw std::invalid_argument("invalid owner exchange matrix or rank");

        std::array<std::uint64_t, distributed::max_world_size> received{};
        for (std::uint32_t src = 0; src < world_; ++src) {
            std::uint64_t sent = 0;
            for (std::uint32_t dst = 0; dst < world_; ++dst) {
                const auto count = matrix[src * world_ + dst];
                if (src == dst) {
                    if (!count) throw std::invalid_argument("zero owner receive capacity");
                    peers_[dst].capacity = count;
                    continue;
                }
                if (src == rank_) {
                    peers_[dst].send_base = static_cast<std::uint32_t>(sent);
                    peers_[dst].outgoing = {received[dst], count};
                }
                if (dst == rank_) peers_[src].incoming = {received[dst], count};
                received[dst] += count;
                sent += count;
                if (sent > UINT32_MAX) throw std::overflow_error("owner send offsets exceed uint32");
            }
            if (src == rank_) {
                if (sent > send_capacity) throw std::overflow_error("owner send exceeds capacity");
                send_total_ = static_cast<std::uint32_t>(sent);
            }
        }
        recv_total_ = received[rank_];
        for (std::uint32_t dst = 0; dst < world_; ++dst) {
            auto& peer = peers_[dst];
            peer.waves = (received[dst] + peer.capacity - 1) / peer.capacity;
            waves_ = std::max(waves_, peer.waves);
        }
    }

    std::uint64_t wave_count() const { return waves_; }
    std::uint64_t recv_total() const { return recv_total_; }

    // Counts have W entries, offsets W+1. Sends reference the original packed
    // row, while receives fill a contiguous prefix of the reused receive slab.
    // Even an idle rank participates in every globally scheduled wave.
    std::uint32_t wave(std::uint64_t index,
                       std::uint32_t* send_count, std::uint32_t* send_offset,
                       std::uint32_t* recv_count, std::uint32_t* recv_offset) const {
        if (index >= waves_) throw std::out_of_range("owner exchange wave index");
        if (!send_count || !send_offset || !recv_count || !recv_offset)
            throw std::invalid_argument("missing owner exchange wave arrays");
        std::uint32_t received = 0;
        for (std::uint32_t p = 0; p < world_; ++p) {
            const auto& peer = peers_[p];
            const auto send = slice(peer.outgoing, peer, index);
            send_count[p] = send.count;
            send_offset[p] = send.count ? peer.send_base + send.skip : 0;
            recv_offset[p] = received;
            recv_count[p] = slice(peer.incoming, peers_[rank_], index).count;
            received += recv_count[p];
        }
        send_offset[world_] = send_total_;
        recv_offset[world_] = received;
        return received;
    }

private:
    struct Segment {
        std::uint64_t begin;
        std::uint32_t count;
    };
    struct Peer {
        Segment outgoing, incoming;
        std::uint64_t waves;
        std::uint32_t capacity, send_base;
    };
    struct Slice {
        std::uint32_t skip, count;
    };

    static Slice slice(Segment segment, const Peer& destination, std::uint64_t index) {
        // A very late wave for a small receiver could overflow index * capacity
        // for an already finished large receiver. Check activity first.
        if (index >= destination.waves || !segment.count) return {};
        const auto base = index * destination.capacity;
        const auto lo = std::max(base, segment.begin);
        const auto hi = std::min(base + destination.capacity, segment.begin + segment.count);
        if (lo >= hi) return {};
        return {static_cast<std::uint32_t>(lo - segment.begin), static_cast<std::uint32_t>(hi - lo)};
    }

    std::uint32_t world_, rank_, send_total_ = 0;
    std::uint64_t recv_total_ = 0, waves_ = 0;
    std::array<Peer, distributed::max_world_size> peers_{};
};

} // namespace beam
