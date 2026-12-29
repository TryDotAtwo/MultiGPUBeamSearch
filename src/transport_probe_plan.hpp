#pragma once

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace beam::component_probe {

// A synthetic uniform translation of a packet of q gross candidates.
// Each complete group of W contains one local candidate. Assign the tail
// to successive peers before self. This yields the largest possible
// remote volume among balanced splits. No fractional packets or padding.
struct PeerPlan {
    std::vector<std::uint32_t> send, recv, send_offsets, recv_offsets;

    PeerPlan(std::uint32_t q, std::uint32_t rank, std::uint32_t world)
        : send(world), recv(world), send_offsets(world + 1U), recv_offsets(world + 1U) {
        if (!q || rank >= world) throw std::invalid_argument("empty transport probe");
        const auto count = [=](std::uint32_t from, std::uint32_t to) {
            const auto distance = (to + world - from) % world;
            return distance ? q / world + (distance <= q % world) : 0U;
        };
        for (std::uint32_t peer = 0; peer < world; ++peer) {
            send[peer] = count(rank, peer);
            recv[peer] = count(peer, rank);
            send_offsets[peer+1] = send_offsets[peer] + send[peer];
            recv_offsets[peer+1] = recv_offsets[peer] + recv[peer];
        }
    }
};

}  // namespace beam::component_probe
