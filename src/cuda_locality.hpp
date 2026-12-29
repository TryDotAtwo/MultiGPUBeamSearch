#pragma once

#include "distributed_rank.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <vector>

namespace beam::distributed::locality {

// A CUDA ordinal has process scope. Match whole device identities, then
// exchange only rank bits. Neither the ordinals nor a launcher's group
// numbers establish a physical-machine boundary.
using Device = std::array<std::uint64_t, 2>;
constexpr auto word_bits = std::numeric_limits<std::uint64_t>::digits;
using Visibility = std::array<std::uint64_t, (max_world_size + word_bits - 1) / word_bits>;

struct Peer {
    Device device;
    std::uint32_t local_size;
    std::uint32_t local_rank;
};

inline Visibility visible_peers(const std::vector<Peer>& peers,
                                const std::vector<Device>& devices) {
    Visibility mask{};
    if (peers.size() > max_world_size) return mask;
    for (std::size_t i = 0; i < peers.size(); ++i) {
        const auto& id = peers[i].device;
        if (id != Device{} && std::count(devices.begin(), devices.end(), id) == 1)
            mask[i / word_bits] |= std::uint64_t{1} << (i % word_bits);
    }
    return mask;
}

// Accept only a partition into complete, mutually visible cohorts with
// exactly one participant per local rank. In particular, two processes
// can both report ordinal zero, or the same LOCAL_RANK on different nodes.
// A split by a container boundary does not prove different physical hosts.
inline std::vector<std::uint32_t> groups(const std::vector<Peer>& peers,
                                         const std::vector<Visibility>& masks) {
    const auto n = peers.size();
    if (n == 0 || n > max_world_size || masks.size() != n) return {};
    std::vector<std::uint32_t> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        const auto& peer = peers[i];
        if (peer.device == Device{} || peer.local_size > n || peer.local_rank >= peer.local_size)
            return {};
        const auto sees = [&](std::size_t j) {
            return (masks[i][j / word_bits] >> (j % word_bits)) & 1U;
        };
        if (!sees(i)) return {};
        std::array<bool, max_world_size> slots{};
        std::size_t count = 0;
        for (std::size_t j = 0; j < n; ++j) {
            if (i != j && peer.device == peers[j].device) return {};
            if (!sees(j)) continue;
            const auto slot = peers[j].local_rank;
            if (masks[i] != masks[j] || peers[j].local_size != peer.local_size ||
                slot >= peer.local_size || slots[slot]) return {};
            slots[slot] = true;
            if (count++ == 0) out[i] = static_cast<std::uint32_t>(j);
        }
        if (count != peer.local_size) return {};
    }
    return out;
}

} // namespace beam::distributed::locality
