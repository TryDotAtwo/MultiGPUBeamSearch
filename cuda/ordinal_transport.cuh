#pragma once

#include "cuda_check.hpp"
#include "ordinal_exchange.hpp"
#include <nccl.h>
#include <cuda_runtime.h>

#include <stdexcept>

namespace beam::ordinal {

struct Traffic {
    std::uint64_t requests = 0;
    std::uint64_t arrivals = 0;
    std::uint64_t payload = 0;
    std::uint64_t control = 0;
    std::uint64_t credits = 0;
    std::uint64_t tail = 0;
    std::uint32_t parked = 0;
    bool prepass = false;
};

inline void checked(ncclResult_t result) {
    if (result != ncclSuccess) throw std::runtime_error(ncclGetErrorString(result));
}

struct Transport {
    std::uint32_t world;
    std::uint32_t rank;
    ncclComm_t comm;
    cudaStream_t stream;
    std::uint32_t* scratch;
    std::size_t scratch_bytes;
    Traffic traffic{};

    Counts gather(const std::uint32_t* values, std::size_t columns) {
        if (world * columns * sizeof(*scratch) > scratch_bytes)
            throw std::logic_error("ordinal gather exceeds the control workspace");
        Counts result(world * columns);
        checked(ncclAllGather(values, scratch, columns, ncclUint32, comm, stream));
        BEAM_CUDA_CHECK(cudaMemcpyAsync(result.data(), scratch, result.size() * sizeof(*scratch),
                                         cudaMemcpyDeviceToHost, stream));
        BEAM_CUDA_CHECK(cudaStreamSynchronize(stream));
        traffic.control += (world - 1U) * columns * sizeof(*scratch);
        return result;
    }

    // Prefix slices for requests and responses are exact transposes.
    // No response header or extra count exchange is required.
    void transfer(const Counts& send, const Counts& recv, const void* src, void* dst,
                  std::size_t stride) {
        const auto* source = static_cast<const unsigned char*>(src);
        auto* destination = static_cast<unsigned char*>(dst);
        if (const auto local = send[rank + 1] - send[rank]) {
            BEAM_CUDA_CHECK(cudaMemcpyAsync(destination + recv[rank] * stride,
                source + send[rank] * stride, local * stride, cudaMemcpyDeviceToDevice, stream));
        }
        bool group = false;
        for (std::uint32_t peer = 0; peer < world; ++peer) {
            if (peer == rank) continue;
            const auto outgoing = (send[peer + 1] - send[peer]) * stride;
            const auto incoming = (recv[peer + 1] - recv[peer]) * stride;
            if (!(outgoing || incoming)) continue;
            if (!group) {
                checked(ncclGroupStart());
                group = true;
            }
            if (outgoing) {
                checked(ncclSend(source + send[peer] * stride, outgoing, ncclUint8, peer, comm, stream));
                traffic.payload += outgoing;
            }
            if (incoming)
                checked(ncclRecv(destination + recv[peer] * stride, incoming, ncclUint8, peer, comm, stream));
        }
        if (group) checked(ncclGroupEnd());
    }
};

} // namespace beam::ordinal
