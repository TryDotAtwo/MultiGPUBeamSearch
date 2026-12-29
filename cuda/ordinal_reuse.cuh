#pragma once

#include "frontier_reuse_plan.cuh"
#include "ordinal_kernels.cuh"
#include "ordinal_transport.cuh"

namespace beam::ordinal {

// Called only after the last donor read and the last write to ordinal
// history. All kernels, NCCL calls, and the handoff of the free stack
// are ordered on the same stream.
inline Traffic materialize(const StaticMemoryPlan& plan, StaticDeviceMemory& memory,
    FrontierReuseLayer& layer, HistoryBackpointerLayout history, const std::uint8_t* generators,
    u32 old_count, u32 target_count, ncclComm_t comm, cudaStream_t stream) {
    const auto world = plan.config.world_size;
    const auto rank = plan.config.local_rank;
    const auto capacity = static_cast<u32>(plan.frontier_states);
    auto& arena = memory.final;
    Transport net{world, rank, comm, stream, reinterpret_cast<u32*>(arena.post_depth_scratch),
                  plan.post_depth_scratch_bytes};
    const u32 columns = world + 4U; // W edges, bad history, old size, packet, snapshot
    if ((world + 1ULL) * columns * sizeof(u32) > net.scratch_bytes)
        throw std::logic_error("insufficient ordinal control storage");
    auto* header = net.scratch + world * columns;
    const FrontierReuseBuckets groups{world, rank, 1U, capacity, capacity};
    BEAM_CUDA_CHECK(cudaMemsetAsync(header, 0, (world + 1U) * sizeof(u32), stream));
    frontier_reuse_count_cuda(arena.final_candidate_buffer, history, target_count,
                               groups, header, nullptr, stream);
    // Materialization slots are contiguous and idle once history has arrived.
    u32 limit = plan.config.direct_ordinal ? plan.ordinal_packet_capacity :
        static_cast<u32>(std::min<std::uint64_t>(UINT32_MAX,
        plan.final_materialize_exchange_capacity * plan.final_materialize_slot_count));
    u32 snapshot = plan.frontier_parent_chunk;
    const u32 info[]{old_count, limit, snapshot};
    BEAM_CUDA_CHECK(cudaMemcpyAsync(header + world + 1U, info, sizeof(info),
                                     cudaMemcpyHostToDevice, stream));
    const auto rows = net.gather(header, columns);
    Counts matrix(world * world);
    bool prepass = false;
    for (u32 r = 0; r < world; ++r) {
        const auto* row = rows.data() + r * columns;
        const auto old = row[world + 1U];
        const auto chunk = row[world + 3U];
        std::uint64_t arriving = 0;
        for (u32 s = 0; s < world; ++s) {
            matrix[r * world + s] = row[s];
            arriving += row[s];
        }
        if (row[world] || old > capacity || arriving > capacity)
            throw std::runtime_error("invalid ordinal history or local capacity");
        limit = std::min(limit, row[world + 2U]);
        snapshot = std::min(snapshot, chunk);
        prepass |= old > chunk && arriving > capacity - old;
    }
    net.traffic.prepass = prepass;
    Schedule schedule(world, limit, matrix);
    Counts offsets(world + 1U);
    for (u32 s = 0; s < world; ++s)
        offsets[s + 1U] = offsets[s] + matrix[rank * world + s];
    if (offsets.back() != target_count)
        throw std::runtime_error("ordinal demand differs from local quota");
    auto* counters = arena.frontier_group_counts;
    BEAM_CUDA_CHECK(cudaMemcpyAsync(counters, offsets.data(), world * sizeof(u32),
                                     cudaMemcpyHostToDevice, stream));
    frontier_reuse_bucket_cuda(arena.final_candidate_buffer, history, target_count,
                               groups, counters, arena.frontier_group_indices, stream);

    const FrontierParentChunk all{0U, 0U, old_count, target_count, 0U};
    if (!prepass) layer.begin(all);
    const auto parents = layer.parents(all);
    auto& free = layer.slots();
    auto* usage = reinterpret_cast<Usage*>(counters);
    static_assert(sizeof(Usage) == 3 * sizeof(u32));
    const Stack stack{free.slots, capacity, usage};
    const Usage initial{free.free_count, 0U, 0U};
    BEAM_CUDA_CHECK(cudaMemcpyAsync(usage, &initial, sizeof(initial), cudaMemcpyHostToDevice, stream));
    auto* uses = static_cast<u32*>(arena.final_selected_buffer);
    const auto wire = HistoryBackpointerLayout::select(capacity, 1U, MOVE_COUNT);
    if (!wire.is_compact()) throw std::logic_error("invalid parent wire format");
    using frontier_reuse_detail::block_size;
    using frontier_reuse_detail::blocks_for;
    Counts cursor = offsets, send(world + 1U), recv(world + 1U);
    const auto packet = [&](const Packet& p, bool count_only) {
        auto* targets = arena.final_mat_key_a;
        auto* outgoing = arena.final_mat_request_a;
        auto* incoming = arena.final_mat_request_recv;
        auto* children = arena.final_mat_response_send;
        auto* responses = arena.final_mat_response_recv;
        for (u32 s = 0; s < world; ++s) {
            const auto n = p.counts[rank * world + s];
            send[s + 1U] = send[s] + n;
            recv[s + 1U] = recv[s] + p.counts[s * world + rank];
            if (!n) continue;
            pack<<<blocks_for(n), block_size, 0, stream>>>(arena.final_candidate_buffer, history,
                arena.frontier_group_indices + cursor[s], n, send[s], wire,
                outgoing, count_only ? nullptr : targets);
            BEAM_CUDA_CHECK(cudaGetLastError());
            cursor[s] += n;
        }
        net.transfer(send, recv, outgoing, incoming, count_only ? sizeof(u32) : wire.entry_bytes());
        const auto reads = recv.back(), arrivals = send.back();
        if (count_only) {
            if (reads) {
                count_uses<<<blocks_for(reads), block_size, 0, stream>>>(
                    reinterpret_cast<const u32*>(incoming), reads, old_count, uses, usage);
                BEAM_CUDA_CHECK(cudaGetLastError());
            }
            return;
        }
        if (reads) {
            build<<<blocks_for(reads), block_size, 0, stream>>>(parents, generators,
                incoming, wire, reads, children, usage);
            BEAM_CUDA_CHECK(cudaGetLastError());
            if (prepass) {
                retire<<<blocks_for(reads), block_size, 0, stream>>>(incoming, wire, reads,
                    old_count, uses, memory.frontier_logical_to_physical, stack);
                BEAM_CUDA_CHECK(cudaGetLastError());
            }
        }
        net.transfer(recv, send, children, responses, sizeof(FinalResponse));
        if (arrivals) {
            put<<<blocks_for(arrivals), block_size, 0, stream>>>(responses, targets, arrivals,
                stack, memory.current_frontier_states, memory.frontier_next_logical_to_physical,
                arena.frontier_parent_snapshot, prepass ? snapshot : 0U);
            BEAM_CUDA_CHECK(cudaGetLastError());
            commit<<<1, 1, 0, stream>>>(usage, arrivals);
            BEAM_CUDA_CHECK(cudaGetLastError());
        }
        net.traffic.requests += reads;
        net.traffic.arrivals += arrivals;
    };

    const auto occupancy = [&] {
        auto all_usage = net.gather(reinterpret_cast<const u32*>(usage), 3);
        for (u32 r = 0; r < world; ++r) {
            if (all_usage[r * 3 + 2] || all_usage[r * 3] > capacity ||
                all_usage[r * 3 + 1] > (prepass ? snapshot : 0U))
                throw std::runtime_error("invalid ordinal retirement, parent, or capacity");
        }
        return all_usage;
    };
    if (prepass) {
        BEAM_CUDA_CHECK(cudaMemsetAsync(uses, 0, old_count * sizeof(u32), stream));
        schedule.proportional([&](const Packet& p) { packet(p, true); });
        cursor = offsets;
        if (old_count) {
            retire<<<blocks_for(old_count), block_size, 0, stream>>>(nullptr, wire, old_count,
                old_count, uses, memory.frontier_logical_to_physical, stack);
            BEAM_CUDA_CHECK(cudaGetLastError());
        }
        Counts available(world);
        for (;;) {
            const auto current = occupancy();
            for (u32 r = 0; r < world; ++r) available[r] = current[r * 3];
            if (!schedule.credits(available, snapshot)) break;
            packet(schedule.packet(), false);
            ++net.traffic.credits;
        }
    }
    schedule.proportional([&](const Packet& p) {
        packet(p, false);
        ++net.traffic.tail;
    });
    const auto last = occupancy();
    free.free_count = last[rank * 3];
    const auto parked = last[rank * 3 + 1];
    if (parked) {
        frontier_reuse_scatter_cuda(arena.frontier_parent_snapshot, parked, layer.take(parked),
            memory.current_frontier_states, memory.frontier_next_logical_to_physical, stream);
    }
    if (!prepass) layer.end(all);
    net.traffic.parked = parked;
    return net.traffic;
}

} // namespace beam::ordinal
