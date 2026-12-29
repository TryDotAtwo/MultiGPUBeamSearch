// A deliberately tiny packet exposes spill, partial retirement and cycles
// on real devices. Compare the entire logical state and all padding bytes.
#include "ordinal_reuse.cuh"

#include <array>
#include <cassert>
#include <cstring>
#include <iostream>
#include <thread>

namespace {
using namespace beam;
using ordinal::u32;
constexpr u32 ranks = 2, n = 12, slots = 3;
using Layer = std::array<std::array<State128, n>, ranks>;

struct Link { u32 source, parent, move; };

Link link_for(u32 depth, u32 rank, u32 child) {
    if (depth) return {1U - rank, (child + 1U) % n, 1U};
    // 14 reads of 12 parents and 10 reads of 10 parents. On rank
    // zero, the first two reads of the entire packet both have siblings.
    if (child < 2) return {0, rank, child};
    if (child < 7) return {0, rank * 5 + child, 0};
    return {1, rank * 5 + child - 7, 1};
}

struct Buffers {
    std::vector<void*> allocations;
    template<class T> T* make(std::size_t count) {
        T* out{};
        BEAM_CUDA_CHECK(cudaMalloc(&out, count * sizeof(T)));
        allocations.push_back(out);
        return out;
    }
    ~Buffers() { for (auto ptr : allocations) cudaFree(ptr); }
};

void check_rank(u32 rank, ncclUniqueId id, u32& spill) {
    BEAM_CUDA_CHECK(cudaSetDevice(rank));
    ncclComm_t comm{};
    ordinal::checked(ncclCommInitRank(&comm, ranks, id, rank));
    cudaStream_t stream{};
    BEAM_CUDA_CHECK(cudaStreamCreate(&stream));
    Buffers buffers;
    StaticMemoryPlan plan{};
    plan.config.world_size = ranks;
    plan.config.local_rank = rank;
    plan.config.single_frontier = true;
    plan.frontier_states = n;
    plan.frontier_parent_chunk = slots;
    plan.final_materialize_exchange_capacity = 1;
    plan.final_materialize_slot_count = slots;
    plan.post_depth_scratch_bytes = (ranks + 1) * (ranks + 4) * sizeof(u32);
    StaticDeviceMemory mem{};
    auto& arena = mem.final;
    mem.current_frontier_states = buffers.make<State128>(n);
    mem.frontier_logical_to_physical = buffers.make<u32>(n);
    mem.frontier_next_logical_to_physical = buffers.make<u32>(n);
    mem.frontier_free_slots = buffers.make<u32>(n);
    mem.frontier_slots_initialized = true;
    arena.post_depth_scratch = buffers.make<std::uint64_t>(plan.post_depth_scratch_bytes / 8);
    arena.frontier_parent_snapshot = buffers.make<State128>(slots);
    arena.frontier_group_counts = buffers.make<u32>(2 * ranks + 1);
    arena.frontier_group_indices = buffers.make<u32>(n);
    arena.final_candidate_buffer = buffers.make<CandidateMeta>(n);
    arena.final_selected_buffer = buffers.make<u32>(n);
    arena.final_mat_key_a = buffers.make<u32>(slots);
    arena.final_mat_request_a = buffers.make<FinalRequest>(slots);
    arena.final_mat_request_recv = buffers.make<FinalRequest>(slots);
    arena.final_mat_response_send = buffers.make<FinalResponse>(slots);
    arena.final_mat_response_recv = buffers.make<FinalResponse>(slots);

    Layer expected{};
    for (u32 r = 0; r < ranks; ++r)
        for (u32 i = 0; i < n; ++i)
            for (u32 p = 0; p < STATE_LEN; ++p)
                expected[r][i].v[p] = static_cast<std::uint8_t>(r * n + i + p * (i + 1));
    std::array<u32, n> index;
    std::array<State128, n> physical;
    for (u32 i = 0; i < n; ++i) {
        index[i] = n - 1 - i;
        physical[index[i]] = expected[rank][i];
    }
    BEAM_CUDA_CHECK(cudaMemcpy(mem.frontier_logical_to_physical, index.data(), sizeof(index),
                               cudaMemcpyHostToDevice));
    BEAM_CUDA_CHECK(cudaMemcpy(mem.current_frontier_states, physical.data(), sizeof(physical),
                               cudaMemcpyHostToDevice));
    std::array<Generator, 2> generators{};
    for (u32 p = 0; p < STATE_LEN; ++p) {
        generators[0][p] = (p + 1) % STATE_LEN;
        generators[1][p] = STATE_LEN - 1 - p;
    }
    // Padding deliberately refers to a nonzero logical byte.
    auto* device_gen = buffers.make<std::uint8_t>(sizeof(generators));
    BEAM_CUDA_CHECK(cudaMemcpy(device_gen, generators.data(), sizeof(generators), cudaMemcpyHostToDevice));
    for (u32 d = 0; d < 2; ++d) {
        const auto layout = d ? HistoryBackpointerLayout::word64()
                              : HistoryBackpointerLayout::select(n, ranks, MOVE_COUNT);
        std::array<std::uint64_t, n> links{};
        Layer next{};
        for (u32 r = 0; r < ranks; ++r) {
            for (u32 i = 0; i < n; ++i) {
                const auto [source, parent, move] = link_for(d, r, i);
                if (r == rank) {
                    CandidateMeta meta{};
                    meta.parent_idx = parent;
                    meta.route_packed = (source << 16U) | ((i % ranks) << 8U) | move;
                    layout.store(links.data(), i, meta);
                }
                for (u32 p = 0; p < STATE_LEN; ++p)
                    next[r][i].v[p] = expected[source][parent].v[generators[move][p]];
            }
        }
        BEAM_CUDA_CHECK(cudaMemcpy(arena.final_candidate_buffer, links.data(), sizeof(links),
                                   cudaMemcpyHostToDevice));
        FrontierReuseLayer layer(plan, mem, n, stream);
        const auto traffic = ordinal::materialize(plan, mem, layer, layout, device_gen, n, n, comm, stream);
        layer.publish(n);
        BEAM_CUDA_CHECK(cudaStreamSynchronize(stream));
        assert(traffic.arrivals == n && traffic.prepass && traffic.tail && !traffic.credits);
        assert(traffic.requests == (d ? n : rank ? 10U : 14U));
        spill += traffic.parked;
        BEAM_CUDA_CHECK(cudaMemcpy(index.data(), mem.frontier_logical_to_physical, sizeof(index),
                                   cudaMemcpyDeviceToHost));
        BEAM_CUDA_CHECK(cudaMemcpy(physical.data(), mem.current_frontier_states, sizeof(physical),
                                   cudaMemcpyDeviceToHost));
        std::array<bool, n> seen{};
        for (u32 i = 0; i < n; ++i) {
            assert(index[i] < n && !seen[index[i]]);
            seen[index[i]] = true;
            assert(!std::memcmp(&physical[index[i]], &next[rank][i], sizeof(State128)));
        }
        std::array<std::uint64_t, n> observed{};
        BEAM_CUDA_CHECK(cudaMemcpy(observed.data(), arena.final_candidate_buffer, sizeof(observed),
                                   cudaMemcpyDeviceToHost));
        assert(links == observed);
        expected = next;
    }
    BEAM_CUDA_CHECK(cudaStreamDestroy(stream));
    ordinal::checked(ncclCommDestroy(comm));
}

} // namespace

int main() {
    if (beam::MOVE_COUNT < 2) throw std::runtime_error("this fixture requires two distinct moves");
    ncclUniqueId id{};
    beam::ordinal::checked(ncclGetUniqueId(&id));
    std::array<unsigned, ranks> spill{};
    std::thread peer([&] { check_rank(1, id, spill[1]); });
    check_rank(0, id, spill[0]);
    peer.join();
    std::cout << "ordinal devices=2 states=" << ranks * n * 2
              << " staged=" << spill[0] + spill[1] << std::endl;
}
