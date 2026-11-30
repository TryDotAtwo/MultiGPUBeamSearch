#include <algorithm>
#include <cstring>

namespace {

std::uint64_t fixture_mix(std::uint64_t x) {
    x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31U);
}

struct WireBenchRank {
    StaticMemoryPlan plan;
    StaticDeviceMemory memory{};
    DispatcherStreams streams{};
    DispatcherEvents events{};
    CudaGraphJobTemplates graphs{};
    CandidateMeta* history = nullptr;
    cudaStream_t history_stream = nullptr;
    cudaEvent_t history_done = nullptr;
};

void run_stream5_wire_benchmark(int rank, unsigned n, bool empty_peer, DispatcherCollective& collective) {
    constexpr unsigned shard_count = 16;
    constexpr unsigned batch_parents = 4096;
    if (n < batch_parents || n > 262144 || (n & (n - 1U)) || STATE_LEN < 32)
        throw std::invalid_argument("invalid Stream5 benchmark geometry");

    const unsigned local_count = empty_peer && rank == 1 ? 0U : n;

    const CandidateMeta edge{{UINT64_MAX, 0xfedcba9876543210ULL}, UINT32_MAX, SCORE_MAX_KEY,
                             pack_route(255, 254, 254)};
    const auto decoded = unpack_stream5_wire(pack_stream5_wire(edge), 255, 254);
    if (std::memcmp(&edge, &decoded, sizeof(edge)) != 0)
        throw std::runtime_error("Stream5 wire boundary round trip failed");

    // The parent id chooses a permutation of positions 0..11. The move
    // permutes a disjoint range, so the normal expansion yields unique states.
    std::vector<State128> parents(local_count);
    for (unsigned i = 0; i < local_count; ++i) {
        auto& state = parents[i];
        for (unsigned p = 0; p < STATE_LEN; ++p) state.v[p] = p;
        auto digits = 1U + i + static_cast<unsigned>(rank) * n;
        for (unsigned p = 0; p < 12; ++p) {
            const auto radix = 12U - p;
            std::swap(state.v[p], state.v[p + digits % radix]);
            digits /= radix;
        }
    }
    std::vector<std::uint8_t> generators(MOVE_COUNT * STATE_STORAGE_LEN);
    for (unsigned move = 0; move < MOVE_COUNT; ++move) {
        auto* gen = generators.data() + move * STATE_STORAGE_LEN;
        for (unsigned p = 0; p < STATE_STORAGE_LEN; ++p) gen[p] = p;
        auto digits = move + 1U;
        for (unsigned p = 16; p < 24; ++p) {
            const auto radix = 24U - p;
            std::swap(gen[p], gen[p + digits % radix]);
            digits /= radix;
        }
    }
    std::vector<Hash128> zobrist(STATE_STORAGE_LEN * STATE_VALUE_PAD);
    for (std::size_t i = 0; i < zobrist.size(); ++i) {
        const std::uint64_t offset = 0x9e3779b97f4a7c15ULL;
        zobrist[i] = {fixture_mix(2 * i + offset), fixture_mix(2 * i + 1 + offset)};
    }
    State128* central = nullptr;
    Hash128* device_zobrist = nullptr;
    std::uint8_t* device_generators = nullptr;
    std::uint32_t* barrier = nullptr;
    cu(cudaMalloc(&central, sizeof(State128)));
    cu(cudaMemset(central, 0, sizeof(State128)));
    cu(cudaMalloc(&device_zobrist, zobrist.size() * sizeof(Hash128)));
    cu(cudaMemcpy(device_zobrist, zobrist.data(), zobrist.size() * sizeof(Hash128), cudaMemcpyHostToDevice));
    cu(cudaMalloc(&device_generators, generators.size()));
    cu(cudaMemcpy(device_generators, generators.data(), generators.size(), cudaMemcpyHostToDevice));
    cu(cudaMalloc(&barrier, sizeof(*barrier)));
    cu(cudaMemset(barrier, 0, sizeof(*barrier)));
    DispatcherDeviceTables tables{};
    tables.generators = device_generators;
    tables.central_state = central;
    tables.zobrist = device_zobrist;
    DispatcherNetwork network{};
    network.uniform_score = true;

    RuntimeConfig config;
    config.world_size = 2;
    config.local_rank = rank;
    config.ring_count = 2;
    config.b_micro = 1024;
    config.stream3_batch_candidates = batch_parents * MOVE_COUNT;
    config.stream4_batch_candidates = 8192;
    config.stream4_trigger_candidates = 8192;
    config.stream4_active_sort_slots = 2;
    config.shard_count = shard_count;
    config.shard_capacity_candidates =
        3U * config.stream3_batch_candidates + 2U * n * MOVE_COUNT / shard_count;
    config.global_spill_capacity = 2U * config.stream3_batch_candidates;
    config.user_global_beam_width = 2U * n;
    config.final_materialize_chunk_candidates = 16384;
    config.final_materialize_exchange_scale_ppm = 1'000'000;
    constexpr auto placement_control_words = 2U * 2U * (2U + 1U);
    cu(cudaMalloc(&collective.final_placement_control, placement_control_words * sizeof(std::uint32_t)));
    collective.final_node_ids = {0, 0};

    // With one empty rank, allocate enough physical space for the populated
    // rank but start with zero parents on the other one. The beam is the same.
    WireBenchRank variants[2];
    for (unsigned mode = 0; mode < 2; ++mode) {
        auto& variant = variants[mode];
        config.stream5_compact_wire = mode != 0;
        variant.plan = make_static_memory_plan(config);
        allocate_static_device_memory(variant.plan, variant.memory);
        create_dispatcher_streams(variant.streams);
        create_dispatcher_events(variant.events);
        cu(cudaMallocHost(&variant.history, n * sizeof(CandidateMeta)));
        cu(cudaStreamCreate(&variant.history_stream));
        cu(cudaEventCreateWithFlags(&variant.history_done, cudaEventDisableTiming));
        auto& memory = variant.memory;
        const Stream2SolvedBuffers solved{memory.solved_flag, memory.stop_flag, memory.solved_count,
            memory.solved_overflow, memory.solved_meta_list, memory.solved_depth_list,
            config.solved_result_capacity};
        instantiate_cuda_graph_job_templates(variant.plan, memory, tables, network, solved,
                                             variant.streams, variant.events, variant.graphs);
    }

    std::vector<State128> baseline(n), output(n);
    std::vector<CandidateMeta> baseline_history(n);
    for (unsigned pair = 0; pair < 6; ++pair) {
        std::uint64_t payload[2]{};
        std::uint64_t final_payload[2]{};
        double time_ms[2]{};
        std::uint32_t threshold[2]{};
        std::uint64_t moved[2]{};
        for (unsigned pass = 0; pass < 2; ++pass) {
            const unsigned mode = pass ^ (pair & 1U);
            auto& variant = variants[mode];
            auto& memory = variant.memory;
            cu(cudaMemset(memory.allocation, 0, memory.allocation_bytes));
            if (local_count != 0)
                cu(cudaMemcpy(memory.current_frontier_states, parents.data(),
                              local_count * sizeof(State128), cudaMemcpyHostToDevice));
            const std::uint32_t initial[]{UINT32_THRESHOLD_MAX, UINT32_THRESHOLD_MAX};
            cu(cudaMemcpy(memory.streams.current_threshold, initial, sizeof(initial), cudaMemcpyHostToDevice));
            nc(ncclAllReduce(barrier, barrier, 1, ncclUint32, ncclMax, collective.comm, variant.streams.stream5));
            cu(cudaDeviceSynchronize());

            const auto start = std::chrono::steady_clock::now();
            const auto depth = run_depth_cuda_graphs(variant.plan, memory, variant.graphs,
                variant.streams, local_count, {}, &collective);
            if (!depth.depth_drained || depth.stop_requested || depth.frontier_cursor != local_count)
                throw std::runtime_error("Stream5 benchmark did not drain the full step");
            const auto final = finalize_depth_single_gpu(variant.plan, memory, tables, variant.streams,
                local_count, variant.history, n, variant.history_stream, variant.history_done,
                nullptr, &collective, &depth.final_clean_counts);
            cu(cudaDeviceSynchronize());
            time_ms[mode] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            payload[mode] = depth.stream5_remote_payload_bytes;
            final_payload[mode] = final.remote_materialize_payload_bytes;
            threshold[mode] = final.final_threshold;
            if (final.final_global_keep_count != 2ULL * n || final.next_frontier_size != n)
                throw std::runtime_error("Stream5 benchmark failed exact global quota");
            cu(cudaMemcpy(output.data(), memory.current_frontier_states, n * sizeof(State128), cudaMemcpyDeviceToHost));
            for (unsigned i = 0; i < n; ++i) {
                const auto& meta = variant.history[i];
                const auto source = unpack_source_rank(meta.route_packed);
                if (source >= 2U || (empty_peer && source == 1U) ||
                    meta.parent_idx >= n || unpack_move(meta.route_packed) >= MOVE_COUNT ||
                    meta.score_key != 0)
                    throw std::runtime_error("Stream5 benchmark corrupted history");
                moved[mode] += source != static_cast<unsigned>(rank);
            }
            if (pass == 0) {
                baseline.swap(output);
                std::copy_n(variant.history, n, baseline_history.begin());
            } else if (std::memcmp(baseline.data(), output.data(), n * sizeof(State128)) != 0 ||
                       std::memcmp(baseline_history.data(), variant.history, n * sizeof(CandidateMeta)) != 0) {
                throw std::runtime_error("Stream5 formats produced different frontiers or histories");
            }
        }
        if (payload[0] % 32U != 0 || payload[0] / 32U * 24U != payload[1] ||
            (local_count != 0 && payload[0] == 0) ||
            threshold[0] != threshold[1] || final_payload[0] != final_payload[1] || moved[0] != moved[1])
            throw std::runtime_error("Stream5 benchmark traffic or finalization mismatch");
        if (pair != 0)
            for (unsigned mode = 0; mode < 2; ++mode)
                std::cout << "WIRE_STEP rank=" << rank << " parents=" << (empty_peer ? n : 2U * n)
                          << " layout=" << (empty_peer ? "empty_peer" : "balanced")
                          << " mode=" << (mode ? "wire24" : "raw32") << " pair=" << pair
                          << " ms=" << time_ms[mode] << " bytes=" << payload[mode]
                          << " final_bytes=" << final_payload[mode] << " final_moved=" << moved[mode] << std::endl;
    }
    for (auto& variant : variants) {
        destroy_cuda_graph_job_templates(variant.graphs);
        destroy_dispatcher_events(variant.events);
        destroy_dispatcher_streams(variant.streams);
        cu(cudaEventDestroy(variant.history_done));
        cu(cudaStreamDestroy(variant.history_stream));
        cu(cudaFreeHost(variant.history));
        free_static_device_memory(variant.memory);
    }
    cu(cudaFree(central));
    cu(cudaFree(device_zobrist));
    cu(cudaFree(device_generators));
    cu(cudaFree(barrier));
    cu(cudaFree(collective.final_placement_control));
    collective.final_placement_control = nullptr;
}

} // namespace
