#include "hash.hpp"
#include "history_backpointer.hpp"
#include <algorithm>
#include <cstring>
#include <tuple>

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
    void* history = nullptr;
    HistoryBackpointerLayout history_layout{};
    cudaEvent_t history_start = nullptr;
    double final_ms = 0.0;
    float d2h_ms = 0.0F;
    cudaStream_t history_stream = nullptr;
    cudaEvent_t history_done = nullptr;
};

struct WireBenchScores {
    WireBenchRank* variant;
    unsigned rank_parent_base;
    unsigned winning_moves;
};

__host__ __device__ std::uint32_t fixture_score(unsigned parent, unsigned move, unsigned winning_moves) {
    return move < winning_moves ? 1U + parent % 997U : 200000U + move;
}

__global__ void wire_bench_scores(std::uint32_t* scores, std::uint32_t count,
                                 unsigned parent_base, unsigned winning_moves) {
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) scores[i] = fixture_score(parent_base + i / MOVE_COUNT, i % MOVE_COUNT, winning_moves);
}

void launch_wire_bench_scores(const DispatcherRingSlotLaunchContext& ctx, void* opaque) {
    const auto& data = *static_cast<const WireBenchScores*>(opaque);
    auto& variant = *data.variant;
    cu(cudaGraphLaunch(variant.graphs.ring_slot_execs.at(ctx.job), ctx.stream1_lane));
    const auto size = ctx.count * static_cast<std::uint32_t>(MOVE_COUNT);
    wire_bench_scores<<<(size + 255U) / 256U, 256, 0, ctx.stream1_lane>>>(
        variant.memory.streams.score_ring + ctx.candidate_offset, size,
        data.rank_parent_base + static_cast<unsigned>(ctx.parent_base), data.winning_moves);
    cu(cudaGetLastError());
}

void run_stream5_wire_benchmark(int rank, unsigned n, bool empty_peer, bool tie_diagnostic,
                                bool serial_sort, DispatcherCollective& collective,
                                bool history_bench = false, unsigned world = 2, bool history64 = false) {
    constexpr unsigned shard_count = 16;
    constexpr unsigned batch_parents = 4096;
    if (n < batch_parents || n > 262144 || (n & (n - 1U)) || STATE_LEN < 32)
        throw std::invalid_argument("invalid Stream5 benchmark geometry");

    const unsigned local_count = empty_peer && rank != 0 ? 0U : n;
    const unsigned winning_moves = empty_peer ? world : 1U;

    const CandidateMeta edge{{UINT64_MAX, 0xfedcba9876543210ULL}, UINT32_MAX, SCORE_MAX_KEY,
                             pack_route(255, 254, 254)};
    const auto decoded = unpack_stream5_wire(pack_stream5_wire(edge), 255, 254);
    if (std::memcmp(&edge, &decoded, sizeof(edge)) != 0)
        throw std::runtime_error("Stream5 wire boundary round trip failed");

    // The parent id chooses a permutation of positions 0..11. The move
    // permutes a disjoint range, so the normal expansion yields unique states.
    std::vector<State128> parents(empty_peer ? n : world * n);
    for (unsigned i = 0; i < parents.size(); ++i) {
        auto& state = parents[i];
        for (unsigned p = 0; p < STATE_LEN; ++p) state.v[p] = p;
        auto digits = 1U + i;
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
    std::uint32_t* membership = nullptr;
    cu(cudaMalloc(&central, sizeof(State128)));
    cu(cudaMemset(central, 0, sizeof(State128)));
    cu(cudaMalloc(&device_zobrist, zobrist.size() * sizeof(Hash128)));
    cu(cudaMemcpy(device_zobrist, zobrist.data(), zobrist.size() * sizeof(Hash128), cudaMemcpyHostToDevice));
    cu(cudaMalloc(&device_generators, generators.size()));
    cu(cudaMemcpy(device_generators, generators.data(), generators.size(), cudaMemcpyHostToDevice));
    cu(cudaMalloc(&barrier, sizeof(*barrier)));
    cu(cudaMemset(barrier, 0, sizeof(*barrier)));
    const auto membership_size = world * n * (tie_diagnostic ? MOVE_COUNT : 1U);
    cu(cudaMalloc(&membership, membership_size * sizeof(*membership)));
    DispatcherDeviceTables tables{};
    tables.generators = device_generators;
    tables.central_state = central;
    tables.zobrist = device_zobrist;
    DispatcherNetwork network{};
    network.uniform_score = true;

    RuntimeConfig config;
    config.world_size = world;
    config.local_rank = rank;
    config.ring_count = 2;
    config.b_micro = 1024;
    config.stream3_batch_candidates = batch_parents * MOVE_COUNT;
    config.stream4_batch_candidates = 8192;
    config.stream4_trigger_candidates = 8192;
    config.stream4_active_sort_slots = serial_sort ? 1U : 2U;
    config.shard_count = shard_count;
    config.shard_capacity_candidates =
        3U * config.stream3_batch_candidates + 2U * n * MOVE_COUNT / shard_count;
    config.global_spill_capacity = 2U * config.stream3_batch_candidates;
    config.user_global_beam_width = world * n;
    config.final_materialize_chunk_candidates = 16384;
    config.final_materialize_exchange_scale_ppm = 1'000'000;
    const auto placement_control_words = 2U * world * (world + 1U);
    cu(cudaMalloc(&collective.final_placement_control, placement_control_words * sizeof(std::uint32_t)));
    collective.final_node_ids.assign(world, 0);

    // With one empty rank, allocate enough physical space for the populated
    // rank but start with zero parents on the other one. The beam is the same.
    WireBenchRank variants[2];
    for (unsigned mode = 0; mode < 2; ++mode) {
        auto& variant = variants[mode];
        config.stream5_compact_wire = !history_bench && mode != 0;
        variant.plan = make_static_memory_plan(config);
        allocate_static_device_memory(variant.plan, variant.memory);
        create_dispatcher_streams(variant.streams);
        create_dispatcher_events(variant.events);
        if (history_bench && mode == 1) {
            variant.history_layout = history64
                ? HistoryBackpointerLayout::word64()
                : HistoryBackpointerLayout::select(variant.plan.frontier_states, world, MOVE_COUNT);
        }
        cu(cudaMallocHost(&variant.history, n * variant.history_layout.entry_bytes()));
        cu(cudaStreamCreate(&variant.history_stream));
        cu(cudaEventCreateWithFlags(&variant.history_done, history_bench ? cudaEventDefault : cudaEventDisableTiming));
        if (history_bench) cu(cudaEventCreate(&variant.history_start));
        auto& memory = variant.memory;
        const Stream2SolvedBuffers solved{memory.solved_flag, memory.stop_flag, memory.solved_count,
            memory.solved_overflow, memory.solved_meta_list, memory.solved_depth_list,
            config.solved_result_capacity};
        instantiate_cuda_graph_job_templates(variant.plan, memory, tables, network, solved,
                                             variant.streams, variant.events, variant.graphs);
        if (variant.graphs.ring_slot_windowed)
            throw std::runtime_error("Stream5 fixture expects one captured graph per physical slot");
    }

    std::vector<State128> output(n);
    std::vector<std::uint32_t> seen(membership_size);
    auto run_depth = [&](unsigned mode, std::uint64_t& payload, std::uint64_t& final_payload,
                         std::uint64_t& moved, double& time_ms) {
        auto& variant = variants[mode];
        auto& memory = variant.memory;
        cu(cudaMemset(memory.allocation, 0, memory.allocation_bytes));
        if (local_count != 0)
            cu(cudaMemcpy(memory.current_frontier_states, parents.data() + rank * n,
                          local_count * sizeof(State128), cudaMemcpyHostToDevice));
        const std::uint32_t initial[]{UINT32_THRESHOLD_MAX, UINT32_THRESHOLD_MAX};
        cu(cudaMemcpy(memory.streams.current_threshold, initial, sizeof(initial), cudaMemcpyHostToDevice));
        if (world > 1) {
            nc(ncclAllReduce(barrier, barrier, 1, ncclUint32, ncclMax, collective.comm, variant.streams.stream5));
        }
        cu(cudaDeviceSynchronize());

        WireBenchScores scoring{&variant, static_cast<unsigned>(rank) * n, winning_moves};
        const DispatcherRingSlotLauncher launcher{launch_wire_bench_scores, &scoring, "wire-fixture"};
        const auto start = std::chrono::steady_clock::now();
        const auto depth = run_depth_cuda_graphs(variant.plan, memory, variant.graphs,
            variant.streams, local_count, {}, &collective, tie_diagnostic ? nullptr : &launcher);
        if (!depth.depth_drained || depth.stop_requested || depth.frontier_cursor != local_count)
            throw std::runtime_error("Stream5 benchmark did not drain the full step");
        if (tie_diagnostic) {
            // Hold the asynchronous copy until the next-layout reset would be
            // ready, making an unsynchronized reuse of its source observable.
            cu(cudaLaunchHostFunc(variant.history_stream, [](void*) {
                std::this_thread::sleep_for(std::chrono::milliseconds(350));
            }, nullptr));
        }
        const auto final_start = std::chrono::steady_clock::now();
        const bool packed = variant.history_layout.is_compact();
        const auto final = finalize_depth_single_gpu(variant.plan, memory, tables, variant.streams,
            local_count, packed ? nullptr : static_cast<CandidateMeta*>(variant.history), n,
            variant.history_stream, variant.history_done,
            nullptr, &collective, &depth.final_clean_counts,
            {packed ? variant.history : nullptr, variant.history_start, variant.history_layout});
        cu(cudaDeviceSynchronize());
        const auto finish = std::chrono::steady_clock::now();
        time_ms = std::chrono::duration<double, std::milli>(finish - start).count();
        variant.final_ms = std::chrono::duration<double, std::milli>(finish - final_start).count();
        if (history_bench) {
            cu(cudaEventElapsedTime(&variant.d2h_ms, variant.history_start, variant.history_done));
        }
        payload = depth.stream5_remote_payload_bytes;
        final_payload = final.remote_materialize_payload_bytes;
        if (final.final_global_keep_count != static_cast<std::uint64_t>(world) * n || final.next_frontier_size != n)
            throw std::runtime_error("Stream5 benchmark failed exact global quota");

        cu(cudaMemcpy(output.data(), memory.current_frontier_states, n * sizeof(State128), cudaMemcpyDeviceToHost));
        std::fill(seen.begin(), seen.end(), 0U);
        for (unsigned i = 0; i < n; ++i) {
            CandidateMeta meta{};
            if (packed) {
                const auto record = variant.history_layout.load(variant.history, i);
                meta.parent_idx = record.parent_idx;
                meta.route_packed = record.route_packed;
            } else {
                meta = static_cast<const CandidateMeta*>(variant.history)[i];
            }
            const auto source = unpack_source_rank(meta.route_packed);
            const auto move = unpack_move(meta.route_packed);
            if (source >= world || (empty_peer && source != 0U) || meta.parent_idx >= n || move >= MOVE_COUNT)
                throw std::runtime_error("Stream5 benchmark corrupted history");
            const auto parent = source * n + static_cast<unsigned>(meta.parent_idx);
            const auto* gen = generators.data() + move * STATE_STORAGE_LEN;
            Hash128 expected_hash{};
            for (unsigned p = 0; p < STATE_STORAGE_LEN; ++p) {
                const auto value = parents[parent].v[gen[p]];
                if (output[i].v[p] != value)
                    throw std::runtime_error("Stream5 candidate failed independent state replay at mode=" +
                        std::to_string(mode) + " index=" + std::to_string(i) +
                        " parent=" + std::to_string(parent) + " byte=" + std::to_string(p));
                const auto part = zobrist[p * STATE_VALUE_PAD + value];
                expected_hash.lo ^= part.lo;
                expected_hash.hi ^= part.hi;
            }
            if (unpack_owner(meta.route_packed) != owner_from_hash128(expected_hash, world))
                throw std::runtime_error("history source/owner route did not match replayed state");
            if (!packed && !(meta.hash == expected_hash))
                throw std::runtime_error("Stream5 candidate failed independent Hash128 replay at mode=" +
                    std::to_string(mode) + " index=" + std::to_string(i) +
                    " parent=" + std::to_string(parent) + " move=" + std::to_string(move));
            moved += source != static_cast<unsigned>(rank);
            if (!tie_diagnostic) {
                if (move >= winning_moves ||
                    (!packed && meta.score_key != fixture_score(parent, move, winning_moves)))
                    throw std::runtime_error("Stream5 selected an unexpected parent, move or score at mode=" +
                        std::to_string(mode) + " index=" + std::to_string(i) +
                        " parent=" + std::to_string(parent) + " move=" + std::to_string(move) +
                        " score=" + std::to_string(meta.score_key));
                ++seen[parent * winning_moves + move];
            } else {
                ++seen[parent * MOVE_COUNT + move];
            }
        }
        // Each logical result must occur at most once across both ranks. The
        // scored cases also have an independently specified exact winner set.
        if (world > 1) {
            cu(cudaMemcpyAsync(membership, seen.data(), seen.size() * sizeof(*membership),
                               cudaMemcpyHostToDevice, variant.streams.stream5));
            nc(ncclAllReduce(membership, membership, seen.size(), ncclUint32, ncclSum,
                             collective.comm, variant.streams.stream5));
            cu(cudaMemcpyAsync(seen.data(), membership, seen.size() * sizeof(*membership),
                               cudaMemcpyDeviceToHost, variant.streams.stream5));
            cu(cudaStreamSynchronize(variant.streams.stream5));
        }
        const auto wrong = std::find_if(seen.begin(), seen.end(), [&](unsigned count) {
            return count > 1U || (!tie_diagnostic && count != 1U);
        });
        if (wrong != seen.end())
            throw std::runtime_error("Stream5 exact global frontier differs from the oracle: mode=" +
                std::to_string(mode) + " membership_index=" + std::to_string(wrong - seen.begin()) +
                " count=" + std::to_string(*wrong) + " ties=" + std::to_string(tie_diagnostic));
        const auto expected_threshold = tie_diagnostic ? 0U : std::min<unsigned>(997U, parents.size());
        if (final.final_threshold != expected_threshold)
            throw std::runtime_error("Stream5 exact global threshold differs from the oracle");
    };

    if (tie_diagnostic) {
        using Entry = std::tuple<std::uint64_t, std::uint64_t, std::uint64_t, std::uint32_t, std::uint32_t>;
        auto history_entries = [&](unsigned mode) {
            const auto* history = static_cast<const CandidateMeta*>(variants[mode].history);
            std::vector<Entry> entries;
            entries.reserve(n);
            for (unsigned i = 0; i < n; ++i) {
                const auto& meta = history[i];
                entries.emplace_back(meta.hash.hi, meta.hash.lo, meta.parent_idx, meta.score_key, meta.route_packed);
            }
            return entries;
        };
        std::vector<Entry> baseline;
        std::vector<std::uint32_t> baseline_selected;
        for (unsigned repeat = 0; repeat < 4; ++repeat) {
            // Repeat the old transport three times before comparing the compact format.
            const unsigned test_mode = repeat < 3 ? 0U : 1U;
            std::uint64_t bytes = 0, final_bytes = 0, moved = 0;
            double ms = 0;
            run_depth(test_mode, bytes, final_bytes, moved, ms);
            auto history = history_entries(test_mode);
            if (repeat == 0) {
                baseline = std::move(history);
                baseline_selected = seen;
                continue;
            }
            const bool same_order = history == baseline;
            auto reference = baseline;
            std::sort(reference.begin(), reference.end());
            std::sort(history.begin(), history.end());
            std::cout << "WIRE_TIE rank=" << rank << " mode=" << (test_mode ? "wire24" : "raw32")
                      << " same_order=" << same_order << " same_rank_set=" << (history == reference)
                      << " same_global_set=" << (seen == baseline_selected) << " replay=pass" << std::endl;
        }
    } else {
        for (unsigned pair = 0; pair < 6; ++pair) {
            std::uint64_t payload[2]{}, final_payload[2]{}, moved[2]{};
            double time_ms[2]{};
            for (unsigned pass = 0; pass < 2; ++pass) {
                const auto mode = pass ^ (pair & 1U);
                run_depth(mode, payload[mode], final_payload[mode], moved[mode], time_ms[mode]);
            }
            if (history_bench && empty_peer && rank != 0 && (moved[0] != n || moved[1] != n))
                throw std::runtime_error("cross-rank history fixture did not transfer all expected backpointers");
            if (pair != 0)
                for (unsigned mode = 0; mode < 2; ++mode)
                    std::cout << (history_bench ? "HISTORY_STEP rank=" : "WIRE_STEP rank=")
                              << rank << " parents=" << (empty_peer ? n : world * n)
                              << " layout=" << (empty_peer ? "empty_peer" : serial_sort ? "balanced_serial" : "balanced")
                              << " mode=" << (mode == 0 ? "raw32" : !history_bench ? "wire24" :
                                    variants[mode].history_layout.entry_bytes() == 4 ? "backref4" : "backref8")
                              << " pair=" << pair << " ms=" << time_ms[mode]
                              << " finalize_ms=" << variants[mode].final_ms << " d2h_ms=" << variants[mode].d2h_ms
                              << " history_bytes=" << static_cast<std::uint64_t>(n) *
                                     variants[mode].history_layout.entry_bytes()
                              << " bytes=" << payload[mode]
                              << " final_bytes=" << final_payload[mode] << " final_moved=" << moved[mode] << std::endl;
        }
    }
    for (auto& variant : variants) {
        destroy_cuda_graph_job_templates(variant.graphs);
        destroy_dispatcher_events(variant.events);
        destroy_dispatcher_streams(variant.streams);
        if (variant.history_start) cu(cudaEventDestroy(variant.history_start));
        cu(cudaEventDestroy(variant.history_done));
        cu(cudaStreamDestroy(variant.history_stream));
        if (variant.history) cu(cudaFreeHost(variant.history));
        free_static_device_memory(variant.memory);
    }
    cu(cudaFree(central));
    cu(cudaFree(device_zobrist));
    cu(cudaFree(device_generators));
    cu(cudaFree(membership));
    cu(cudaFree(barrier));
    cu(cudaFree(collective.final_placement_control));
    collective.final_placement_control = nullptr;
}

} // namespace
