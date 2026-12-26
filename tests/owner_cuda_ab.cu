// owner_ab DEVICE [SHARD [REPLAYS]]. Omit SHARD to run all cases, or run
// shards 0 and 1 independently. Each process uses exactly one physical GPU.
// W is the number of owner domains in this local partition, not an NCCL run.
#include "../cuda/stream3.hpp"
#include "hash.hpp"

#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace beam;
using U32 = std::uint32_t;
using U64 = std::uint64_t;
constexpr U32 micro = 2048;
constexpr U32 per_slot = micro * MOVE_COUNT;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Arena {
    std::vector<void*> allocations;
    template<class T> T* take(std::size_t n) {
        T* p = nullptr;
        check(cudaMalloc(&p, n * sizeof(T)));
        allocations.push_back(p);
        return p;
    }
    ~Arena() { for (void* p : allocations) cudaFree(p); }
};

struct Replay {
    cudaGraphExec_t exec = nullptr;
    cudaStream_t stream;

    template<class Launch> Replay(cudaStream_t s, Launch launch) : stream(s) {
        cudaGraph_t graph = nullptr;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        launch();
        check(cudaPeekAtLastError());
        check(cudaStreamEndCapture(stream, &graph));
        check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        check(cudaGraphDestroy(graph));
    }
    ~Replay() { cudaGraphExecDestroy(exec); }
    void run() const { check(cudaGraphLaunch(exec, stream)); }
    float mean_ms(int replays) const {
        cudaEvent_t a, b;
        check(cudaEventCreate(&a));
        check(cudaEventCreate(&b));
        check(cudaEventRecord(a, stream));
        for (int i = 0; i < replays; ++i) run();
        check(cudaEventRecord(b, stream));
        check(cudaEventSynchronize(b));
        float ms = 0;
        check(cudaEventElapsedTime(&ms, a, b));
        check(cudaEventDestroy(a));
        check(cudaEventDestroy(b));
        return ms / replays;
    }
};

enum class Pattern { Uniform, Skew, Local, Remote };
struct Case { const char* name; U32 count; Pattern pattern; };

void run_world(int device, int shard, int replays, cudaStream_t stream,
               U32 world, U32 rank, U32 capacity, const std::vector<Case>& cases) {
    Arena arena;
    auto* keys = arena.take<Hash128>(capacity);
    auto* values = arena.take<U64>(capacity);
    auto* count = arena.take<U32>(1);
    auto* local = arena.take<CandidateMeta>(capacity);
    auto* remote = arena.take<CandidateMeta>(capacity);
    auto* local_count = arena.take<U32>(1);
    auto* sends = arena.take<U32>(world);
    auto* offsets = arena.take<U32>(world + 1U);
    auto* routes = arena.take<U32>(capacity);
    auto* tiles = arena.take<U32>(capacity);
    auto* fatal = arena.take<U32>(1);
    auto* trace = arena.take<U64>(STREAM_FATAL_TRACE_WORDS);
    std::vector<U64> bases(1U + (capacity - 1U) / per_slot);
    for (U32 slot = 0; slot < bases.size(); ++slot) bases[slot] = (1ULL << 40) + slot * 100003ULL;
    auto* parents = arena.take<U64>(bases.size());
    check(cudaMemcpy(parents, bases.data(), bases.size() * sizeof(U64), cudaMemcpyHostToDevice));
    const auto items = stream3_owner_tiled_scan_items(capacity, world);
    std::size_t bytes = 0;
    check(cub::DeviceScan::ExclusiveSum(nullptr, bytes, tiles, tiles, static_cast<int>(items), stream));
    auto* scratch = arena.take<unsigned char>(bytes);
    Replay legacy(stream, [&] {
        stream3_restore_owner_split_cuda(keys, values, count, parents, local, local_count,
            remote, sends, offsets, routes, rank, world, micro, capacity, stream);
    });
    Replay tiled(stream, [&] {
        stream3_restore_owner_tiled_cuda(keys, values, count, parents, local, local_count,
            remote, sends, offsets, routes, tiles, rank, world, micro, capacity, stream,
            scratch, bytes, fatal, trace);
    });

    unsigned index = 0;
    for (const auto& c : cases) {
        const auto parity = index++ & 1U;
        if (shard >= 0 && parity != static_cast<unsigned>(shard)) continue;
        std::vector<Hash128> hashes(c.count);
        std::vector<U64> payloads(c.count);
        std::vector<std::vector<CandidateMeta>> expected(world);
        U64 nonce = 0;
        for (U32 i = 0; i < c.count; ++i) {
            // Increasing keys, nonmonotonic original payload ids, repeated scores.
            // The skewed case forces 15 in 16 records to one remote destination.
            const U32 target = c.pattern == Pattern::Local ? rank :
                (c.pattern == Pattern::Remote || (c.pattern == Pattern::Skew && i % 16U != 0U))
                    ? (rank + 1U) % world : world;
            U32 peer;
            do {
                hashes[i] = Hash128{++nonce, 0x8cf30c1b85b61d79ULL};
                peer = hash128_owner_distribution_key(hashes[i]) % world;
            } while (target < world && target != peer);
            const U32 payload = (i * 65537ULL + 31U) % capacity;
            const U32 score = (i % 29U) * 1024U;
            payloads[i] = (U64(score) << 32U) | payload;
            const U32 within = payload % per_slot;
            const U32 move = within % MOVE_COUNT;
            expected[peer].push_back({hashes[i], bases[payload / per_slot] + within / MOVE_COUNT,
                                      score, (rank << 16U) | (peer << 8U) | move});
        }
        if (c.count) {
            check(cudaMemcpy(keys, hashes.data(), c.count * sizeof(Hash128), cudaMemcpyHostToDevice));
            check(cudaMemcpy(values, payloads.data(), c.count * sizeof(U64), cudaMemcpyHostToDevice));
        }
        check(cudaMemcpy(count, &c.count, sizeof(U32), cudaMemcpyHostToDevice));
        const U32 nlocal = expected[rank].size();
        const U32 nremote = c.count - nlocal;
        std::vector<U32> send_counts(world), send_offsets(world + 1U);
        std::vector<CandidateMeta> actual(c.count);
        auto verify = [&](const Replay& graph, const char* variant) {
            const auto context = std::string(variant) + " W=" + std::to_string(world) + " " + c.name;
            // Poison shared outputs before each variant so an omitted write fails.
            check(cudaMemsetAsync(fatal, 0, sizeof(U32), stream));
            check(cudaMemsetAsync(local_count, 0xff, sizeof(U32), stream));
            check(cudaMemsetAsync(sends, 0xff, world * sizeof(U32), stream));
            check(cudaMemsetAsync(offsets, 0xff, (world + 1U) * sizeof(U32), stream));
            check(cudaMemsetAsync(local, 0xa5, capacity * sizeof(CandidateMeta), stream));
            check(cudaMemsetAsync(remote, 0xa5, capacity * sizeof(CandidateMeta), stream));
            graph.run();
            check(cudaStreamSynchronize(stream));
            U32 got_local = 0, error = 0;
            check(cudaMemcpy(&error, fatal, sizeof(U32), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(&got_local, local_count, sizeof(U32), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(send_counts.data(), sends, world * sizeof(U32), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(send_offsets.data(), offsets, (world + 1U) * sizeof(U32), cudaMemcpyDeviceToHost));
            if (error || got_local != nlocal || send_offsets.front() || send_offsets.back() != nremote)
                throw std::runtime_error(context + " local or remote total mismatch");
            if (nlocal) check(cudaMemcpy(actual.data(), local, nlocal * sizeof(CandidateMeta), cudaMemcpyDeviceToHost));
            if (nremote) check(cudaMemcpy(actual.data() + nlocal, remote, nremote * sizeof(CandidateMeta), cudaMemcpyDeviceToHost));
            for (U32 peer = 0; peer < world; ++peer) {
                const U32 size = expected[peer].size();
                if (send_counts[peer] != (peer == rank ? 0U : size) ||
                    send_offsets[peer + 1U] != send_offsets[peer] + send_counts[peer])
                    throw std::runtime_error(context + " send layout mismatch at peer " + std::to_string(peer));
                const U32 start = peer == rank ? 0U : nlocal + send_offsets[peer];
                if (size && std::memcmp(expected[peer].data(), actual.data() + start, size * sizeof(CandidateMeta)))
                    throw std::runtime_error(context + " metadata/order mismatch at peer " + std::to_string(peer));
            }
        };
        verify(legacy, "legacy");
        verify(tiled, "tiled");
        // The verified launches above warm the exact graphs and inputs. Only
        // CUDA event times of subsequent graph replays enter the comparison.
        const auto a = (parity ? tiled : legacy).mean_ms(replays);
        const auto b = (parity ? legacy : tiled).mean_ms(replays);
        const auto old_ms = parity ? b : a;
        const auto new_ms = parity ? a : b;
        if (new_ms <= 0 || old_ms <= 0) throw std::runtime_error("invalid CUDA event time");
        std::cout << std::setprecision(8)
            << "OWNER_AB {\"scope\":\"single_device_owner_partition\",\"device\":" << device
            << ",\"world\":" << world << ",\"rank\":" << rank << ",\"case\":\"" << c.name
            << "\",\"capacity\":" << capacity << ",\"unique\":" << c.count
            << ",\"local\":" << nlocal << ",\"remote\":" << nremote
            << ",\"send_bytes\":" << U64(nremote) * sizeof(CandidateMeta)
            << ",\"nonempty_peers\":" << std::count_if(send_counts.begin(), send_counts.end(), [](U32 n) { return n > 0; })
            << ",\"scan_items\":" << items << ",\"replays\":" << replays
            << ",\"legacy_ms\":" << old_ms << ",\"tiled_ms\":" << new_ms
            << ",\"speedup\":" << old_ms / new_ms << ",\"cpu_oracle_match\":true}" << std::endl;
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2 || argc > 4) throw std::invalid_argument("usage: owner_ab DEVICE [SHARD [REPLAYS]]");
        const auto device = std::stoi(argv[1]);
        const auto shard = argc >= 3 ? std::stoi(argv[2]) : -1;
        const auto replays = argc >= 4 ? std::stoi(argv[3]) : 5;
        if (shard < -1 || shard > 1 || replays <= 0) throw std::invalid_argument("invalid shard or replays");
        check(cudaSetDevice(device));
        cudaStream_t stream;
        check(cudaStreamCreate(&stream));
        constexpr U32 capacity = 1U << 20;
        for (U32 w : {2U, 4U, 8U, 32U, 128U}) {
            run_world(device, shard, replays, stream, w, w / 2U, capacity, {
                {"uniform", capacity, Pattern::Uniform}, {"skew", capacity - 17U, Pattern::Skew},
                {"tail_local", 257, Pattern::Local}, {"tail_remote", 255, Pattern::Remote},
                {"empty", 0, Pattern::Uniform}, {"singleton", 1, Pattern::Uniform}});
        }
        // Both sides of the binary route, odd W, and B < W scratch reuse.
        for (U32 w : {2U, 3U, 256U})
            run_world(device, shard, replays, stream, w, 0, 513, {
                {"last_tile", 513, Pattern::Uniform}, {"boundary", 256, Pattern::Uniform}});
        run_world(device, shard, replays, stream, 256, 255, 17, {
            {"small_batch", 17, Pattern::Uniform}, {"small_local", 17, Pattern::Local}});
        check(cudaStreamDestroy(stream));
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "OWNER_AB_ERROR " << e.what() << std::endl;
        return 1;
    }
}
