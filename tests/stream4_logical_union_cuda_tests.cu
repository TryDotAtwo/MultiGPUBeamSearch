#include <cuda_runtime.h>
#include "../cuda/stream4.hpp"
#include <algorithm>
#include <array>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

using namespace beam;
namespace {
void check(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
struct Fixture {
#ifndef BEAM_TEST_UNION_CAPACITY
#define BEAM_TEST_UNION_CAPACITY 257
#endif
    static constexpr unsigned cap = BEAM_TEST_UNION_CAPACITY;
    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    unsigned graph_threshold = 0;
    unsigned graph_sort_bound = 0;
    std::vector<void*> allocations;
    template<class T> T* alloc(std::size_t n) {
        T* p = nullptr; check(cudaMalloc(&p, n * sizeof(T))); allocations.push_back(p);
        check(cudaMemset(p, 0, n * sizeof(T))); return p;
    }
    CandidateMeta* states = alloc<CandidateMeta>(2 * cap);
    Hash128 *key = alloc<Hash128>(2 * cap), *reduced_key = alloc<Hash128>(2 * cap);
    CandidateMeta *value = alloc<CandidateMeta>(2 * cap), *reduced_value = alloc<CandidateMeta>(2 * cap);
    unsigned *score_a = alloc<unsigned>(2 * cap), *score_b = alloc<unsigned>(2 * cap);
    std::uint64_t *count_a = alloc<std::uint64_t>(2 * cap), *count_b = alloc<std::uint64_t>(2 * cap);
    unsigned *flags = alloc<unsigned>(2 * cap), *blocks = alloc<unsigned>((2ULL * cap + 255) / 256), *offsets = alloc<unsigned>((2ULL * cap + 255) / 256);
    unsigned *count = alloc<unsigned>(1), *clean = alloc<unsigned>(2), *dirty = alloc<unsigned>(2);
    unsigned *processing = alloc<unsigned>(2), *hist_a = alloc<unsigned>(2ULL * SCORE_BIN_COUNT);
    unsigned *hist_b = alloc<unsigned>(2ULL * SCORE_BIN_COUNT), *active = alloc<unsigned>(2);
#ifndef BEAM_TEST_UNION_TEMP_BYTES
#define BEAM_TEST_UNION_TEMP_BYTES (8ULL << 20)
#endif
    static constexpr std::size_t temp_bytes = BEAM_TEST_UNION_TEMP_BYTES;
    void* temp = alloc<unsigned char>(temp_bytes);
    Fixture() { check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
    ~Fixture() {
        if (executable) cudaGraphExecDestroy(executable);
        if (graph) cudaGraphDestroy(graph);
        cudaStreamDestroy(stream);
        for (void* p : allocations) cudaFree(p);
    }
    void run(const std::vector<CandidateMeta>& a, const std::vector<CandidateMeta>& b, unsigned threshold) {
        if (a.size() > cap || b.size() > cap) throw std::runtime_error("bad test fixture size");
        // Holes contain valid-looking low-score states; counts must exclude them.
        std::vector<CandidateMeta> input(2 * cap, CandidateMeta{Hash128{99999, 99999}, 0, 0, 0});
        std::copy(a.begin(), a.end(), input.begin());
        std::copy(b.begin(), b.end(), input.begin() + cap);
        unsigned counts[2]{static_cast<unsigned>(a.size()), static_cast<unsigned>(b.size())};
        check(cudaMemcpy(states, input.data(), input.size() * sizeof(input[0]), cudaMemcpyHostToDevice));
        check(cudaMemcpy(clean, counts, sizeof(counts), cudaMemcpyHostToDevice));
        check(cudaMemset(dirty, 0, 2 * sizeof(unsigned)));
        unsigned sort_bound = 0;
#ifdef BEAM_TEST_UNION_SORT_BOUND
        sort_bound = std::max(1U, static_cast<unsigned>(a.size() + b.size()));
        std::cout << "sort_item_bound=" << sort_bound << " physical_items=" << 2 * cap << '\n';
#endif
// Fault injection: the first nonempty fixture exceeds this bound. The process
// must fail at the device guard, never return a truncated successful union.
#ifdef BEAM_TEST_UNION_BAD_SORT_BOUND
        sort_bound = 1;
        std::cout << "fault_injection=underbound sort_item_bound=1" << std::endl;
#endif
        const auto enqueue = [&]() {
#ifdef BEAM_TEST_LOGICAL_UNION
        stream4_finalize_logical_shard_union_cuda(states, clean, dirty, processing, threshold, cap,
            key, reduced_key, value, reduced_value, score_a, score_b, count_a, count_b,
            flags, blocks, offsets, count, hist_a, hist_b, active, temp, temp_bytes, stream, sort_bound);
#else
        for (unsigned physical = 0; physical < 2; ++physical) {
            stream4_shard_job_cuda(states + physical * cap, clean + physical, dirty + physical,
                processing + physical, threshold, cap, key, reduced_key, value, reduced_value,
                score_a, score_b, count_a, count_b, flags, blocks, offsets, count,
                hist_a + physical * SCORE_BIN_COUNT, hist_b + physical * SCORE_BIN_COUNT,
                active + physical, temp, temp_bytes, stream);
        }
#endif
        };
#ifdef BEAM_TEST_UNION_GRAPH
        if (!executable || graph_threshold != threshold || graph_sort_bound != sort_bound) {
            if (executable) { check(cudaGraphExecDestroy(executable)); executable = nullptr; }
            if (graph) { check(cudaGraphDestroy(graph)); graph = nullptr; }
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            enqueue();
            check(cudaStreamEndCapture(stream, &graph));
            check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
            graph_threshold = threshold;
            graph_sort_bound = sort_bound;
            std::cout << "union_graph=captured threshold=" << threshold << '\n';
        } else {
            std::cout << "union_graph=reused threshold=" << threshold << '\n';
        }
        check(cudaGraphLaunch(executable, stream));
#else
        enqueue();
#endif
        check(cudaGetLastError()); check(cudaStreamSynchronize(stream));
#ifdef BEAM_TEST_INDEX_SORT
        // The index-sort variant keeps threshold-compacted metadata stationary
        // throughout sorting and reduction; only the index arrays may move.
        std::vector<CandidateMeta> expected_stationary;
        for (const auto* candidates : {&a, &b}) for (const auto& c : *candidates)
            if (c.score_key <= threshold) expected_stationary.push_back(c);
        std::vector<CandidateMeta> actual_stationary(expected_stationary.size());
        if (!actual_stationary.empty())
            check(cudaMemcpy(actual_stationary.data(), value,
                             actual_stationary.size() * sizeof(CandidateMeta), cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < expected_stationary.size(); ++i) {
            const auto& x = expected_stationary[i];
            const auto& y = actual_stationary[i];
            if (!(x.hash == y.hash) || x.parent_idx != y.parent_idx ||
                x.score_key != y.score_key || x.route_packed != y.route_packed)
                throw std::runtime_error("index sort modified stationary metadata at " + std::to_string(i));
        }
        std::cout << "stationary_metadata=verified count=" << expected_stationary.size() << '\n';
#endif
    }
    bool verify(const std::vector<CandidateMeta>& a, const std::vector<CandidateMeta>& b, unsigned threshold) {
        using Key = std::pair<std::uint64_t, std::uint64_t>;
        std::map<Key, CandidateMeta> oracle, observed;
        auto order = [](const CandidateMeta& c) { return std::make_tuple(c.score_key, c.parent_idx, c.route_packed); };
        for (const auto* values : {&a, &b}) for (auto c : *values) {
            if (c.score_key > threshold) continue;
            const Key k{c.hash.hi, c.hash.lo};
            if (!oracle.count(k) || order(c) < order(oracle.at(k))) oracle[k] = c;
        }
        std::array<unsigned, 2> counts{}, dirt{}, busy{}, published{};
        check(cudaMemcpy(counts.data(), clean, sizeof(counts), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(dirt.data(), dirty, sizeof(dirt), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(busy.data(), processing, sizeof(busy), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(published.data(), active, sizeof(published), cudaMemcpyDeviceToHost));
        std::cout << "expected_unique=" << oracle.size() << " observed_count=" << counts[0]+counts[1] << '\n';
        if (counts[0] + counts[1] != oracle.size()) return false;
        std::vector<CandidateMeta> output(2 * cap);
        check(cudaMemcpy(output.data(), states, output.size() * sizeof(output[0]), cudaMemcpyDeviceToHost));
        for (unsigned physical = 0; physical < 2; ++physical) {
            if (counts[physical] > cap || dirt[physical] || busy[physical]) return false;
            std::vector<unsigned> expected(SCORE_BIN_COUNT, 0), actual(SCORE_BIN_COUNT);
            for (unsigned i = 0; i < counts[physical]; ++i) {
                auto c = output[physical * cap + i];
                if (c.score_key >= SCORE_BIN_COUNT) return false;
                ++expected[c.score_key];
                if (!observed.emplace(Key{c.hash.hi, c.hash.lo}, c).second) return false;
            }
            auto* h = (published[physical] & 1) ? hist_b : hist_a;
            check(cudaMemcpy(actual.data(), h + physical * SCORE_BIN_COUNT,
                             actual.size() * sizeof(unsigned), cudaMemcpyDeviceToHost));
            if (expected != actual) return false;
        }
        if (oracle.size() != observed.size()) return false;
        for (auto item : oracle) {
            if (!observed.count(item.first) || order(item.second) != order(observed.at(item.first))) return false;
        }
        return true;
    }
};

#ifdef BEAM_TEST_LOGICAL_UNION
// Independent union in final order. A duplicate at merge ordinals 255/256
// tests the split between CTAs. A strictly better row after the tie cutoff
// must survive even when earlier shards have spent the entire allowance.
void pressure_case(Fixture& f) {
    constexpr unsigned cap = 257, shards = 2, physical = 2 * shards;
    constexpr unsigned boundary = 3;
    using Key = std::pair<std::uint64_t, std::uint64_t>;
    using Payload = std::tuple<unsigned, std::uint64_t, unsigned>;
    auto order = [](const CandidateMeta& c) -> Payload {
        return {c.score_key, c.parent_idx, c.route_packed};
    };
    std::vector<CandidateMeta> input(physical * cap), observed(input.size());
    std::vector<unsigned> lengths(physical), result(physical), active(physical);
    std::array<std::map<Key, CandidateMeta>, shards> oracle;
    auto append = [&](unsigned bank, CandidateMeta c) {
        auto& n = lengths.at(bank);
        if (n >= cap || (n && !std::less<Key>{}(
                Key{input[bank * cap + n - 1].hash.hi, input[bank * cap + n - 1].hash.lo},
                Key{c.hash.hi, c.hash.lo}))) throw std::runtime_error("unsorted pressure fixture");
        input[bank * cap + n++] = c;
        auto [it, fresh] = oracle[bank / 2].emplace(Key{c.hash.hi, c.hash.lo}, c);
        if (!fresh && order(c) < order(it->second)) it->second = c;
    };
    for (unsigned i = 0; i < 255; ++i)
        append(i % 2, CandidateMeta{{i, 0}, i, i % 2 ? 3U : 1U, i});
    append(0, CandidateMeta{{255, 0}, 10, 3, 3});
    append(1, CandidateMeta{{255, 0}, 10, 3, 1});
    append(0, CandidateMeta{{256, 0}, 4, 3, 2});
    append(1, CandidateMeta{{256, 0}, 2, 3, 9});
    append(0, CandidateMeta{{257, 0}, 1, 3, 3});
    append(1, CandidateMeta{{257, 0}, 9, 1, 9});
    append(1, CandidateMeta{{258, 0}, 0, 4, 1});
    append(2, CandidateMeta{{2, 1}, 4, 3, 8});
    append(3, CandidateMeta{{3, 1}, 5, 3, 2});
    append(3, CandidateMeta{{UINT64_MAX, UINT64_MAX}, 7, 2, 1});
    auto* rows = f.alloc<CandidateMeta>(input.size());
    auto* clean = f.alloc<unsigned>(physical);
    auto* hist = f.alloc<unsigned>(physical * SCORE_BIN_COUNT);
    auto* index = f.alloc<unsigned>(physical);
    auto* remaining = f.alloc<std::uint64_t>(1);
    auto* allowance = f.alloc<std::uint64_t>(1);
    auto* first = f.alloc<CandidateMeta>(cap);
    auto* second = f.alloc<CandidateMeta>(cap);
    auto* prefix = f.alloc<std::uint64_t>(cap);
    std::vector<unsigned> bins(physical * SCORE_BIN_COUNT);
    for (const auto room : {0ULL, 130ULL, (1ULL << 32)}) {
        check(cudaMemcpy(rows, input.data(), input.size() * sizeof(input[0]), cudaMemcpyHostToDevice));
        check(cudaMemcpy(clean, lengths.data(), physical * sizeof(unsigned), cudaMemcpyHostToDevice));
        check(cudaMemset(index, 1, physical * sizeof(unsigned)));
        stream4_merge_clean_banks_cuda(rows, clean, hist, index, first, second, prefix, allowance,
            remaining, shards, cap, boundary, room, f.stream);
        check(cudaStreamSynchronize(f.stream));
        check(cudaMemcpy(result.data(), clean, physical * sizeof(unsigned), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(active.data(), index, physical * sizeof(unsigned), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(bins.data(), hist, bins.size() * sizeof(unsigned), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(observed.data(), rows, observed.size() * sizeof(input[0]), cudaMemcpyDeviceToHost));
        auto left = room;
        for (unsigned shard = 0; shard < shards; ++shard) {
            unsigned n = 0;
            for (const auto& entry : oracle[shard]) {
                const auto& expected = entry.second;
                if (expected.score_key > boundary || (expected.score_key == boundary && !left)) continue;
                if (expected.score_key == boundary) --left;
                const auto offset = 2U * cap * shard + n++;
                const auto& actual = observed.at(offset);
                if (!(expected.hash == actual.hash) || order(expected) != order(actual))
                    throw std::runtime_error("pressure payload or tie position differs");
                --bins.at(offset / cap * SCORE_BIN_COUNT + expected.score_key);
            }
            if (result[2 * shard] != std::min(n, cap) || result[2 * shard + 1] != n - std::min(n, cap))
                throw std::runtime_error("pressure count mismatch");
        }
        if (std::any_of(bins.begin(), bins.end(), [](auto v) { return v != 0; }) ||
            std::any_of(active.begin(), active.end(), [](auto v) { return v != 0; }))
            throw std::runtime_error("stale pressure histogram");
    }
    std::cout << "PRESSURE_ORACLE_PASS" << std::endl;
}
#endif
}
int main() {
    try {
        int n = 0; check(cudaGetDeviceCount(&n));
#ifdef BEAM_TEST_SINGLE_GPU
        if (n < 1) throw std::runtime_error("requires a physical GPU");
        n = 1;
        std::cout << "scope=local_single_gpu_only\n";
#else
        if (n != 2) throw std::runtime_error("requires two physical GPUs");
#endif
        bool passed = true;
        for (int gpu = 0; gpu < n; ++gpu) {
            check(cudaSetDevice(gpu)); Fixture f;
#ifdef BEAM_TEST_LOGICAL_UNION
            pressure_case(f);
#endif
            std::vector<CandidateMeta> a{{{1, 0}, 9, 5, 3}, {{2, 0}, 8, 2, 2}, {{3, 0}, 7, 7, 1}};
            std::vector<CandidateMeta> b{{{1, 0}, 10, 3, 0}, {{2, 0}, 4, 2, 1}};
            f.run(a, b, SCORE_MAX_KEY);
            std::cout << "gpu=" << gpu << ' ';
            passed = f.verify(a, b, SCORE_MAX_KEY) && passed;
#ifdef BEAM_TEST_LOGICAL_UNION
            // Same threshold, changed occupancy: graph replay must not retain
            // old counts or treat a legitimate all-ones Hash128 as a tail hole.
            const auto replay_edge = [&]() {
                f.run(a, b, SCORE_MAX_KEY);
                if (!f.verify(a, b, SCORE_MAX_KEY)) throw std::runtime_error("union occupancy edge mismatch");
            };
            a.clear(); b.clear(); replay_edge();
            for (unsigned i = 0; i < Fixture::cap; ++i)
                a.push_back(CandidateMeta{{i + 1U, 5}, SCORE_MAX_KEY, i, 0});
            replay_edge();
            b.swap(a); replay_edge();
            a = b; replay_edge();
            for (auto& candidate : b) candidate.hash.hi = 6;
            replay_edge(); // All 514 unique entries must survive: no shard cap.
            a.clear(); b.clear(); replay_edge();
            a.push_back(CandidateMeta{{UINT64_MAX, UINT64_MAX}, SCORE_MAX_KEY, 7, 3});
            replay_edge(); // One valid maximum key must not be mistaken for padding.
            b.push_back(CandidateMeta{{UINT64_MAX, UINT64_MAX}, SCORE_MAX_KEY, 8, 2});
            replay_edge();
            // Full-width key identity and the score/parent/route tie chain.
            a = {{{7, UINT64_MAX}, 5, 3, 9}, {{UINT64_MAX, 7}, 5, 3, 9},
                 {{17, 19}, 6, 4, 8}, {{17, 19}, 5, 4, 7}};
            b = {{{7, UINT64_MAX}, 4, 3, 11}, {{UINT64_MAX, 7}, 5, 3, 2},
                 {{17, 19}, 5, 4, 6}, {{17, 20}, 5, 4, 6}};
            replay_edge();
            a.clear(); b.clear(); replay_edge();
            std::mt19937 rng(918U + gpu);
            for (unsigned trial = 0; trial < 20; ++trial) {
                a.clear(); b.clear();
                for (unsigned i = 0; i < Fixture::cap; ++i) {
                    auto make = [&]() { return CandidateMeta{{rng() % (trial & 1 ? 40 : 9999), rng() % 3},
                                                              rng() % 50, static_cast<unsigned>(rng() % 17),
                                                              static_cast<unsigned>(rng() % 24)}; };
                    if (trial != 0) a.push_back(make());
                    if (trial > 1) b.push_back(make());
                }
                const unsigned threshold = trial % 3 == 0 ? 8 : SCORE_MAX_KEY;
                f.run(a, b, threshold);
                if (!f.verify(a, b, threshold)) throw std::runtime_error("union oracle mismatch trial=" + std::to_string(trial));
            }
#endif
        }
        if (!passed) { std::cerr << "FAIL: cross-buffer unique union missing\n"; return 1; }
        std::cout << "PASS: logical union and exact physical histograms\n"; return 0;
    } catch (const std::exception& e) { std::cerr << "ERROR: " << e.what() << '\n'; return 2; }
}
