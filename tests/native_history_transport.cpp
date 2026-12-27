// CPU engine for beam-runner. Replace CUDA allocations and completion events,
// keeping the actual slot writer, ABI registration and Rust owner in the loop.
#include "native/history_bridge.hpp"
#include "src/history_backpointer.hpp"
#include "src/history_budget.hpp"
#include "tools/host_memory_budget.hpp"
#include "third_party/nlohmann/json.hpp"
#include <cassert>
#include <cstring>
#include <fcntl.h>
#include <future>
#include <iostream>
#include <unistd.h>

using namespace beam;
namespace {
using cudaError_t = int;
using cudaStream_t = int*;
using cudaEvent_t = int*;
constexpr int cudaSuccess = 0, cudaErrorNotReady = 1, cudaStreamNonBlocking = 1;
constexpr int cudaHostRegisterPortable = 1, cudaHostAllocPortable = 1;
constexpr int cudaEventDefault = 0, cudaEventDisableTiming = 2;
int completed;
int cudaStreamCreateWithFlags(int** p, int) { *p = &completed; return 0; }
int cudaEventCreateWithFlags(int** p, int) { *p = &completed; return 0; }
int cudaEventCreate(int** p) { return cudaEventCreateWithFlags(p, 0); }
int cudaHostAlloc(void** p, size_t n, int) { return posix_memalign(p, alignof(CandidateMeta), n); }
void cudaFreeHost(void* p) { std::free(p); }
int cudaHostRegister(void*, size_t, int) { return 1; }
void cudaHostUnregister(void*) {}
int cudaEventSynchronize(int* p) { return *p; }
int cudaEventQuery(int* p) { return *p; }
int cudaEventElapsedTime(float*, int*, int*) { return 1; }
void cudaStreamSynchronize(int*) {}
void cudaStreamDestroy(int*) {}
void cudaEventDestroy(int*) {}
#define BEAM_CUDA_CHECK(call) do { if ((call) != 0) throw std::runtime_error(#call); } while (0)
uint32_t env_u32(const char*, uint32_t fallback) { return fallback; }
#include "tools/history/candidate_history.hpp"

constexpr uint32_t ranks = 127;
constexpr uint32_t boundary = 1U << (32 - 2 * 7 - 5); // 7-bit ranks, 5-bit moves
static_assert(MOVE_COUNT == 25);
static_assert(HistoryBackpointerLayout::select(boundary, ranks, MOVE_COUNT).entry_bytes() == 4);
static_assert(HistoryBackpointerLayout::select(boundary + 1, ranks, MOVE_COUNT).entry_bytes() == 8);

void roundtrip(CandidateHistoryMode mode, uint32_t capacity, bool request_compact) {
    const bool v2 = std::getenv("EXPECT_LEGACY_HISTORY") == nullptr;
    const auto requested = request_compact ? HistoryBackpointerLayout::select(capacity, ranks, MOVE_COUNT)
                                           : HistoryBackpointerLayout{};
    const auto width = v2 ? requested.entry_bytes() : sizeof(CandidateMeta);
    CpuCandidateHistory h;
    assert(h.rust_history && h.rust_history.accepts_compact() == v2);
    h.dir = std::filesystem::current_path();
    // Exactly one slot, one staging buffer and one static RAM reservation.
    const auto budget = capacity * (width + sizeof(HistoryEntry)) + MOVE_COUNT * sizeof(HistoryEntry);
    h.initialize(mode, capacity, 1, 1, 1, 0, 0, budget, 0, {}, requested, false, ranks);
    assert(h.gpu_entry_bytes() == width && !h.prune_enabled);
    auto& slot = h.acquire_slot();
    assert(slot.staging.empty());
    CandidateMeta expected[2]{};
    expected[0].parent_idx = capacity - 1;
    expected[0].route_packed = (126U << 16) | (109U << 8) | 24U;
    expected[1].parent_idx = 0;
    expected[1].route_packed = (1U << 16) | (2U << 8) | 3U;
    for (unsigned i = 0; i < 2; ++i) h.gpu_layout.store(slot.host, i, expected[i]);
    if (h.gpu_layout.is_compact()) {
        const auto* api = native::current_history_v2();
        assert(api);
        auto invalid = [&](const void* p, uint64_t count, uint32_t stride, uint64_t bytes) {
            assert(api->write_compact(api->base.user_data, 0, p, count, stride, bytes) == BEAM_FAILED);
        };
        invalid(nullptr, 1, width, width);
        invalid(static_cast<char*>(slot.host) + 1, 1, width, width);
        invalid(slot.host, 1, width, width - 1);
        invalid(slot.host, 1, 12 - width, 12 - width);
        invalid(slot.host, capacity + 1, width, (capacity + 1) * width);
        assert(api->base.write(api->base.user_data, 0, slot.host, 1) == BEAM_FAILED);
    }
    h.commit_slot(slot, 0, 2);
    h.finish_all();
    for (unsigned i = 0; i < 2; ++i) {
        const auto item = h.read_entry(0, i);
        assert(item.parent_idx == expected[i].parent_idx && item.route_packed == expected[i].route_packed);
    }
    const auto stats = h.rust_history.stats();
    assert(stats.bytes_pinned_slots == capacity * width && h.bytes_pinned_slots == stats.bytes_pinned_slots);
    assert(stats.bytes_received == 2 * width && h.bytes_received == stats.bytes_received);
    assert(stats.bytes_stored == 2 * sizeof(HistoryEntry));
    if (mode == CandidateHistoryMode::Disk) assert(stats.bytes_stored_disk == stats.bytes_stored);
    else assert(stats.bytes_stored_ram == stats.bytes_stored);
    std::cout << "history_host_abi=" << (v2 ? 2 : 1) << " width=" << width
              << " bytes_received=" << stats.bytes_received << " stored=" << stats.bytes_stored << '\n';
    h.destroy();
}

void check_owner() {
    roundtrip(CandidateHistoryMode::StaticHybrid, boundary, true);
    roundtrip(CandidateHistoryMode::Disk, boundary + 1, true);
    roundtrip(CandidateHistoryMode::Ram, boundary, false);
}
} // namespace

void beam_engine_layout(beam_layout_v1& layout) {
    layout = {1, sizeof(layout), STATE_LEN, STATE_STORAGE_LEN, STATE_ALIGNMENT, MOVE_COUNT, 32, 32, 16, 16};
}
int run_production_runner(int, char**) {
    if (auto* control = native::current_control()) {
        native::Job job;
        while (control->next(job)) {
            check_owner();
            control->complete(job.sequence);
        }
    } else {
        check_owner();
    }
    return 0;
}
