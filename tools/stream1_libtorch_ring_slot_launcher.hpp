#pragma once

#include "../cuda/dispatcher.hpp"
#include "../cuda/stream2.hpp"
#include "../src/types.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <optional>

namespace beam::stream1_libtorch {

struct RingSlotLauncherConfig {
    std::filesystem::path weight_dir;
    std::filesystem::path blend_dir;
    std::uint32_t* numeric_error = nullptr;
    int device_index = 0;
    std::uint32_t inference_parallelism = 0;
    std::uint32_t local_rank = 0;
    std::uint32_t b_micro = 0;
    std::uint32_t move_count = 0;
    const State128* current_frontier_states = nullptr;
    const std::uint32_t* frontier_logical_to_physical = nullptr;
    const std::uint64_t* parent_base = nullptr;
    const std::uint32_t* count = nullptr;
    std::uint32_t* score_ring = nullptr;
    Hash128* hash_ring = nullptr;
    const std::uint8_t* generators = nullptr;
    const State128* central_state = nullptr;
    const Hash128* zobrist = nullptr;
    Stream2SolvedBuffers solved{};

    // Required for mapped frontiers. The caller owns inference_parallelism * b_micro
    // device states and keeps them alive until all Stream1 lanes have finished.
    State128* frontier_gather_scratch = nullptr;
    bool identify_scorer = false;
    std::optional<bool> common_cutlass;
    // Absent for legacy standalone launcher clients. Present but empty
    // selects a standalone blend rather than rechecking path existence.
    std::optional<std::string> ensemble_manifest;
    std::optional<std::string> model_manifest;
};

class RingSlotLauncher {
public:
    explicit RingSlotLauncher(RingSlotLauncherConfig config);
    ~RingSlotLauncher();

    RingSlotLauncher(const RingSlotLauncher&) = delete;
    RingSlotLauncher& operator=(const RingSlotLauncher&) = delete;
    RingSlotLauncher(RingSlotLauncher&&) noexcept;
    RingSlotLauncher& operator=(RingSlotLauncher&&) noexcept;

    const DispatcherRingSlotLauncher& dispatcher_launcher() const;
    std::string scorer_identity() const;
    // Called only in disposable cold admission, never inside a search.
    static void begin_observation(int device);
    static void release_observation();
    std::uint64_t observe_forward(const DispatcherStreams& streams, std::uint32_t parents);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace beam::stream1_libtorch
